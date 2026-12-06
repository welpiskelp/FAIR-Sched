"""R11: the line-to-dispatcher link over the stream (P7).

A link stands in for P6's in-process ``Channel`` inside ``StreamSession``: it
has the same ``send(msg)`` / ``receive(now)`` / ``stats()`` interface, but the
messages travel as records:

    line side --LINE_TOPIC--> fault stage --OBSERVED_TOPIC--> dispatcher

``receive(now)`` publishes a watermark at ``now`` and waits for the stage to
pass it back; the observed messages before it are exactly those
``Channel.receive(now)`` returns in process (same class, same seed, same
order). If nothing was sent since the last call at the same ``now``, nothing
new can be due, so no round trip is made (the in-process channel would also
return nothing).

Transports:

* ``KafkaLink``: Kafka (the R11 pipeline; the stage runs in its own process);
* ``LocalLink``: a ``StageCore`` in memory, records still JSON-encoded and
  validated (unit tests without a broker);
* ``ReplayLink``: replays a stored run from its recorded records and checks
  that the line side sends the same records again (E6 replay).

The link also measures, per delivered message, wall-clock latency (transport
only, and end to end including the simulated hold in the fault stage) and
simulated latency (delivery time minus event time), reported separately.
"""

from __future__ import annotations

import time
import uuid
from collections import deque

from src.faults.channel import FaultConfig, Message

from .schema import (BOOTSTRAP, CLIENT, CONSUMER, LINE_TOPIC, OBSERVED_TOPIC, PRODUCER, batch, decode, encode,
                     factors_of,
                     msg_fields, record, strip_wall, to_message, unpack)
from .stage import StageCore


class LinkError(RuntimeError):
    pass


def _pct(xs: list[float], q: float) -> float:
    if not xs:
        return float("nan")
    s = sorted(xs)
    return s[min(len(s) - 1, int(round(q * (len(s) - 1))))]


class _LinkBase:
    """Run protocol shared by every transport."""

    def __init__(self):
        self.run_id: str | None = None
        self.ch_stats: dict = {}

    # transport hooks -------------------------------------------------------
    def _publish(self, rec: dict) -> None: ...
    def _flush(self) -> None: ...
    def _next_observed(self) -> dict: ...

    # protocol ----------------------------------------------------------------
    def start_run(self, run_id: str, faults: FaultConfig, channel_seed: int, meta: dict) -> None:
        self.run_id = run_id
        self._pending = 0
        self._last_now = None
        self._wm = 0
        self.n_line = self.n_observed = self.round_trips = self.skipped = 0
        self.rt_ms: list[float] = []
        self.transport_ms: list[float] = []
        self.e2e_ms: list[float] = []
        self.sim_lat_s: list[int] = []
        self.ch_stats = {}
        self._publish(record("run_start", run_id, factors=factors_of(faults), channel_seed=channel_seed,
                             line_ns=time.time_ns(), **meta))

    def send(self, msg: Message) -> None:
        self._pending += 1
        self.n_line += 1
        self._publish(record("msg", self.run_id, **msg_fields(msg), line_ns=time.time_ns()))

    def receive(self, now: int) -> list[Message]:
        if not self._pending and now == self._last_now:
            self.skipped += 1
            return []
        self._pending, self._last_now = 0, now
        self._wm += 1
        t0 = time.perf_counter()
        self._publish(record("watermark", self.run_id, t=now, wm=self._wm, line_ns=time.time_ns()))
        self._flush()
        out = []
        while True:
            rec = self._next_observed()
            rx = time.time_ns()
            if rec["type"] == "watermark":
                if rec["t"] != now or rec["wm"] != self._wm:
                    raise LinkError(f"watermark {rec['wm']}@{rec['t']} != {self._wm}@{now}")
                break
            if rec["type"] != "msg":
                raise LinkError(f"unexpected {rec['type']} record inside a batch")
            out.append(to_message(rec))
            self.n_observed += 1
            self.sim_lat_s.append(rec["deliver_t"] - rec["t"])
            if rec.get("line_ns") and rec.get("stage_tx_ns"):
                self.transport_ms.append(((rec["stage_rx_ns"] - rec["line_ns"]) + (rx - rec["stage_tx_ns"])) / 1e6)
                self.e2e_ms.append((rx - rec["line_ns"]) / 1e6)
        self.round_trips += 1
        self.rt_ms.append((time.perf_counter() - t0) * 1e3)
        return out

    def end_run(self) -> dict:
        self._publish(record("run_end", self.run_id, line_ns=time.time_ns()))
        self._flush()
        while True:
            rec = self._next_observed()
            if rec["type"] == "run_stats":
                self.ch_stats = rec["stats"]
                return self.ch_stats
            raise LinkError(f"unexpected {rec['type']} record after run_end")

    def stats(self) -> dict:
        """Channel counters as reported by the fault stage (P6 ``Channel.stats``)."""
        return dict(self.ch_stats)

    def stream_stats(self) -> dict:
        r = lambda x: round(x, 4) if x == x else x  # noqa: E731
        return {"st_line_records": self.n_line, "st_observed_msgs": self.n_observed,
                "st_round_trips": self.round_trips, "st_skipped_receives": self.skipped,
                "st_rt_ms_p50": r(_pct(self.rt_ms, .5)), "st_rt_ms_p95": r(_pct(self.rt_ms, .95)),
                "st_rt_ms_max": r(max(self.rt_ms, default=float("nan"))),
                "st_transport_ms_p50": r(_pct(self.transport_ms, .5)),
                "st_transport_ms_p95": r(_pct(self.transport_ms, .95)),
                "st_transport_ms_p99": r(_pct(self.transport_ms, .99)),
                "st_e2e_wall_ms_p50": r(_pct(self.e2e_ms, .5)), "st_e2e_wall_ms_p95": r(_pct(self.e2e_ms, .95)),
                "st_sim_latency_s_mean": r(sum(self.sim_lat_s) / max(1, len(self.sim_lat_s))),
                "st_sim_latency_s_p95": _pct(self.sim_lat_s, .95) if self.sim_lat_s else float("nan"),
                "st_sim_latency_s_max": max(self.sim_lat_s, default=0)}


class LocalLink(_LinkBase):
    """In-memory transport: records are encoded, decoded and validated, and
    processed by a ``StageCore`` as the Kafka stage would."""

    def __init__(self):
        super().__init__()
        self.core = StageCore()
        self.queue: list[bytes] = []
        self.line_log: list[dict] = []
        self.observed_log: list[dict] = []

    def _publish(self, rec):
        rec = decode(encode(rec))
        self.line_log.append(rec)
        for o in self.core.handle(rec, time.time_ns()):
            o["stage_tx_ns"] = time.time_ns()
            self.observed_log.append(o)
            self.queue.append(encode(o))

    def _flush(self):
        pass

    def _next_observed(self):
        if not self.queue:
            raise LinkError("no observed record pending")
        return decode(self.queue.pop(0))


class ReplayLink(_LinkBase):
    """Replays one stored run: serves its recorded observed records, and checks
    that every line record the session sends equals the recorded one (wall
    stamps aside)."""

    def __init__(self, line_recs: list[dict], observed_recs: list[dict]):
        super().__init__()
        self.line = [strip_wall(r) for r in line_recs]
        self.obs = list(observed_recs)
        self.li = self.oi = 0
        self.mismatch: str | None = None

    def _publish(self, rec):
        exp = self.line[self.li] if self.li < len(self.line) else None
        got = strip_wall(rec)
        if got["type"] == "run_start":          # run id and wall fields differ by design
            got = {k: v for k, v in got.items() if k != "run"}
            exp = {k: v for k, v in (exp or {}).items() if k != "run"}
        elif exp is not None:
            exp = {**exp, "run": got["run"]}
        if got != exp and self.mismatch is None:
            self.mismatch = f"line record {self.li}: {got} != {exp}"
        self.li += 1

    def _flush(self):
        pass

    def _next_observed(self):
        if self.oi >= len(self.obs):
            raise LinkError("replay ran past the recorded observed stream")
        rec = self.obs[self.oi]
        self.oi += 1
        return rec

    @property
    def complete(self) -> bool:
        return self.mismatch is None and self.li == len(self.line) and self.oi == len(self.obs)


# --------------------------------------------------------------------- Kafka
def ensure_topics(bootstrap: str = BOOTSTRAP) -> None:
    from confluent_kafka.admin import AdminClient, NewTopic
    admin = AdminClient({"bootstrap.servers": bootstrap, **CLIENT})
    have = admin.list_topics(timeout=10).topics
    new = [NewTopic(t, 1, 1) for t in (LINE_TOPIC, OBSERVED_TOPIC) if t not in have]
    for _, f in admin.create_topics(new).items() if new else []:
        try:
            f.result()
        except Exception as e:  # noqa: BLE001 - created concurrently by another process
            if "TOPIC_ALREADY_EXISTS" not in str(e):
                raise
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:          # wait until both partitions have a leader
        md = admin.list_topics(timeout=10).topics
        if all(t in md and md[t].partitions and md[t].partitions[0].leader >= 0 for t in (LINE_TOPIC, OBSERVED_TOPIC)):
            return
        time.sleep(0.2)
    raise LinkError("topics have no leader")


def end_offsets(bootstrap: str = BOOTSTRAP) -> dict:
    from confluent_kafka import Consumer, TopicPartition
    c = Consumer({"bootstrap.servers": bootstrap, **CLIENT, "group.id": f"fairrail-offsets-{uuid.uuid4().hex}"})
    try:
        return {t: c.get_watermark_offsets(TopicPartition(t, 0), timeout=10)[1] for t in (LINE_TOPIC, OBSERVED_TOPIC)}
    finally:
        c.close()


class KafkaLink(_LinkBase):
    """Kafka transport. One link serves one run at a time; it reads the
    observed topic from where it stood when the link was created."""

    def __init__(self, bootstrap: str = BOOTSTRAP, timeout_s: float = 60.0):
        super().__init__()
        from confluent_kafka import Consumer, Producer, TopicPartition
        self.bootstrap, self.timeout_s = bootstrap, timeout_s
        self.prod = Producer({"bootstrap.servers": bootstrap, **PRODUCER})
        self.cons = Consumer({"bootstrap.servers": bootstrap, "group.id": f"fairrail-dispatcher-{uuid.uuid4().hex}",
                              **CONSUMER})
        _, hi = self.cons.get_watermark_offsets(TopicPartition(OBSERVED_TOPIC, 0), timeout=10)
        self.cons.assign([TopicPartition(OBSERVED_TOPIC, 0, hi)])
        self.offsets: dict = {}
        self._out: list[dict] = []
        self._inbox: deque = deque()

    def start_run(self, run_id, faults, channel_seed, meta):
        self.offsets = {f"start_{k}": v for k, v in end_offsets(self.bootstrap).items()}
        super().start_run(run_id, faults, channel_seed, meta)

    def end_run(self):
        st = super().end_run()
        self.offsets.update({f"end_{k}": v for k, v in end_offsets(self.bootstrap).items()})
        return st

    def _publish(self, rec):
        if self._out and self._out[0]["run"] != rec["run"]:
            self._flush()
        self._out.append(rec)

    def _flush(self):
        """Sends the records gathered since the last flush as one batch."""
        if self._out:
            recs, self._out = self._out, []
            self.prod.produce(LINE_TOPIC, encode(batch(recs[0]["run"], recs)), key=recs[0]["run"].encode())
        if self.prod.flush(self.timeout_s) > 0:
            raise LinkError("line records not delivered")

    def _next_observed(self):
        if self._inbox:
            return self._inbox.popleft()
        deadline = time.monotonic() + self.timeout_s
        while time.monotonic() < deadline:
            m = self.cons.poll(0.5)
            if m is None:
                continue
            if m.error():
                raise LinkError(str(m.error()))
            rec = decode(m.value())
            if rec["run"] == self.run_id:
                self._inbox.extend(unpack(rec))
                return self._inbox.popleft()
        raise LinkError(f"no observed record for run {self.run_id} within {self.timeout_s} s (is the fault stage running?)")

    def close(self):
        self.prod.flush(10)
        self.cons.close()


def read_run(run_id: str, offsets: dict, bootstrap: str = BOOTSTRAP) -> tuple[list[dict], list[dict]]:
    """A stored run's records, read back from Kafka (replay): (line, observed)."""
    from confluent_kafka import Consumer, TopicPartition
    out = []
    for topic in (LINE_TOPIC, OBSERVED_TOPIC):
        lo, hi = offsets[f"start_{topic}"], offsets[f"end_{topic}"]
        c = Consumer({"bootstrap.servers": bootstrap, **CLIENT, "group.id": f"fairrail-replay-{uuid.uuid4().hex}",
                      "enable.auto.commit": False})
        c.assign([TopicPartition(topic, 0, lo)])
        recs, pos = [], lo
        deadline = time.monotonic() + 120
        while pos < hi and time.monotonic() < deadline:
            for m in c.consume(10000, 1.0):
                if m.error():
                    raise LinkError(str(m.error()))
                pos = m.offset() + 1
                rec = decode(m.value())
                if rec["run"] == run_id:
                    recs.extend(unpack(rec))
                if pos >= hi:
                    break
        c.close()
        if pos < hi:
            raise LinkError(f"replay of {topic} stopped at offset {pos} < {hi}")
        out.append(recs)
    return out[0], out[1]


def ping_stage(bootstrap: str = BOOTSTRAP, wait_s: float = 60.0) -> float:
    """Round trip through the fault stage; returns seconds. Retries until the
    stage answers (it reads the line topic from where it stood at start)."""
    link = KafkaLink(bootstrap, timeout_s=1.0)
    nonce = uuid.uuid4().hex
    link.run_id = "control"
    t0 = time.monotonic()
    try:
        while time.monotonic() - t0 < wait_s:
            link._publish(record("ping", "control", nonce=nonce))
            link._flush()
            try:
                while True:
                    rec = link._next_observed()
                    if rec["type"] == "pong" and rec["nonce"] == nonce:
                        return time.monotonic() - t0
            except LinkError:
                continue
        raise LinkError("fault stage did not answer")
    finally:
        link.close()


def stop_stage(bootstrap: str = BOOTSTRAP) -> None:
    from confluent_kafka import Producer
    p = Producer({"bootstrap.servers": bootstrap, **CLIENT})
    p.produce(LINE_TOPIC, encode(batch("control", [record("stop", "control")])))
    p.flush(10)
