"""R11: the fault stage. Applies the Stage 2 fault model on the stream (P7).

The stage reads the line topic and writes the observed topic. For every run
it keeps one ``Channel`` (``src/faults/channel.py``, the same class and seed
as P6), so the stream is faulted exactly as the in-process channel faults it:

* ``run_start``: a new ``Channel(factors, channel_seed)`` for the run;
* ``msg``: ``Channel.send`` (it may drop, delay, hold back or duplicate it);
* ``watermark`` at simulated time ``t``: ``Channel.receive(t)``, i.e. every
  copy due by ``t`` in delivery order, written to the observed topic, then
  the watermark itself, so the consumer knows the batch for ``t`` is complete;
* ``run_end``: the channel's counters as a ``run_stats`` record.

``StageCore`` is the transport-free part (used as is by the Kafka loop, by
the in-memory link of the tests and by replay). ``serve`` is the Kafka loop:

    python -m src.streaming.stage            # until a ``stop`` record

Simulation, synthetic.
"""

from __future__ import annotations

import sys
import time

from src.faults.channel import Channel, FaultConfig, Message

from .schema import (BOOTSTRAP, CONSUMER, LINE_TOPIC, OBSERVED_TOPIC, PRODUCER, SchemaError, batch, decode,
                     encode, msg_fields, record, unpack)


class StageCore:
    def __init__(self):
        self.channels: dict[str, Channel] = {}
        self.meta: dict[str, dict[int, int]] = {}      # run -> gen -> line_ns
        self.n_in = self.n_out = self.n_rejected = 0

    def handle(self, rec: dict, rx_ns: int = 0) -> list[dict]:
        """One line record in, the observed records it releases out (wall
        stamps ``stage_rx_ns`` filled here; ``stage_tx_ns`` by the transport)."""
        self.n_in += 1
        rtype, run = rec["type"], rec["run"]
        out: list[dict] = []
        if rtype == "run_start":
            self.channels[run] = Channel(FaultConfig(**rec["factors"]), rec["channel_seed"])
            self.meta[run] = {}
        elif rtype == "msg":
            ch = self.channels[run]
            self.meta[run][ch.n_gen] = rec.get("line_ns", 0)
            ch.send(Message(rec["kind"], rec["train"], rec["pos"], rec["t"], rec["seq"], rec["arrival"],
                            rec["from_res"]))
        elif rtype == "watermark":
            ch, meta, t = self.channels[run], self.meta[run], rec["t"]
            for m in ch.receive(t):
                out.append(record("msg", run, **msg_fields(m), gen=m.gen, deliver_t=t,
                                  line_ns=meta.get(m.gen, 0), stage_rx_ns=rx_ns))
            out.append(record("watermark", run, t=t, wm=rec["wm"], line_ns=rec.get("line_ns", 0),
                              stage_rx_ns=rx_ns))
        elif rtype == "run_end":
            ch = self.channels.pop(run)
            self.meta.pop(run, None)
            out.append(record("run_stats", run, stats=ch.stats()))
        elif rtype == "ping":
            out.append(record("pong", run, nonce=rec["nonce"]))
        self.n_out += len(out)
        return out


def serve(bootstrap: str = BOOTSTRAP, idle_exit_s: float | None = None) -> int:
    """Kafka loop: line topic in, observed topic out, until a ``stop`` record.
    Each input Kafka message (a batch) gives at most one output message per run."""
    from confluent_kafka import Consumer, Producer, TopicPartition

    from .link import ensure_topics
    ensure_topics(bootstrap)
    prod = Producer({"bootstrap.servers": bootstrap, **PRODUCER})
    cons = Consumer({"bootstrap.servers": bootstrap, "group.id": "fairrail-fault-stage",
                     **CONSUMER})
    tp = TopicPartition(LINE_TOPIC, 0)
    _, hi = cons.get_watermark_offsets(tp, timeout=10)
    cons.assign([TopicPartition(LINE_TOPIC, 0, hi)])
    core = StageCore()
    last = time.monotonic()
    print(f"fault stage: reading {LINE_TOPIC} from offset {hi}", flush=True)
    while True:
        m = cons.poll(0.2)
        if m is None:
            if idle_exit_s is not None and time.monotonic() - last > idle_exit_s:
                break
            continue
        if m.error():
            print(f"fault stage: {m.error()}", file=sys.stderr, flush=True)
            continue
        last = time.monotonic()
        rx = time.time_ns()
        try:
            rec = decode(m.value())
        except SchemaError as e:              # skipped and counted, never fatal
            core.n_rejected += 1
            print(f"fault stage: rejected record at offset {m.offset()}: {e}", file=sys.stderr, flush=True)
            continue
        if any(r["type"] == "stop" for r in unpack(rec)):
            break
        outs = [o for r in unpack(rec) for o in core.handle(r, rx)]
        by_run: dict[str, list[dict]] = {}
        for o in outs:
            by_run.setdefault(o["run"], []).append(o)
        for run, recs in by_run.items():      # one Kafka message per run and input message
            tx = time.time_ns()
            for o in recs:
                o["stage_tx_ns"] = tx
            prod.produce(OBSERVED_TOPIC, encode(batch(run, recs)), key=run.encode())
        if outs:
            prod.flush()
    prod.flush()
    cons.close()
    print(f"fault stage: stopped ({core.n_in} records in, {core.n_out} out, {core.n_rejected} rejected)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(serve())
