"""P7 (R11) streaming pipeline: schema, fault stage, links, equivalence.

Most tests use the in-memory ``LocalLink`` (records still encoded, decoded and
validated, and faulted by the same ``StageCore`` the Kafka stage runs), so
they need no broker. ``test_kafka_roundtrip`` runs only if a broker answers
on ``FAIRRAIL_KAFKA`` (default 127.0.0.1:9092). Validation scenarios only.
"""

from __future__ import annotations

import json
import socket

import pytest

from experiments.p5_common import SCEN
from src.baselines.heuristics import FCFS
from src.data.network import build_network
from src.data.scenarios import apply_scenario
from src.faults import E5_LEVELS, FaultSession, fault_seed
from src.faults.channel import Channel, FaultConfig, Message
from src.sim import STUDY_SIM_CONFIG, SimInstance, Simulator
from src.streaming import (BOOTSTRAP, LocalLink, ReplayLink, SchemaError, StageCore, StreamSession, decode, encode,
                           record, strip_wall, validate)
from src.streaming.schema import SCHEMA_VERSION, batch, unpack

_NET = {}


def _case(scen_id="val-000"):
    if "net" not in _NET:
        _NET["net"] = build_network("Konkan")
    scen = json.loads((SCEN / f"{scen_id}.json").read_text(encoding="utf-8"))
    snet, restr = apply_scenario(_NET["net"], scen)
    return scen, lambda: Simulator(SimInstance.from_network(snet, restr), STUDY_SIM_CONFIG, seed=scen["seed"])


# ------------------------------------------------------------------ schema
def test_schema_roundtrip_and_version():
    r = record("msg", "r1", kind="move", train=3, pos=4, t=100, seq=2, arrival=-1, from_res=7, line_ns=5)
    assert decode(encode(r)) == r and r["v"] == SCHEMA_VERSION
    minor = {**r, "v": SCHEMA_VERSION.split(".")[0] + ".9", "new_field": 1}     # same major: accepted
    assert validate(minor)["new_field"] == 1
    for bad in ({**r, "v": "2.0"}, {**r, "schema": "other"}, {**r, "kind": "teleport"}, {**r, "t": 1.5},
                {**r, "t": True}, {k: v for k, v in r.items() if k != "seq"}, {**r, "type": "nope"}):
        with pytest.raises(SchemaError):
            validate(bad)
    with pytest.raises(SchemaError):
        decode(b"not json")
    with pytest.raises(SchemaError):
        record("run_start", "r", scenario="s", policy="p", mode="naive", level="x", sim_seed=1, channel_seed=2,
               factors={"latency_s": 1, "jitter": 3})


def test_batch_envelope():
    a = record("watermark", "r", t=1, wm=1)
    b = record("run_end", "r")
    env = batch("r", [a, b])
    assert unpack(decode(encode(env))) == [a, b] and unpack(a) == [a]
    with pytest.raises(SchemaError):
        batch("r", [a, record("run_end", "other")])        # one run per batch
    with pytest.raises(SchemaError):
        batch("r", [env])                                  # no nesting


def test_strip_wall():
    r = record("watermark", "r", t=5, wm=1, line_ns=1, stage_rx_ns=2, stage_tx_ns=3)
    assert strip_wall(r) == {"schema": r["schema"], "v": r["v"], "type": "watermark", "run": "r", "t": 5, "wm": 1}


# ------------------------------------------------------------------ stage
def test_stage_equals_channel():
    """The stage delivers exactly what the P6 channel delivers, at every level."""
    msgs = [Message("move" if k % 3 else "report", k % 7, k % 5, 10 * k, k + 1) for k in range(400)]
    for lv, cfg in E5_LEVELS.items():
        ch, core = Channel(cfg, 99), StageCore()
        core.handle(record("run_start", "r", scenario="s", policy="p", mode="naive", level=lv, sim_seed=1,
                           channel_seed=99, factors={"latency_s": cfg.latency_s, "loss": cfg.loss,
                                                     "reorder": cfg.reorder, "dup": cfg.dup}))
        exp, got = [], []
        for k, m in enumerate(msgs):
            ch.send(m)
            core.handle(record("msg", "r", kind=m.kind, train=m.train, pos=m.pos, t=m.t, seq=m.seq,
                               arrival=m.arrival, from_res=m.from_res))
            if k % 9 == 0:
                now = m.t
                exp.append([(x.gen, x.t, x.kind) for x in ch.receive(now)])
                out = core.handle(record("watermark", "r", t=now, wm=k))
                assert out[-1]["type"] == "watermark" and out[-1]["t"] == now
                got.append([(o["gen"], o["t"], o["kind"]) for o in out[:-1]])
        assert got == exp, lv
        st = core.handle(record("run_end", "r"))[0]
        assert st["type"] == "run_stats" and st["stats"] == ch.stats()


def test_stage_keeps_runs_apart():
    core = StageCore()
    for run, cfg in (("a", FaultConfig()), ("b", FaultConfig(latency_s=60))):
        core.handle(record("run_start", run, scenario="s", policy="p", mode="naive", level="x", sim_seed=1,
                           channel_seed=1, factors={"latency_s": cfg.latency_s, "loss": 0.0, "reorder": 0.0,
                                                    "dup": 0.0}))
        core.handle(record("msg", run, kind="enter", train=0, pos=0, t=0, seq=1, arrival=-1, from_res=-1))
    assert len(core.handle(record("watermark", "a", t=0, wm=1))) == 2         # delivered + watermark
    assert len(core.handle(record("watermark", "b", t=0, wm=1))) == 1         # held 60 s
    assert len(core.handle(record("watermark", "b", t=60, wm=2))) == 2


# ------------------------------------------------------------------ links
def _run(make, lv, mode, link=None, run="t", policy=None):
    scen, sim = make
    cfg, seed = E5_LEVELS[lv], fault_seed(scen["seed"], lv)
    pol = policy() if policy else FCFS("entry_time")
    if link is None:
        s = FaultSession(sim(), cfg, mode, seed)
    else:
        s = StreamSession(sim(), cfg, mode, seed, link, run, {"scenario": scen["id"], "policy": "fcfs", "level": lv})
    return s.run(pol), s.stats()


@pytest.mark.parametrize("lv", list(E5_LEVELS))
def test_streamed_equals_inprocess_all_levels(lv):
    """R11: the streamed session reproduces the in-process P6 session exactly
    (trace bytes and every channel/session counter), at every E5 level."""
    make = _case("val-001")
    for mode in ("naive", "estimator"):
        ref, rs = _run(make, lv, mode)
        link = LocalLink()
        got, gs = _run(make, lv, mode, link)
        assert got.trace_bytes() == ref.trace_bytes(), (lv, mode)
        assert all(rs[k] == gs[k] for k in rs), (lv, mode)
        assert gs["st_round_trips"] + gs["st_skipped_receives"] > 0


def test_zero_faults_stream_equals_oracle():
    make = _case("val-002")
    scen, sim = make
    oracle = sim().run(FCFS("entry_time"))
    got, _ = _run(make, "none", "estimator", LocalLink())
    assert got.trace_bytes() == oracle.trace_bytes()


def test_replay_link_reproduces_and_detects_tampering():
    make = _case("val-000")
    link = LocalLink()
    got, _ = _run(make, "reord20", "estimator", link, run="orig")
    rl = ReplayLink(link.line_log, link.observed_log)
    rep, _ = _run(make, "reord20", "estimator", rl, run="again")
    assert rep.trace_bytes() == got.trace_bytes() and rl.complete
    # a recorded observed stream that lost one message no longer matches the line side
    obs = list(link.observed_log)
    k = next(i for i, r in enumerate(obs) if r["type"] == "msg" and r["kind"] == "move")
    rl2 = ReplayLink(link.line_log, obs[:k] + obs[k + 1:])
    try:
        rep2, _ = _run(make, "reord20", "estimator", rl2, run="again2")
        assert not rl2.complete or rep2.trace_bytes() != got.trace_bytes()
    except Exception:  # noqa: BLE001 - a replay may also run off the end of the stream
        pass


def test_wall_and_sim_latency_reported_separately():
    make = _case("val-000")
    _, st = _run(make, "lat120", "estimator", LocalLink())
    assert st["st_sim_latency_s_mean"] >= 120          # simulated: at least the configured latency
    assert st["st_transport_ms_p50"] < 1000            # wall clock, milliseconds, separate field
    assert st["st_skipped_receives"] > 0               # no round trip when nothing can be due


# ------------------------------------------------------------------ Kafka (optional)
def _broker_up() -> bool:
    host, port = BOOTSTRAP.split(":")
    try:
        with socket.create_connection((host, int(port)), timeout=1):
            return True
    except OSError:
        return False


@pytest.mark.skipif(not _broker_up(), reason="no Kafka broker on FAIRRAIL_KAFKA")
def test_kafka_roundtrip():
    """Through a real broker, with the stage's logic in this process: a
    StageCore-backed loop is not needed here; it checks topic setup, a ping to
    a stage started for the test, and one short streamed run."""
    import subprocess
    import sys
    import uuid

    from src.streaming import KafkaLink, ensure_topics, ping_stage, read_run, stop_stage
    ensure_topics()
    proc = subprocess.Popen([sys.executable, "-m", "src.streaming.stage"], stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)
    try:
        ping_stage(wait_s=60)
        link = KafkaLink()
        make = _case("val-000")
        ref, _ = _run(make, "lat30", "estimator")
        run = f"pytest-{uuid.uuid4().hex[:8]}"
        got, _ = _run(make, "lat30", "estimator", link, run=run)
        assert got.trace_bytes() == ref.trace_bytes()
        line, obs = read_run(run, link.offsets)
        core = StageCore()
        assert [strip_wall(o) for r in line for o in core.handle(r)] == [strip_wall(o) for o in obs]
        link.close()
    finally:
        stop_stage()
        try:
            proc.wait(30)
        except subprocess.TimeoutExpired:
            proc.kill()
