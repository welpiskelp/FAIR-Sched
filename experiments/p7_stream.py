"""P7 / E6: streamed vs in-process equivalence, replay, load test (docs/p7_protocol.md).

Needs the Kafka broker (``docker compose -f docker/kafka-compose.yml up -d``).
Starts the fault stage (``python -m src.streaming.stage``) itself and stops it
at the end. Validation scenarios only: the test scenarios are not loaded.

    python -m experiments.p7_stream check [workers]   # equivalence + replay  -> results/p7/e6_runs.csv
    python -m experiments.p7_stream load              # load test + burst replay -> results/p7/e6_load.csv
    python -m experiments.p7_stream report            # e6_checks.json from the two files
    python -m experiments.p7_stream all [workers]
    python -m experiments.p7_stream demo [runs]       # a few streamed runs for the UI's live panel; writes no results

No research claim: P7 checks that the pipeline reproduces P6 exactly and
reports its wall-clock cost. Simulation, synthetic.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import re
import subprocess
import sys
import time
import uuid
from multiprocessing import Pool

from experiments.p5_common import SCEN, make_policy
from src.baselines.common import Timed
from src.baselines.heuristics import FCFS
from src.data.loader import REPO_ROOT
from src.data.network import build_network
from src.data.scenarios import apply_scenario
from src.faults import E5_LEVELS, FaultSession, fault_seed
from src.sim import STUDY_SIM_CONFIG, SimInstance, Simulator
from src.utils.runlog import run_metadata, write_json

OUT = REPO_ROOT / "results" / "p7"
TRACES = REPO_ROOT / "results" / "runs" / "p7"
SAMPLES = OUT / "sample_traces"
SPLIT = "val"
RL_V2, AGE = "v2_fair_l0.25_t20", "p6_age_l0.25_t20"
LABEL = "simulation, synthetic"

# protocol §3: which runs E6 streams
ZERO_POLICIES = ["fcfs", "heur:0:1:0:1200", f"rl:{RL_V2}:0", f"rl:{AGE}:0"]
NONZERO = [lv for lv in E5_LEVELS if lv != "none"]
FAULT_SCEN = 5                      # first 5 validation scenarios for the faulted runs
SAMPLE_JOBS = {("fcfs", "estimator", "none", "val-000"), ("fcfs", "estimator", "lat120", "val-000"),
               ("heur:0:1:0:1200", "estimator", "none", "val-000"), (f"rl:{RL_V2}:0", "estimator", "none", "val-000")}

_W: dict = {}


def _scen_ids() -> list[str]:
    return sorted(p.stem for p in SCEN.glob(f"{SPLIT}-*.json"))


def jobs() -> list[tuple[str, str, str, str]]:
    sc = _scen_ids()
    out = [(p, "estimator", "none", s) for p in ZERO_POLICIES for s in sc]
    out += [("fcfs", "estimator", lv, s) for lv in NONZERO for s in sc[:FAULT_SCEN]]
    out += [(f"rl:{RL_V2}:0", "estimator", lv, s) for lv in ("lat120", "loss10") for s in sc[:FAULT_SCEN]]
    out += [("fcfs", "naive", lv, s) for lv in ("reord20", "dup10") for s in sc[:FAULT_SCEN]]
    return out


def _setup(scen_id: str):
    if "net" not in _W:
        _W["net"] = build_network("Konkan")
    scen = json.loads((SCEN / f"{scen_id}.json").read_text(encoding="utf-8"))
    snet, restr = apply_scenario(_W["net"], scen)
    return scen, snet, restr


def _policy(spec: str, scen: dict):
    return Timed(FCFS("entry_time") if spec == "fcfs" else make_policy(spec, _W["net"], scen))


def _sim(snet, restr, scen):
    return Simulator(SimInstance.from_network(snet, restr), STUDY_SIM_CONFIG, seed=scen["seed"])


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", s)


def run_job(job: tuple[str, str, str, str]) -> dict:
    """One E6 job: in-process reference(s), the streamed run, and its replays."""
    from src.streaming import KafkaLink, ReplayLink, StageCore, StreamSession, read_run, strip_wall
    spec, mode, level, scen_id = job
    scen, snet, restr = _setup(scen_id)
    faults, cseed = E5_LEVELS[level], fault_seed(scen["seed"], level)
    meta = {"scenario": scen_id, "policy": spec, "level": level}
    if "link" not in _W:
        _W["link"] = KafkaLink()
    link = _W["link"]

    # in-process references
    t0 = time.perf_counter()
    ref_sess = FaultSession(_sim(snet, restr, scen), faults, mode, cseed)
    ref = ref_sess.run(_policy(spec, scen))
    wall_ref = time.perf_counter() - t0
    ref_stats = ref_sess.stats()
    oracle_sha = ""
    if level == "none" and not spec.startswith(f"rl:{AGE}"):
        oracle_sha = _sha(_sim(snet, restr, scen).run(_policy(spec, scen)).trace_bytes(spec))

    # streamed
    run_id = f"e6-{_safe(spec)}-{mode}-{level}-{scen_id}-{uuid.uuid4().hex[:8]}"
    t0 = time.perf_counter()
    sess = StreamSession(_sim(snet, restr, scen), faults, mode, cseed, link, run_id, meta)
    res = sess.run(_policy(spec, scen))
    wall_stream = time.perf_counter() - t0
    st = sess.stats()
    offsets = dict(link.offsets)
    tb = res.trace_bytes(spec)
    d = TRACES / _safe(spec)
    d.mkdir(parents=True, exist_ok=True)
    with gzip.open(d / f"{scen_id}_{mode}_{level}.jsonl.gz", "wb") as fh:
        fh.write(tb)
    if (spec, mode, level, scen_id) in SAMPLE_JOBS:
        SAMPLES.mkdir(parents=True, exist_ok=True)
        (SAMPLES / f"{_safe(spec)}_{scen_id}_{mode}_{level}.jsonl.gz").write_bytes(gzip.compress(tb, mtime=0))

    # replay 1: the stored line stream through a fresh fault stage
    t0 = time.perf_counter()
    line, obs = read_run(run_id, offsets)
    core = StageCore()
    again = [strip_wall(o) for r in line for o in core.handle(r)]
    stage_replay_ok = again == [strip_wall(o) for o in obs]
    # replay 2: the closed loop fed from the stored observed stream
    rl = ReplayLink(line, obs)
    rep = StreamSession(_sim(snet, restr, scen), faults, mode, cseed, rl, run_id + "-replay", meta).run(_policy(spec, scen))
    loop_replay_ok = rep.trace_bytes(spec) == tb and rl.complete
    wall_replay = time.perf_counter() - t0

    ch_keys = [k for k in ref_stats if k.startswith("ch_")]
    stats_equal = all(ref_stats[k] == st[k] for k in ch_keys) and all(
        ref_stats[k] == st[k] for k in ("commands", "stale_commands", "guard_rejections", "epochs",
                                         "belief_pos_errors", "belief_checks"))
    return {"label": LABEL, "policy": spec, "mode": mode, "level": level, "scenario": scen_id, "split": scen["split"],
            "sim_seed": scen["seed"], "channel_seed": cseed, "run_id": run_id, "status": res.status,
            "n_unfinished": len(res.unfinished),
            "trace_sha256_stream": _sha(tb), "trace_sha256_inprocess": _sha(ref.trace_bytes(spec)),
            "trace_sha256_oracle": oracle_sha,
            "equal_inprocess": tb == ref.trace_bytes(spec),
            "equal_oracle": (_sha(tb) == oracle_sha) if oracle_sha else "",
            "stats_equal": stats_equal, "stage_replay_ok": stage_replay_ok, "loop_replay_ok": loop_replay_ok,
            "replay_mismatch": rl.mismatch or "",
            "line_records": len(line), "observed_records": len(obs),
            "wall_s_inprocess": round(wall_ref, 3), "wall_s_stream": round(wall_stream, 3),
            "wall_s_replay": round(wall_replay, 3),
            "belief_error_rate": st["belief_error_rate"], "ch_sent": st["ch_sent"], "ch_lost": st["ch_lost"],
            "ch_delivered": st["ch_delivered"], "ch_loss_rate": st["ch_loss_rate"],
            "ch_reorder_rate": st["ch_reorder_rate"], "ch_dup_rate": st["ch_dup_rate"],
            **{k: v for k, v in st.items() if k.startswith("st_")},
            **{f"offset_{k}": v for k, v in offsets.items()}}


def _init_worker():
    import torch
    torch.set_num_threads(1)


class Stage:
    """The fault stage as its own process, for the duration of a ``with``."""

    def __enter__(self):
        from src.streaming import ensure_topics, ping_stage
        ensure_topics()
        OUT.mkdir(parents=True, exist_ok=True)
        self.log = open(OUT / "stage.log", "a", encoding="utf-8")
        self.proc = subprocess.Popen([sys.executable, "-m", "src.streaming.stage"], stdout=self.log,
                                     stderr=subprocess.STDOUT, cwd=REPO_ROOT)
        print(f"fault stage up ({ping_stage():.2f} s)", flush=True)
        return self

    def __exit__(self, *exc):
        from src.streaming import stop_stage
        try:
            stop_stage()
            self.proc.wait(30)
        except Exception:  # noqa: BLE001
            self.proc.kill()
        self.log.close()
        return False


def _write(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def check(workers: int = 3) -> int:
    js = jobs()
    print(f"E6 check: {len(js)} streamed runs on {SPLIT} scenarios, {workers} workers", flush=True)
    rows, t0 = [], time.perf_counter()
    with Stage(), Pool(workers, initializer=_init_worker) as pool:
        for k, r in enumerate(pool.imap_unordered(run_job, js), 1):
            rows.append(r)
            ok = r["equal_inprocess"] and r["stats_equal"] and r["stage_replay_ok"] and r["loop_replay_ok"]
            if not ok or k % 10 == 0 or k == len(js):
                print(f"  {k}/{len(js)} {r['policy']}|{r['mode']}|{r['level']} {r['scenario']}: "
                      f"{'ok' if ok else 'MISMATCH'} stream {r['wall_s_stream']:.1f}s "
                      f"({time.perf_counter() - t0:.0f}s)", flush=True)
    rows.sort(key=lambda r: (r["policy"], r["mode"], r["level"], r["scenario"]))
    _write(OUT / "e6_runs.csv", rows)
    write_json(OUT / "e6_run_metadata.json", {**run_metadata(config={"split": SPLIT, "jobs": len(js), "workers": workers,
                                                                    "kafka_image": _kafka_image()},
                                                            data_files=[]), "wall_s": round(time.perf_counter() - t0)})
    return 0


def _kafka_image() -> str:
    try:
        return subprocess.run(["docker", "inspect", "-f", "{{.Config.Image}} {{.Image}}", "fairrail-kafka"],
                              capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


# ------------------------------------------------------------------ load test
def _load_job(job):
    spec, level, scen_id, tag = job
    r = run_job((spec, "estimator", level, scen_id))
    return {**r, "tag": tag}


def burst(run_id: str, offsets: dict, chunk: int = 500) -> dict:
    """Re-publishes a stored run's line records as fast as possible under a new
    run id (batches of ``chunk`` records) and reads the stage's output: stage
    throughput, and the output must equal the stored observed stream."""
    from confluent_kafka import Consumer, Producer, TopicPartition

    from src.streaming import BOOTSTRAP, OBSERVED_TOPIC, LINE_TOPIC, read_run, strip_wall
    from src.streaming.schema import CONSUMER, PRODUCER, batch, decode, encode, unpack
    line, obs = read_run(run_id, offsets)
    new = f"burst-{uuid.uuid4().hex[:8]}"
    recs = [{**r, "run": new} for r in line]
    cons = Consumer({"bootstrap.servers": BOOTSTRAP, **CONSUMER, "group.id": f"fairrail-burst-{uuid.uuid4().hex}"})
    tp = TopicPartition(OBSERVED_TOPIC, 0)
    cons.assign([TopicPartition(OBSERVED_TOPIC, 0, cons.get_watermark_offsets(tp, timeout=10)[1])])
    prod = Producer({"bootstrap.servers": BOOTSTRAP, **PRODUCER})
    t0 = time.perf_counter()
    for i in range(0, len(recs), chunk):
        prod.produce(LINE_TOPIC, encode(batch(new, recs[i:i + chunk])), key=new.encode())
        prod.poll(0)
    prod.flush(60)
    t_pub = time.perf_counter() - t0
    got, deadline = [], time.monotonic() + 300
    while time.monotonic() < deadline:
        m = cons.poll(1.0)
        if m is None or m.error():
            continue
        rec = decode(m.value())
        if rec["run"] == new:
            got.extend(unpack(rec))
            if got and got[-1]["type"] == "run_stats":
                break
    t_all = time.perf_counter() - t0
    cons.close()
    same = [strip_wall({**r, "run": run_id}) for r in got] == [strip_wall(o) for o in obs]
    return {"tag": "burst", "source_run": run_id, "line_records": len(recs), "observed_records": len(got),
            "publish_s": round(t_pub, 3), "total_s": round(t_all, 3),
            "records_per_s": round((len(recs) + len(got)) / t_all, 1), "output_equal": same}


def load() -> int:
    sc = _scen_ids()
    rows = []
    with Stage():
        for k in (1, 2, 4):
            js = [("fcfs", "lat120", sc[i % len(sc)], f"concurrent_{k}") for i in range(k)]
            t0 = time.perf_counter()
            with Pool(k, initializer=_init_worker) as pool:
                rs = pool.map(_load_job, js)
            wall = time.perf_counter() - t0
            recs = sum(r["line_records"] + r["observed_records"] for r in rs)
            for r in rs:
                rows.append({"tag": f"concurrent_{k}", "concurrency": k, "scenario": r["scenario"],
                             "policy": r["policy"], "level": r["level"], "equal_inprocess": r["equal_inprocess"],
                             "loop_replay_ok": r["loop_replay_ok"], "wall_s_stream": r["wall_s_stream"],
                             "wall_s_inprocess": r["wall_s_inprocess"], "batch_wall_s": round(wall, 3),
                             "records_per_s": round(recs / wall, 1),
                             **{kk: v for kk, v in r.items() if kk.startswith("st_")}, "run_id": r["run_id"],
                             **{kk: v for kk, v in r.items() if kk.startswith("offset_")}})
            print(f"  concurrency {k}: {[round(r['wall_s_stream'], 1) for r in rs]} s per run, "
                  f"equal {all(r['equal_inprocess'] for r in rs)}", flush=True)
        src = rows[0]
        offs = {k[len("offset_"):]: v for k, v in src.items() if k.startswith("offset_")}
        for chunk in (100, 1000):
            b = burst(src["run_id"], offs, chunk)
            rows.append({**b, "tag": f"burst_{chunk}", "concurrency": 1})
            print(f"  burst (batches of {chunk}): {b['records_per_s']:.0f} records/s, output equal {b['output_equal']}",
                  flush=True)
    _write(OUT / "e6_load.csv", rows)
    return 0


# ------------------------------------------------------------------ report
def _b(x) -> bool:
    return str(x) == "True"


def report() -> int:
    runs = list(csv.DictReader(open(OUT / "e6_runs.csv", encoding="utf-8")))
    load_rows = list(csv.DictReader(open(OUT / "e6_load.csv", encoding="utf-8"))) if (OUT / "e6_load.csv").exists() else []
    zero = [r for r in runs if r["level"] == "none"]
    with_oracle = [r for r in zero if r["trace_sha256_oracle"]]
    f = lambda r, k: float(r[k])  # noqa: E731
    med = lambda xs: sorted(xs)[len(xs) // 2] if xs else float("nan")  # noqa: E731
    out = {
        "label": LABEL, "split": SPLIT, "test_scenarios_used": False,
        "runs": len(runs),
        "zero_fault_streamed_equals_inprocess": sum(_b(r["equal_inprocess"]) for r in zero),
        "zero_fault_runs": len(zero),
        "zero_fault_streamed_equals_oracle": sum(_b(r["equal_oracle"]) for r in with_oracle),
        "zero_fault_runs_with_oracle": len(with_oracle),
        "faulted_streamed_equals_inprocess": sum(_b(r["equal_inprocess"]) for r in runs if r["level"] != "none"),
        "faulted_runs": sum(r["level"] != "none" for r in runs),
        "channel_and_session_counters_equal": sum(_b(r["stats_equal"]) for r in runs),
        "stage_replay_identical": sum(_b(r["stage_replay_ok"]) for r in runs),
        "closed_loop_replay_identical": sum(_b(r["loop_replay_ok"]) for r in runs),
        "wall_clock": {
            "stream_s_per_run_median": med([f(r, "wall_s_stream") for r in runs]),
            "inprocess_s_per_run_median": med([f(r, "wall_s_inprocess") for r in runs]),
            "round_trip_ms_p50_median": med([f(r, "st_rt_ms_p50") for r in runs]),
            "round_trip_ms_p95_median": med([f(r, "st_rt_ms_p95") for r in runs]),
            "transport_ms_p95_median": med([f(r, "st_transport_ms_p95") for r in runs]),
            "transport_ms_p99_max": max((f(r, "st_transport_ms_p99") for r in runs), default=float("nan")),
        },
        "simulated_time": {
            "delivery_latency_s_mean_by_level": {
                lv: round(sum(f(r, "st_sim_latency_s_mean") for r in runs if r["level"] == lv) /
                          max(1, sum(r["level"] == lv for r in runs)), 2)
                for lv in dict.fromkeys(r["level"] for r in runs)},
        },
        "load": {r["tag"]: {k: r.get(k) for k in ("concurrency", "wall_s_stream", "st_rt_ms_p50", "st_rt_ms_p95",
                                                   "equal_inprocess", "records_per_s", "output_equal")
                            if r.get(k) not in (None, "")}
                 for r in load_rows},
    }
    # a blank cell means the check does not apply to that row (bursts have no in-process run,
    # concurrent runs no burst output); only filled cells count
    load_flags = [r.get(k, "") for r in load_rows for k in ("equal_inprocess", "loop_replay_ok", "output_equal")]
    out["load_checks"] = sum(v != "" for v in load_flags)
    out["load_all_equal"] = all(_b(v) for v in load_flags if v != "") if load_rows else None
    out["pass"] = (out["zero_fault_streamed_equals_inprocess"] == out["zero_fault_runs"] > 0
                   and out["zero_fault_streamed_equals_oracle"] == out["zero_fault_runs_with_oracle"]
                   and out["faulted_streamed_equals_inprocess"] == out["faulted_runs"]
                   and out["channel_and_session_counters_equal"] == len(runs)
                   and out["stage_replay_identical"] == len(runs)
                   and out["closed_loop_replay_identical"] == len(runs)
                   and out["load_all_equal"] is True)
    write_json(OUT / "e6_checks.json", out)
    print(json.dumps(out, indent=1))
    return 0


def demo(n: int = 4) -> int:
    """Stream a few FCFS runs through Kafka so the UI's live panel has traffic
    to show. Writes no result file (only the stage log); not part of E6."""
    from src.streaming import KafkaLink, StreamSession
    sc = _scen_ids()
    with Stage():
        link = KafkaLink()
        for k in range(n):
            scen_id, level = sc[k % len(sc)], ("none", "lat120")[k % 2]
            scen, snet, restr = _setup(scen_id)
            run_id = f"demo-fcfs-{level}-{scen_id}-{uuid.uuid4().hex[:8]}"
            t0 = time.perf_counter()
            sess = StreamSession(_sim(snet, restr, scen), E5_LEVELS[level], "estimator",
                                 fault_seed(scen["seed"], level), link, run_id,
                                 {"scenario": scen_id, "policy": "fcfs", "level": level})
            res = sess.run(_policy("fcfs", scen))
            print(f"demo run {k + 1}/{n}: {scen_id}, faults {level}, status {res.status}, "
                  f"{time.perf_counter() - t0:.0f} s wall", flush=True)
    return 0


def main(argv: list[str]) -> int:
    cmd = argv[0] if argv else "all"
    w = int(argv[1]) if len(argv) > 1 else 3
    if cmd == "demo":
        return demo(int(argv[1]) if len(argv) > 1 else 4)
    if cmd == "check":
        return check(w)
    if cmd == "load":
        return load()
    if cmd == "report":
        return report()
    if cmd == "all":
        check(w)
        load()
        return report()
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
