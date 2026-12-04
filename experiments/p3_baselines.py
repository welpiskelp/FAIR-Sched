"""P3: run every baseline on every scenario through the shared pipeline (R4).

Policies (all on the study configuration ``STUDY_SIM_CONFIG``, same guard):

* ``fcfs_train_id``, ``fcfs_entry_time``, ``fcfs_random`` (D7; the random
  tie-break is seeded with the scenario seed, so every run is replayable);
* ``mdf``;
* ``khadilkar_rl_s{0,1,2}``: trained Q-tables (train split), test-time
  (alpha, tau) selected on validation (``results/p3/khadilkar/selected.json``),
  eps = 0;
* ``ppo_s{0,1,2}``: delay-only MaskablePPO, best validation checkpoint,
  deterministic.

Every scenario uses its own seed as the simulator seed, identical for every
policy (paired design; ``run_manifest.json`` lists it per policy). Every trace
goes through the independent checker. Per-train metrics use the frozen
definitions with **no penalty and no starvation flag** (``tau`` and D8 are
settled in P4); censored trains are flagged. Traces are stored gzipped
under ``results/runs/p3/`` (not tracked).

**No bias analysis and no delay or fairness summaries** are produced here:
only completion, deadlocks, checker results and decision runtime per policy
(plan P3 checks; D9). Test scenarios are run once with frozen policies; the
access is logged in ``test_access_log.csv``.

Run:  python -m experiments.p3_baselines [workers]
"""

from __future__ import annotations

import gzip
import json
import sys
import time
from datetime import datetime, timezone
from multiprocessing import Pool

from src.baselines.common import Timed
from src.baselines.heuristics import FCFS, MDF
from src.checker import check_trace
from src.data.loader import DATA_ROOT, REPO_ROOT
from src.data.network import build_network
from src.data.scenarios import apply_scenario
from src.fairness.metrics import DEFINITIONS_VERSION, as_rows, train_metrics
from src.sim import STUDY_SIM_CONFIG, SimInstance, Simulator
from src.utils.runlog import run_metadata, write_csv, write_json

OUT = REPO_ROOT / "results" / "p3"
RUNS = REPO_ROOT / "results" / "runs" / "p3"
SCEN = REPO_ROOT / "results" / "p2" / "scenarios"
POLICIES = ["fcfs_train_id", "fcfs_entry_time", "fcfs_random", "mdf",
            "khadilkar_rl_s0", "khadilkar_rl_s1", "khadilkar_rl_s2", "ppo_s0", "ppo_s1", "ppo_s2"]
TAU_PLACEHOLDER_S = 10 ** 9   # starvation is not evaluated in P3 (tau is D9)


def make_policy(name: str, scen: dict, net: dict):
    if name.startswith("fcfs_"):
        return FCFS(name[5:], seed=scen["seed"])
    if name == "mdf":
        return MDF()
    if name.startswith("khadilkar_rl_s"):
        from src.baselines.khadilkar import KhadilkarPolicy, QTable
        seed = int(name[-1])
        qt = _cache(f"qt{seed}", lambda: QTable.from_json(json.loads(
            (OUT / "khadilkar" / f"qtable_seed{seed}.json").read_text(encoding="utf-8"))))
        sel = json.loads((OUT / "khadilkar" / "selected.json").read_text(encoding="utf-8"))[str(seed)]
        return KhadilkarPolicy(qt, eps=0.0, alpha=sel["alpha"], tau=sel["tau"], seed=scen["seed"],
                               name=name)
    if name.startswith("ppo_s"):
        import torch
        from sb3_contrib import MaskablePPO

        from src.baselines.ppo_config import PPO_CONFIG
        from src.envs import EnvDispatcher, RailDispatchEnv
        torch.set_num_threads(1)
        seed = int(name[-1])
        model = _cache(f"ppo{seed}", lambda: MaskablePPO.load(
            OUT / "ppo" / f"seed{seed}" / "best_model.zip", device="cpu"))
        env = RailDispatchEnv(net, [scen], features=PPO_CONFIG["features"])
        return EnvDispatcher(model, env, name)
    raise ValueError(name)


_CACHE: dict = {}


def _cache(key, fn):
    if key not in _CACHE:
        _CACHE[key] = fn()
    return _CACHE[key]


def run_job(job: tuple[str, str]) -> tuple[dict, list[dict]]:
    policy_name, scen_id = job
    net = build_network("Konkan")
    scen = json.loads((SCEN / f"{scen_id}.json").read_text(encoding="utf-8"))
    snet, restr = apply_scenario(net, scen)
    cfg = STUDY_SIM_CONFIG
    pol = Timed(make_policy(policy_name, scen, net))
    t0 = time.perf_counter()
    res = Simulator(SimInstance.from_network(snet, restr), cfg, seed=scen["seed"]).run(pol)
    wall = time.perf_counter() - t0
    rep = check_trace(snet, res.events, res.trains, restr, headway_s=cfg.headway_s)
    path = RUNS / policy_name / f"{scen_id}.jsonl.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wb", compresslevel=6) as fh:
        fh.write(res.trace_bytes(policy_name))
    tm = train_metrics(snet, res.events, res.trains, res.t_end, TAU_PLACEHOLDER_S, restr, penalty_s=0)
    rows = []
    for r in as_rows(tm):
        r.pop("starved")
        rows.append({"policy": policy_name, "scenario": scen_id, "split": scen["split"], **r})
    run = {"policy": policy_name, "scenario": scen_id, "split": scen["split"], "sim_seed": scen["seed"],
           "status": res.status, "n_unfinished": len(res.unfinished),
           "checker_ok": rep.ok, "checker_violations": json.dumps(rep.counts, sort_keys=True),
           "decide_calls": pol.calls, "policy_s": round(pol.seconds, 4),
           "ms_per_decide": round(1000 * pol.seconds / max(1, pol.calls), 4),
           "moves": res.counters["moves"] + res.counters["entries"],
           "holds": res.counters["holds"], "rejections": res.counters["rejections"],
           "wall_s": round(wall, 3), "trace": path.relative_to(REPO_ROOT).as_posix()}
    return run, rows


def main(workers: int = 6) -> int:
    scen_ids = sorted(p.stem for p in SCEN.glob("*.json"))
    jobs = [(p, s) for p in POLICIES for s in scen_ids]
    n_test = sum(s.startswith("test-") for s in scen_ids)
    log_path = OUT / "test_access_log.csv"
    prev = []
    if log_path.exists():
        import csv
        prev = list(csv.DictReader(open(log_path, encoding="utf-8")))
    write_csv(log_path, prev + [{"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                 "phase": "P3", "policies": " ".join(POLICIES),
                                 "n_test_scenarios": n_test,
                                 "purpose": "baseline runs with frozen, already selected policies; "
                                            "per-train metrics stored, not analysed (P4)"}])
    t0 = time.perf_counter()
    with Pool(workers) as pool:
        out = pool.map(run_job, jobs, chunksize=4)
    runs = [r for r, _ in out]
    metrics = [m for _, ms in out for m in ms]
    write_csv(OUT / "runs.csv", runs)
    write_csv(OUT / "train_metrics.csv", metrics)

    manifest = {p: [(r["scenario"], r["sim_seed"]) for r in runs if r["policy"] == p] for p in POLICIES}
    ref = manifest[POLICIES[0]]
    summary = []
    for p in POLICIES:
        rs = [r for r in runs if r["policy"] == p]
        calls = sum(r["decide_calls"] for r in rs)
        summary.append({
            "policy": p, "runs": len(rs),
            "completed": sum(r["status"] == "completed" for r in rs),
            "deadlocks": sum(r["status"] == "deadlock" for r in rs),
            "horizon": sum(r["status"] == "horizon" for r in rs),
            "trains_unfinished": sum(r["n_unfinished"] for r in rs),
            "train_completion_rate": round(1 - sum(r["n_unfinished"] for r in rs) / (81 * len(rs)), 6),
            "checker_failures": sum(not r["checker_ok"] for r in rs),
            "ms_per_decide": round(1000 * sum(r["policy_s"] for r in rs) / max(1, calls), 4),
            "policy_s_per_run": round(sum(r["policy_s"] for r in rs) / len(rs), 3),
            "rejections": sum(r["rejections"] for r in rs),
        })
    write_csv(OUT / "policy_summary.csv", summary)
    write_json(OUT / "run_manifest.json", {
        "label": "simulation, synthetic", "definitions_version": DEFINITIONS_VERSION,
        "sim_config": STUDY_SIM_CONFIG.__dict__, "policies": POLICIES,
        "scenarios_and_seeds": ref,
        "identical_for_every_policy": all(manifest[p] == ref for p in POLICIES)})
    write_json(OUT / "run_metadata.json", run_metadata(
        config={"policies": POLICIES, "sim": STUDY_SIM_CONFIG.__dict__, "workers": workers,
                "wall_s": round(time.perf_counter() - t0)},
        data_files=[p for p in (DATA_ROOT / "Konkan").rglob("*") if p.is_file()]))
    for r in summary:
        print(r)
    ok = all(r["checker_failures"] == 0 for r in summary)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 6))
