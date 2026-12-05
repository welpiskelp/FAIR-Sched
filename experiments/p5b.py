"""P5b: fairness-aware RL v2 (liveness mask + FCFS warm start), selection on
validation, single test evaluation and analysis (docs/p5b_protocol.md).

    python -m experiments.p5b select [workers]   # after round A trainings
    python -m experiments.p5b test [workers]     # after round B trainings
    python -m experiments.p5b analysis

Outputs in ``results/p5b/``. The P5 / G1 results are not changed.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from multiprocessing import Pool

import numpy as np

from experiments import p5_analysis as pa
from experiments.p5_common import (BASELINES, RUNS, SCEN, baseline_rows, by_run, group_scenario_stats,
                                   read_rows, run_job, write_rows)
from src.data.loader import DATA_ROOT, REPO_ROOT
from src.fairness import bias
from src.fairness.rl_config import PRIMARY_TAU_S, SEEDS, V2_LAMBDAS
from src.utils.runlog import run_metadata, write_csv, write_json

OUT = REPO_ROOT / "results" / "p5b"
RL = REPO_ROOT / "results" / "p5" / "rl"
DELAY_BOUND = 1.10
TAU = PRIMARY_TAU_S


def v2_name(lam: float) -> str:
    return f"v2_fair_l{lam:g}_t{TAU // 60}"


def _scen(split: str) -> list[str]:
    return sorted(p.stem for p in SCEN.glob(f"{split}-*.json"))


def _summ(runs, members, scen) -> dict:
    st = group_scenario_stats(runs, members, scen)
    out = {k: float(v.mean()) for k, v in st.items() if k not in ("deadlock", "completed_run")}
    out["deadlocks"] = int(st["deadlock"].sum())
    return out


# ------------------------------------------------------------------ select
def select(workers: int = 2) -> int:
    names = [v2_name(l) for l in V2_LAMBDAS]
    for n in names + ["v2_delay"]:
        if not (RL / n / "seed0" / "run_metadata.json").exists():
            raise SystemExit(f"round A training not finished: {n} seed 0")
    val = _scen("val")
    specs = [f"rl:{n}:0" for n in names]
    with Pool(workers) as pool:
        out = pool.map(run_job, [(s, sc, False) for s in specs for sc in val], chunksize=4)
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "val_runs.csv", [r for r, _ in out])
    write_rows(RUNS / "p5b_val_tables.csv.gz", [x for _, rs in out for x in rs])
    runs = by_run([x for _, rs in out for x in rs])
    summ = {s: _summ(runs, [s], val) for s in specs}
    base = _summ(by_run(baseline_rows("val")), ["fcfs_entry_time"], val)

    def ok(x):
        return (x["total_delay_s"] <= DELAY_BOUND * base["total_delay_s"]
                and x["completion"] >= base["completion"] and x["deadlocks"] <= base["deadlocks"])
    elig = [s for s in specs if ok(summ[s])]
    if elig:
        best = min(elig, key=lambda s: (summ[s][f"starved_{TAU}"], summ[s]["total_delay_s"], s))
    else:
        best = min(specs, key=lambda s: (summ[s]["total_delay_s"], s))
    chosen = best.split(":")[1]
    sel = {"label": "simulation, synthetic", "rules": "docs/p5b_protocol.md §3", "tau_s": TAU,
           "chosen": chosen, "eligible": bool(elig), "n_eligible": len(elig),
           "val": {s: {k: summ[s][k] for k in ("total_delay_s", f"starved_{TAU}", "completion", "deadlocks")}
                   for s in specs},
           "fcfs_entry_time_val": {k: base[k] for k in ("total_delay_s", f"starved_{TAU}", "completion",
                                                        "deadlocks")},
           "selected_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    write_json(OUT / "selected.json", sel)
    (RL / "jobs_p5b_b.txt").write_text("".join(f"{chosen} {s}\n" for s in SEEDS if s != 0), encoding="utf-8")
    write_csv(OUT / "val_summary.csv", [{"config": s, "eligible": ok(summ[s]), **summ[s]} for s in specs]
              + [{"config": "fcfs_entry_time", "eligible": "", **base}])
    print(json.dumps(sel, indent=1))
    return 0


# ------------------------------------------------------------------ test
def groups(sel: dict) -> dict[str, list[str]]:
    return {"v2_fair": [f"rl:{sel['chosen']}:{s}" for s in SEEDS],
            "v2_delay": [f"rl:v2_delay:{s}" for s in SEEDS],
            "ppo_live": [f"ppo3:{s}:live" for s in SEEDS],
            "rl_t20_live": [f"rl:fair_l0.25_t20:{s}:live" for s in SEEDS]}


def test(workers: int = 3) -> int:
    sel_path = OUT / "selected.json"
    sel = json.loads(sel_path.read_text(encoding="utf-8"))
    g = groups(sel)
    for m in g.values():
        for s in m:
            if s.startswith("rl:"):
                _, n, seed, *_ = s.split(":")
                if not (RL / n / f"seed{seed}" / "best_model.zip").exists():
                    raise SystemExit(f"missing model {s}")
    specs = sorted({s for m in g.values() for s in m})
    tst = _scen("test")
    log = OUT / "test_access_log.csv"
    prev = list(csv.DictReader(open(log, encoding="utf-8"))) if log.exists() else []

    def sha(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()
    write_csv(log, prev + [{"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "phase": "P5b",
                            "configurations": " ".join(specs), "n_test_scenarios": len(tst),
                            "protocol_sha256": sha(REPO_ROOT / "docs" / "p5b_protocol.md"),
                            "selected_sha256": sha(sel_path),
                            "purpose": "single test evaluation of the P5b configurations chosen on validation"}])
    with Pool(workers) as pool:
        out = pool.map(run_job, [(s, sc, True) for s in specs for sc in tst], chunksize=4)
    write_csv(OUT / "test_runs.csv", [r for r, _ in out])
    write_rows(RUNS / "p5b_test_tables.csv.gz", [x for _, rs in out for x in rs])
    write_json(OUT / "test_groups.json", g)
    write_json(OUT / "test_run_metadata.json", run_metadata(
        config={"groups": g, "scenarios": tst, "workers": workers},
        data_files=[p for p in (DATA_ROOT / "Konkan").rglob("*") if p.is_file()]))
    runs = [r for r, _ in out]
    bad = sum(not r["checker_ok"] for r in runs)
    print(f"{len(runs)} test runs, checker failures {bad}, deadlocks "
          f"{sum(r['status'] == 'deadlock' for r in runs)}, horizon {sum(r['status'] == 'horizon' for r in runs)}")
    return 0 if bad == 0 else 1


# ------------------------------------------------------------------ analysis
def analysis() -> int:
    g5 = json.loads((REPO_ROOT / "results" / "p5" / "test_groups.json").read_text(encoding="utf-8"))
    gb = json.loads((OUT / "test_groups.json").read_text(encoding="utf-8"))
    rows = (baseline_rows("test") + read_rows(RUNS / "test_tables.csv.gz")
            + read_rows(RUNS / "p5b_test_tables.csv.gz"))
    runs = by_run(rows)
    scen = _scen("test")
    allg = {**BASELINES, "heur_t20": g5["heur_t20"], "rl_t20": g5["rl_t20"], **gb}
    st = {k: group_scenario_stats(runs, m, scen) for k, m in allg.items()}
    boot = pa.Boot(len(scen))
    recs = list(csv.DictReader(open(REPO_ROOT / "results" / "p3" / "runs.csv", encoding="utf-8")))
    recs += list(csv.DictReader(open(REPO_ROOT / "results" / "p5" / "test_runs.csv", encoding="utf-8")))
    recs += list(csv.DictReader(open(OUT / "test_runs.csv", encoding="utf-8")))
    recs = [r for r in recs if r["split"] == "test"]
    meta = {}
    for k, m in allg.items():
        rr = [r for r in recs if r["policy"] in m]
        meta[k] = {"runs": len(rr), "deadlocks": sum(r["status"] == "deadlock" for r in rr),
                   "horizon": sum(r["status"] == "horizon" for r in rr),
                   "deadlock_rate": sum(r["status"] == "deadlock" for r in rr) / max(1, len(rr)),
                   "checker_failures": sum(r["checker_ok"] not in ("True", "true") for r in rr),
                   "ms_per_decide": float(np.mean([float(r["ms_per_decide"]) for r in rr]))}
    summary = []
    for k in allg:
        rec = {"label": pa.LABEL, "group": k, "members": " ".join(allg[k]), **meta[k]}
        for s in pa.LEVEL_STATS:
            lo, hi = boot.mean_ci(st[k][s])
            rec[s], rec[f"{s}_ci95_lo"], rec[f"{s}_ci95_hi"] = float(st[k][s].mean()), lo, hi
        summary.append(rec)
    write_csv(OUT / "test_summary.csv", summary)

    refs = ("v2_delay", "fcfs_entry_time", "mdf", "ppo")
    primary = [{"family": "primary", **pa.compare(st, "v2_fair", r, m, boot)}
               for r in refs for m in (f"starved_{TAU}", "total_delay_s")]
    pa.family(primary)
    targets = [pa.target(st, meta, "v2_fair", r, TAU, primary) for r in refs]
    write_csv(OUT / "comparisons.csv", primary)
    write_csv(OUT / "targets.csv", targets)
    pairs = [("rl_t20_live", "rl_t20"), ("v2_fair", "rl_t20_live"), ("ppo_live", "ppo"),
             ("v2_delay", "ppo_live"), ("v2_fair", "heur_t20")]
    abl = [{"family": "attribution", **pa.compare(st, a, b, m, boot)}
           for a, b in pairs for m in (f"starved_{TAU}", "total_delay_s", "mean_d")]
    pa.family(abl)
    write_csv(OUT / "attribution.csv", abl)

    def meets(r):
        return next(t["meets_target"] for t in targets if t["reference"] == r)
    verdict = ("supported" if meets("v2_delay") and meets("fcfs_entry_time")
               else "partly supported" if meets("v2_delay") or meets("ppo") else "not supported")
    dec = {"label": pa.LABEL, "addendum_to": "docs/g1_report.md (G1 verdict unchanged)",
           "verdict_rq2_p5b": verdict, "rule": "docs/p5b_protocol.md §5",
           "meets_target": {r: meets(r) for r in refs}, "groups": gb,
           "checker_failures": sum(meta[k]["checker_failures"] for k in gb),
           "deadlocks": sum(meta[k]["deadlocks"] for k in gb), "horizon_runs": sum(meta[k]["horizon"] for k in gb),
           "bootstrap": {"B": bias.B, "seed": bias.BOOT_SEED}}
    write_json(OUT / "g1b_decision.json", dec)
    print(json.dumps({k: dec[k] for k in ("verdict_rq2_p5b", "meets_target")}, indent=1))
    for r in summary:
        print(f"{r['group']:16s} tot_h={r['total_delay_s'] / 3600:7.1f} s20={r['starved_1200']:.3f} "
              f"comp={r['completion']:.4f} horizon={r['horizon']}")
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1]
    arg = [int(x) for x in sys.argv[2:]]
    sys.exit({"select": select, "test": test, "analysis": analysis}[cmd](*arg))
