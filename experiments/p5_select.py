"""P5 E3: choose the final configurations on the **validation split**
(selection rules of docs/p5_protocol.md §3). Test scenarios are not loaded.

    python -m experiments.p5_select heuristic      # after p5_heuristic_sweep
    python -m experiments.p5_select rl [workers]   # after the RL sweep trainings

``rl`` first runs every trained sweep model (best checkpoint, deterministic)
on the 20 validation scenarios. Both steps update ``results/p5/selected.json``
and ``results/p5/val_summary.csv`` (one row per configuration, for the
validation Pareto fronts).
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from multiprocessing import Pool


from experiments.p5_common import (BASELINES, RUNS, SCEN, TAUS, baseline_rows, by_run,
                                   group_scenario_stats, read_rows, run_job, write_rows)
from src.data.loader import REPO_ROOT
from src.fairness.rl_config import PRIMARY_TAU_S, SWEEP_LAMBDAS, sweep_name
from src.utils.runlog import write_csv, write_json

OUT = REPO_ROOT / "results" / "p5"
SELECTED = OUT / "selected.json"
BASE_SPEC = "heur:0:0:0:1200"
DELAY_BOUND = 1.10


def val_scenarios() -> list[str]:
    return sorted(p.stem for p in SCEN.glob("val-*.json"))


def summarize(runs: dict, members: list[str], scen: list[str]) -> dict:
    st = group_scenario_stats(runs, members, scen)
    out = {k: float(v.mean()) for k, v in st.items() if k not in ("deadlock", "completed_run")}
    out["deadlocks"] = int(st["deadlock"].sum())
    out["completed_runs"] = int(st["completed_run"].sum())
    out["runs"] = len(scen) * len(members)
    return out


def baseline_summary(scen) -> dict:
    runs = by_run(baseline_rows("val"))
    return {g: summarize(runs, m, scen) for g, m in BASELINES.items()}


def _load() -> dict:
    return json.loads(SELECTED.read_text(encoding="utf-8")) if SELECTED.exists() else {}


def _save(sel: dict, rows: list[dict]) -> None:
    sel["label"] = "simulation, synthetic"
    sel["rules"] = "docs/p5_protocol.md §3"
    write_json(SELECTED, sel)
    path = OUT / "val_summary.csv"
    old = []
    if path.exists():
        import csv
        old = [r for r in csv.DictReader(open(path, encoding="utf-8"))
               if r["config"] not in {x["config"] for x in rows}]
    write_csv(path, old + rows)


def eligible(x: dict, ref: dict) -> bool:
    return (x["total_delay_s"] <= DELAY_BOUND * ref["total_delay_s"]
            and x["completion"] >= ref["completion"] and x["deadlocks"] <= ref["deadlocks"])


def select_heuristic() -> int:
    scen = val_scenarios()
    runs = by_run(read_rows(RUNS / "val_heuristic_tables.csv.gz"))
    specs = sorted({p for p, _ in runs})
    summ = {p: summarize(runs, [p], scen) for p in specs}
    base = summ[BASE_SPEC]
    bl = baseline_summary(scen)
    # sanity: the zero-weight heuristic is FCFS entry_time (same validation runs as P3)
    same = abs(base["total_delay_s"] - bl["fcfs_entry_time"]["total_delay_s"]) < 1e-6
    choice = {}
    for tau in TAUS:
        cands = [p for p in specs if p == BASE_SPEC or p.endswith(f":{tau}")]
        elig = [p for p in cands if eligible(summ[p], base)]
        best = min(elig, key=lambda p: (summ[p][f"starved_{tau}"], summ[p]["total_delay_s"],
                                        sum(float(w) != 0 for w in p.split(":")[1:4]), p))
        choice[str(tau)] = {"spec": best, "n_settings": len(cands), "n_eligible": len(elig),
                            "val": {k: summ[best][k] for k in ("total_delay_s", f"starved_{tau}",
                                                               "completion", "deadlocks")},
                            "base_val": {k: base[k] for k in ("total_delay_s", f"starved_{tau}",
                                                              "completion", "deadlocks")}}
    sel = _load()
    sel["heuristic"] = choice
    sel["heuristic_base_equals_fcfs_entry_time_on_val"] = same
    sel["heuristic_selected_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows = [{"config": p, "family": "heuristic", "tau_s": int(p.split(":")[4]) if p != BASE_SPEC else "",
             "eligible": eligible(summ[p], base), **summ[p]} for p in specs]
    rows += [{"config": g, "family": "baseline", "tau_s": "", "eligible": "", **v} for g, v in bl.items()]
    _save(sel, rows)
    print(json.dumps(choice, indent=1), "\nbase == fcfs_entry_time on val:", same)
    return 0 if same else 1


def select_rl(workers: int = 2) -> int:
    scen = val_scenarios()
    names = [sweep_name(l, t) for t in TAUS for l in SWEEP_LAMBDAS]
    missing = [n for n in names if not (OUT / "rl" / n / "seed0" / "run_metadata.json").exists()]
    if missing:
        raise SystemExit(f"sweep trainings not finished: {missing}")
    specs = [f"rl:{n}:0" for n in names]
    jobs = [(s, sc, False) for s in specs for sc in scen]
    with Pool(workers) as pool:
        out = pool.map(run_job, jobs, chunksize=4)
    write_csv(OUT / "rl" / "val_runs.csv", [r for r, _ in out])
    write_rows(RUNS / "val_rl_tables.csv.gz", [x for _, rs in out for x in rs])
    runs = by_run([x for _, rs in out for x in rs])
    summ = {s: summarize(runs, [s], scen) for s in specs}
    ppo = baseline_summary(scen)["ppo"]
    choice = {}
    for tau in TAUS:
        cands = [f"rl:{sweep_name(l, tau)}:0" for l in SWEEP_LAMBDAS]
        elig = [s for s in cands if eligible(summ[s], ppo)]
        if elig:
            best = min(elig, key=lambda s: (summ[s][f"starved_{tau}"], summ[s]["total_delay_s"], s))
        else:
            best = min(cands, key=lambda s: (summ[s]["total_delay_s"], s))
        choice[str(tau)] = {"config": best.split(":")[1], "eligible": bool(elig),
                            "n_eligible": len(elig),
                            "val": {k: summ[best][k] for k in ("total_delay_s", f"starved_{tau}",
                                                               "completion", "deadlocks")},
                            "ppo_val": {k: ppo[k] for k in ("total_delay_s", f"starved_{tau}",
                                                            "completion", "deadlocks")}}
    lam20 = float(choice[str(PRIMARY_TAU_S)]["config"].split("_t")[0][len("fair_l"):])
    sel = _load()
    sel["rl"] = choice
    sel["rl_ablations"] = {"abl_no_penalty": "abl_no_penalty",
                           "abl_no_features": sweep_name(lam20, PRIMARY_TAU_S, "base")}
    sel["rl_selected_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows = [{"config": s, "family": "rl", "tau_s": int(s.split("_t")[-1].split(":")[0]) * 60,
             "eligible": eligible(summ[s], ppo), **summ[s]} for s in specs]
    _save(sel, rows)
    print(json.dumps(choice, indent=1), json.dumps(sel["rl_ablations"]))
    return 0


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "heuristic":
        sys.exit(select_heuristic())
    sys.exit(select_rl(int(sys.argv[2]) if len(sys.argv) > 2 else 2))
