"""POST-HOC, EXPLORATORY (not pre-registered): is any fairness configuration
better than a reference on **any** metric, by any margin?

Requested by the project owner after G1 and P5b ("even if the fairness
scheduler is slightly better in any sense, it counts"). It does **not**
replace the pre-registered verdicts (docs/g1_report.md, docs/g1b_report.md),
which use the Stage 1 target fixed before any test run.

To avoid picking the one metric that happens to look good, every
(fairness configuration x reference x metric) comparison is tested, and Holm
is applied over the whole family. An improvement "counts" here if the
paired per-scenario difference favours the fairness configuration and its
Holm-adjusted Wilcoxon p < 0.05; unadjusted results are listed too.

Output: ``results/p5/posthoc_any_improvement.csv``.

Run:  python -m experiments.p5_posthoc_any
"""

from __future__ import annotations

import json
import sys

import numpy as np

from experiments import p5_analysis as pa
from experiments.p5_common import (BASELINES, RUNS, SCEN, baseline_rows, by_run, group_scenario_stats,
                                   read_rows)
from src.data.loader import REPO_ROOT
from src.fairness.stats import holm
from src.utils.runlog import write_csv

OUT = REPO_ROOT / "results" / "p5" / "posthoc_any_improvement.csv"
# metric -> True if lower is better
METRICS = {"starved_600": True, "starved_1200": True, "starved_1800": True, "total_delay_s": True,
           "mean_d": True, "p95_d": True, "max_d": True, "gini_d": True, "worst_decile_mean_d": True,
           "max_W_s": True, "W_gt_1200": True, "max_consecutive_denials": True, "abs_direction_gap_d": True,
           "completion": False}


def main() -> int:
    g5 = json.loads((REPO_ROOT / "results" / "p5" / "test_groups.json").read_text(encoding="utf-8"))
    gb = json.loads((REPO_ROOT / "results" / "p5b" / "test_groups.json").read_text(encoding="utf-8"))
    rows = (baseline_rows("test") + read_rows(RUNS / "test_tables.csv.gz")
            + read_rows(RUNS / "p5b_test_tables.csv.gz"))
    runs = by_run(rows)
    scen = sorted(p.stem for p in SCEN.glob("test-*.json"))
    fair = {"R7 heuristic (tau 10)": g5["heur_t10"], "R7 heuristic (tau 20/30)": g5["heur_t20"],
            "R8 RL P5 (tau 10)": g5["rl_t10"], "R8 RL P5 (tau 20)": g5["rl_t20"],
            "R8 RL P5 (tau 30)": g5["rl_t30"], "R8 RL v2 (tau 20)": gb["v2_fair"]}
    refs = {"FCFS entry_time": BASELINES["fcfs_entry_time"], "MDF": BASELINES["mdf"],
            "delay-only PPO": BASELINES["ppo"], "delay-only PPO v2": gb["v2_delay"]}
    st = {k: group_scenario_stats(runs, m, scen) for k, m in {**fair, **refs}.items()}
    for v in st.values():
        v["abs_direction_gap_d"] = np.abs(v["direction_gap_d"])
    boot = pa.Boot(len(scen))
    out = []
    for f in fair:
        for r in refs:
            for m, lower in METRICS.items():
                c = pa.compare(st, f, r, m, boot)
                better = c["mean_diff"] < 0 if lower else c["mean_diff"] > 0
                out.append({"label": "simulation, synthetic; POST-HOC exploratory", "policy": f, "reference": r,
                            "metric": m, "lower_is_better": lower, "favours_policy": bool(better),
                            **{k: c[k] for k in ("policy_mean", "reference_mean", "mean_diff", "diff_ci95_lo",
                                                 "diff_ci95_hi", "ratio", "wilcoxon_p")}})
    adj = holm([r["wilcoxon_p"] for r in out])
    for r, p in zip(out, adj):
        r["holm_p_family"] = p
        r["counts_as_improvement"] = bool(r["favours_policy"] and p < 0.05)
        r["improvement_unadjusted"] = bool(r["favours_policy"] and r["wilcoxon_p"] < 0.05)
    write_csv(OUT, out)
    print(f"{len(out)} comparisons (Holm over all)")
    for r in out:
        if r["improvement_unadjusted"]:
            print(f"{'COUNTS ' if r['counts_as_improvement'] else 'unadj. '}{r['policy']:26s} vs {r['reference']:18s} "
                  f"{r['metric']:24s} {r['policy_mean']:.4g} vs {r['reference_mean']:.4g} "
                  f"(ratio {r['ratio']:.3f}, p={r['wilcoxon_p']:.2g}, Holm {r['holm_p_family']:.2g})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
