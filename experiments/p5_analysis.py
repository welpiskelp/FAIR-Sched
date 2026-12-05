"""P5 E3/E4 analysis on the test split and the G1 decision (docs/p5_protocol.md §6-7).

Inputs: P5 test runs (``results/runs/p5/test_tables.csv.gz``,
``results/p5/test_groups.json``), baseline test runs (P4 cache), validation
summaries (``results/p5/val_summary.csv``).

Outputs in ``results/p5/``:
``test_summary.csv`` (levels with 95% CIs), ``comparisons.csv`` (primary and
secondary families: paired differences, bootstrap CIs, Wilcoxon, Holm, target
conditions), ``ablations.csv`` (E4 family), ``g1_decision.json``,
``pareto_val.png``, ``pareto_test.png``.

Run:  python -m experiments.p5_analysis
"""

from __future__ import annotations

import csv
import json
import sys

import numpy as np

from experiments.p5_common import (BASELINES, RUNS, SCEN, TAUS, baseline_rows, by_run,
                                   group_scenario_stats, read_rows)
from src.data.loader import REPO_ROOT
from src.fairness import bias
from src.fairness.stats import holm, wilcoxon
from src.utils.runlog import run_metadata, write_csv, write_json

OUT = REPO_ROOT / "results" / "p5"
STARV_MIN_REDUCTION = 0.20
DELAY_BOUND = 1.10
LEVEL_STATS = ("total_delay_s", "mean_d", "p95_d", "gini_d", "worst_decile_mean_d", "max_W_s",
               "max_consecutive_denials", "completion", "starved_600", "starved_1200", "starved_1800",
               "W_gt_1200", "direction_gap_d")
LABEL = "simulation, synthetic"


def group_tau(g: str) -> int:
    return int(g.split("_t")[1].split("_")[0]) * 60


class Boot:
    """Scenario bootstrap with one shared set of resampling indices."""

    def __init__(self, n: int, b: int = bias.B, seed: int = bias.BOOT_SEED):
        self.idx = np.random.default_rng(seed).integers(0, n, size=(b, n))

    def ci(self, stat) -> tuple[float, float]:
        v = stat(self.idx)
        return float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))

    def mean_ci(self, x):
        return self.ci(lambda i: x[i].mean(axis=1))

    def ratio_ci(self, a, b):
        return self.ci(lambda i: a[i].mean(axis=1) / b[i].mean(axis=1))


def compare(st: dict, a: str, b: str, metric: str, boot: Boot) -> dict:
    x, y = st[a][metric], st[b][metric]
    d = x - y
    w = wilcoxon(d)
    lo, hi = boot.mean_ci(d)
    rlo, rhi = boot.ratio_ci(x, y) if y.mean() > 0 else (float("nan"), float("nan"))
    return {"policy": a, "reference": b, "metric": metric, "policy_mean": float(x.mean()),
            "reference_mean": float(y.mean()), "mean_diff": float(d.mean()), "diff_ci95_lo": lo,
            "diff_ci95_hi": hi, "ratio": float(x.mean() / y.mean()) if y.mean() > 0 else float("nan"),
            "ratio_ci95_lo": rlo, "ratio_ci95_hi": rhi, "wilcoxon_n": w["n"],
            "wilcoxon_p": w["p"], "wilcoxon_method": w["method"]}


def family(rows: list[dict]) -> list[dict]:
    adj = holm([r["wilcoxon_p"] for r in rows])
    for r, p in zip(rows, adj):
        r["holm_p"] = p
    return rows


def target(st, runs_meta, a, b, tau, comp_rows) -> dict:
    """Stage 1 target conditions of a against reference b (protocol §7)."""
    s = next(r for r in comp_rows if r["policy"] == a and r["reference"] == b
             and r["metric"] == f"starved_{tau}")
    t = next(r for r in comp_rows if r["policy"] == a and r["reference"] == b
             and r["metric"] == "total_delay_s")
    red = 1 - s["ratio"]
    c = {"policy": a, "reference": b, "tau_s": tau,
         "starvation_reduction": red, "starvation_holm_p": s["holm_p"],
         "total_delay_ratio": t["ratio"],
         "completion": float(st[a]["completion"].mean()), "reference_completion": float(st[b]["completion"].mean()),
         "deadlock_rate": runs_meta[a]["deadlock_rate"], "reference_deadlock_rate": runs_meta[b]["deadlock_rate"]}
    c["cond_starvation"] = bool(red >= STARV_MIN_REDUCTION and s["holm_p"] < 0.05 and s["mean_diff"] < 0)
    c["cond_delay"] = bool(t["ratio"] <= DELAY_BOUND)
    c["cond_completion"] = bool(c["completion"] >= c["reference_completion"] - 1e-12)
    c["cond_deadlocks"] = bool(c["deadlock_rate"] <= c["reference_deadlock_rate"])
    c["meets_target"] = all(c[k] for k in ("cond_starvation", "cond_delay", "cond_completion",
                                            "cond_deadlocks"))
    return c


# ------------------------------------------------------------------ figures
def pareto_front(pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
    front = []
    for x, y in sorted(pts):
        if not front or y < front[-1][1]:
            front.append((x, y))
    return front


C_HEUR, C_RL, C_BASE, C_GRID = "#257de0", "#f47230", "#00b894", "#b8c4d0"
BASE_MARK = {"fcfs_entry_time": ("s", "FCFS entry time (base)"), "fcfs_train_id": ("D", "FCFS train ID"),
             "fcfs_random": ("v", "FCFS random"), "mdf": ("^", "MDF"),
             "khadilkar_rl": ("P", "Khadilkar RL"), "ppo": ("X", "delay-only PPO")}


def _style(ax):
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator([100, 150, 200, 300, 500, 1000, 2000, 3000]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(True, color="#e5e7eb", lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#9ca3af")
    ax.spines["bottom"].set_color("#9ca3af")
    ax.tick_params(colors="#4b5563", labelsize=8)


def _legend(fig, extra):
    from matplotlib.lines import Line2D
    h = list(extra)
    for g, (m, lab) in BASE_MARK.items():
        h.append(Line2D([], [], marker=m, color=C_BASE, mec="white", ls="", ms=7, label=lab))
    h.append(Line2D([], [], color="#6b7280", ls="--", label="Pareto front"))
    fig.legend(handles=h, loc="lower center", ncol=5, fontsize=7.5, frameon=False)


def plot_val(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    rows = list(csv.DictReader(open(OUT / "val_summary.csv", encoding="utf-8")))
    sel = json.loads((OUT / "selected.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.0))
    for ax, tau in zip(axes, TAUS):
        y = f"starved_{tau}"
        def P(r): return float(r["total_delay_s"]) / 3600, float(r[y])
        grid = [r for r in rows if r["family"] == "heuristic"
                and (r["tau_s"] == str(tau) or r["config"] == "heur:0:0:0:1200")]
        rl = [r for r in rows if r["family"] == "rl" and r["tau_s"] == str(tau)]
        base = [r for r in rows if r["family"] == "baseline"]
        pts = [P(r) for r in grid + rl + base]
        ax.scatter(*zip(*[P(r) for r in grid]), s=14, color=C_GRID, zorder=2)
        hr = next(r for r in grid if r["config"] == sel["heuristic"][str(tau)]["spec"])
        ax.scatter(*P(hr), s=70, color=C_HEUR, edgecolor="white", lw=1.5, zorder=5)
        rc = f"rl:{sel['rl'][str(tau)]['config']}:0" if "rl" in sel else None
        for r in rl:
            lam = r["config"].split("_l")[1].split("_t")[0]
            ax.scatter(*P(r), s=70 if r["config"] == rc else 36, color=C_RL, edgecolor="white", lw=1.2, zorder=4)
            ax.annotate(f"λ={lam}", P(r), xytext=(5, 3), textcoords="offset points", fontsize=7, color="#374151")
        for r in base:
            ax.scatter(*P(r), s=42, marker=BASE_MARK[r["config"]][0], color=C_BASE, edgecolor="white",
                       lw=0.8, zorder=3)
        fr = pareto_front(pts)
        ax.step(*zip(*fr), where="post", color="#6b7280", lw=1, ls="--", zorder=1)
        ax.set_title(f"τ = {tau // 60} min", fontsize=10, color="#111827")
        ax.set_xlabel("mean total delay per scenario (h, log scale)", fontsize=8, color="#374151")
        ax.set_ylabel(f"starvation rate (spell > {tau // 60} min)", fontsize=8, color="#374151")
        _style(ax)
    _legend(fig, [Line2D([], [], marker="o", color=C_GRID, ls="", label="R7 heuristic settings (27)"),
                  Line2D([], [], marker="o", color=C_HEUR, ls="", ms=8, label="R7 chosen"),
                  Line2D([], [], marker="o", color=C_RL, ls="", label="R8 RL, λ sweep (seed 0; large = chosen)")])
    fig.suptitle("P5 E3 validation sweep (20 validation scenarios). Simulation, synthetic.",
                 fontsize=10, color="#111827")
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_test(path, st, boot, groups):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.0))
    finals = [g for g in groups if g.count("_") == 1]
    for ax, tau in zip(axes, TAUS):
        y = f"starved_{tau}"
        pts = []
        for g in list(BASE_MARK) + finals:
            x, yy = st[g]["total_delay_s"] / 3600, st[g][y]
            xm, ym = x.mean(), yy.mean()
            xl, xh = boot.mean_ci(x)
            yl, yh = boot.mean_ci(yy)
            if g in BASE_MARK:
                col, mk, own = C_BASE, BASE_MARK[g][0], True
            else:
                col, mk = (C_HEUR if g.startswith("heur") else C_RL), "o"
                own = group_tau(g) == tau
            ax.errorbar(xm, ym, xerr=[[xm - xl], [xh - xm]], yerr=[[ym - yl], [yh - ym]], fmt=mk,
                        color=col, ms=8 if own else 6, mfc=col if own else "white", mec=col if not own else "white",
                        mew=1.2, elinewidth=0.8, capsize=0, zorder=3)
            if g.startswith("rl"):
                ax.annotate(f"τ={group_tau(g) // 60}", (xm, ym), xytext=(6, 3), textcoords="offset points",
                            fontsize=7, color="#374151")
            pts.append((xm, ym))
        fr = pareto_front(pts)
        ax.step(*zip(*fr), where="post", color="#6b7280", lw=1, ls="--", zorder=1)
        ax.set_title(f"τ = {tau // 60} min", fontsize=10, color="#111827")
        ax.set_xlabel("mean total delay per scenario (h, log scale)", fontsize=8, color="#374151")
        ax.set_ylabel(f"starvation rate (spell > {tau // 60} min)", fontsize=8, color="#374151")
        _style(ax)
    _legend(fig, [Line2D([], [], marker="o", color=C_HEUR, ls="", label="R7 heuristic (filled: chosen for this τ)"),
                  Line2D([], [], marker="o", color=C_RL, ls="", label="R8 RL, labelled by its τ (filled: this τ)")])
    fig.suptitle("P5 test evaluation (40 test scenarios, 95% bootstrap CIs). Simulation, synthetic.",
                 fontsize=10, color="#111827")
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ main
def main(split: str = "test", out=OUT, groups=None, extra_rows=None, extra_runs=None) -> int:
    """``split``/``groups``/``extra_*`` are overridable only for the dry run
    (tests); the G1 analysis is the default call on the test split."""
    if groups is None:
        groups = json.loads((OUT / "test_groups.json").read_text(encoding="utf-8"))
        extra_rows = read_rows(RUNS / "test_tables.csv.gz")
        extra_runs = list(csv.DictReader(open(OUT / "test_runs.csv", encoding="utf-8")))
    rows = baseline_rows(split) + list(extra_rows)
    runs = by_run(rows)
    scen = sorted(p.stem for p in SCEN.glob(f"{split}-*.json"))
    allg = {**BASELINES, **groups}
    st = {g: group_scenario_stats(runs, m, scen) for g, m in allg.items()}
    boot = Boot(len(scen))

    run_recs = list(csv.DictReader(open(REPO_ROOT / "results" / "p3" / "runs.csv", encoding="utf-8")))
    run_recs += list(extra_runs)
    run_recs = [r for r in run_recs if r["split"] == split]
    meta = {}
    for g, m in allg.items():
        rr = [r for r in run_recs if r["policy"] in m]
        meta[g] = {"runs": len(rr), "deadlocks": sum(r["status"] == "deadlock" for r in rr),
                   "horizon": sum(r["status"] == "horizon" for r in rr),
                   "deadlock_rate": sum(r["status"] == "deadlock" for r in rr) / max(1, len(rr)),
                   "checker_failures": sum(r["checker_ok"] not in ("True", "true") for r in rr),
                   "ms_per_decide": float(np.mean([float(r["ms_per_decide"]) for r in rr]))}

    # levels
    summary = []
    for g in allg:
        rec = {"label": LABEL, "group": g, "members": " ".join(allg[g]), **meta[g]}
        for k in LEVEL_STATS:
            x = st[g][k]
            lo, hi = boot.mean_ci(x)
            rec[k] = float(x.mean())
            rec[f"{k}_ci95_lo"], rec[f"{k}_ci95_hi"] = lo, hi
        summary.append(rec)
    write_csv(out / "test_summary.csv", summary)

    finals = [g for g in groups if g.startswith(("heur_t", "rl_t")) and g.count("_") == 1]
    primary, secondary = [], []
    for g in finals:
        tau = group_tau(g)
        for metric in (f"starved_{tau}", "total_delay_s"):
            primary.append({"family": "primary", **compare(st, g, "ppo", metric, boot)})
            for ref in ("fcfs_entry_time", "mdf"):
                secondary.append({"family": "secondary", **compare(st, g, ref, metric, boot)})
    family(primary)
    family(secondary)
    comps = primary + secondary
    targets = [target(st, meta, g, ref, group_tau(g), comps)
               for g in finals for ref in ("ppo", "fcfs_entry_time", "mdf")]
    write_csv(out / "comparisons.csv", comps)
    write_csv(out / "targets.csv", targets)

    # E4 ablations
    abl = []
    pairs = [(g, "rl_t20") for g in groups if g.startswith("rl_t20_")]
    pairs += [(g, "heur_t20") for g in groups if g.startswith("heur_t20_")]
    pairs += [("fcfs_entry_time", "heur_t20"), ("heur_t20", "rl_t20")]
    for a, b in pairs:
        for metric in ("starved_1200", "total_delay_s", "mean_d"):
            abl.append({"family": "ablation", **compare(st, a, b, metric, boot)})
    family(abl)
    write_csv(out / "ablations.csv", abl)

    def meets(g, ref):
        return next(t["meets_target"] for t in targets if t["policy"] == g and t["reference"] == ref)
    sup = [g for g in finals if group_tau(g) == 1200 and meets(g, "ppo") and meets(g, "fcfs_entry_time")]
    part = [g for g in finals if meets(g, "ppo")]
    verdict = "supported" if sup else ("partly supported" if part else "not supported")
    dec = {"label": LABEL, "verdict_rq2": verdict, "rule": "docs/p5_protocol.md §7",
           "meets_target_vs_ppo": {g: meets(g, "ppo") for g in finals},
           "meets_target_vs_fcfs_entry_time": {g: meets(g, "fcfs_entry_time") for g in finals},
           "meets_target_vs_mdf": {g: meets(g, "mdf") for g in finals},
           "supporting_configs": sup, "groups": groups,
           "checker_failures_p5": sum(meta[g]["checker_failures"] for g in groups),
           "deadlocks_p5": sum(meta[g]["deadlocks"] for g in groups),
           "horizon_runs_p5": sum(meta[g]["horizon"] for g in groups),
           "bootstrap": {"B": bias.B, "seed": bias.BOOT_SEED}}
    write_json(out / "g1_decision.json", dec)
    write_json(out / "analysis_metadata.json", run_metadata(config={"groups": allg, "scenarios": scen},
                                                            data_files=[]))
    if (OUT / "val_summary.csv").exists():
        plot_val(out / "pareto_val.png")
    plot_test(out / "pareto_test.png", st, boot, groups)
    print(json.dumps({k: dec[k] for k in ("verdict_rq2", "meets_target_vs_ppo",
                                          "meets_target_vs_fcfs_entry_time", "meets_target_vs_mdf")},
                     indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
