"""P4: the pre-registered bias analysis and G0 decision (R6, E2).

Implements ``docs/preregistration.md`` exactly; constants are in
``src/fairness/bias.py``. Inputs are the stored P3 baseline traces
(``results/p3/runs.csv``) and the P4 sensitivity reruns
(``results/p4/sensitivity_runs.csv``, from ``experiments.p4_sensitivity_runs``).

Steps (numbering as in the pre-registration §7):
1. Per-train tables from every trace with the frozen definitions (cached in
   ``results/runs/p4/train_tables.csv.gz``, not tracked).
2. Primary analysis on the **test** split: direction, length and entry
   effects on d_i and the tail criterion, per baseline, with scenario
   bootstrap CIs (95 % and Bonferroni-simultaneous), and the G0 rule.
3. FCFS tie-break comparison.
4. Secondary metrics per baseline.
5. Sensitivity: D8 penalty 0 h / 4 h, tau 10 / 30 min, validation split,
   D2 rule (b) (heuristics), reservation off (diagnostic, heuristics).
6. ``g0_decision.json`` and a forest plot.

Run:  python -m experiments.p4_bias_analysis [workers]
"""

from __future__ import annotations

import csv
import gzip
import json
import sys
from datetime import datetime, timezone
from multiprocessing import Pool

import numpy as np

from src.data.loader import DATA_ROOT, REPO_ROOT
from src.data.network import build_network
from src.data.scenarios import apply_scenario
from src.fairness import bias
from src.fairness.metrics import DEFINITIONS_VERSION
from src.utils.runlog import run_metadata, write_csv, write_json

OUT = REPO_ROOT / "results" / "p4"
CACHE = REPO_ROOT / "results" / "runs" / "p4" / "train_tables.csv.gz"
SCEN = REPO_ROOT / "results" / "p2" / "scenarios"
GROUPS = {
    "fcfs_train_id": ["fcfs_train_id"],
    "fcfs_entry_time": ["fcfs_entry_time"],
    "fcfs_random": ["fcfs_random"],
    "mdf": ["mdf"],
    "khadilkar_rl": ["khadilkar_rl_s0", "khadilkar_rl_s1", "khadilkar_rl_s2"],
    "ppo": ["ppo_s0", "ppo_s1", "ppo_s2"],
}
HEURISTIC_GROUPS = ["fcfs_train_id", "fcfs_entry_time", "fcfs_random", "mdf"]
FCFS = ["fcfs_train_id", "fcfs_entry_time", "fcfs_random"]
PRIMARY_SPLIT = "test"
TABLE_COLS = None


# ------------------------------------------------------------------ step 1
def _clock_hours() -> dict[int, int]:
    rows = csv.DictReader(open(REPO_ROOT / "results" / "p2" / "free_flow.csv", encoding="utf-8"))
    return {int(r["train"]): int(r["entry_hour"]) for r in rows}


def table_job(job):
    config, rule, policy, scen_id, trace = job
    net = build_network("Konkan", rule=rule)
    scen = json.loads((SCEN / f"{scen_id}.json").read_text(encoding="utf-8"))
    snet, restr = apply_scenario(net, scen)
    events, trains, t_end, status = bias.load_trace(REPO_ROOT / trace)
    rows = bias.train_table(snet, restr, events, trains, t_end, _clock_hours())
    return [{"config": config, "policy": policy, "scenario": scen_id, "split": scen["split"],
             "run_status": status, **r} for r in rows]


def build_tables(workers: int) -> list[dict]:
    jobs = []
    for r in csv.DictReader(open(REPO_ROOT / "results" / "p3" / "runs.csv", encoding="utf-8")):
        if r["split"] in ("test", "val"):
            jobs.append(("study", "min", r["policy"], r["scenario"], r["trace"]))
    sens = OUT / "sensitivity_runs.csv"
    if sens.exists():
        for r in csv.DictReader(open(sens, encoding="utf-8")):
            jobs.append((r["config"], r["rule"], r["policy"], r["scenario"], r["trace"]))
    with Pool(workers) as pool:
        parts = pool.map(table_job, jobs, chunksize=4)
    rows = [x for p in parts for x in p]
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(CACHE, "wt", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


def _typed(r: dict) -> dict:
    out = dict(r)
    for k in ("n_sections", "entry_s", "clock_hour", "delay0_s", "W_s", "W_policy_s", "W_physical_s",
              "W_reservation_s", "W_disruption_s", "max_spell_s", "denials", "max_spell_denials", "train"):
        out[k] = int(r[k])
    for k in list(r):
        if k.startswith("W_sd_"):
            out[k] = int(r[k])
        if k.startswith("starved_") or k == "censored":
            out[k] = r[k] in (True, "True", "true", "1")
    return out


def load_tables() -> list[dict]:
    with gzip.open(CACHE, "rt", encoding="utf-8") as fh:
        return [_typed(r) for r in csv.DictReader(fh)]


# ------------------------------------------------------------------ helpers
def by_run(rows: list[dict]) -> dict:
    out: dict = {}
    for r in rows:
        out.setdefault((r["config"], r["policy"], r["scenario"]), []).append(r)
    return out


def scenario_values(runs: dict, config: str, members: list[str], scenarios: list[str], fn) -> dict:
    """{stat: array over scenarios}; seeds averaged within a scenario."""
    acc: dict = {}
    for s in scenarios:
        per_seed = [fn(runs[(config, m, s)]) for m in members if (config, m, s) in runs]
        if not per_seed:
            raise KeyError(f"no run for {config} {members} {s}")
        for k in per_seed[0]:
            acc.setdefault(k, []).append(float(np.mean([x[k] for x in per_seed])))
    return {k: np.array(v) for k, v in acc.items()}


def completion(runs: dict, config: str, members: list[str], scenarios: list[str]) -> float:
    rs = [r for m in members for s in scenarios for r in runs.get((config, m, s), [])]
    return float(np.mean([not r["censored"] for r in rs]))


# ------------------------------------------------------------------ step 2
def g0_analysis(runs, config, split, groups, penalty, tau, label) -> tuple[list[dict], dict]:
    scenarios = sorted({s for (c, _, s), rs in runs.items() if c == config and rs[0]["split"] == split})
    m = len(groups) * (len(bias.EFFECTS) + 1)
    lev = bias.family_level(m)
    rows, decision = [], {}
    for g in groups:
        members = GROUPS[g]
        if not any((config, x, scenarios[0]) in runs for x in members):
            continue
        eff = scenario_values(runs, config, members, scenarios, lambda rs: bias.scenario_effects(rs, penalty))
        tail = scenario_values(runs, config, members, scenarios, lambda rs: bias.tail_stats(rs, penalty, tau))
        comp = completion(runs, config, members, scenarios)
        eligible = comp >= bias.MIN_COMPLETION
        passes = []
        for e in bias.EFFECTS:
            est, ci = bias.bootstrap(eff[e], (0.95, lev))
            ok = bias.effect_passes(est, ci[lev])
            rows.append({"analysis": label, "config": config, "split": split, "penalty_s": penalty,
                         "tau_s": tau, "policy": g, "n_scenarios": len(scenarios), "n_seeds": len(members),
                         "statistic": e, "unit": "s/section", "estimate": round(est, 3),
                         "ci95_lo": round(ci[0.95][0], 3), "ci95_hi": round(ci[0.95][1], 3),
                         "ci_adj_level": round(lev, 5), "ci_adj_lo": round(ci[lev][0], 3),
                         "ci_adj_hi": round(ci[lev][1], 3), "completion": round(comp, 4),
                         "eligible": eligible, "criterion_met": ok})
            if ok:
                passes.append(e)
        A, Aci = bias.bootstrap(tail["A"], (0.95, lev))
        G, Gci = bias.bootstrap(tail["G"], (0.95, lev))
        okt = bias.tail_passes(A, Aci[lev], G)
        for name, est, ci, unit in (("tail_A", A, Aci, "share"), ("tail_G", G, Gci, "s/section")):
            rows.append({"analysis": label, "config": config, "split": split, "penalty_s": penalty,
                         "tau_s": tau, "policy": g, "n_scenarios": len(scenarios), "n_seeds": len(members),
                         "statistic": name, "unit": unit, "estimate": round(est, 4),
                         "ci95_lo": round(ci[0.95][0], 4), "ci95_hi": round(ci[0.95][1], 4),
                         "ci_adj_level": round(lev, 5), "ci_adj_lo": round(ci[lev][0], 4),
                         "ci_adj_hi": round(ci[lev][1], 4), "completion": round(comp, 4),
                         "eligible": eligible, "criterion_met": okt if name == "tail_A" else ""})
        if okt:
            passes.append("tail")
        decision[g] = {"completion": comp, "eligible": eligible, "criteria_met": passes,
                       "counts_for_g0": eligible and bool(passes)}
    verdict = any(v["counts_for_g0"] for v in decision.values())
    return rows, {"label": label, "config": config, "split": split, "penalty_s": penalty, "tau_s": tau,
                  "family_size": m, "adjusted_level": lev, "policies": decision, "g0_pass": verdict}


# ------------------------------------------------------------------ step 3
FCFS_MEASURES = ("mean_d", "p95_d", "gini_d", "direction_gap_d", "frac_starved", "train_id_effect")


def fcfs_measures(rs, penalty, tau):
    ids = sorted(r["train"] for r in rs)
    rank = {t: i / (len(ids) - 1) for i, t in enumerate(ids)}
    s = bias.run_summary(rs, penalty, tau)
    e = bias.scenario_effects(rs, penalty, extra=[rank[r["train"]] for r in rs])
    return {k: s[k] for k in FCFS_MEASURES[:-1]} | {"train_id_effect": e["extra"]}


def fcfs_comparison(runs, split, penalty, tau):
    scenarios = sorted({s for (c, _, s), rs in runs.items() if c == "study" and rs[0]["split"] == split})
    vals = {g: scenario_values(runs, "study", [g], scenarios, lambda rs: fcfs_measures(rs, penalty, tau))
            for g in FCFS}
    pairs = [("fcfs_entry_time", "fcfs_train_id"), ("fcfs_random", "fcfs_train_id"),
             ("fcfs_random", "fcfs_entry_time")]
    lev = bias.family_level(len(pairs) * len(FCFS_MEASURES))
    rows = []
    for a, b in pairs:
        for k in FCFS_MEASURES:
            est, ci = bias.bootstrap(vals[a][k] - vals[b][k], (0.95, lev))
            rows.append({"split": split, "contrast": f"{a} - {b}", "measure": k, "estimate": round(est, 4),
                         "ci95_lo": round(ci[0.95][0], 4), "ci95_hi": round(ci[0.95][1], 4),
                         "ci_adj_level": round(lev, 5), "ci_adj_lo": round(ci[lev][0], 4),
                         "ci_adj_hi": round(ci[lev][1], 4),
                         "excludes_zero_adj": ci[lev][0] > 0 or ci[lev][1] < 0})
    level = {g: {k: round(float(vals[g][k].mean()), 4) for k in FCFS_MEASURES} for g in FCFS}
    worst = sorted(FCFS, key=lambda g: (-level[g]["frac_starved"], -level[g]["gini_d"], g))[0]
    return rows, level, worst


# ------------------------------------------------------------------ step 4
def secondary(runs, split, penalty, tau):
    scenarios = sorted({s for (c, _, s), rs in runs.items() if c == "study" and rs[0]["split"] == split})
    out = []
    for g, members in GROUPS.items():
        v = scenario_values(runs, "study", members, scenarios, lambda rs: bias.run_summary(rs, penalty, tau))
        for k, arr in v.items():
            est, ci = bias.bootstrap(arr, (0.95,))
            out.append({"split": split, "policy": g, "metric": k, "mean_over_scenarios": round(est, 4),
                        "ci95_lo": round(ci[0.95][0], 4), "ci95_hi": round(ci[0.95][1], 4)})
    return out


BLOCKS = ((0, 6), (6, 12), (12, 18), (18, 24))


def entry_blocks(runs, split, penalty):
    """Mean d_i per 6-hour block of base-timetable origin clock hour, minus the
    scenario mean (pre-registration §7, descriptive)."""
    scenarios = sorted({s for (c, _, s), rs in runs.items() if c == "study" and rs[0]["split"] == split})

    def fn(rs):
        _, d = bias.delays(rs, penalty)
        h = np.array([r["clock_hour"] for r in rs])
        return {f"{a:02d}-{b:02d}h": float(d[(h >= a) & (h < b)].mean() - d.mean()) for a, b in BLOCKS}
    out = []
    for g, members in GROUPS.items():
        v = scenario_values(runs, "study", members, scenarios, fn)
        for k, arr in v.items():
            est, ci = bias.bootstrap(arr, (0.95,))
            out.append({"split": split, "policy": g, "clock_block": k, "mean_d_minus_scenario_mean": round(est, 3),
                        "ci95_lo": round(ci[0.95][0], 3), "ci95_hi": round(ci[0.95][1], 3)})
    return out


def waiting_attribution(runs, split):
    """Where the waiting of starved trains comes from (pre-registration §4.3)."""
    out = []
    for g, members in GROUPS.items():
        rs = [r for (c, p, s), rr in runs.items() if c == "study" and p in members and rr[0]["split"] == split
              for r in rr]
        st = [r for r in rs if r[f"starved_{bias.TAU_S}"]]
        for name, sel in (("all_trains", rs), ("starved_trains", st)):
            W = sum(r["W_s"] for r in sel) or 1
            out.append({"split": split, "policy": g, "trains": name, "n": len(sel),
                        "share_policy": round(sum(r["W_policy_s"] for r in sel) / W, 4),
                        "share_physical": round(sum(r["W_physical_s"] for r in sel) / W, 4),
                        "share_reservation": round(sum(r["W_reservation_s"] for r in sel) / W, 4),
                        "W_in_denied_starved_spells_share":
                            round(sum(r[f"W_sd_{bias.TAU_S}"] for r in sel) / W, 4),
                        "mean_denials": round(float(np.mean([r["denials"] for r in sel])) if sel else 0, 3)})
    return out


# ------------------------------------------------------------------ step 6
def forest(rows, path):
    """Forest plot of the primary effects. Presentation only: an interval far
    outside the other baselines' range (PPO) is drawn clipped and annotated."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.edgecolor": "#9c9c9c"})
    prim = [r for r in rows if r["analysis"] == "primary" and r["statistic"] in bias.EFFECTS]
    pols = list(GROUPS)
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    for k, e in enumerate(bias.EFFECTS):
        rs = {r["policy"]: r for r in prim if r["statistic"] == e}
        core = [v for g, r in rs.items() if g != "ppo" for v in (r["ci_adj_lo"], r["ci_adj_hi"])]
        lo, hi = min(core + [-bias.DELTA_S]) - 15, max(core + [bias.DELTA_S]) + 15
        for j, g in enumerate(pols):
            r = rs.get(g)
            if r is None:
                continue
            c = lambda x: min(max(x, lo), hi)  # noqa: E731
            ax[k].plot([c(r["ci_adj_lo"]), c(r["ci_adj_hi"])], [j, j], color="#9c9c9c", lw=1.2,
                       label="Bonferroni CI" if j == 0 else None)
            ax[k].plot([c(r["ci95_lo"]), c(r["ci95_hi"])], [j, j], color="#257de0", lw=3,
                       solid_capstyle="round", label="95% CI" if j == 0 else None)
            if lo <= r["estimate"] <= hi:
                ax[k].plot([r["estimate"]], [j], "o", color="#1f1f1f", ms=5)
            else:
                ax[k].annotate(f"off scale: {r['estimate']:,.0f}", (hi if r["estimate"] > hi else lo, j),
                               xytext=(-4 if r["estimate"] > hi else 4, 7), textcoords="offset points",
                               ha="right" if r["estimate"] > hi else "left", fontsize=8, color="#555555")
        for x in (-bias.DELTA_S, bias.DELTA_S):
            ax[k].axvline(x, ls="--", color="#555555", lw=0.8)
        ax[k].axvline(0, color="#1f1f1f", lw=0.6)
        ax[k].set_xlim(lo, hi)
        ax[k].set_title(f"{e} effect on d_i", fontsize=10)
        ax[k].set_xlabel("s/section (dashed: ±δ = 30)", fontsize=9)
    ax[0].set_yticks(range(len(pols)), pols)
    h, l = ax[0].get_legend_handles_labels()
    ax[2].legend(h, l, loc="lower left", fontsize=8, frameon=False)
    fig.suptitle("Simulation, synthetic. Test split, 40 scenarios; per-scenario OLS, scenario bootstrap "
                 "B = 20,000. Data: results/p4/effects.csv", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def main(workers: int = 4) -> int:
    log = OUT / "test_access_log.csv"
    prev = list(csv.DictReader(open(log, encoding="utf-8"))) if log.exists() else []
    write_csv(log, prev + [{"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                            "phase": "P4", "what": "pre-registered bias analysis (stored P3 test traces)",
                            "n_test_scenarios": 40, "configs": "study d2_min_tt reservation_off"}])
    rows = build_tables(workers) if "--reuse" not in sys.argv else load_tables()
    rows = [_typed(r) for r in rows] if not isinstance(rows[0]["n_sections"], int) else rows
    runs = by_run(rows)
    P, T = bias.PENALTY_S, bias.TAU_S
    all_groups = list(GROUPS)

    effects, decisions = [], []
    for args in [("study", PRIMARY_SPLIT, all_groups, P, T, "primary"),
                 ("study", PRIMARY_SPLIT, all_groups, 0, T, "penalty_0h"),
                 ("study", PRIMARY_SPLIT, all_groups, 14400, T, "penalty_4h"),
                 ("study", PRIMARY_SPLIT, all_groups, P, 600, "tau_10min"),
                 ("study", PRIMARY_SPLIT, all_groups, P, 1800, "tau_30min"),
                 ("study", "val", all_groups, P, T, "validation_split"),
                 ("d2_min_tt", PRIMARY_SPLIT, HEURISTIC_GROUPS, P, T, "d2_rule_b"),
                 ("reservation_off", PRIMARY_SPLIT, HEURISTIC_GROUPS, P, T, "reservation_off_diagnostic")]:
        if not any(k[0] == args[0] for k in runs):
            continue
        r, d = g0_analysis(runs, *args)
        effects += r
        decisions.append(d)
    write_csv(OUT / "effects.csv", effects)

    fc_rows, fc_level, worst = fcfs_comparison(runs, PRIMARY_SPLIT, P, T)
    write_csv(OUT / "fcfs_tiebreak.csv", fc_rows)
    write_csv(OUT / "secondary_metrics.csv", secondary(runs, PRIMARY_SPLIT, P, T))
    write_csv(OUT / "waiting_attribution.csv", waiting_attribution(runs, PRIMARY_SPLIT))
    write_csv(OUT / "entry_clock_blocks.csv", entry_blocks(runs, PRIMARY_SPLIT, P))
    sens_runs = []
    if (OUT / "sensitivity_runs.csv").exists():
        for c in ("d2_min_tt", "reservation_off"):
            for g in HEURISTIC_GROUPS:
                rs = [r for r in csv.DictReader(open(OUT / "sensitivity_runs.csv", encoding="utf-8"))
                      if r["config"] == c and r["policy"] == g]
                sens_runs.append({"config": c, "policy": g, "runs": len(rs),
                                  **{s: sum(r["status"] == s for r in rs) for s in ("completed", "deadlock", "horizon")},
                                  "checker_failures": sum(r["checker_ok"] != "True" for r in rs)})
    forest(effects, OUT / "effects_forest.png")

    primary = next(d for d in decisions if d["label"] == "primary")
    write_json(OUT / "g0_decision.json", {
        "label": "simulation, synthetic", "definitions_version": DEFINITIONS_VERSION,
        "preregistration": "docs/preregistration.md",
        "constants": {"tau_s": T, "delta_s_per_section": bias.DELTA_S, "penalty_s": P, "B": bias.B,
                      "alpha": bias.ALPHA, "tail_share_min": bias.TAIL_SHARE_MIN,
                      "tail_share_lower": bias.TAIL_SHARE_LOWER, "min_completion": bias.MIN_COMPLETION},
        "g0_pass": primary["g0_pass"], "primary": primary,
        "sensitivity": [d for d in decisions if d["label"] != "primary"],
        "fcfs_tiebreak_level_means": fc_level, "fcfs_worst_tiebreak_for_P5": worst,
        "sensitivity_run_status": sens_runs})
    write_json(OUT / "run_metadata.json", run_metadata(
        config={"groups": GROUPS, "primary_split": PRIMARY_SPLIT, "bootstrap_B": bias.B,
                "bootstrap_seed": bias.BOOT_SEED},
        data_files=[p for p in (DATA_ROOT / "Konkan").rglob("*") if p.is_file()]))
    for d in decisions:
        print(d["label"], "G0 pass" if d["g0_pass"] else "G0 fail",
              {g: v["criteria_met"] for g, v in d["policies"].items()})
    print("worst FCFS tie-break:", worst)
    return 0


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    sys.exit(main(int(args[0]) if args else 4))
