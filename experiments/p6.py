"""P6 / E5: observation faults, single test evaluation and the G2 analysis
(docs/p6_protocol.md).

    python -m experiments.p6 test [workers]   # after the age-aware RL trainings
    python -m experiments.p6 analysis

Arms: policy x observation mode x fault level (``arms()``). Every run uses the
scenario's own simulator seed and, for a faulty arm, the channel seed of its
(scenario, level) pair, shared by all policies. Each true trace goes through
the independent checker; its SHA-256 is kept so the zero-fault identity check
can be done on the test runs themselves.

Outputs in ``results/p6/`` (per-train rows in ``results/runs/p6/``):
``test_runs.csv``, ``test_access_log.csv``, ``test_groups.json``,
``test_run_metadata.json``, then ``test_summary.csv``, ``dose_response.csv``,
``comparisons.csv`` (primary RQ3 family), ``mitigation.csv`` (secondary
family), ``fault_rates.csv``, ``checks.json``, ``g2_decision.json`` and
``e5_dose_response.png``.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from multiprocessing import Pool

import numpy as np

from experiments import p5_analysis as pa
from experiments.p5_common import (RUNS, SCEN, _clock_hours, by_run, group_scenario_stats, make_policy,
                                   read_rows, write_rows)
from src.baselines.common import Timed
from src.baselines.heuristics import FCFS
from src.checker import check_trace
from src.data.loader import DATA_ROOT, REPO_ROOT
from src.data.network import build_network
from src.data.scenarios import apply_scenario
from src.fairness import bias
from src.fairness.rl_config import SEEDS, model_dir
from src.faults import E5_LEVELS, FAULT_TYPES, MAX_LEVEL, FaultSession, fault_seed
from src.sim import STUDY_SIM_CONFIG, SimInstance, Simulator
from src.utils.runlog import run_metadata, write_csv, write_json

OUT = REPO_ROOT / "results" / "p6"
RUNS6 = REPO_ROOT / "results" / "runs" / "p6"
SPLIT = "test"                      # module globals: overridden only by the dry-run test
TAU = 1200
HARM_MIN = 0.10                     # practical size of a starvation increase (protocol §6)
RATE_TOL = 0.005                    # realized fault-rate tolerance, pooled per level (protocol §5)
RL_V2 = "v2_fair_l0.25_t20"
AGE = "p6_age_l0.25_t20"
POLICIES = {"fcfs": ["fcfs"], "r7": ["heur:0:1:0:1200"],
            "rl": [f"rl:{RL_V2}:{s}" for s in SEEDS], "age": [f"rl:{AGE}:{s}" for s in SEEDS]}
LABELS = {"fcfs": "FCFS", "r7": "R7 heuristic", "rl": "fairness RL v2", "age": "age-aware RL"}
NONZERO = [lv for lv in E5_LEVELS if lv != "none"]

_NET: dict = {}


def arms() -> dict[str, list[str]]:
    """{group: members}; a member is ``<policy spec>|<mode>|<level>``."""
    out = {}
    for p in ("fcfs", "r7", "rl"):
        modes = [("oracle", "none")] + [("naive", lv) for lv in E5_LEVELS] + [("estimator", lv) for lv in NONZERO]
        for mode, lv in modes:
            out[f"{p}|{mode}|{lv}"] = [f"{s}|{mode}|{lv}" for s in POLICIES[p]]
    for lv in E5_LEVELS:
        out[f"age|estimator|{lv}"] = [f"{s}|estimator|{lv}" for s in POLICIES["age"]]
    return out


def _scen(split: str) -> list[str]:
    return sorted(p.stem for p in SCEN.glob(f"{split}-*.json"))


def run_fault_job(job: tuple[str, str]) -> tuple[dict, list[dict]]:
    """(member, scenario id) -> (run record, per-train rows)."""
    member, scen_id = job
    spec, mode, level = member.split("|")
    if "net" not in _NET:
        _NET["net"] = build_network("Konkan")
    net = _NET["net"]
    scen = json.loads((SCEN / f"{scen_id}.json").read_text(encoding="utf-8"))
    snet, restr = apply_scenario(net, scen)
    cfg = STUDY_SIM_CONFIG
    pol = Timed(FCFS("entry_time") if spec == "fcfs" else make_policy(spec, net, scen))
    sim = Simulator(SimInstance.from_network(snet, restr), cfg, seed=scen["seed"])
    t0 = time.perf_counter()
    stats = {}
    if mode == "oracle":
        res = sim.run(pol)
    else:
        sess = FaultSession(sim, E5_LEVELS[level], mode, fault_seed(scen["seed"], level))
        res = sess.run(pol)
        stats = sess.stats()
    wall = time.perf_counter() - t0
    rep = check_trace(snet, res.events, res.trains, restr, headway_s=cfg.headway_s)
    rows = bias.train_table(snet, restr, res.events, res.trains, res.t_end, _clock_hours())
    rows = [{"config": "study", "policy": member, "scenario": scen_id, "split": scen["split"],
             "run_status": res.status, **r} for r in rows]
    run = {"policy": member, "spec": spec, "mode": mode, "level": level, "scenario": scen_id,
           "split": scen["split"], "sim_seed": scen["seed"], "status": res.status,
           "n_unfinished": len(res.unfinished), "checker_ok": rep.ok,
           "checker_violations": json.dumps(rep.counts, sort_keys=True), "decide_calls": pol.calls,
           "ms_per_decide": round(1000 * pol.seconds / max(1, pol.calls), 4),
           "sim_rejections": res.counters["rejections"], "wall_s": round(wall, 3),
           "trace_sha256": hashlib.sha256(res.trace_bytes("")).hexdigest(), **stats}
    return run, rows


# ------------------------------------------------------------------ test
def test(workers: int = 3) -> int:
    for s in POLICIES["rl"] + POLICIES["age"]:
        if not s.startswith("rl:"):
            continue
        _, n, seed = s.split(":")
        if not (model_dir(n) / f"seed{seed}" / "best_model.zip").exists():
            raise SystemExit(f"missing model {s}")
    if (OUT / "test_runs.csv").exists():
        raise SystemExit("results/p6/test_runs.csv exists: the E5 test evaluation runs once")
    g = arms()
    members = sorted({m for ms in g.values() for m in ms})
    tst = _scen(SPLIT)
    OUT.mkdir(parents=True, exist_ok=True)
    log = OUT / "test_access_log.csv"
    prev = list(csv.DictReader(open(log, encoding="utf-8"))) if log.exists() else []

    def sha(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()
    write_csv(log, prev + [{"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "phase": "P6",
                            "n_arms": len(g), "n_members": len(members), "n_test_scenarios": len(tst),
                            "protocol_sha256": sha(REPO_ROOT / "docs" / "p6_protocol.md"),
                            "purpose": "single E5 test evaluation (docs/p6_protocol.md)"}])
    # RL members first (slowest), so the pool stays busy to the end
    jobs = [(m, sc) for m in sorted(members, key=lambda m: not m.startswith("rl:")) for sc in tst]
    t0 = time.perf_counter()
    out = []
    with Pool(workers) as pool:
        for k, r in enumerate(pool.imap_unordered(run_fault_job, jobs, chunksize=2)):
            out.append(r)
            if (k + 1) % 100 == 0:
                print(f"{k + 1}/{len(jobs)} runs, {time.perf_counter() - t0:.0f} s", flush=True)
    out.sort(key=lambda r: (r[0]["policy"], r[0]["scenario"]))
    recs = [r for r, _ in out]
    keys = list(dict.fromkeys(k for r in recs for k in r))
    write_csv(OUT / "test_runs.csv", recs, fieldnames=keys)
    write_rows(RUNS6 / "test_tables.csv.gz", [x for _, rs in out for x in rs])
    write_json(OUT / "test_groups.json", g)
    write_json(OUT / "test_run_metadata.json", run_metadata(
        config={"arms": g, "scenarios": tst, "workers": workers, "levels": {k: v.factors() for k, v in E5_LEVELS.items()},
                "wall_s": round(time.perf_counter() - t0)},
        data_files=[p for p in (DATA_ROOT / "Konkan").rglob("*") if p.is_file()]))
    runs = [r for r, _ in out]
    bad = sum(not r["checker_ok"] for r in runs)
    print(f"{len(runs)} test runs, checker failures {bad}, deadlocks "
          f"{sum(r['status'] == 'deadlock' for r in runs)}, horizon {sum(r['status'] == 'horizon' for r in runs)}")
    return 0 if bad == 0 else 1


# ------------------------------------------------------------------ analysis
def _f(x) -> float:
    return float(x) if x not in ("", None) else float("nan")


def checks(recs: list[dict]) -> dict:
    """Protocol §5 checks on the test runs."""
    by = {(r["policy"], r["scenario"]): r for r in recs}
    zero = []
    for (m, sc), r in by.items():
        spec, mode, lv = m.split("|")
        if mode == "naive" and lv == "none":
            o = by[(f"{spec}|oracle|none", sc)]
            zero.append(r["trace_sha256"] == o["trace_sha256"])
    one_factor = all(len(c.factors()) <= 1 for c in E5_LEVELS.values())
    rates = []
    for lv, c in E5_LEVELS.items():
        rr = [r for r in recs if r["level"] == lv and r["mode"] != "oracle"]
        sent = sum(_f(r["ch_sent"]) for r in rr)
        lost = sum(_f(r["ch_lost"]) for r in rr)
        kept = sent - lost
        reo = sum(_f(r["ch_reordered"]) for r in rr)
        dup = sum(_f(r["ch_duplicated"]) for r in rr)
        rec = {"level": lv, "runs": len(rr), "messages_sent": int(sent),
               "loss_configured": c.loss, "loss_realized": lost / sent,
               "reorder_configured": c.reorder, "reorder_realized": reo / kept,
               "dup_configured": c.dup, "dup_realized": dup / kept,
               "out_of_order_rate": sum(_f(r["ch_out_of_order"]) for r in rr) / sum(_f(r["ch_delivered"]) for r in rr),
               "latency_configured_s": c.latency_s,
               "latency_mismatches": int(sum(_f(r["ch_latency_mismatch"]) for r in rr))}
        rec["within_tolerance"] = bool(abs(rec["loss_realized"] - c.loss) <= RATE_TOL
                                       and abs(rec["reorder_realized"] - c.reorder) <= RATE_TOL
                                       and abs(rec["dup_realized"] - c.dup) <= RATE_TOL
                                       and rec["latency_mismatches"] == 0)
        rates.append(rec)
    return {"zero_fault_identical_runs": int(sum(zero)), "zero_fault_runs": len(zero),
            "zero_fault_identical": bool(zero) and all(zero), "one_factor_per_level": one_factor,
            "fault_rates_within_tolerance": all(r["within_tolerance"] for r in rates),
            "checker_failures": sum(r["checker_ok"] not in ("True", "true") for r in recs),
            "deadlocks": sum(r["status"] == "deadlock" for r in recs),
            "horizon_runs": sum(r["status"] == "horizon" for r in recs), "rates": rates}


def plot(path, st, boot) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    col = {"fcfs": "#257de0", "r7": "#f47230", "rl": "#00b894", "age": "#6a4ce2"}
    metrics = [("starved_1200", "starvation rate (spell > 20 min)"), ("total_delay_s", "mean total delay (h)")]
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.2), sharex="col")
    for c, (ftype, lvls) in enumerate(FAULT_TYPES.items()):
        xs = ["none", *lvls]
        for r, (m, ylab) in enumerate(metrics):
            ax = axes[r, c]
            scale = 3600.0 if m == "total_delay_s" else 1.0
            lines = [(p, mode) for p in ("fcfs", "r7", "rl") for mode in ("naive", "estimator")] + [("age", "estimator")]
            for k, (p, mode) in enumerate(lines):
                gs = [f"{p}|oracle|none" if (lv == "none" and p != "age") else f"{p}|{mode}|{lv}" for lv in xs]
                ys = [st[g][m].mean() / scale for g in gs]
                ci = [boot.mean_ci(st[g][m] / scale) for g in gs]
                xpos = np.arange(len(xs)) + (k - 3) * 0.04
                ax.errorbar(xpos, ys, yerr=[[y - lo for y, (lo, _) in zip(ys, ci)], [hi - y for y, (_, hi) in zip(ys, ci)]],
                            color=col[p], ls="-" if mode == "naive" else "--", lw=2 if p != "age" else 2.4,
                            marker="o" if mode == "naive" else "s", ms=5, elinewidth=0.8, capsize=0,
                            mfc=col[p] if mode == "naive" else "white", mec=col[p])
            ax.set_xticks(range(len(xs)))
            ax.set_xticklabels(xs, fontsize=8)
            if c == 0:
                ax.set_ylabel(ylab, fontsize=9, color="#374151")
            if r == 0:
                ax.set_title(ftype, fontsize=10, color="#111827")
            ax.grid(True, color="#e5e7eb", lw=0.6)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.tick_params(colors="#4b5563", labelsize=8)
    h = [Line2D([], [], color=col[p], lw=2, label=LABELS[p]) for p in col]
    h += [Line2D([], [], color="#6b7280", lw=2, ls="-", marker="o", label="naive view"),
          Line2D([], [], color="#6b7280", lw=2, ls="--", marker="s", mfc="white", label="estimator view (R10)")]
    fig.legend(handles=h, loc="lower center", ncol=6, fontsize=8.5, frameon=False)
    n = len(next(iter(st.values()))["total_delay_s"])
    fig.suptitle(f"E5: one fault at a time; level 'none' = true state (oracle; age-aware RL: its own view "
                 f"without faults). {n} {SPLIT} scenarios, 95% bootstrap CIs. Simulation, synthetic.",
                 fontsize=10, color="#111827")
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def analysis() -> int:
    g = json.loads((OUT / "test_groups.json").read_text(encoding="utf-8"))
    rows = read_rows(RUNS6 / "test_tables.csv.gz")
    runs = by_run(rows)
    scen = _scen(SPLIT)
    st = {k: group_scenario_stats(runs, m, scen) for k, m in g.items()}
    recs = list(csv.DictReader(open(OUT / "test_runs.csv", encoding="utf-8")))
    boot = pa.Boot(len(scen))
    ck = checks(recs)
    write_csv(OUT / "fault_rates.csv", ck["rates"])

    diag_keys = ("belief_error_rate", "stale_commands", "guard_rejections", "ms_per_decide")
    summary = []
    for k, ms in g.items():
        rr = [r for r in recs if r["policy"] in ms]
        p, mode, lv = k.split("|")
        rec = {"label": pa.LABEL, "group": k, "policy": p, "mode": mode, "level": lv, "runs": len(rr),
               "deadlocks": sum(r["status"] == "deadlock" for r in rr),
               "horizon": sum(r["status"] == "horizon" for r in rr),
               "checker_failures": sum(r["checker_ok"] not in ("True", "true") for r in rr)}
        for dk in diag_keys:
            v = [_f(r.get(dk)) for r in rr]
            rec[dk] = float(np.nanmean(v)) if v and not all(np.isnan(v)) else float("nan")
        for s in pa.LEVEL_STATS:
            lo, hi = boot.mean_ci(st[k][s])
            rec[s], rec[f"{s}_ci95_lo"], rec[f"{s}_ci95_hi"] = float(st[k][s].mean()), lo, hi
        summary.append(rec)
    write_csv(OUT / "test_summary.csv", summary)

    def oracle(p):
        return "age|estimator|none" if p == "age" else f"{p}|oracle|none"
    dose = []
    for k in g:
        p, mode, lv = k.split("|")
        if k == oracle(p):
            continue
        for m in ("starved_1200", "starved_1800", "total_delay_s", "mean_d", "gini_d", "worst_decile_mean_d",
                  "p95_d", "max_consecutive_denials", "completion"):
            dose.append({"family": "descriptive", **pa.compare(st, k, oracle(p), m, boot)})
    write_csv(OUT / "dose_response.csv", dose)

    primary = [{"family": "primary", "policy_group": p, "fault_type": f,
                **pa.compare(st, f"{p}|naive|{MAX_LEVEL[f]}", f"{p}|oracle|none", f"starved_{TAU}", boot)}
               for p in ("fcfs", "r7", "rl") for f in FAULT_TYPES]
    pa.family(primary)
    for r in primary:
        r["increase"] = r["ratio"] - 1
        r["significant_increase"] = bool(r["holm_p"] < 0.05 and r["mean_diff"] > 0)
        r["harm"] = bool(r["significant_increase"] and r["increase"] >= HARM_MIN)
    write_csv(OUT / "comparisons.csv", primary)

    sec = []
    for p in ("fcfs", "r7", "rl"):
        for f, lv in MAX_LEVEL.items():
            for m in (f"starved_{TAU}", "total_delay_s"):
                sec.append({"family": "mitigation", "question": "estimator vs naive", "fault_type": f,
                            **pa.compare(st, f"{p}|estimator|{lv}", f"{p}|naive|{lv}", m, boot)})
    for f, lv in MAX_LEVEL.items():
        for m in (f"starved_{TAU}", "total_delay_s"):
            sec.append({"family": "mitigation", "question": "age-aware RL vs estimator + RL v2", "fault_type": f,
                        **pa.compare(st, f"age|estimator|{lv}", f"rl|estimator|{lv}", m, boot)})
    for m in (f"starved_{TAU}", "total_delay_s"):
        sec.append({"family": "mitigation", "question": "age-aware RL (no faults) vs RL v2 (oracle)",
                    "fault_type": "none", **pa.compare(st, "age|estimator|none", "rl|oracle|none", m, boot)})
    pa.family(sec)
    write_csv(OUT / "mitigation.csv", sec)

    harm_types = {f: sum(r["harm"] for r in primary if r["fault_type"] == f) for f in FAULT_TYPES}
    any_sig = any(r["significant_increase"] for r in primary)
    verdict = ("supported" if any(v >= 2 for v in harm_types.values())
               else "partly supported" if any_sig else "not supported")
    dec = {"label": pa.LABEL, "verdict_rq3": verdict, "rule": "docs/p6_protocol.md §6",
           "policies_with_harm_per_fault_type": harm_types,
           "significant_increases": [{k: r[k] for k in ("policy_group", "fault_type", "increase", "holm_p")}
                                     for r in primary if r["significant_increase"]],
           "significant_decreases": [{k: r[k] for k in ("policy_group", "fault_type", "increase", "holm_p")}
                                     for r in primary if r["holm_p"] < 0.05 and r["mean_diff"] < 0],
           "checks": {k: v for k, v in ck.items() if k != "rates"},
           "bootstrap": {"B": bias.B, "seed": bias.BOOT_SEED}}
    write_json(OUT / "g2_decision.json", dec)
    write_json(OUT / "checks.json", ck)
    write_json(OUT / "analysis_metadata.json", run_metadata(
        config={"tau_s": TAU, "harm_min": HARM_MIN, "rate_tol": RATE_TOL},
        data_files=[OUT / "test_runs.csv", RUNS6 / "test_tables.csv.gz"]))
    plot(OUT / "e5_dose_response.png", st, boot)
    print(json.dumps({k: dec[k] for k in ("verdict_rq3", "policies_with_harm_per_fault_type", "checks")}, indent=1))
    for r in primary:
        print(f"{r['policy_group']:5s} {r['fault_type']:10s} starvation {r['reference_mean']:.3f} -> {r['policy_mean']:.3f} "
              f"({r['increase']:+.1%}, Holm p={r['holm_p']:.3g})")
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1]
    arg = [int(x) for x in sys.argv[2:]]
    sys.exit({"test": test, "analysis": analysis}[cmd](*arg))
