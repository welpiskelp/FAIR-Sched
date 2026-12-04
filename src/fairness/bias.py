"""Pre-registered bias analysis (P4: R6, E2). See ``docs/preregistration.md``.

Every constant below is fixed by the pre-registration. Changing one needs a
dated Deviations entry in ``project_plan.md``.

Unit of inference: the **scenario**. Each statistic is first computed within a
scenario (over its 81 trains), then averaged over scenarios. For a policy
with several training seeds, the seed values are averaged within a scenario
first. Confidence intervals are percentile intervals of a bootstrap that
resamples scenarios with replacement. Trains are never resampled.

This module only computes; it does not import the simulator.
"""

from __future__ import annotations

import gzip
import json
import math

import numpy as np

from .metrics import train_metrics

# ---------------------------------------------------------------- frozen constants
TAU_S = 1200                     # starvation threshold tau (D9): 20 min
TAU_SENSITIVITY_S = (600, 1800)  # 10 and 30 min (the E3 grid)
DELTA_S = 30.0                   # practical-significance size on d_i, s/section (D9)
PENALTY_S = 7200                 # D8 primary: 2 h per unfinished train
PENALTY_SENSITIVITY_S = (0, 14400)
LENGTH_SCALE = 49.0              # IQR of n_sections in the base timetable (9 to 58)
B = 20_000                       # bootstrap resamples
ALPHA = 0.05
BOOT_SEED = 20261204
TAIL_SHARE_MIN = 0.25            # tail criterion: point estimate of A
TAIL_SHARE_LOWER = 0.10          # tail criterion: adjusted lower bound of A
MIN_COMPLETION = 0.95            # eligibility of a baseline for a G0 pass
EFFECTS = ("direction", "length", "entry")


# ---------------------------------------------------------------- trace -> trains
def load_trace(path) -> tuple[list[dict], list[dict], int, str]:
    events, trains, t_end, status = [], [], None, None
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            k = r.get("rec")
            if k == "event":
                events.append(r)
            elif k == "train":
                trains.append(r)
            elif k == "end":
                t_end, status = int(r["t_end"]), r["status"]
    return events, trains, t_end, status


def train_table(net: dict, restrictions: list[dict], events, trains, t_end: int,
                clock_hour: dict[int, int]) -> list[dict]:
    """One row per train with everything the analysis needs, computed with the
    frozen definitions (v1.1) and **no penalty** (it is added per analysis).

    ``W_sd_<tau>``: waiting inside spells longer than tau that contain at least
    one denial (policy-attributable starvation). ``starved_<tau>``: max spell > tau.
    """
    spells: dict = {}
    tm = train_metrics(net, events, trains, t_end, TAU_S, restrictions, penalty_s=0,
                       spells_out=spells)
    rows = []
    for m in tm:
        sp = spells[m.train]
        row = {"train": m.train, "direction": m.direction, "n_sections": m.n_sections,
               "entry_s": m.entry_s, "clock_hour": clock_hour[m.train], "status": m.status,
               "censored": m.censored, "delay0_s": m.delay_s, "W_s": m.W_s,
               "W_policy_s": m.W_policy_s, "W_physical_s": m.W_physical_s,
               "W_reservation_s": m.W_reservation_s, "W_disruption_s": m.W_disruption_s,
               "max_spell_s": m.max_spell_s, "denials": m.denials,
               "max_spell_denials": m.max_spell_denials}
        for tau in (TAU_S, *TAU_SENSITIVITY_S):
            row[f"W_sd_{tau}"] = sum(w for w, d in sp if w > tau and d >= 1)
            row[f"starved_{tau}"] = m.max_spell_s > tau
        rows.append(row)
    return rows


# ---------------------------------------------------------------- within-scenario
def delays(rows: list[dict], penalty_s: int) -> tuple[np.ndarray, np.ndarray]:
    """(D_i, d_i) with the D8 penalty added to censored trains."""
    D = np.array([r["delay0_s"] + (penalty_s if r["censored"] else 0) for r in rows], float)
    n = np.array([r["n_sections"] for r in rows], float)
    return D, D / n


def scenario_effects(rows: list[dict], penalty_s: int, extra: np.ndarray | None = None) -> dict:
    """Within-scenario OLS: d_i ~ 1 + up_i + n_i/LENGTH_SCALE + r_i/IQR(r).

    * ``direction``: up minus down, s/section.
    * ``length``: change in d_i from a 9- to a 58-section trip (one IQR), s/section.
    * ``entry``: change in d_i over one within-scenario IQR of release time, s/section.
    ``extra`` adds one more regressor (used for the FCFS train-ID check).
    """
    _, d = delays(rows, penalty_s)
    up = np.array([1.0 if r["direction"] == "up" else 0.0 for r in rows])
    n = np.array([r["n_sections"] for r in rows], float) / LENGTH_SCALE
    rel = np.array([r["entry_s"] for r in rows], float)
    q75, q25 = np.percentile(rel, [75, 25])
    iqr = q75 - q25 if q75 > q25 else 1.0
    cols = [np.ones_like(d), up, n, (rel - rel.min()) / iqr]
    if extra is not None:
        cols.append(np.asarray(extra, float))
    X = np.column_stack(cols)
    beta, *_ = np.linalg.lstsq(X, d, rcond=None)
    out = {"direction": beta[1], "length": beta[2], "entry": beta[3]}
    if extra is not None:
        out["extra"] = beta[4]
    return out


def tail_stats(rows: list[dict], penalty_s: int, tau_s: int) -> dict:
    """Tail criterion inputs for one scenario.

    * ``A``: share of the worst decile's delay that was spent in
      policy-attributable starvation spells (spells longer than tau with at
      least one denial). The worst decile is the ceil(n/10) trains with the
      largest d_i.
    * ``G``: worst-decile mean d_i minus median d_i, s/section.
    """
    D, d = delays(rows, penalty_s)
    k = max(1, math.ceil(len(rows) / 10))
    idx = np.argsort(-d, kind="stable")[:k]
    wsd = np.array([rows[i][f"W_sd_{tau_s}"] for i in idx], float)
    den = D[idx].sum()
    A = float(wsd.sum() / den) if den > 0 else 0.0
    G = float(d[idx].mean() - np.median(d))
    return {"A": A, "G": G}


def run_summary(rows: list[dict], penalty_s: int, tau_s: int) -> dict:
    """Secondary run-level metrics (requirements §6), with the penalty applied."""
    from .metrics import gini, percentile
    D, d = delays(rows, penalty_s)
    k = max(1, math.ceil(len(rows) / 10))
    up = [x for r, x in zip(rows, d) if r["direction"] == "up"]
    dn = [x for r, x in zip(rows, d) if r["direction"] == "down"]
    W = [r["W_s"] for r in rows]
    return {"total_delay_s": float(D.sum()), "mean_d": float(d.mean()),
            "p95_d": percentile(list(d), 95), "max_d": float(d.max()), "gini_d": gini(list(d)),
            "direction_gap_d": float(np.mean(up) - np.mean(dn)),
            "worst_decile_mean_d": float(np.sort(d)[::-1][:k].mean()),
            "max_W_s": max(W), "frac_W_gt_tau": float(np.mean([w > tau_s for w in W])),
            "frac_starved": float(np.mean([r[f"starved_{tau_s}"] for r in rows])),
            "max_consecutive_denials": max(r["max_spell_denials"] for r in rows),
            "completion_rate": float(np.mean([not r["censored"] for r in rows]))}


# ---------------------------------------------------------------- inference
def bootstrap(values: np.ndarray, levels: tuple[float, ...], b: int = B,
              seed: int = BOOT_SEED) -> tuple[float, dict]:
    """Mean over scenarios and percentile CIs from a scenario bootstrap.

    The same resampling indices are used for every statistic of an analysis
    (same seed, same number of scenarios), so CIs are paired across statistics."""
    v = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(b, len(v)))
    means = v[idx].mean(axis=1)
    cis = {}
    for lev in levels:
        a = (1 - lev) / 2
        cis[lev] = (float(np.quantile(means, a)), float(np.quantile(means, 1 - a)))
    return float(v.mean()), cis


def family_level(m: int, alpha: float = ALPHA) -> float:
    """Bonferroni simultaneous confidence level for a family of m intervals."""
    return 1 - alpha / m


def effect_passes(est: float, ci_adj: tuple[float, float], delta: float = DELTA_S) -> bool:
    """G0 effect rule: the adjusted CI excludes zero and |estimate| >= delta."""
    excludes_zero = ci_adj[0] > 0 or ci_adj[1] < 0
    return bool(excludes_zero and abs(est) >= delta)


def tail_passes(A: float, A_ci_adj: tuple[float, float], G: float, delta: float = DELTA_S) -> bool:
    """G0 tail rule: A >= 0.25, adjusted lower bound of A >= 0.10, and G >= delta."""
    return bool(A >= TAIL_SHARE_MIN and A_ci_adj[0] >= TAIL_SHARE_LOWER and G >= delta)
