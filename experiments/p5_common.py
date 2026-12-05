"""P5 shared helpers: run one policy on one scenario, and per-run summaries.

Policy specs (strings, so jobs can go through a process pool):

* ``heur:<w_wait>:<w_den>:<w_move>:<tau_s>``: R7 heuristic (``src/fairness/heuristic.py``);
* ``rl:<config>:<seed>``: R8 model ``results/p5/rl/<config>/seed<k>/best_model.zip``,
  deterministic; with the config's liveness mask (P5b ``v2_`` configs);
* ``rl:<config>:<seed>:live`` / ``ppo3:<seed>:live``: a P5 R8 model / the P3
  delay-only PPO model run with the P5b liveness mask added (no retraining).

Every run uses the scenario's own seed (paired design), goes through the
independent checker, and yields per-train rows in the P4 cache format
(``src/fairness/bias.train_table``: frozen metrics, no penalty, starvation
flags and denied-starvation waiting at tau = 10, 20, 30 min). Baseline rows
(FCFS, MDF, Khadilkar, delay-only PPO) are read from the P4 cache, not rerun.
"""

from __future__ import annotations

import csv
import gzip
import json
import time

import numpy as np

from src.baselines.common import Timed
from src.checker import check_trace
from src.data.loader import REPO_ROOT
from src.data.network import build_network
from src.data.scenarios import apply_scenario
from src.fairness import bias
from src.fairness.heuristic import FairnessHeuristic
from src.sim import STUDY_SIM_CONFIG, SimInstance, Simulator

SCEN = REPO_ROOT / "results" / "p2" / "scenarios"
RUNS = REPO_ROOT / "results" / "runs" / "p5"
P4_CACHE = REPO_ROOT / "results" / "runs" / "p4" / "train_tables.csv.gz"
TAUS = (600, 1200, 1800)
PENALTY_S = bias.PENALTY_S
BASELINES = {"fcfs_entry_time": ["fcfs_entry_time"], "fcfs_train_id": ["fcfs_train_id"],
             "fcfs_random": ["fcfs_random"], "mdf": ["mdf"],
             "khadilkar_rl": ["khadilkar_rl_s0", "khadilkar_rl_s1", "khadilkar_rl_s2"],
             "ppo": ["ppo_s0", "ppo_s1", "ppo_s2"]}

_CACHE: dict = {}


def heur_spec(ww, wd, wm, tau_s) -> str:
    return f"heur:{ww:g}:{wd:g}:{wm:g}:{int(tau_s)}"


def make_policy(spec: str, net: dict, scen: dict):
    kind, *a = spec.split(":")
    if kind == "heur":
        return FairnessHeuristic(float(a[0]), float(a[1]), float(a[2]), int(a[3]), name=spec)
    if kind in ("rl", "ppo3"):
        import torch
        from sb3_contrib import MaskablePPO

        from src.envs import EnvDispatcher, RailDispatchEnv
        from src.fairness.rl_config import V2_LIVENESS_S, rl_config
        torch.set_num_threads(1)
        if kind == "rl":
            name, seed, opt = a[0], int(a[1]), a[2:]
            path = REPO_ROOT / "results" / "p5" / "rl" / name / f"seed{seed}" / "best_model.zip"
            cfg = rl_config(name)
            features, live = cfg["features"], cfg["liveness_s"]
        else:
            name, seed, opt = "ppo3", int(a[0]), a[1:]
            path = REPO_ROOT / "results" / "p3" / "ppo" / f"seed{seed}" / "best_model.zip"
            features, live = "base", None
        if opt == ["live"]:
            live = V2_LIVENESS_S
        elif opt:
            raise ValueError(spec)
        key = (str(path),)
        if key not in _CACHE:
            _CACHE[key] = MaskablePPO.load(path, device="cpu")
        env = RailDispatchEnv(net, [scen], features=features, liveness_s=live)
        return EnvDispatcher(_CACHE[key], env, spec)
    raise ValueError(spec)


def _clock_hours() -> dict[int, int]:
    if "clock" not in _CACHE:
        rows = csv.DictReader(open(REPO_ROOT / "results" / "p2" / "free_flow.csv", encoding="utf-8"))
        _CACHE["clock"] = {int(r["train"]): int(r["entry_hour"]) for r in rows}
    return _CACHE["clock"]


def run_job(job: tuple[str, str, bool]) -> tuple[dict, list[dict]]:
    """(spec, scenario id, store trace) -> (run record, per-train rows)."""
    spec, scen_id, store = job
    if "net" not in _CACHE:
        _CACHE["net"] = build_network("Konkan")
    net = _CACHE["net"]
    scen = json.loads((SCEN / f"{scen_id}.json").read_text(encoding="utf-8"))
    snet, restr = apply_scenario(net, scen)
    cfg = STUDY_SIM_CONFIG
    pol = Timed(make_policy(spec, net, scen))
    t0 = time.perf_counter()
    res = Simulator(SimInstance.from_network(snet, restr), cfg, seed=scen["seed"]).run(pol)
    wall = time.perf_counter() - t0
    rep = check_trace(snet, res.events, res.trains, restr, headway_s=cfg.headway_s)
    trace = ""
    if store:
        path = RUNS / spec.replace(":", "_") / f"{scen_id}.jsonl.gz"
        path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, "wb", compresslevel=6) as fh:
            fh.write(res.trace_bytes(spec))
        trace = path.relative_to(REPO_ROOT).as_posix()
    rows = bias.train_table(snet, restr, res.events, res.trains, res.t_end, _clock_hours())
    rows = [{"config": "study", "policy": spec, "scenario": scen_id, "split": scen["split"],
             "run_status": res.status, **r} for r in rows]
    run = {"policy": spec, "scenario": scen_id, "split": scen["split"], "sim_seed": scen["seed"],
           "status": res.status, "n_unfinished": len(res.unfinished), "checker_ok": rep.ok,
           "checker_violations": json.dumps(rep.counts, sort_keys=True),
           "decide_calls": pol.calls, "ms_per_decide": round(1000 * pol.seconds / max(1, pol.calls), 4),
           "rejections": res.counters["rejections"], "wall_s": round(wall, 3), "trace": trace}
    return run, rows


# ------------------------------------------------------------------ tables
def typed(r: dict) -> dict:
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


def read_rows(path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [typed(r) for r in csv.DictReader(fh)]


def write_rows(path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def baseline_rows(split: str) -> list[dict]:
    """Study-configuration baseline rows of one split from the P4 cache."""
    with gzip.open(P4_CACHE, "rt", encoding="utf-8") as fh:
        return [typed(r) for r in csv.DictReader(fh) if r["config"] == "study" and r["split"] == split]


def by_run(rows: list[dict]) -> dict:
    out: dict = {}
    for r in rows:
        out.setdefault((r["policy"], r["scenario"]), []).append(r)
    return out


def run_stats(rows: list[dict], status: str) -> dict:
    """Per-run numbers used in P5 (D8 penalty 2 h on censored trains)."""
    D, d = bias.delays(rows, PENALTY_S)
    out = {"total_delay_s": float(D.sum()), "mean_d": float(d.mean()),
           "completion": float(np.mean([not r["censored"] for r in rows])),
           "deadlock": status == "deadlock", "completed_run": status == "completed"}
    s = bias.run_summary(rows, PENALTY_S, 1200)
    for k in ("p95_d", "max_d", "gini_d", "direction_gap_d", "worst_decile_mean_d", "max_W_s",
              "max_consecutive_denials"):
        out[k] = s[k]
    for t in TAUS:
        out[f"starved_{t}"] = float(np.mean([r[f"starved_{t}"] for r in rows]))
        out[f"W_gt_{t}"] = float(np.mean([r["W_s"] > t for r in rows]))
    return out


def group_scenario_stats(runs: dict, members: list[str], scenarios: list[str]) -> dict[str, np.ndarray]:
    """{stat: array over scenarios}, seeds (members) averaged within a scenario.
    ``deadlock`` and ``completed_run`` are summed over members, not averaged."""
    acc: dict = {}
    for s in scenarios:
        per = [run_stats(runs[(m, s)], runs[(m, s)][0]["run_status"]) for m in members]
        for k in per[0]:
            v = [float(x[k]) for x in per]
            acc.setdefault(k, []).append(sum(v) if k in ("deadlock", "completed_run") else float(np.mean(v)))
    return {k: np.array(v) for k, v in acc.items()}
