"""P3: Khadilkar port vs the notebook on the 10 provided perturbed Konkan
timetables (D3: replication use only, never R5 scenarios).

Notebook protocol (section 10): train 300 episodes on the base Konkan
timetable, then evaluate with the Q-table frozen on the 10 perturbed
timetables (simulator seeds 100+k) at test-time (alpha, tau) = (0.9, 0.9) and
(1.0, 0.6); compare with the greedy dispatcher and the untrained prior.
Notebook values: greedy 0/10 deadlocks, J 27.47; prior only 27.47; trained
(0.9, 0.9) 27.93; trained (1.0, 0.6) 27.59.

The port runs on the P1 rule (``SimConfig()``: reservation only), which is
the notebook's setting, and again on the study configuration. Training is
repeated for 3 seeds (the notebook used one).

Run:  python -m experiments.p3_khadilkar_replication
"""

from __future__ import annotations

import math
import statistics as stats
import sys

from src.baselines.common import notebook_J
from src.baselines.khadilkar import KhadilkarPolicy, QTable, train_qtable
from src.data.loader import DATA_ROOT, REPO_ROOT
from src.data.network import build_network
from src.sim import STUDY_SIM_CONFIG, SimConfig, SimInstance, Simulator
from src.sim.policies import GreedyDispatcher
from src.utils.runlog import run_metadata, write_csv, write_json

OUT = REPO_ROOT / "results" / "p3" / "khadilkar_replication"
NOTEBOOK = {"greedy": 27.47, "prior_only": 27.47, "rl_a0.9_t0.9": 27.93, "rl_a1.0_t0.6": 27.59}
SEEDS = (0, 1, 2)
EPISODES = 300


def evaluate(make_policy, cfg) -> tuple[int, float, list]:
    Js, dead, rows = [], 0, []
    for k in range(1, 11):
        net = build_network("Konkan", perturbed=k)
        res = Simulator(SimInstance.from_network(net), cfg, seed=100 + k).run(make_policy())
        J = notebook_J(net, res.events, res.status)
        dead += res.status != "completed"
        if math.isfinite(J):
            Js.append(J)
        rows.append({"timetable": k, "status": res.status, "J_min": J})
    return dead, (stats.mean(Js) if Js else float("nan")), rows


def main() -> int:
    base = build_network("Konkan")
    inst = SimInstance.from_network(base)
    rows, curves = [], []
    for cname, cfg in (("p1_rule", SimConfig()), ("study_config", STUDY_SIM_CONFIG)):
        d, J, _ = evaluate(lambda: GreedyDispatcher("critical_first"), cfg)
        rows.append({"config": cname, "method": "greedy", "seed": "", "deadlocks": d, "mean_J_min": J,
                     "notebook_J_min": NOTEBOOK["greedy"]})
        d, J, _ = evaluate(lambda: KhadilkarPolicy(QTable()), cfg)
        rows.append({"config": cname, "method": "prior_only", "seed": "", "deadlocks": d, "mean_J_min": J,
                     "notebook_J_min": NOTEBOOK["prior_only"]})
        for seed in SEEDS:
            qt, hist = train_qtable([(base, inst)], EPISODES, cfg, seed=seed)
            curves += [{"config": cname, "seed": seed, **h} for h in hist]
            for a, tau in ((0.9, 0.9), (1.0, 0.6)):
                d, J, _ = evaluate(lambda: KhadilkarPolicy(qt, alpha=a, tau=tau, seed=seed), cfg)
                key = f"rl_a{a}_t{tau}"
                rows.append({"config": cname, "method": key, "seed": seed, "deadlocks": d,
                             "mean_J_min": J, "notebook_J_min": NOTEBOOK[key]})
            print(cname, seed, [(r["method"], r["deadlocks"], round(r["mean_J_min"], 2))
                                for r in rows[-2:]], flush=True)
    write_csv(OUT / "replication.csv", rows)
    write_csv(OUT / "training_curves.csv", curves)
    write_json(OUT / "run_metadata.json", run_metadata(
        config={"episodes": EPISODES, "seeds": SEEDS, "eval_seeds": "100+k"},
        data_files=[p for p in (DATA_ROOT / "Konkan").rglob("*") if p.is_file()]))
    for r in rows:
        print(f"{r['config']:13s} {r['method']:13s} seed={r['seed']!s:2s} deadlocks {r['deadlocks']}/10 "
              f"J {r['mean_J_min']:.2f} (notebook {r['notebook_J_min']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
