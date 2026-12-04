"""P3: train the Khadilkar Q-table for the study (R4).

* Training: the **train split only**, on the study configuration, 300
  episodes cycling through the 40 train scenarios in order, for seeds 0, 1, 2.
* Model selection: the test-time (alpha, tau) is chosen per seed on the
  **validation split** between the notebook's two settings, (0.9, 0.9) and
  (1.0, 0.6), lexicographically: most validation runs completed first, then
  the lowest mean notebook J (the RL's own objective) over the completed
  runs. (J is infinite for an unfinished run, so a plain mean-J rule cannot
  rank settings once any run stalls.) Validation is used for nothing else;
  test scenarios are never loaded.

``--select-only`` reloads the saved Q-tables and redoes only the selection.

Outputs in ``results/p3/khadilkar/``: ``qtable_seed<k>.json``,
``training_curves.csv``, ``selection.csv``, ``selected.json``.

Run:  python -m experiments.p3_train_khadilkar [--select-only]
"""

from __future__ import annotations

import json
import math
import statistics as stats
import sys

from src.baselines.common import notebook_J
from src.baselines.khadilkar import KhadilkarPolicy, train_qtable
from src.data.loader import DATA_ROOT, REPO_ROOT
from src.data.network import build_network
from src.data.scenarios import apply_scenario
from src.sim import STUDY_SIM_CONFIG, SimInstance, Simulator
from src.utils.runlog import run_metadata, write_csv, write_json

OUT = REPO_ROOT / "results" / "p3" / "khadilkar"
SCEN = REPO_ROOT / "results" / "p2" / "scenarios"
SEEDS = (0, 1, 2)
EPISODES = 300
SETTINGS = ((0.9, 0.9), (1.0, 0.6))


def load(net, split):
    out = []
    for p in sorted(SCEN.glob(f"{split}-*.json")):
        s = json.loads(p.read_text(encoding="utf-8"))
        snet, restr = apply_scenario(net, s)
        out.append((s, snet, SimInstance.from_network(snet, restr)))
    return out


def select(qt, seed, val, sel_rows, val_rows):
    best = None
    for a, tau in SETTINGS:
        Js, done = [], 0
        for s, snet, inst in val:
            res = Simulator(inst, STUDY_SIM_CONFIG, seed=s["seed"]).run(
                KhadilkarPolicy(qt, alpha=a, tau=tau, seed=seed))
            J = notebook_J(snet, res.events, res.status)
            done += res.status == "completed"
            val_rows.append({"seed": seed, "alpha": a, "tau": tau, "scenario": s["id"],
                             "status": res.status, "n_unfinished": len(res.unfinished)})
            Js.append(J)
        finite = [x for x in Js if math.isfinite(x)]
        mean_J = stats.mean(finite) if finite else float("inf")
        sel_rows.append({"seed": seed, "alpha": a, "tau": tau, "val_completed": done,
                         "val_n": len(val), "val_mean_J_completed_min": mean_J})
        key = (-done, mean_J)
        if best is None or key < best[0]:
            best = (key, a, tau, done, mean_J)
    print(seed, best[1:], flush=True)
    return {"alpha": best[1], "tau": best[2], "val_completed": best[3],
            "val_mean_J_completed_min": best[4]}


def main(select_only: bool = False) -> int:
    from src.baselines.khadilkar import QTable
    net = build_network("Konkan")
    val = load(net, "val")
    train = [] if select_only else load(net, "train")
    curves, sel_rows, val_rows, selected = [], [], [], {}
    for seed in SEEDS:
        if select_only:
            qt = QTable.from_json(json.loads((OUT / f"qtable_seed{seed}.json").read_text(encoding="utf-8")))
        else:
            qt, hist = train_qtable([(snet, inst) for _, snet, inst in train], EPISODES,
                                    STUDY_SIM_CONFIG, seed=seed)
            curves += [{"seed": seed, **h} for h in hist]
            write_json(OUT / f"qtable_seed{seed}.json", qt.to_json())
        selected[seed] = select(qt, seed, val, sel_rows, val_rows)
    if not select_only:
        write_csv(OUT / "training_curves.csv", curves)
        write_json(OUT / "run_metadata.json", run_metadata(
            config={"episodes": EPISODES, "seeds": SEEDS, "settings": SETTINGS,
                    "sim": STUDY_SIM_CONFIG.__dict__, "train": [s["id"] for s, _, _ in train],
                    "val": [s["id"] for s, _, _ in val]},
            data_files=[p for p in (DATA_ROOT / "Konkan").rglob("*") if p.is_file()]))
    write_csv(OUT / "selection.csv", sel_rows)
    write_csv(OUT / "selection_val_runs.csv", val_rows)
    write_json(OUT / "selected.json", selected)
    return 0


if __name__ == "__main__":
    sys.exit(main("--select-only" in sys.argv[1:]))
