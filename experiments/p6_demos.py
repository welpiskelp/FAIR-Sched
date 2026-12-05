"""P6: demonstrations for the age-aware RL warm start (docs/p6_protocol.md §4).

Runs the privileged FCFS teacher (``src/faults/teacher.py``) through the
faulty-observation env on every (train scenario, E5 level) pair (40 x 8
episodes, estimator view, liveness 600 s) and writes
``results/p6/rl/demos_age.npz``. Train split only; validation and test
scenarios are not loaded.

Run:  python -m experiments.p6_demos [workers]
"""

from __future__ import annotations

import sys
import time

import numpy as np

from experiments.p3_train_ppo import load_split
from src.data.loader import REPO_ROOT
from src.faults import E5_LEVELS
from src.faults.teacher import DEMO_EVERY, collect_fault_demos
from src.fairness.rl_config import V2_LIVENESS_S
from src.utils.runlog import write_json

OUT = REPO_ROOT / "results" / "p6" / "rl"


def main(workers: int = 3) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    train = load_split("train")
    d = collect_fault_demos(train, tuple(E5_LEVELS), "age", DEMO_EVERY, V2_LIVENESS_S, workers=workers)
    np.savez(OUT / "demos_age.npz", **d)
    n_ep = int(d["n_episodes"])
    done = sum(bool(d[f"s{k}_completed"]) for k in range(n_ep))
    info = {"label": "simulation, synthetic", "episodes": n_ep, "completed": done, "samples": int(len(d["acts"])),
            "every": DEMO_EVERY, "levels": list(E5_LEVELS), "train_scenarios": [s["id"] for s in train],
            "end_epoch_share": float(np.mean(d["acts"] == d["masks"].shape[1] - 1)),
            "wall_s": round(time.perf_counter() - t0)}
    write_json(OUT / "demos_age.json", info)
    print(info)
    return 0


if __name__ == "__main__":
    sys.exit(main(*(int(x) for x in sys.argv[1:])))
