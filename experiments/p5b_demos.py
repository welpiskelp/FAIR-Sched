"""P5b: FCFS demonstrations for the warm start (train split only).

For each feature set (``fairness`` for the fairness-aware v2 RL, ``base``
for the delay-only v2 PPO), runs FCFS (``entry_time``) through the env with
the P5b liveness mask on all 40 **train** scenarios and stores
``results/p5/rl/demos_<features>.npz`` (untracked). Validation and test
scenarios are not loaded.

Run:  python -m experiments.p5b_demos [features ...]
"""

from __future__ import annotations

import sys
import time
from multiprocessing import Pool

import numpy as np

from experiments.p3_train_ppo import load_split
from src.data.loader import REPO_ROOT
from src.data.network import build_network
from src.fairness.rl_config import V2_LIVENESS_S
from src.fairness.warmstart import collect_demos

OUT = REPO_ROOT / "results" / "p5" / "rl"


def build(features: str) -> str:
    t0 = time.perf_counter()
    demo = collect_demos(build_network("Konkan"), load_split("train"), features, liveness_s=V2_LIVENESS_S)
    np.savez_compressed(OUT / f"demos_{features}.npz", **demo)
    return (f"{features}: {len(demo['acts'])} samples from {int(demo['n_episodes'])} train scenarios, "
            f"{time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    feats = sys.argv[1:] or ["fairness", "base"]
    with Pool(len(feats)) as pool:
        for line in pool.map(build, feats):
            print(line)
