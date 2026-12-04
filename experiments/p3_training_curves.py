"""P3: plot training curves (PPO train returns and validation selection metric,
Khadilkar training J). Training-process figures only, no baseline comparison.

Run:  python -m experiments.p3_training_curves
"""

from __future__ import annotations

import csv
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.data.loader import REPO_ROOT  # noqa: E402

OUT = REPO_ROOT / "results" / "p3"
SEED_COLORS = {0: "#257de0", 1: "#f47230", 2: "#00b894"}   # categorical slots 1-3, fixed order
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.edgecolor": "#9c9c9c",
                     "axes.titlesize": 10, "axes.labelsize": 9, "legend.frameon": False})


def monitor_rows(seed: int) -> list[tuple[float, float]]:
    """(cumulative timesteps, episode return), merged over the 4 envs by wall time."""
    eps = []
    for p in sorted((OUT / "ppo" / f"seed{seed}").glob("monitor.*.monitor.csv")):
        lines = p.read_text(encoding="utf-8").splitlines()[1:]
        for r in csv.DictReader(lines):
            eps.append((float(r["t"]), float(r["r"]), int(r["l"])))
    eps.sort()
    out, steps = [], 0
    for _, r, length in eps:
        steps += length
        out.append((steps, r))
    return out


def main() -> int:
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for seed in (0, 1, 2):
        m = monitor_rows(seed)
        if m:
            k = 10
            xs = [x for x, _ in m][k - 1:]
            ys = [sum(r for _, r in m[i - k + 1:i + 1]) / k for i in range(k - 1, len(m))]
            ax[0].plot(xs, ys, lw=1.5, color=SEED_COLORS[seed], label=f"seed {seed}")
        ev = list(csv.DictReader(open(OUT / "ppo" / f"seed{seed}" / "eval.csv", encoding="utf-8")))
        ax[1].plot([int(r["timesteps"]) for r in ev], [float(r["mean_total_delay_s"]) / 3600 for r in ev],
                   marker="o", ms=5, lw=2, color=SEED_COLORS[seed], label=f"seed {seed}")
    ax[0].set(title="PPO training return (train split, 10-episode mean)", xlabel="timesteps",
              ylabel="return (−delay h)")
    ax[1].set(title="PPO validation: mean total delay incl. D8 penalty", xlabel="timesteps",
              ylabel="hours", yscale="log")
    kh = OUT / "khadilkar" / "training_curves.csv"
    if kh.exists():
        rows = list(csv.DictReader(open(kh, encoding="utf-8")))
        for seed in sorted({r["seed"] for r in rows}):
            rs = [r for r in rows if r["seed"] == seed]
            ax[2].plot([int(r["episode"]) for r in rs],
                       [float(r["J"]) if math.isfinite(float(r["J"])) else float("nan") for r in rs],
                       lw=1.2, color=SEED_COLORS[int(seed)], label=f"seed {seed}")
        ax[2].set(title="Khadilkar training J per episode (train split)", xlabel="episode",
                  ylabel="J (min)")
    for a in ax:
        a.legend()
    fig.suptitle("Simulation, synthetic: training curves (P3). Data: results/p3/ppo/seed*/eval.csv, monitor.*.csv; results/p3/khadilkar/training_curves.csv", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "training_curves.png", dpi=120)
    print("wrote", OUT / "training_curves.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
