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
            ax[0].plot(xs, ys, label=f"seed {seed}")
        ev = list(csv.DictReader(open(OUT / "ppo" / f"seed{seed}" / "eval.csv", encoding="utf-8")))
        ax[1].plot([int(r["timesteps"]) for r in ev], [float(r["mean_total_delay_s"]) / 3600 for r in ev],
                   marker="o", label=f"seed {seed}")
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
                       lw=0.8, label=f"seed {seed}")
        ax[2].set(title="Khadilkar training J per episode (train split)", xlabel="episode",
                  ylabel="J (min)")
    for a in ax:
        a.legend()
    fig.suptitle("Simulation, synthetic: training curves (P3)")
    fig.tight_layout()
    fig.savefig(OUT / "training_curves.png", dpi=120)
    print("wrote", OUT / "training_curves.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
