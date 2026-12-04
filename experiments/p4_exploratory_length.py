"""P4, EXPLORATORY (not pre-registered): delay by trip-length band.

Written after the pre-registered analysis, to interpret its length effect.
It is not part of the G0 rule. Reads the per-train cache built by
``experiments.p4_bias_analysis`` (test split, study configuration, no penalty:
every non-PPO train finishes).

Output: ``results/p4/exploratory_length_bands.csv``.

Run:  python -m experiments.p4_exploratory_length
"""

from __future__ import annotations

import csv
import gzip

import numpy as np

from src.data.loader import REPO_ROOT
from src.utils.runlog import write_csv

CACHE = REPO_ROOT / "results" / "runs" / "p4" / "train_tables.csv.gz"
OUT = REPO_ROOT / "results" / "p4" / "exploratory_length_bands.csv"
BANDS = ((1, 9), (10, 27), (28, 57), (58, 58))


def main() -> int:
    with gzip.open(CACHE, "rt", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["config"] == "study" and r["split"] == "test"]
    out = []
    for pol in sorted({r["policy"] for r in rows}):
        for a, b in BANDS:
            x = [r for r in rows if r["policy"] == pol and a <= int(r["n_sections"]) <= b]
            D = np.array([int(r["delay0_s"]) for r in x], float)
            n = np.array([int(r["n_sections"]) for r in x], float)
            out.append({"label": "simulation, synthetic; exploratory", "policy": pol,
                        "sections": f"{a}-{b}", "train_runs": len(x),
                        "mean_D_min": round(D.mean() / 60, 2), "median_D_min": round(float(np.median(D)) / 60, 2),
                        "mean_d_s_per_section": round(float((D / n).mean()), 2),
                        "share_zero_delay": round(float((D == 0).mean()), 3),
                        "mean_W_min": round(np.mean([int(r["W_s"]) for r in x]) / 60, 2)})
    write_csv(OUT, out)
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
