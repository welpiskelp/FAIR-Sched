"""P5 E3: R7 heuristic sweep on the **validation split only** (docs/p5_protocol.md §2).

Grid: w_wait, w_den, w_move in {0, 1, 4} x tau in {10, 20, 30} min. The
all-zero setting is the base policy and does not depend on tau, so it is run
once. Each setting runs on the 20 validation scenarios. Test scenarios are
not loaded.

Outputs: ``results/p5/heuristic/val_runs.csv`` (one row per run, checker
included) and ``results/runs/p5/val_heuristic_tables.csv.gz`` (per-train
rows, P4 cache format; untracked).

Run:  python -m experiments.p5_heuristic_sweep [workers]
"""

from __future__ import annotations

import itertools
import sys
import time
from multiprocessing import Pool

from experiments.p5_common import RUNS, SCEN, heur_spec, run_job, write_rows
from src.data.loader import DATA_ROOT, REPO_ROOT
from src.utils.runlog import run_metadata, write_csv, write_json

OUT = REPO_ROOT / "results" / "p5" / "heuristic"
WEIGHTS = (0, 1, 4)
TAUS = (600, 1200, 1800)


def settings() -> list[str]:
    out = [heur_spec(0, 0, 0, 1200)]
    for tau in TAUS:
        for w in itertools.product(WEIGHTS, repeat=3):
            if any(w):
                out.append(heur_spec(*w, tau))
    return out


def main(workers: int = 2) -> int:
    val = sorted(p.stem for p in SCEN.glob("val-*.json"))
    jobs = [(spec, s, False) for spec in settings() for s in val]
    t0 = time.perf_counter()
    with Pool(workers) as pool:
        out = pool.map(run_job, jobs, chunksize=8)
    runs = [r for r, _ in out]
    write_csv(OUT / "val_runs.csv", runs)
    write_rows(RUNS / "val_heuristic_tables.csv.gz", [x for _, rs in out for x in rs])
    write_json(OUT / "sweep_metadata.json", run_metadata(
        config={"settings": settings(), "scenarios": val, "workers": workers,
                "wall_s": round(time.perf_counter() - t0)},
        data_files=[p for p in (DATA_ROOT / "Konkan").rglob("*") if p.is_file()]))
    bad = sum(not r["checker_ok"] for r in runs)
    print(f"{len(runs)} runs, checker failures {bad}, deadlocks "
          f"{sum(r['status'] == 'deadlock' for r in runs)}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 2))
