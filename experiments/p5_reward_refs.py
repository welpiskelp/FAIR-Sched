"""P5: normalization references for the R8 objective (train split only).

Runs the base policy (FCFS, ``entry_time`` tie-break) on every **train**
scenario and stores the mean over scenarios of ``mean_i d_i`` (D8 penalty
included) and of ``mean_i S_i`` for each tau in {10, 20, 30} min
(``src/fairness/rl.py``). Validation and test scenarios are not loaded.

Output: ``results/p5/reward_refs.json``.

Run:  python -m experiments.p5_reward_refs
"""

from __future__ import annotations

import json
import sys

from src.baselines.heuristics import FCFS
from src.data.loader import DATA_ROOT, REPO_ROOT
from src.data.network import build_network
from src.data.scenarios import apply_scenario
from src.fairness.rl import run_components
from src.fairness.rl_config import TAUS_S
from src.sim import STUDY_SIM_CONFIG, SimInstance, Simulator
from src.utils.runlog import run_metadata, write_json

SCEN = REPO_ROOT / "results" / "p2" / "scenarios"
OUT = REPO_ROOT / "results" / "p5" / "reward_refs.json"


def main() -> int:
    net = build_network("Konkan")
    scen = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(SCEN.glob("train-*.json"))]
    md, ms = [], {t: [] for t in TAUS_S}
    for s in scen:
        snet, restr = apply_scenario(net, s)
        res = Simulator(SimInstance.from_network(snet, restr), STUDY_SIM_CONFIG,
                        seed=s["seed"]).run(FCFS("entry_time"))
        for t in TAUS_S:
            d, sq = run_components(snet, res.events, res.trains, res.t_end, restr, t)
            ms[t].append(sq)
        md.append(d)
    out = {"label": "simulation, synthetic", "base_policy": "fcfs_entry_time", "split": "train",
           "n_scenarios": len(scen), "d_ref": sum(md) / len(md),
           "s_ref": {str(t): sum(v) / len(v) for t, v in ms.items()},
           "meta": run_metadata(config={"what": "R8 normalization references"},
                                data_files=[p for p in (DATA_ROOT / "Konkan").rglob("*") if p.is_file()])}
    write_json(OUT, out)
    print({k: out[k] for k in ("d_ref", "s_ref")})
    return 0


if __name__ == "__main__":
    sys.exit(main())
