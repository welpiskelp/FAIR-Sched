"""P2: free-flow time ``F_i`` per train, closed form vs a single-train simulation.

``F_i`` (closed form, ``src/fairness/metrics.free_flow_s``) is the sum of the
minimum halts and the rule-D2 run times. For every train, the simulator is
run with that train alone on the line, and its travel time (exit minus
release) must equal ``F_i``. Both the primary rule (a) and the sensitivity
rule (b) are tabulated.

Run:  python -m experiments.p2_free_flow
"""

from __future__ import annotations

import sys

from src.data.itinerary import PRIMARY_RUN_TIME_RULE, SENSITIVITY_RUN_TIME_RULE, build_itineraries
from src.data.loader import DATA_ROOT, REPO_ROOT, load_corridor
from src.data.network import network_from_itineraries
from src.fairness.metrics import direction, free_flow_s
from src.sim import SimConfig, SimInstance, Simulator
from src.sim.policies import GreedyDispatcher
from src.utils.runlog import run_metadata, write_csv, write_json

OUT = REPO_ROOT / "results" / "p2"


def single_train_travel(net: dict, tr: dict) -> int:
    one = dict(net, trains=[tr])
    res = Simulator(SimInstance.from_network(one), SimConfig()).run(GreedyDispatcher())
    rec = res.trains[0]
    if rec["status"] != "finished":
        raise RuntimeError(f"train {tr['id']} did not finish alone: {res.status}")
    return rec["exited_s"] - tr["entry_s"]


def main() -> int:
    corridor = load_corridor("Konkan")
    itins = build_itineraries(corridor)
    nets = {r: network_from_itineraries(corridor, itins, r)
            for r in (PRIMARY_RUN_TIME_RULE, SENSITIVITY_RUN_TIME_RULE)}
    rows, mismatches = [], 0
    for tr_a, tr_b, it in zip(nets["min"]["trains"], nets["min_tt"]["trains"], itins.trains):
        fa, fb = free_flow_s(tr_a), free_flow_s(tr_b)
        sa, sb = single_train_travel(nets["min"], tr_a), single_train_travel(nets["min_tt"], tr_b)
        mismatches += (fa != sa) + (fb != sb)
        rows.append({"train": tr_a["id"], "direction": direction(nets["min"], tr_a),
                     "n_sections": len(tr_a["stations"]) - 1, "entry_hour": it.entry_hour,
                     "F_s": fa, "F_sim_s": sa, "F_min_tt_s": fb, "F_min_tt_sim_s": sb,
                     "match": fa == sa and fb == sb})
    write_csv(OUT / "free_flow.csv", rows)
    summary = {"label": "simulation, synthetic", "n_trains": len(rows),
               "mismatches": mismatches, "excluded_D1": nets["min"]["excluded"],
               "rules": ["min (primary, D2 a)", "min_tt (sensitivity, D2 b)"]}
    write_json(OUT / "free_flow_summary.json", summary)
    write_json(OUT / "run_metadata_free_flow.json", run_metadata(
        config={"rules": list(nets)},
        data_files=[p for p in (DATA_ROOT / "Konkan").rglob("*") if p.is_file()]))
    print(summary)
    return 0 if mismatches == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
