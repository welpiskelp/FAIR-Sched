"""P2: CP-SAT reference schedule on small cases, checked by the P1 checker."""

import json

from src.checker import check_trace
from src.data.loader import REPO_ROOT
from src.data.network import toy_network
from src.reference.cpsat import solve_reference


def tr(tid, stations, entry=0, runs=None):
    return {"id": tid, "priority": 1, "stations": stations, "entry_s": entry,
            "halt_s": [0] * len(stations), "run_s": runs or [600] * (len(stations) - 1)}


def test_opposing_trains_are_sequenced_and_pass_the_checker():
    # A - B - C single track, capacity-1 stations at the ends. Two opposing trains
    # want both sections at time 0; the optimum delays one of them.
    net = toy_network([("A", 1), ("B", 2), ("C", 1)], [1, 1],
                      [tr(1, ["A", "B", "C"]), tr(2, ["C", "B", "A"])])
    tt = {1: [0, 10, 20], 2: [0, 10, 20]}      # desired arrivals in minutes
    ref = solve_reference(net, tt, workers=1, det_time=10.0)
    assert ref.status == "OPTIMAL"
    rep = check_trace(net, ref.events(net), ref.trains(net), headway_s=60)
    assert rep.ok, rep.counts
    # Both meet each other at B (capacity 2): 1 runs A|B 0..10 while 2 runs C|B 0..10,
    # both arrive at B at 10; then one enters the next section at 10 and the other waits.
    assert ref.objective_min > 0


def test_station_capacity_with_headway():
    # Three trains released at minute 0 at a capacity-1 origin, one 5-min section.
    # Section entries are spaced by run time plus the 1-minute headway (0, 6, 12).
    # The origin is free again 1 min after a train leaves it, so the next train
    # enters A then and waits there (A entries 0, 1, 7).
    net = toy_network([("A", 1), ("B", 3)], [1],
                      [tr(i, ["A", "B"], runs=[300]) for i in (1, 2, 3)])
    ref = solve_reference(net, {i: [0, 5] for i in (1, 2, 3)}, workers=1, det_time=10.0)
    assert ref.status == "OPTIMAL"
    assert check_trace(net, ref.events(net), ref.trains(net), headway_s=60).ok
    assert sorted(ts[1] for ts in ref.enter_min.values()) == [0, 6, 12]
    assert sorted(ts[0] for ts in ref.enter_min.values()) == [0, 1, 7]


def test_stored_konkan_reference_passed_the_checker():
    log = REPO_ROOT / "results" / "p2" / "reference" / "solver_log.json"
    if not log.exists():
        import pytest
        pytest.skip("run python -m experiments.p2_reference_schedule first")
    d = json.loads(log.read_text(encoding="utf-8"))
    assert d["status"] in ("OPTIMAL", "FEASIBLE")
    assert d["checker_ok"] is True and d["checker_violations"] == {}
    assert d["gap"] is not None
