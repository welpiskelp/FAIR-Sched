"""P2: D4 as revised in P2, slot reservation plus the gridlock check.

The P1 rule (slot reservation alone) is kept as ``SimConfig()`` for P1
reproducibility; study runs use ``STUDY_SIM_CONFIG``.
"""

import pytest

from src.checker import check_trace
from src.data.network import build_network, toy_network
from src.fairness.metrics import train_metrics
from src.sim import STUDY_SIM_CONFIG, SimConfig, SimInstance, Simulator
from src.sim.guard import _knot_free
from src.sim.policies import AlwaysMove, GreedyDispatcher, PerTrainAdapter


def tr(tid, stations):
    return {"id": tid, "priority": 1, "stations": stations, "entry_s": 0,
            "halt_s": [0] * len(stations), "run_s": [600] * (len(stations) - 1)}


def line(caps):
    names = [f"S{k}" for k in range(len(caps))]
    return names, [(n, c) for n, c in zip(names, caps)]


def inst_of(caps, trains):
    names, stations = line(caps)
    net = toy_network(stations, [1] * (len(caps) - 1), trains)
    return SimInstance.from_network(net)


# Route positions: station k of a train's route is index 2k, the section after it 2k+1.
def test_two_full_stations_facing_each_other_is_gridlock():
    # S1 (cap 1) holds an up train bound for S2; S2 (cap 1) holds a down train bound for S1.
    inst = inst_of([1, 1, 1, 1], [tr(1, ["S1", "S2", "S3"]), tr(2, ["S2", "S1", "S0"])])
    assert not _knot_free(inst, {0: 0, 1: 0})


def test_a_free_track_at_either_end_breaks_the_chain():
    inst = inst_of([1, 1, 2, 1], [tr(1, ["S1", "S2", "S3"]), tr(2, ["S2", "S1", "S0"])])
    assert _knot_free(inst, {0: 0, 1: 0})      # S2 has a second track for the up train


def test_train_in_a_section_holds_its_station_beyond():
    # The up train is inside S1|S2 (route index 1), so it already holds S2's only track
    # and next needs S3. The down train is at S3 (cap 1) and next needs S2.
    # Each waits on the station the other holds: gridlock.
    inst = inst_of([1, 1, 1, 1, 1], [tr(1, ["S1", "S2", "S3", "S4"]), tr(2, ["S3", "S2", "S1"])])
    assert not _knot_free(inst, {0: 1, 1: 0})


def test_trains_reaching_their_destination_leave():
    # The down train is one section from its destination S1: it will leave, so no chain.
    inst = inst_of([1, 1, 1, 1], [tr(1, ["S1", "S2", "S3"]), tr(2, ["S2", "S1"])])
    assert _knot_free(inst, {0: 0, 1: 1})


def test_empty_line_is_free():
    assert _knot_free(inst_of([1, 1], [tr(1, ["S0", "S1"])]), {})


@pytest.mark.parametrize("make", [lambda: GreedyDispatcher("critical_first"),
                                  lambda: PerTrainAdapter(AlwaysMove(), "critical_first")])
def test_hyp3_timetable_7_gridlocks_under_p1_rule_but_not_under_study_rule(make):
    # P1 (results/p1): HYP-3 perturbed timetable 7 deadlocks with reservation on,
    # as in the notebook (two full stations facing each other).
    net = build_network("HYP-3", perturbed=7, check_constant_columns=False)
    inst = SimInstance.from_network(net)
    old = Simulator(inst, SimConfig(), seed=107).run(make())
    new = Simulator(inst, STUDY_SIM_CONFIG, seed=107).run(make())
    assert old.status == "deadlock"
    assert new.status == "completed"
    assert check_trace(net, new.events, new.trains, headway_s=60).ok
    assert any(e["ev"] == "hold" and e["reason"] == "gridlock" for e in new.events)


def test_study_config_keeps_p1_defaults_otherwise():
    assert STUDY_SIM_CONFIG.reservation and STUDY_SIM_CONFIG.gridlock_check
    assert not SimConfig().gridlock_check           # P1 results stay reproducible
    for f in ("headway_s", "hold_step_s", "deadlock_patience", "horizon_s"):
        assert getattr(STUDY_SIM_CONFIG, f) == getattr(SimConfig(), f)


def test_gridlock_holds_are_avoidance_waiting_and_identity_holds():
    net = build_network("HYP-3", perturbed=7, check_constant_columns=False)
    res = Simulator(SimInstance.from_network(net), STUDY_SIM_CONFIG, seed=107).run(
        GreedyDispatcher("critical_first"))
    tm = train_metrics(net, res.events, res.trains, res.t_end, tau_s=1200)
    assert all(m.delay_s == m.W_s + m.W_disruption_s for m in tm)
    assert sum(m.W_reservation_s for m in tm) > 0


def test_study_config_replays_identically():
    net = build_network("HYP-3", perturbed=7, check_constant_columns=False)
    inst = SimInstance.from_network(net)
    a = Simulator(inst, STUDY_SIM_CONFIG, seed=107).run(GreedyDispatcher("random", seed=3))
    b = Simulator(inst, STUDY_SIM_CONFIG, seed=107).run(GreedyDispatcher("random", seed=3))
    assert a.trace_bytes() == b.trace_bytes()
