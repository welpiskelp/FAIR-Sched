"""E1: simulator, guard and checker on hand-checkable cases (R2, R3).

Every expected time below was worked out by hand (docs/e1_report.md).
Units: seconds. Defaults: headway 60 s, hold step 60 s, critical-first
greedy dispatcher.
"""

import ast
from pathlib import Path

import pytest

from src.checker import check_trace, check_trace_lines
from src.data.network import build_network, toy_network
from src.sim import (COMPLETED, DEADLOCK, HORIZON, PermissiveGuard, SimConfig, SimInstance,
                     Simulator)
from src.sim.policies import AlwaysMove, ForceAll, GreedyDispatcher, HoldAll, PerTrainAdapter


def train(tid, stations, entry=0, halts=None, runs=None, prio=1):
    return {"id": tid, "priority": prio, "stations": stations, "entry_s": entry,
            "halt_s": halts or [0] * len(stations), "run_s": runs or [600] * (len(stations) - 1)}


def run(net, reservation=True, restrictions=None, policy=None, **cfg):
    sim = Simulator(SimInstance.from_network(net, restrictions),
                    SimConfig(reservation=reservation, **cfg))
    res = sim.run(policy or GreedyDispatcher("critical_first"))
    rep = check_trace(net, res.events, res.trains, restrictions, headway_s=sim.cfg.headway_s)
    return res, rep


def movements(res):
    out = []
    for e in res.events:
        if e["ev"] == "enter":
            out.append((e["t"], e["train"], "enter", e["to"]))
        elif e["ev"] == "move":
            out.append((e["t"], e["train"], e["from"], e["to"]))
        elif e["ev"] == "exit":
            out.append((e["t"], e["train"], "exit", e["from"]))
    return out


def holds(res, tid):
    return [(e["t"], e["reason"]) for e in res.events if e["ev"] == "hold" and e["train"] == tid]


# ----------------------------------------------------------------------------
# Case 1: opposing trains on one single-track section
# ----------------------------------------------------------------------------
OPPOSING = toy_network([("A", 2), ("B", 2)], [1],
                       [train(1, ["A", "B"]), train(2, ["B", "A"])])


@pytest.mark.parametrize("reservation", [True, False])
def test_opposing_trains_one_section(reservation):
    res, rep = run(OPPOSING, reservation)
    assert res.status == COMPLETED and rep.ok, rep.violations
    assert movements(res) == [
        (0, 1, "enter", "A"),
        (0, 1, "A", "A|B"),
        (0, 2, "enter", "B"),
        (600, 1, "A|B", "B"),
        (600, 1, "exit", "B"),
        (660, 2, "B", "A|B"),       # section released at 600 + 60 s headway
        (1260, 2, "A|B", "A"),
        (1260, 2, "exit", "A"),
    ]
    h = holds(res, 2)
    assert h[0] == (0, "section_occupied") and h[-1] == (600, "headway")
    assert len(h) == 11  # 0, 60, ..., 600


# ----------------------------------------------------------------------------
# Case 2: full station ahead
# ----------------------------------------------------------------------------
FULL_STATION = toy_network(
    [("A", 1), ("B", 1), ("C", 1)], [1, 1],
    [train(2, ["B", "C"], entry=0, halts=[1800, 0], runs=[300]),
     train(1, ["A", "B", "C"], entry=60)])


def test_full_station_with_reservation_waits_at_station():
    res, rep = run(FULL_STATION, reservation=True)
    assert res.status == COMPLETED and rep.ok, rep.violations
    assert movements(res) == [
        (0, 2, "enter", "B"),
        (60, 1, "enter", "A"),
        (1800, 2, "B", "B|C"),
        (1860, 1, "A", "A|B"),      # no slot at B until T2 leaves (+ headway)
        (2100, 2, "B|C", "C"),
        (2100, 2, "exit", "C"),
        (2460, 1, "A|B", "B"),
        (2460, 1, "B", "B|C"),
        (3060, 1, "B|C", "C"),
        (3060, 1, "exit", "C"),
    ]
    assert {r for _, r in holds(res, 1)} == {"no_slot_beyond"}


def test_full_station_without_reservation_waits_in_section():
    res, rep = run(FULL_STATION, reservation=False)
    assert res.status == COMPLETED and rep.ok, rep.violations
    assert movements(res) == [
        (0, 2, "enter", "B"),
        (60, 1, "enter", "A"),
        (60, 1, "A", "A|B"),
        (1800, 2, "B", "B|C"),
        (1860, 1, "A|B", "B"),      # sat at the end of A|B from 660 to 1860
        (2100, 2, "B|C", "C"),
        (2100, 2, "exit", "C"),
        (2160, 1, "B", "B|C"),
        (2760, 1, "B|C", "C"),
        (2760, 1, "exit", "C"),
    ]
    reasons = {r for _, r in holds(res, 1)}
    assert reasons == {"station_full", "headway", "section_occupied"}


# ----------------------------------------------------------------------------
# Case 3: blocked section (closure) and station capacity reduction
# ----------------------------------------------------------------------------
def test_section_closure_blocks_until_window_ends():
    net = toy_network([("A", 1), ("B", 1)], [1], [train(1, ["A", "B"])])
    closure = [{"resource": "A|B", "start_s": 0, "end_s": 1800, "capacity": 0}]
    # A patience of 5 epochs would flag a deadlock after 5 minutes if closure
    # epochs were counted.
    res, rep = run(net, restrictions=closure, deadlock_patience=5)
    assert res.status == COMPLETED and rep.ok, rep.violations
    assert movements(res) == [(0, 1, "enter", "A"), (1800, 1, "A", "A|B"),
                              (2400, 1, "A|B", "B"), (2400, 1, "exit", "B")]
    assert {r for _, r in holds(res, 1)} == {"closed"}
    assert len(holds(res, 1)) == 30


def test_station_capacity_reduction():
    net = toy_network([("A", 1), ("B", 2), ("C", 1)], [1, 1],
                      [train(2, ["B", "C"], halts=[1200, 0], runs=[300]),
                       train(1, ["A", "B", "C"])])
    reduce = [{"resource": "B", "start_s": 0, "end_s": 900, "capacity": 1}]
    res, rep = run(net, restrictions=reduce)
    assert res.status == COMPLETED and rep.ok, rep.violations
    m = movements(res)
    assert (900, 1, "A", "A|B") in m
    assert {r for t, r in holds(res, 1) if t < 900} == {"no_slot_beyond"}
    # Without the reduction the train leaves A at once.
    res2, _ = run(net)
    assert (0, 1, "A", "A|B") in movements(res2)


def test_checker_flags_closure_violation():
    net = toy_network([("A", 1), ("B", 1)], [1], [train(1, ["A", "B"])])
    res, _ = run(net)  # simulated without the closure
    closure = [{"resource": "A|B", "start_s": 0, "end_s": 1800, "capacity": 0}]
    rep = check_trace(net, res.events, res.trains, closure)
    assert rep.counts == {"closure": 1}


# ----------------------------------------------------------------------------
# Case 4: circular dependency (HYP-3 case): two full stations facing each
# other across an empty section. Deadlocks with and without reservation, and
# the deadlock is detected and reported, never silent.
# ----------------------------------------------------------------------------
CIRCULAR = toy_network([("A", 1), ("B", 1), ("C", 1), ("D", 1)], [1, 1, 1],
                       [train(1, ["B", "C", "D"], halts=[60, 0, 0]),
                        train(2, ["C", "B", "A"], halts=[60, 0, 0])])


@pytest.mark.parametrize("reservation", [True, False])
def test_circular_dependency_deadlock_detected(reservation):
    res, rep = run(CIRCULAR, reservation)
    assert res.status == DEADLOCK
    assert rep.ok, rep.violations  # a deadlock is not a safety violation
    dl = [e for e in res.events if e["ev"] == "deadlock"]
    assert len(dl) == 1 and dl[0]["unfinished"] == [1, 2]
    assert sorted(res.unfinished) == [1, 2]
    assert {x["status"] for x in res.trains} == {"unfinished"}
    # detected after deadlock_patience (100) epochs without a possible move
    assert dl[0]["t"] - dl[0]["since"] == 100 * 60
    if reservation:
        assert {r for _, r in holds(res, 1)} == {"no_slot_beyond"}
    else:
        assert (60, 1, "B", "B|C") in movements(res)


# ----------------------------------------------------------------------------
# Case 5: head-on convoy that only the reservation rule resolves (D4)
# ----------------------------------------------------------------------------
CONVOY = toy_network([("A", 1), ("B", 1), ("C", 2)], [1, 1],
                     [train(1, ["A", "B", "C"]), train(2, ["C", "B", "A"])])


def test_convoy_deadlocks_without_reservation():
    res, rep = run(CONVOY, reservation=False)
    assert res.status == DEADLOCK and rep.ok
    assert sorted(res.unfinished) == [1, 2]


def test_convoy_completes_with_reservation():
    res, rep = run(CONVOY, reservation=True)
    assert res.status == COMPLETED and rep.ok, rep.violations
    assert movements(res) == [
        (0, 1, "enter", "A"),
        (0, 1, "A", "A|B"),
        (0, 2, "enter", "C"),
        (600, 1, "A|B", "B"),
        (600, 1, "B", "B|C"),
        (1200, 1, "B|C", "C"),
        (1200, 1, "exit", "C"),
        (1260, 2, "C", "B|C"),
        (1860, 2, "B|C", "B"),
        (1860, 2, "B", "A|B"),
        (2460, 2, "A|B", "A"),
        (2460, 2, "exit", "A"),
    ]
    assert holds(res, 2)[0] == (0, "no_slot_beyond")


# ----------------------------------------------------------------------------
# Other simulator guarantees
# ----------------------------------------------------------------------------
def test_policy_that_never_moves_stops_at_horizon_not_deadlock():
    res, rep = run(OPPOSING, policy=HoldAll(), horizon_s=3600)
    assert res.status == HORIZON and rep.ok
    assert {x["status"] for x in res.trains} == {"not_entered"}
    assert all(e["feasible"] for e in res.events if e["ev"] == "hold")


def test_per_train_interface_rejections_are_logged():
    res, rep = run(OPPOSING, policy=PerTrainAdapter(AlwaysMove()))
    assert res.status == COMPLETED and rep.ok
    rej = [e for e in res.events if e["ev"] == "reject"]
    assert rej and {e["reason"] for e in rej} == {"section_occupied", "headway"}
    assert res.counters["rejections"] == len(rej)


def test_min_times_respected_and_due_entry():
    net = toy_network([("A", 1), ("B", 1)], [1],
                      [train(1, ["A", "B"], entry=120, halts=[300, 60], runs=[420])])
    res, rep = run(net)
    assert rep.ok
    assert movements(res) == [(120, 1, "enter", "A"), (420, 1, "A", "A|B"),
                              (840, 1, "A|B", "B"), (900, 1, "exit", "B")]


@pytest.mark.parametrize("name", ["HYP-1", "HYP-2"])
def test_smoke_hyp(name):
    net = build_network(name)
    for reservation in (True, False):
        res, rep = run(net, reservation)
        assert res.status == COMPLETED, (name, reservation)
        assert rep.ok, rep.violations[:5]
        assert len(res.trains) == len(net["trains"])


# ----------------------------------------------------------------------------
# Determinism and state copy
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_replay_is_byte_identical(seed):
    net = build_network("HYP-2")

    def once():
        sim = Simulator(SimInstance.from_network(net), SimConfig(), seed=seed)
        return sim.run(GreedyDispatcher("random", seed=seed)).trace_bytes("random")

    assert once() == once()


def test_different_seeds_differ():
    net = build_network("HYP-2")
    traces = {Simulator(SimInstance.from_network(net), seed=s).run(
        GreedyDispatcher("random", seed=s)).trace_bytes() for s in (1, 2)}
    assert len(traces) == 2


def test_state_copy_evolves_independently():
    net = build_network("HYP-2")
    sim = Simulator(SimInstance.from_network(net), seed=7)
    pol = GreedyDispatcher("critical_first")
    pol.reset(sim)
    for _ in range(300):
        a = pol.decide(sim)
        sim.end_epoch() if a is None else sim.move(a)
    snapshot = (sim.t, len(sim.st.events), list(sim.st.pos), [list(o) for o in sim.st.occ])

    clone = sim.copy()
    r_clone = clone.run(GreedyDispatcher("critical_first"))
    assert r_clone.status == COMPLETED
    # the original is untouched by running the copy
    assert snapshot == (sim.t, len(sim.st.events), list(sim.st.pos), [list(o) for o in sim.st.occ])
    # and continuing the original with the same policy gives the same trace
    while not sim.done:
        a = pol.decide(sim)
        sim.end_epoch() if a is None else sim.move(a)
    assert sim.result().trace_bytes() == r_clone.trace_bytes()

    # a copy driven differently diverges without affecting the other
    other = Simulator(SimInstance.from_network(net), seed=7)
    r_a = other.copy().run(GreedyDispatcher("train_index"))
    r_b = other.run(GreedyDispatcher("critical_first"))
    assert r_a.trace_bytes() != r_b.trace_bytes()
    assert r_b.trace_bytes() == r_clone.trace_bytes()


# ----------------------------------------------------------------------------
# Mutation tests: the checker catches what a broken guard lets through
# ----------------------------------------------------------------------------
def test_broken_guard_capacity_violations_reported():
    sim = Simulator(SimInstance.from_network(CONVOY), SimConfig(), guard=PermissiveGuard())
    res = sim.run(GreedyDispatcher("critical_first"))
    rep = check_trace(CONVOY, res.events, res.trains, headway_s=60)
    assert not rep.ok
    assert rep.counts.get("station_capacity", 0) + rep.counts.get("section_exclusivity", 0) >= 1


FORCED = toy_network([("A", 1), ("B", 1)], [1],
                     [train(1, ["A", "B"]), train(2, ["B", "A"], halts=[1200, 0]),
                      train(3, ["A", "B"], entry=300)])


def test_broken_guard_min_time_and_entry_violations_reported():
    net = FORCED
    sim = Simulator(SimInstance.from_network(net), SimConfig(), guard=PermissiveGuard())
    res = sim.run(ForceAll())
    rep = check_trace(net, res.events, res.trains, headway_s=60)
    for code in ("min_time", "early_entry", "section_exclusivity"):
        assert rep.counts.get(code, 0) > 0, rep.counts
    # the same policy under the real guard commits nothing illegal
    res_ok = Simulator(SimInstance.from_network(net), SimConfig()).run(ForceAll())
    assert check_trace(net, res_ok.events, res_ok.trains, headway_s=60).ok


def test_checker_flags_tampered_traces():
    res, rep = run(OPPOSING)
    assert rep.ok
    lines = res.trace_lines()
    # drop T2's move into the section: route violation
    bad = [ln for ln in lines if not ('"ev":"move"' in ln and '"to":"A|B"' in ln and '"train":2' in ln)]
    assert "route" in check_trace_lines(OPPOSING, bad).counts
    # claim train 2 finished while hiding its exit: summary violation
    bad = [ln for ln in lines if not ('"ev":"exit"' in ln and '"train":2' in ln)]
    assert check_trace_lines(OPPOSING, bad).counts == {"summary": 1}
    # drop train 1 from the summary: summary violation
    bad = [ln for ln in lines if not ('"rec":"train"' in ln and '"train":1}' in ln)]
    assert check_trace_lines(OPPOSING, bad).counts == {"summary": 1}


def test_checker_does_not_import_simulator():
    for path in Path("src/checker").glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            mods = []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                mods = [("." * node.level) + (node.module or "")]
            for m in mods:
                assert "sim" not in m.split("."), f"{path} imports {m}"
                assert not m.startswith(".."), f"{path} uses a parent-relative import {m}"


# ----------------------------------------------------------------------------
# Denial records (D6 is frozen in P2; P1 logs the raw facts)
# ----------------------------------------------------------------------------
def test_denial_recorded_when_feasible_train_loses_to_another():
    net = toy_network([("A", 2), ("B", 2)], [1],
                      [train(1, ["A", "B"], halts=[60, 0]), train(2, ["A", "B"], halts=[60, 0])])
    res, rep = run(net)
    assert rep.ok
    first = [e for e in res.events if e["ev"] == "hold" and e["t"] == 60]
    assert len(first) == 1 and first[0]["train"] == 2
    assert first[0]["feasible_at_start"] is True and first[0]["feasible"] is False
    assert first[0]["reason"] == "section_occupied"
    assert res.counters["denials"] == 1


def test_no_denial_when_never_feasible():
    res, _ = run(OPPOSING)
    assert res.counters["denials"] == 0
    assert all(not e["feasible_at_start"] for e in res.events if e["ev"] == "hold")
