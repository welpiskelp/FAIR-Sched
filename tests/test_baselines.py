"""P3: shared env and baselines (R4)."""

import json
import random

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from src.baselines.common import DelayTracker, notebook_J
from src.baselines.heuristics import FCFS, MDF
from src.baselines.khadilkar import HALT, MOVE, KhadilkarPolicy, QTable, choose_action, train_qtable
from src.checker import check_trace
from src.data.loader import REPO_ROOT
from src.data.network import build_network, toy_network
from src.envs import RailDispatchEnv
from src.fairness.metrics import train_metrics
from src.sim import STUDY_SIM_CONFIG, SimConfig, SimInstance, Simulator
from src.sim.policies import GreedyDispatcher

SCEN = REPO_ROOT / "results" / "p2" / "scenarios"


@pytest.fixture(scope="module")
def net():
    return build_network("Konkan")


@pytest.fixture(scope="module")
def scen():
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(SCEN.glob("train-00*.json"))]


def tr(tid, stations, entry=0, runs=None):
    return {"id": tid, "priority": 1, "stations": stations, "entry_s": entry,
            "halt_s": [0] * len(stations), "run_s": runs or [600] * (len(stations) - 1)}


# ------------------------------------------------------------- live delay
def test_live_delay_matches_frozen_delay_at_run_end(net):
    sim = Simulator(SimInstance.from_network(net), STUDY_SIM_CONFIG)
    res = sim.run(FCFS("train_id"))
    tm = train_metrics(net, res.events, res.trains, res.t_end, 1200)
    tracker = DelayTracker(sim.inst)
    assert [tracker.delay(sim, i) for i in range(len(tm))] == [m.delay_s for m in tm]


def test_live_delay_matches_for_censored_trains():
    net = toy_network([("A", 1), ("B", 1)], [1], [tr(1, ["A", "B"]), tr(2, ["A", "B"])])
    from src.sim.policies import HoldAll
    sim = Simulator(SimInstance.from_network(net), SimConfig(horizon_s=1000))
    res = sim.run(HoldAll())
    tm = train_metrics(net, res.events, res.trains, res.t_end, 1200)
    tracker = DelayTracker(sim.inst)
    assert [tracker.delay(sim, i) for i in range(2)] == [m.delay_s for m in tm]


# ------------------------------------------------------------- heuristics
def _first_mover(policy, trains, stations=(("A", 3), ("B", 3))):
    net = toy_network(list(stations), [1], trains)
    res = Simulator(SimInstance.from_network(net), STUDY_SIM_CONFIG).run(policy)
    assert res.status == "completed"
    return [e["train"] for e in res.events if e["ev"] == "move"][0]


def test_fcfs_tiebreaks():
    # Three trains ready at once at A (released 0, 0, 0 but different IDs / entry order).
    trains = [tr(30, ["A", "B"]), tr(10, ["A", "B"]), tr(20, ["A", "B"])]
    assert _first_mover(FCFS("train_id"), trains) == 10
    # entry_time: same release -> train ID again
    assert _first_mover(FCFS("entry_time"), trains) == 10
    # random: seeded, replayable
    a = _first_mover(FCFS("random", seed=5), trains)
    assert a == _first_mover(FCFS("random", seed=5), trains)
    assert {_first_mover(FCFS("random", seed=s), trains) for s in range(20)} == {10, 20, 30}


def test_fcfs_serves_longest_ready_first():
    # Train 2 released at 0, train 1 at 60: 2 has been ready longer, so it enters A first.
    trains = [tr(1, ["A", "B"], entry=60), tr(2, ["A", "B"], entry=0)]
    net = toy_network([("A", 1), ("B", 3)], [1], trains)
    res = Simulator(SimInstance.from_network(net), STUDY_SIM_CONFIG).run(FCFS("train_id"))
    assert [e["train"] for e in res.events if e["ev"] == "enter"][0] == 2


def test_mdf_moves_the_most_delayed_train():
    # Both wait at A for the section; 2 was released earlier, so it has more delay.
    trains = [tr(1, ["A", "B"], entry=120), tr(2, ["A", "B"], entry=0),
              tr(3, ["B", "A"], entry=0)]
    net = toy_network([("A", 3), ("B", 3)], [1], trains)
    res = Simulator(SimInstance.from_network(net), STUDY_SIM_CONFIG).run(MDF())
    assert res.status == "completed"
    moves = [e["train"] for e in res.events if e["ev"] == "move" and e["from"] == "A"]
    assert moves.index(2) < moves.index(1)


@pytest.mark.parametrize("p", [lambda: FCFS("train_id"), lambda: FCFS("entry_time"),
                               lambda: FCFS("random", 3), MDF])
def test_heuristics_pass_checker_and_replay(p, net, scen):
    from src.data.scenarios import apply_scenario
    snet, restr = apply_scenario(net, scen[0])
    inst = SimInstance.from_network(snet, restr)
    a = Simulator(inst, STUDY_SIM_CONFIG, seed=scen[0]["seed"]).run(p())
    b = Simulator(inst, STUDY_SIM_CONFIG, seed=scen[0]["seed"]).run(p())
    assert a.trace_bytes() == b.trace_bytes()
    assert check_trace(snet, a.events, a.trains, restr, headway_s=60).ok


# -------------------------------------------------------------- Khadilkar
def test_choose_action_matches_notebook_cell_9():
    rng = random.Random(0)
    assert all(choose_action(0.8, 0.2, 0.0, 0.9, 0.9, rng) == MOVE for _ in range(200))
    m = np.mean([choose_action(0.50, 0.52, 0.0, 0.9, 0.9, rng) == MOVE for _ in range(4000)])
    assert 0.87 < m < 0.93
    m = np.mean([choose_action(0.75, 0.25, 1.0, 0.9, 0.9, rng) == MOVE for _ in range(4000)])
    assert 0.72 < m < 0.78
    assert choose_action(0.0, 1.0, 0.0, 0.9, 0.9, rng) == HALT


def test_prior_only_equals_greedy_as_in_notebook():
    """Notebook section 10: the untrained prior gives the greedy J (27.47 over 10 timetables).
    Per timetable, the port gives the greedy J exactly (P1 rule, as in the notebook)."""
    for k in (1, 2):
        n = build_network("Konkan", perturbed=k)
        inst = SimInstance.from_network(n)
        g = Simulator(inst, SimConfig(), seed=100 + k).run(GreedyDispatcher("critical_first"))
        r = Simulator(inst, SimConfig(), seed=100 + k).run(KhadilkarPolicy(QTable()))
        assert notebook_J(n, r.events, r.status) == pytest.approx(notebook_J(n, g.events, g.status))


def test_qtable_learns_and_round_trips(net):
    inst = SimInstance.from_network(net)
    qt, hist = train_qtable([(net, inst)], 2, STUDY_SIM_CONFIG, seed=0)
    assert len(hist) == 2 and len(qt.e) > 100
    qt2 = QTable.from_json(json.loads(json.dumps(qt.to_json())))
    assert qt2.e == qt.e and qt2.best_J == qt.best_J
    s = next(iter(qt.e))[0]
    assert qt2.q(s, MOVE) == qt.q(s, MOVE)


def test_closure_rejection_is_not_penalised_as_infeasible():
    """P3 adaptation: a MOVE rejected because of a scenario closure must not mark the
    state infeasible for good (that stalled every training episode). Regression test:
    the train waits out the closure, then moves on in the same state."""
    net = toy_network([("A", 1), ("B", 1)], [1], [tr(1, ["A", "B"])])
    closure = [{"resource": "A|B", "start_s": 0, "end_s": 1800, "capacity": 0}]
    qt = QTable()
    pol = KhadilkarPolicy(qt, learn=True)
    res = Simulator(SimInstance.from_network(net, closure), STUDY_SIM_CONFIG).run(pol)
    assert res.status == "completed"
    assert res.counters["rejected_closed"] > 0
    assert not any(e[5] for (s, a), e in qt.e.items() if a == MOVE)


def test_notebook_rejections_are_still_penalised():
    """Without restrictions, a rejected MOVE still marks the state infeasible, as in the notebook."""
    net = toy_network([("A", 1), ("B", 1)], [1], [tr(1, ["A", "B"])])
    qt = QTable()
    pol = KhadilkarPolicy(qt, learn=True)
    sim = Simulator(SimInstance.from_network(net), STUDY_SIM_CONFIG)
    orig = sim.move
    calls = {"n": 0}

    def reject_first_move(i):
        if sim.current_resource(i) >= 0 and calls["n"] == 0:
            calls["n"] += 1
            sim.hold(i, "policy_hold")
            return False, "section_occupied"
        return orig(i)
    sim.move = reject_first_move
    res = sim.run(pol)
    assert calls["n"] == 1
    assert sum(e[5] for (s, a), e in qt.e.items() if a == MOVE) == 1
    assert res.status in ("completed", "horizon", "deadlock")


# -------------------------------------------------------------------- env
@pytest.mark.parametrize("features", ["base", "fairness"])
def test_env_passes_gymnasium_check(net, scen, features):
    check_env(RailDispatchEnv(net, scen, features=features, seed=0), skip_render_check=True)


def test_masks_equal_guard_feasible_set(net, scen):
    """On a sample of states along a random masked episode, the mask equals the set of
    ready trains the guard accepts, checked independently with Guard.check."""
    env = RailDispatchEnv(net, scen, seed=0)
    env.reset(seed=3)
    rng = np.random.default_rng(0)
    checked = 0
    for step in range(3000):
        m = env.action_masks()
        sim = env.sim
        if step % 25 == 0:
            ready = sim.ready_trains()
            feas = {i for i in ready if sim.guard.check(sim.inst, sim.st, i, sim.t)[0]}
            assert set(np.flatnonzero(m[:-1])) == feas
            assert m[-1]
            assert feas, "the env only stops at states with a real choice"
            checked += 1
        a = rng.choice(np.flatnonzero(m))
        _, _, term, trunc, info = env.step(a)
        assert not info["invalid_action"]
        if term or trunc:
            env.reset()
    assert checked >= 100


def test_delay_reward_sums_to_minus_total_delay(net, scen):
    env = RailDispatchEnv(net, scen, seed=0)
    env.reset(seed=1)
    total, done = 0.0, False
    while not done:
        m = env.action_masks()
        f = np.flatnonzero(m[:-1])
        _, r, te, tr_, _ = env.step(f[0] if len(f) else env.n)
        total += r
        done = te or tr_
    assert env.sim.status == "completed"
    assert total == pytest.approx(-DelayTracker(env.sim.inst).total(env.sim) / 3600, rel=1e-9)
