"""P2: frozen metric definitions on hand-computed toy traces, plus invariants
on real simulator traces. Every expected number below is worked out in the
comments (units: seconds). See docs/definitions.md."""

import ast
import math
from pathlib import Path

import pytest

from src.data.network import build_network, toy_network
from src.fairness.metrics import (DEFINITIONS_VERSION, free_flow_s, gini, percentile,
                                  summarize, train_metrics)
from src.sim import SimConfig, SimInstance, Simulator
from src.sim.policies import GreedyDispatcher, HoldAll

TAU = 300


def tr(tid, stations, entry=0, halts=None, runs=None):
    return {"id": tid, "priority": 1, "stations": stations, "entry_s": entry,
            "halt_s": halts or [0] * len(stations), "run_s": runs or [300] * (len(stations) - 1)}


def ev(t, kind, train, **kw):
    return {"t": t, "ev": kind, "train": train, **kw}


def hold(t, train, at, reason, fas=False):
    return ev(t, "hold", train, at=at, reason=reason, feasible=reason == "policy_hold",
              feasible_at_start=fas)


def fin(train, entered, exited, last):
    return {"train": train, "status": "finished", "entered_s": entered, "exited_s": exited,
            "last_resource": last}


def by_id(tm):
    return {x.train: x for x in tm}


# ------------------------------------------------------------ toy trace 1
def test_toy1_free_run_has_no_delay():
    # A --600-- B, halt 60 at B. F = 0 + 600 + 60 = 660, travel 660, delay 0.
    net = toy_network([("A", 1), ("B", 1)], [1], [tr(1, ["A", "B"], halts=[0, 60], runs=[600])])
    events = [ev(0, "enter", 1, to="A"), ev(0, "move", 1, **{"from": "A", "to": "A|B"}),
              ev(600, "move", 1, **{"from": "A|B", "to": "B"}), ev(660, "exit", 1, **{"from": "B"})]
    (m,) = train_metrics(net, events, [fin(1, 0, 660, "B")], 660, TAU)
    assert (m.free_flow_s, m.travel_s, m.delay_s, m.d, m.W_s) == (660, 660, 0, 0.0, 0)
    assert (m.n_spells, m.denials, m.starved, m.censored) == (0, 0, False, False)


# ------------------------------------------------------------ toy trace 2
def toy2():
    """Two trains A -> B (run 600, no halts). Train 1 goes at 0. Train 2 is
    denied entry at 0 (policy hold, feasible), enters at 60, waits for the
    section (occupied 60..600, headway 600..660) and leaves A at 660."""
    net = toy_network([("A", 2), ("B", 2)], [1],
                      [tr(1, ["A", "B"], runs=[600]), tr(2, ["A", "B"], runs=[600])])
    e = [ev(0, "enter", 1, to="A"), ev(0, "move", 1, **{"from": "A", "to": "A|B"}),
         hold(0, 2, None, "policy_hold", fas=True), ev(60, "enter", 2, to="A")]
    e += [hold(t, 2, "A", "section_occupied") for t in range(60, 600, 60)]
    e += [ev(600, "move", 1, **{"from": "A|B", "to": "B"}), ev(600, "exit", 1, **{"from": "B"}),
          hold(600, 2, "A", "headway"), ev(660, "move", 2, **{"from": "A", "to": "A|B"}),
          ev(1260, "move", 2, **{"from": "A|B", "to": "B"}), ev(1260, "exit", 2, **{"from": "B"})]
    trains = [fin(1, 0, 600, "B"), fin(2, 60, 1260, "B")]
    return net, e, trains


def test_toy2_denial_and_starvation_spell():
    net, e, trains = toy2()
    m = by_id(train_metrics(net, e, trains, 1260, TAU))
    assert (m[1].delay_s, m[1].W_s, m[1].denials, m[1].starved) == (0, 0, 0, False)
    t2 = m[2]
    # F = 600; travel = 1260 - 0 = 1260; delay = 660 = W.
    assert (t2.free_flow_s, t2.travel_s, t2.delay_s, t2.d) == (600, 1260, 660, 660.0)
    # Policy hold 0..60 (60). Section occupied 60..600 (540) + headway 600..660 (60).
    assert (t2.W_policy_s, t2.W_physical_s, t2.W_reservation_s, t2.W_disruption_s) == (60, 600, 0, 0)
    assert t2.W_s == 660
    # Spell 1 before entry (W 60, one denial), spell 2 at A (W 600, no denial).
    assert (t2.n_spells, t2.max_spell_s, t2.denials, t2.max_spell_denials) == (2, 600, 1, 1)
    assert t2.starved                      # 600 > tau = 300
    assert not by_id(train_metrics(net, e, trains, 1260, tau_s=600))[2].starved   # not strictly >

    s = summarize(list(m.values()), TAU, status="completed", checker_violations=0)
    assert s["mean_d"] == 330.0 and s["max_d"] == 660.0
    assert s["gini_d"] == pytest.approx(0.5)            # [0, 660]: 660 / (2 * 660)
    assert s["total_denials"] == 1 and s["max_consecutive_denials"] == 1
    assert s["frac_starved"] == 0.5 and s["frac_W_gt_tau"] == 0.5
    assert s["completion_rate"] == 1.0 and s["deadlock"] is False
    assert math.isnan(s["direction_gap_d"])             # no down trains
    assert s["definitions_version"] == DEFINITIONS_VERSION


# ------------------------------------------------------------ toy trace 3
def toy3():
    """A - B - C, runs 300, no halts. Section B|C closed [0, 900).
    Train 3 up A -> C, train 4 down C -> A, both released at 0.

    * 4 enters C at 0 and is held there by the closure until 900.
    * 3 runs A|B 0..300 and is held at B by the closure 300..900.
    * At 900 both want B|C. 3 is moved; 4 was feasible at the start of the
      epoch, so its hold is a denial (reason section_occupied).
    * 4 waits for the section 900..1200 and the headway 1200..1260, then the
      policy holds it (feasible, denial each epoch) 1260..1860, when the run
      hits its horizon with 4 still at C."""
    net = toy_network([("A", 1), ("B", 1), ("C", 2)], [1, 1],
                      [tr(3, ["A", "B", "C"]), tr(4, ["C", "B", "A"])])
    restr = [{"resource": "B|C", "start_s": 0, "end_s": 900, "capacity": 0}]
    e = [ev(0, "enter", 3, to="A"), ev(0, "move", 3, **{"from": "A", "to": "A|B"}),
         ev(0, "enter", 4, to="C")]
    e += [hold(t, 4, "C", "closed") for t in range(0, 300, 60)]
    e += [ev(300, "move", 3, **{"from": "A|B", "to": "B"})]
    for t in range(300, 900, 60):
        e += [hold(t, 3, "B", "closed"), hold(t, 4, "C", "closed")]
    e += [ev(900, "move", 3, **{"from": "B", "to": "B|C"}),
          hold(900, 4, "C", "section_occupied", fas=True)]
    e += [hold(t, 4, "C", "section_occupied") for t in range(960, 1200, 60)]
    e += [ev(1200, "move", 3, **{"from": "B|C", "to": "C"}), ev(1200, "exit", 3, **{"from": "C"}),
          hold(1200, 4, "C", "headway")]
    e += [hold(t, 4, "C", "policy_hold", fas=True) for t in range(1260, 1860, 60)]
    trains = [fin(3, 0, 1200, "C"),
              {"train": 4, "status": "unfinished", "entered_s": 0, "exited_s": None,
               "last_resource": "C"}]
    return net, e, trains, restr


def test_toy3_disruption_censoring_and_direction_gap():
    net, e, trains, restr = toy3()
    m = by_id(train_metrics(net, e, trains, 1860, TAU, restr))
    t3, t4 = m[3], m[4]
    # Train 3: F = 600, travel 1200, delay 600, all of it the closure (300..900).
    assert (t3.free_flow_s, t3.delay_s, t3.W_s, t3.W_disruption_s) == (600, 600, 0, 600)
    assert (t3.n_spells, t3.max_spell_s, t3.starved, t3.d) == (1, 0, False, 300.0)
    # Train 4: unfinished, censored. Delay accrued = 1860 - 0 (no stay done) = 1860.
    assert (t4.status, t4.censored, t4.exit_s, t4.delay_s, t4.d) == ("unfinished", True, None, 1860, 930.0)
    # Closure 0..900; section 900..1200 + headway 1200..1260; policy 1260..1860.
    assert (t4.W_disruption_s, t4.W_physical_s, t4.W_policy_s) == (900, 360, 600)
    assert t4.W_s == 960 and t4.delay_s == t4.W_s + t4.W_disruption_s
    # One spell (no movement after entry); its W excludes the closure.
    assert (t4.n_spells, t4.max_spell_s, t4.starved) == (1, 960, True)
    # Denials: the hold at 900 plus 10 policy holds (1260..1800).
    assert (t4.denials, t4.max_spell_denials) == (11, 11)
    # D8 penalty is added to censored trains only.
    p = by_id(train_metrics(net, e, trains, 1860, TAU, restr, penalty_s=100))
    assert p[4].delay_s == 1960 and p[3].delay_s == 600

    s = summarize([t3, t4], TAU, status="horizon")
    assert s["direction_gap_d"] == 300.0 - 930.0        # up minus down
    assert s["completion_rate"] == 0.5 and s["n_censored"] == 1
    assert s["worst_decile_mean_d"] == 930.0            # ceil(2 / 10) = 1 train
    assert s["p95_d"] == pytest.approx(300 + 0.95 * 630)
    assert s["gini_d"] == pytest.approx(630 / 2460)
    assert s["max_consecutive_denials"] == 11 and s["max_W_s"] == 960


def test_toy4_reservation_vs_restricted_station():
    """A -> B, run 300. Station B reduced to capacity 1 during [0, 120).
    Holds for ``no_slot_beyond`` while B is restricted are disruption; after
    that a reservation hold is reservation waiting."""
    net = toy_network([("A", 1), ("B", 2)], [1], [tr(5, ["A", "B"])])
    restr = [{"resource": "B", "start_s": 0, "end_s": 120, "capacity": 1}]
    e = [ev(0, "enter", 5, to="A"), hold(0, 5, "A", "no_slot_beyond"),
         hold(60, 5, "A", "no_slot_beyond"), hold(120, 5, "A", "reserved_slot"),
         ev(180, "move", 5, **{"from": "A", "to": "A|B"}),
         ev(480, "move", 5, **{"from": "A|B", "to": "B"}), ev(480, "exit", 5, **{"from": "B"})]
    (m,) = train_metrics(net, e, [fin(5, 0, 480, "B")], 480, TAU, restr)
    assert (m.delay_s, m.W_disruption_s, m.W_reservation_s, m.W_s) == (180, 120, 60, 60)


def test_unknown_hold_reason_is_an_error():
    net = toy_network([("A", 1), ("B", 1)], [1], [tr(1, ["A", "B"])])
    e = [hold(0, 1, None, "mystery")]
    with pytest.raises(ValueError):
        train_metrics(net, e, [{"train": 1, "status": "not_entered", "entered_s": None,
                                "exited_s": None, "last_resource": None}], 60, TAU)


def test_gini_and_percentile():
    assert gini([0, 0, 0]) == 0.0
    assert gini([1, 1, 1, 1]) == 0.0
    assert gini([0, 0, 0, 4]) == pytest.approx(0.75)
    assert percentile([1, 2, 3, 4, 5], 50) == 3
    assert percentile([10, 20], 95) == pytest.approx(19.5)


# --------------------------------------------- invariants on real traces
def _check_identity(net, res, restr=None):
    tm = train_metrics(net, res.events, res.trains, res.t_end, TAU, restr)
    for m in tm:
        assert m.delay_s == m.W_s + m.W_disruption_s, m
    assert sum(m.denials for m in tm) == res.counters["denials"]
    return tm


def test_identity_on_konkan_base():
    net = build_network("Konkan")
    res = Simulator(SimInstance.from_network(net), SimConfig()).run(GreedyDispatcher())
    assert res.status == "completed"
    tm = _check_identity(net, res)
    assert len(tm) == 81 and all(not m.censored for m in tm)


def test_identity_with_restrictions_and_hold_all():
    net = toy_network([("A", 1), ("B", 1), ("C", 2)], [1, 1],
                      [tr(3, ["A", "B", "C"]), tr(4, ["C", "B", "A"], entry=120)])
    restr = [{"resource": "B|C", "start_s": 0, "end_s": 900, "capacity": 0}]
    res = Simulator(SimInstance.from_network(net, restr), SimConfig()).run(GreedyDispatcher())
    tm = _check_identity(net, res, restr)
    assert sum(m.W_disruption_s for m in tm) > 0
    # A policy that never moves anything: every train is censored, all waiting is policy.
    res = Simulator(SimInstance.from_network(net), SimConfig(horizon_s=3600)).run(HoldAll())
    tm = _check_identity(net, res)
    assert all(m.censored and m.status == "not_entered" for m in tm)
    assert all(m.W_s == m.W_policy_s > 0 for m in tm)


def test_free_flow_closed_form_matches_single_train_simulation():
    net = build_network("Konkan")
    for t in net["trains"]:
        res = Simulator(SimInstance.from_network(dict(net, trains=[t])), SimConfig()).run(
            GreedyDispatcher())
        assert res.trains[0]["exited_s"] - t["entry_s"] == free_flow_s(t), t["id"]


def test_metrics_do_not_import_the_simulator():
    src = Path(__file__).resolve().parents[1] / "src" / "fairness" / "metrics.py"
    tree = ast.parse(src.read_text(encoding="utf-8"))
    mods = [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    mods += [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    assert not any(m.startswith(("src.sim", "src.checker")) for m in mods), mods


def test_spells_out_matches_spell_summaries():
    """P4 hook: the exposed spells reproduce n_spells, max_spell_s, max_spell_denials and denials."""
    from src.data.network import build_network
    from src.sim import STUDY_SIM_CONFIG, SimInstance, Simulator
    from src.sim.policies import GreedyDispatcher
    net = build_network("Konkan")
    res = Simulator(SimInstance.from_network(net), STUDY_SIM_CONFIG).run(GreedyDispatcher("critical_first"))
    sp = {}
    tm = train_metrics(net, res.events, res.trains, res.t_end, 1200, spells_out=sp)
    assert tm == train_metrics(net, res.events, res.trains, res.t_end, 1200)
    for m in tm:
        s = sp[m.train]
        assert len(s) == m.n_spells
        assert max((w for w, _ in s), default=0) == m.max_spell_s
        assert max((d for _, d in s), default=0) == m.max_spell_denials
        assert sum(d for _, d in s) == m.denials
