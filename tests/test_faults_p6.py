"""P6: fault wrapper (R9), belief view and estimator (R10), age-aware RL
plumbing and the E5 analysis (simulation, synthetic). Train scenarios only,
except the analysis dry run, which uses two validation scenarios with
heuristics standing in for the RL policies (no model, no test data)."""

import json
import random

import numpy as np
import pytest

from src.baselines.heuristics import FCFS, MDF
from src.data.loader import REPO_ROOT
from src.data.network import build_network
from src.data.scenarios import apply_scenario
from src.fairness.heuristic import FairnessHeuristic
from src.faults import E5_LEVELS, FAULT_TYPES, BeliefView, FaultConfig, FaultSession, fault_seed
from src.faults.channel import EXIT, MOVE, REPORT, Channel, Message
from src.sim import STUDY_SIM_CONFIG, SimInstance, Simulator

SCEN = REPO_ROOT / "results" / "p2" / "scenarios"


@pytest.fixture(scope="module")
def net():
    return build_network("Konkan")


def scenario(k: int, split: str = "train") -> dict:
    return json.loads((SCEN / f"{split}-{k:03d}.json").read_text(encoding="utf-8"))


def instance(net, k):
    s = scenario(k)
    snet, restr = apply_scenario(net, s)
    return s, SimInstance.from_network(snet, restr)


def new_sim(inst, s):
    return Simulator(inst, STUDY_SIM_CONFIG, seed=s["seed"])


# ------------------------------------------------------------------ R9 checks
def test_levels_are_the_e5_grid_one_factor_each():
    assert all(len(c.factors()) <= 1 for c in E5_LEVELS.values())
    assert E5_LEVELS["none"].zero
    got = {k: c.factors() for k, c in E5_LEVELS.items() if k != "none"}
    assert got == {"lat30": {"latency_s": 30}, "lat120": {"latency_s": 120}, "loss5": {"loss": 0.05},
                   "loss10": {"loss": 0.10}, "reord10": {"reorder": 0.10}, "reord20": {"reorder": 0.20},
                   "dup10": {"dup": 0.10}}
    assert {lv for v in FAULT_TYPES.values() for lv in v} == set(E5_LEVELS) - {"none"}


@pytest.mark.parametrize("k", [0, 3])
@pytest.mark.parametrize("make", [lambda: FCFS("entry_time"), MDF, lambda: FairnessHeuristic(0, 1, 0, 1200),
                                  lambda: FairnessHeuristic(1, 1, 1, 600)])
@pytest.mark.parametrize("mode", ["naive", "estimator"])
def test_zero_faults_trace_is_byte_identical(net, k, make, mode):
    s, inst = instance(net, k)
    a = new_sim(inst, s).run(make())
    sess = FaultSession(new_sim(inst, s), E5_LEVELS["none"], mode, 7)
    b = sess.run(make())
    assert a.trace_bytes("x") == b.trace_bytes("x")
    st = sess.stats()
    assert st["belief_pos_errors"] == 0 and st["stale_commands"] == 0 and st["guard_rejections"] == 0


@pytest.mark.parametrize("level", ["lat120", "loss10", "reord20", "dup10"])
def test_fixed_commands_give_the_same_trajectory_under_faults(net, level):
    s, inst = instance(net, 2)
    acts = []

    class Rec(FCFS):
        def decide(self, sim):
            a = super().decide(sim)
            acts.append(a)
            return a
    ref = new_sim(inst, s).run(Rec("entry_time"))
    sim = new_sim(inst, s)
    sess = FaultSession(sim, E5_LEVELS[level], "naive", fault_seed(s["seed"], level))
    for a in acts:
        if a is None:
            sess.end_epoch()
        else:
            assert sess.command(a, target_pos=sim.st.pos[a] + 1)
    assert sim.done
    assert sim.result().trace_bytes("x") == ref.trace_bytes("x")
    st = sess.stats()
    assert st["ch_lost"] + st["ch_reordered"] + st["ch_duplicated"] > 0 or level == "lat120"
    assert st["belief_pos_errors"] > 0 or level == "dup10"       # the view was wrong, the line was not


@pytest.mark.parametrize("level", [lv for lv in E5_LEVELS if lv != "none"])
def test_trusting_own_commands_recovers_the_true_state(net, level):
    """In this simulator every movement is commanded or a timetabled exit."""
    s, inst = instance(net, 1)
    a = new_sim(inst, s).run(FCFS("entry_time"))
    sess = FaultSession(new_sim(inst, s), E5_LEVELS[level], "cmdlog", fault_seed(s["seed"], level))
    assert sess.run(FCFS("entry_time")).trace_bytes("x") == a.trace_bytes("x")
    assert sess.stats()["belief_pos_errors"] == 0


def test_estimator_filters_duplicates_exactly_and_naive_does_not(net):
    s, inst = instance(net, 4)
    a = new_sim(inst, s).run(FCFS("entry_time"))
    est = FaultSession(new_sim(inst, s), E5_LEVELS["dup10"], "estimator", 11)
    assert est.run(FCFS("entry_time")).trace_bytes("x") == a.trace_bytes("x")
    nai = FaultSession(new_sim(inst, s), E5_LEVELS["dup10"], "naive", 11)
    nai.run(FCFS("entry_time"))
    assert nai.stats()["belief_pos_errors"] > 0


@pytest.mark.parametrize("cfg", [FaultConfig(loss=0.1), FaultConfig(reorder=0.2), FaultConfig(dup=0.1),
                                 FaultConfig(latency_s=120)])
def test_realized_rates_match_configuration(cfg):
    ch = Channel(cfg, 5)
    n = 100_000
    for k in range(n):
        ch.send(Message(MOVE, k % 81, 1, k, k + 1))
    got = ch.receive(10 ** 9)
    st = ch.stats()
    assert abs(st["loss_rate"] - cfg.loss) < 0.005
    assert abs(st["reorder_rate"] - cfg.reorder) < 0.005
    assert abs(st["dup_rate"] - cfg.dup) < 0.005
    assert st["latency_mismatch"] == 0
    assert len(got) == n - st["lost"] + st["duplicated"]
    if cfg.latency_s:
        assert st["out_of_order"] == 0


def test_channel_does_not_touch_the_simulator_rng(net):
    s, inst = instance(net, 0)
    sim = new_sim(inst, s)
    before = sim.st.rng.getstate()
    FaultSession(sim, E5_LEVELS["loss10"], "naive", 3)
    assert sim.st.rng.getstate() == before


# ------------------------------------------------------------------ R10 view
def test_naive_view_goes_back_on_a_stale_message_estimator_does_not(net):
    s, inst = instance(net, 0)
    i = 0
    route = inst.trains[i].route
    views = {m: BeliefView(inst, STUDY_SIM_CONFIG, m) for m in ("naive", "estimator")}
    t0 = inst.trains[i].entry_s
    msgs = [Message("enter", i, 0, t0, 1), Message(MOVE, i, 1, t0 + 60, 2, from_res=route[0]),
            Message("enter", i, 0, t0, 1)]               # a late duplicate of the entry
    for v in views.values():
        v.begin_epoch(t0 + 120)
        v.receive(msgs, t0 + 120)
    assert views["naive"].st.pos[i] == 0
    assert views["estimator"].st.pos[i] == 1
    assert views["estimator"].n_ignored == 1
    # occupancy stays consistent in both views
    for v in views.values():
        occ = [j for r in range(inst.n_resources) for j in v.st.occ[r] if j == i]
        assert occ == [i]


def test_estimator_takes_a_train_off_at_the_end_of_its_stay(net):
    s, inst = instance(net, 0)
    i = 0
    tp = inst.trains[i]
    last = len(tp.route) - 1
    for mode, gone in (("naive", False), ("estimator", True)):
        v = BeliefView(inst, STUDY_SIM_CONFIG, mode)
        v.begin_epoch(tp.entry_s)
        v.receive([Message(REPORT, i, last, tp.entry_s + 10_000, 9, arrival=tp.entry_s + 10_000)], tp.entry_s)
        v.begin_epoch(tp.entry_s + 10_000 + tp.min_stay[last] + 1)
        assert v.st.finished[i] is gone
        if gone:
            assert v.st.exited_s[i] == tp.entry_s + 10_000 + tp.min_stay[last]
            v.receive([Message(EXIT, i, -2, v.st.exited_s[i], 10, from_res=tp.route[-1])], v.st.t)
            assert v.n_ignored == 1                       # the real exit message adds nothing


def test_report_repairs_a_lost_event(net):
    s, inst = instance(net, 0)
    i = 0
    tp = inst.trains[i]
    for mode in ("naive", "estimator"):
        v = BeliefView(inst, STUDY_SIM_CONFIG, mode)
        v.begin_epoch(tp.entry_s)
        v.receive([Message("enter", i, 0, tp.entry_s, 1)], tp.entry_s)
        # the move to position 1 was lost; a report at position 2 arrives
        v.receive([Message(REPORT, i, 2, tp.entry_s + 900, 3, arrival=tp.entry_s + 800)], tp.entry_s + 900)
        assert v.st.pos[i] == 2 and v.st.ready_since[i] == tp.entry_s + 800 + tp.min_stay[2]
        assert v.n_corrections == 1


# ------------------------------------------------------------------ age-aware RL
def test_fault_env_zero_level_and_teacher_equal_fcfs(net):
    from src.envs.fault_env import FaultyDispatchEnv
    from src.faults.teacher import teacher_action
    s = scenario(5)
    env = FaultyDispatchEnv(net, [s], features="age", liveness_s=600)
    o, info = env.reset(options={"scenario": s, "level": "none"})
    assert o.shape == (env.n * 17 + 4,) and info["level"] == "none"
    fc = FCFS("entry_time")
    fc.reset(env.sim)
    done, n = False, 0
    while not done:
        a = teacher_action(env)
        b = fc.decide(env.sim)
        assert a == (env.n if b is None else b)
        o, _, term, trunc, _ = env.step(a)
        assert -1.0 <= o.min() and o.max() <= 1.0
        done, n = term or trunc, n + 1
    assert env.sim.status == "completed" and n > 100
    ref = Simulator(env.sim.inst, STUDY_SIM_CONFIG, seed=s["seed"]).run(FCFS("entry_time"))
    assert env.sim.result().trace_bytes("x") == ref.trace_bytes("x")


def test_age_features_show_stale_information(net):
    from src.envs.fault_env import FaultyDispatchEnv
    s = scenario(5)
    env = FaultyDispatchEnv(net, [s], features="age")
    env.reset(options={"scenario": s, "level": "lat120"})
    rng = random.Random(0)
    ages = []
    for _ in range(400):
        m = np.flatnonzero(env.action_masks())
        o, *_ = env.step(int(rng.choice(m)))
        F = o[: env.n * 17].reshape(env.n, 17)
        ages.append(F[:, 15].max())
    assert max(ages) * 600 >= 120          # at least the channel latency
    assert env.level == "lat120"


def test_fault_env_draws_levels_and_is_seeded(net):
    from src.envs.fault_env import FaultyDispatchEnv
    s = scenario(6)
    lv = []
    for _ in range(2):
        env = FaultyDispatchEnv(net, [s], features="age", seed=3)
        lv.append([env.reset()[1]["level"] for _ in range(6)])
    assert lv[0] == lv[1] and len(set(lv[0])) > 1


def test_p6_config_changes_only_features_reward_and_training_env():
    from src.baselines.ppo_config import PPO_CONFIG
    from src.fairness.rl_config import model_dir, ppo_config_for, rl_config
    c = rl_config("p6_age_l0.25_t20")
    assert (c["features"], c["lam"], c["tau_s"], c["liveness_s"], c["warmstart"], c["faults"]) == (
        "age", 0.25, 1200, 600, True, True)
    p = ppo_config_for("p6_age_l0.25_t20")
    assert {k for k in PPO_CONFIG if PPO_CONFIG[k] != p[k]} <= {"features", "reward", "selection_metric"}
    assert set(p) - set(PPO_CONFIG) <= {"liveness_s", "warmstart", "fault_training"}
    assert model_dir("p6_age_l0.25_t20").parts[-3:] == ("p6", "rl", "p6_age_l0.25_t20")
    assert model_dir("v2_delay").parts[-3:] == ("p5", "rl", "v2_delay")
    assert "faults" not in rl_config("v2_fair_l0.25_t20")


def test_demo_rewards_include_the_penalty_of_an_unfinished_run():
    from src.fairness.warmstart import step_rewards
    demo = {"s0_total": np.array([0.0, 3600.0, 7200.0]), "s0_md": np.array([0.0, 10.0, 20.0]),
            "s0_ms_1200": np.zeros(3), "s0_completed": np.array(False), "s0_pen_total": np.array(7200.0),
            "s0_pen_d": np.array(5.0)}
    r = step_rewards(demo, 0, {"reward": "delay"}, None)
    assert r.tolist() == [-1.0, -1.0 - 2.0]
    r = step_rewards(demo, 0, {"reward": "fairness", "lam": 0.25, "tau_s": 1200},
                     {"d_ref": 10.0, "s_ref": {1200: 1.0}})
    assert r == pytest.approx([-100.0, -100.0 - 50.0])
    del demo["s0_pen_d"]
    with pytest.raises(ValueError):
        step_rewards(demo, 0, {"reward": "fairness", "lam": 0.25, "tau_s": 1200},
                     {"d_ref": 10.0, "s_ref": {1200: 1.0}})


# ------------------------------------------------------------------ analysis
def test_e5_pipeline_dry_run_on_validation_with_heuristics(tmp_path, monkeypatch):
    """Every step of experiments/p6.py (runs, checks, statistics, verdict,
    figure) on two validation scenarios, heuristics standing in for the RL."""
    from experiments import p6
    monkeypatch.setattr(p6, "OUT", tmp_path / "p6")
    monkeypatch.setattr(p6, "RUNS6", tmp_path / "runs")
    monkeypatch.setattr(p6, "SPLIT", "val")
    monkeypatch.setattr(p6, "_scen", lambda split: ["val-000", "val-001"])
    monkeypatch.setattr(p6, "POLICIES", {"fcfs": ["fcfs"], "r7": ["heur:0:1:0:1200"],
                                         "rl": ["heur:1:0:0:1200", "heur:0:0:1:1200"],
                                         "age": ["heur:1:1:0:600"]})
    assert p6.test(3) == 0
    with pytest.raises(SystemExit):
        p6.test(3)                                        # runs once
    assert p6.analysis() == 0
    dec = json.loads((tmp_path / "p6" / "g2_decision.json").read_text(encoding="utf-8"))
    assert dec["verdict_rq3"] in ("supported", "partly supported", "not supported")
    ck = dec["checks"]
    assert ck["zero_fault_identical"] and ck["zero_fault_runs"] == 2 * 4
    assert ck["one_factor_per_level"] and ck["checker_failures"] == 0
    import csv
    comp = list(csv.DictReader(open(tmp_path / "p6" / "comparisons.csv", encoding="utf-8")))
    assert len(comp) == 12
    mit = list(csv.DictReader(open(tmp_path / "p6" / "mitigation.csv", encoding="utf-8")))
    assert len(mit) == 34
    assert (tmp_path / "p6" / "e5_dose_response.png").exists()
    log = list(csv.DictReader(open(tmp_path / "p6" / "test_access_log.csv", encoding="utf-8")))
    assert len(log) == 1
