"""P5: live waiting tracker, R7 heuristic and R8 reward (simulation, synthetic)."""

import json
import random

import numpy as np
import pytest

from src.baselines.heuristics import FCFS
from src.data.loader import REPO_ROOT
from src.data.network import build_network
from src.data.scenarios import apply_scenario
from src.fairness.heuristic import FairnessHeuristic
from src.fairness.live import LiveWaiting
from src.fairness.metrics import train_metrics
from src.fairness.rl import FairnessReward, objective_value
from src.fairness.rl_config import ppo_config_for, rl_config
from src.sim import STUDY_SIM_CONFIG, SimConfig, SimInstance, Simulator

SCEN = REPO_ROOT / "results" / "p2" / "scenarios"


@pytest.fixture(scope="module")
def net():
    return build_network("Konkan")


def scenario(k: int) -> dict:
    return json.loads((SCEN / f"train-{k:03d}.json").read_text(encoding="utf-8"))


class LiveProbe:
    """Wraps a policy and feeds a LiveWaiting tracker at every decision."""

    def __init__(self, policy):
        self.policy, self.name = policy, "probe"

    def reset(self, sim):
        self.policy.reset(sim)
        self.live = LiveWaiting(sim.inst)

    def decide(self, sim):
        self.live.update(sim)
        return self.policy.decide(sim)


class Holder:
    """Holds every train for its first two epochs at each resource, then FCFS."""

    name = "holder"

    def reset(self, sim):
        self.fcfs, self.seen = FCFS("train_id"), {}
        self.fcfs.reset(sim)

    def decide(self, sim):
        for i in sim.feasible_trains():
            key = (i, sim.st.pos[i])
            if self.seen.get(key, 0) < 2:
                self.seen[key] = self.seen.get(key, 0) + 1
                sim.hold(i)
        return self.fcfs.decide(sim)


@pytest.mark.parametrize("k", [0, 3, 7])
@pytest.mark.parametrize("make", [lambda: FCFS("entry_time"), Holder])
def test_live_spells_equal_frozen_metrics(net, k, make):
    s = scenario(k)
    snet, restr = apply_scenario(net, s)
    sim = Simulator(SimInstance.from_network(snet, restr), STUDY_SIM_CONFIG, seed=s["seed"])
    probe = LiveProbe(make())
    res = sim.run(probe)
    lv = probe.live
    lv.update(sim)
    spells = {}
    tm = train_metrics(snet, res.events, res.trains, res.t_end, 1200, restr, spells_out=spells)
    for i, m in enumerate(tm):
        assert m.train == sim.inst.trains[i].train_id
        assert lv.all_spells(i, res.t_end) == [w for w, _ in spells[m.train]]
        assert lv.total_wait(i, res.t_end) == m.W_s


@pytest.mark.parametrize("k", [0, 5, 11])
def test_zero_weight_heuristic_reproduces_base_policy(net, k):
    s = scenario(k)
    snet, restr = apply_scenario(net, s)
    inst = SimInstance.from_network(snet, restr)
    a = Simulator(inst, STUDY_SIM_CONFIG, seed=s["seed"]).run(FCFS("entry_time"))
    b = Simulator(inst, STUDY_SIM_CONFIG, seed=s["seed"]).run(FairnessHeuristic(0, 0, 0, 1200))
    assert a.trace_bytes("x") == b.trace_bytes("x")


def test_heuristic_prefers_the_most_urgent_train(net):
    s = scenario(2)
    snet, restr = apply_scenario(net, s)
    inst = SimInstance.from_network(snet, restr)
    base = Simulator(inst, STUDY_SIM_CONFIG, seed=s["seed"]).run(FCFS("entry_time"))
    h = FairnessHeuristic(1, 1, 0, 600)
    res = Simulator(inst, STUDY_SIM_CONFIG, seed=s["seed"]).run(h)
    assert res.status == "completed"
    assert res.trace_bytes("x") != base.trace_bytes("x")     # the weights change decisions


def test_reward_return_equals_minus_objective(net):
    from src.envs import RailDispatchEnv
    s = scenario(4)
    snet, restr = apply_scenario(net, s)
    cfg = SimConfig(reservation=True, gridlock_check=True, horizon_s=20 * 3600)   # forces censoring
    rw = FairnessReward(lam=2.0, tau_s=600, d_ref=200.0, s_ref=5.0)
    env = RailDispatchEnv(net, [s], sim_config=cfg, features="fairness", reward_fn=rw, seed=1)
    env.reset()
    rng, ret, done = random.Random(0), 0.0, False
    while not done:
        m = np.flatnonzero(env.action_masks())
        _, r, term, trunc, _ = env.step(int(rng.choice(m)))
        ret += r
        done = term or trunc
    res = env.sim.result()
    assert res.unfinished, "the short horizon should leave trains unfinished"
    J = objective_value(snet, res.events, res.trains, res.t_end, restr, 2.0, 600, 200.0, 5.0)
    assert ret == pytest.approx(-100.0 * J, rel=1e-9, abs=1e-6)


def test_rl_configs_change_only_features_and_reward():
    from src.baselines.ppo_config import PPO_CONFIG
    for name in ("fair_l1_t20", "fair_l0.25_t10_basefeat", "abl_no_penalty", "v2_fair_l1_t20", "v2_delay"):
        c = ppo_config_for(name)
        diff = {k for k in PPO_CONFIG if PPO_CONFIG[k] != c[k]}
        assert diff <= {"features", "reward", "selection_metric"}
        assert set(c) - set(PPO_CONFIG) <= {"liveness_s", "warmstart"}
        assert c["net_arch"] == PPO_CONFIG["net_arch"]
        assert c["total_timesteps"] == PPO_CONFIG["total_timesteps"]
    assert rl_config("fair_l0.25_t10_basefeat") == {
        "name": "fair_l0.25_t10_basefeat", "features": "base", "reward": "fairness",
        "lam": 0.25, "tau_s": 600, "liveness_s": None, "warmstart": False}
    assert rl_config("abl_no_penalty")["lam"] == 0.0
    v2 = rl_config("v2_fair_l1_t20")
    assert (v2["features"], v2["lam"], v2["tau_s"], v2["warmstart"]) == ("fairness", 1.0, 1200, True)
    assert v2["liveness_s"] == 600 and rl_config("v2_delay")["reward"] == "delay"


def test_liveness_mask_forces_a_move_after_a_stall(net):
    from src.envs import RailDispatchEnv
    s = scenario(1)
    env = RailDispatchEnv(net, [s], features="base", liveness_s=600)
    env.reset()
    n = env.n
    steps = 0
    while env.action_masks()[n] and steps < 200:      # keep ending epochs while allowed
        env.step(n)
        steps += 1
    m = env.action_masks()
    st = env.sim.st
    assert not m[n] and m[:n].any()
    assert st.t - st.last_progress_t >= 600
    off = RailDispatchEnv(net, [s], features="base")  # default: no liveness, P3/P5 unchanged
    off.reset()
    for _ in range(steps):
        off.step(n)
    assert off.action_masks()[n]


def test_warmstart_rewards_match_the_env_and_objective(net):
    from src.fairness.warmstart import collect_demos, returns, step_rewards
    s = scenario(6)
    d = collect_demos(net, [s], "fairness", liveness_s=600, every=1)
    cfg = {"reward": "fairness", "lam": 2.0, "tau_s": 600}
    refs = {"d_ref": 200.0, "s_ref": {600: 5.0}}
    snet, restr = apply_scenario(net, s)
    res = Simulator(SimInstance.from_network(snet, restr), STUDY_SIM_CONFIG, seed=s["seed"]).run(
        FCFS("entry_time"))
    J = objective_value(snet, res.events, res.trains, res.t_end, restr, 2.0, 600, 200.0, 5.0)
    assert step_rewards(d, 0, cfg, refs).sum() == pytest.approx(-100.0 * J, rel=1e-9)
    G = returns(d, cfg, refs, 1.0)
    assert G[0] == pytest.approx(-100.0 * J, rel=1e-6)
    assert (d["acts"] < 81).all()                     # FCFS always moves a feasible train
    assert d["masks"][np.arange(len(d["acts"])), d["acts"]].all()


def test_wilcoxon_exact_and_normal_by_hand():
    from src.fairness.stats import holm, wilcoxon
    # n = 5, all positive, distinct: W+ = 15, exact two-sided p = 2 / 32
    r = wilcoxon([1, 2, 3, 4, 5])
    assert r["method"] == "exact" and r["w_plus"] == 15 and r["p"] == pytest.approx(2 / 32)
    # signs + + - + +, ranks 1..5 with rank 3 negative: W+ = 12; P(W+ >= 12) = 5/32 -> p = 10/32
    r = wilcoxon([1, 2, -3, 4, 5])
    assert r["w_plus"] == 12 and r["p"] == pytest.approx(10 / 32)
    # zeros dropped, symmetric -> p = 1
    assert wilcoxon([0, 1, -1.5, 1.5, -1])["p"] == pytest.approx(1.0)
    assert wilcoxon([0, 0])["p"] == 1.0
    # ties -> normal approximation: |d| = 1,1,2,2,... average ranks
    r = wilcoxon([1, 1, 2, 2, 3, 3, 4, 4, 5, 5])
    assert r["method"] == "normal" and r["w_plus"] == 55
    var = 10 * 11 * 21 / 24 - 5 * (8 - 2) / 48
    z = (55 - 27.5 - 0.5) / var ** 0.5
    import math
    assert r["p"] == pytest.approx(math.erfc(z / math.sqrt(2)))
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_g1_analysis_dry_run_on_validation_baselines(tmp_path):
    """Every step of experiments/p5_analysis.py on the P3 validation runs, with
    baselines standing in for the P5 groups (no P5 or test data involved)."""
    from experiments import p5_analysis as pa
    from experiments.p5_common import P4_CACHE
    if not P4_CACHE.exists():
        pytest.skip("P4 per-train cache not built (results/runs is untracked)")
    groups = {"heur_t10": ["fcfs_train_id"], "heur_t20": ["fcfs_random"], "heur_t30": ["mdf"],
              "rl_t10": ["khadilkar_rl_s0"], "rl_t20": ["khadilkar_rl_s0", "khadilkar_rl_s1"],
              "rl_t30": ["khadilkar_rl_s2"], "rl_t20_no_penalty": ["ppo_s0", "ppo_s1", "ppo_s2"],
              "heur_t20_no_wait": ["fcfs_train_id"]}
    assert pa.main("val", tmp_path, groups, [], []) == 0
    dec = json.loads((tmp_path / "g1_decision.json").read_text(encoding="utf-8"))
    assert dec["verdict_rq2"] in ("supported", "partly supported", "not supported")
    assert set(dec["meets_target_vs_ppo"]) == {"heur_t10", "heur_t20", "heur_t30", "rl_t10", "rl_t20", "rl_t30"}
    import csv
    comps = list(csv.DictReader(open(tmp_path / "comparisons.csv", encoding="utf-8")))
    assert len(comps) == 6 * 2 * 3
    abl = list(csv.DictReader(open(tmp_path / "ablations.csv", encoding="utf-8")))
    assert len(abl) == 4 * 3
    assert (tmp_path / "pareto_test.png").exists()
