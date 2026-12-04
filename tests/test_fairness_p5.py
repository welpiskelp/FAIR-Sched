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
    for name in ("fair_l1_t20", "fair_l0.25_t10_basefeat", "abl_no_penalty"):
        c = ppo_config_for(name)
        diff = {k for k in PPO_CONFIG if PPO_CONFIG[k] != c[k]}
        assert diff <= {"features", "reward", "selection_metric"}
        assert c["net_arch"] == PPO_CONFIG["net_arch"]
        assert c["total_timesteps"] == PPO_CONFIG["total_timesteps"]
    assert rl_config("fair_l0.25_t10_basefeat") == {
        "name": "fair_l0.25_t10_basefeat", "features": "base", "reward": "fairness",
        "lam": 0.25, "tau_s": 600}
    assert rl_config("abl_no_penalty")["lam"] == 0.0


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
