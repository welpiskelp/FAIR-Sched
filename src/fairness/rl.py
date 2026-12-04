"""R8 fairness-aware RL (P5): the reward and the objective it optimises.

Objective (requirements R8), per run, both components normalized:

    J = mean_i(d_i) / d_ref  +  lambda * mean_i(S_i) / s_ref(tau)
    S_i = sum over the train's waiting spells of max(0, w - tau)^2 / tau^2

* ``d_i`` is the frozen normalized delay (s/section) with the D8 penalty for
  an unfinished train (2 h added to ``D_i``).
* ``W_i - tau`` in R8 is read **per waiting spell**: requirements §4 defines
  starvation as "a waiting spell with W_i > tau", and the Stage 1 target
  measures starvation per spell. Spell length excludes disruption time.
* ``d_ref`` and ``s_ref(tau)`` are the means of ``mean_i d_i`` and
  ``mean_i S_i`` of the base policy (FCFS, ``entry_time`` tie-break) over the
  **train split** (``results/p5/reward_refs.json``). So J = 1 + lambda for the
  base policy on an average train scenario, and lambda = 1 weighs a relative
  change in starvation like the same relative change in mean delay.

``FairnessReward`` is the dense form: after each env step the reward is
``-scale * (J(t) - J(t_prev))`` with J evaluated on the live delay and live
spells, and at a deadlock or horizon stop the D8 penalty of every unfinished
train. The episode return is therefore ``-scale * J`` (tested), and
``objective_value`` computes J from a finished trace with the frozen metrics.
"""

from __future__ import annotations

import json

from src.envs.rail_env import D8_PENALTY_S

from .live import LiveWaiting
from .metrics import train_metrics

REWARD_SCALE = 100.0     # episode return ~ -100 * J (about the size of the delay-only returns)


def n_sections(tp) -> int:
    return len(tp.route) // 2


class FairnessReward:
    def __init__(self, lam: float, tau_s: int, d_ref: float, s_ref: float,
                 scale: float = REWARD_SCALE, penalty_s: int = D8_PENALTY_S):
        if d_ref <= 0 or s_ref <= 0:
            raise ValueError("references must be positive")
        self.lam, self.tau_s = float(lam), int(tau_s)
        self.d_ref, self.s_ref, self.scale, self.penalty_s = d_ref, s_ref, scale, penalty_s
        self.name = f"fairness_l{lam:g}_t{tau_s // 60}"

    def components(self, env) -> tuple[float, float]:
        """(mean live d_i, mean live S_i) at the current time, no penalty."""
        sim, tr, lv = env.sim, env.tracker, self.live
        lv.update(sim)
        t, trains = sim.st.t, sim.inst.trains
        n = len(trains)
        md = sum(tr.delay(sim, i) / n_sections(trains[i]) for i in range(n)) / n
        ms = sum(lv.excess_sq(i, t, self.tau_s) for i in range(n)) / n if self.lam else 0.0
        return md, ms

    def J(self, env) -> float:
        md, ms = self.components(env)
        return md / self.d_ref + self.lam * ms / self.s_ref

    def reset(self, env) -> None:
        self.live = LiveWaiting(env.sim.inst)
        self.prev = self.J(env)

    def __call__(self, env) -> float:
        now = self.J(env)
        r = -self.scale * (now - self.prev)
        self.prev = now
        sim = env.sim
        if sim.done and sim.status != "completed":
            trains = sim.inst.trains
            pen = sum(self.penalty_s / n_sections(trains[i])
                      for i in range(len(trains)) if not sim.st.finished[i])
            r -= self.scale * pen / len(trains) / self.d_ref
        return r


def run_components(net: dict, events, trains, t_end: int, restrictions, tau_s: int,
                   penalty_s: int = D8_PENALTY_S) -> tuple[float, float]:
    """(mean d_i with the D8 penalty, mean S_i) of a finished trace, frozen metrics."""
    spells: dict = {}
    tm = train_metrics(net, events, trains, t_end, tau_s, restrictions, penalty_s=penalty_s,
                       spells_out=spells)
    md = sum(m.d for m in tm) / len(tm)
    ms = sum(sum(max(0, w - tau_s) ** 2 for w, _ in spells[m.train]) for m in tm) / tau_s ** 2 / len(tm)
    return md, ms


def objective_value(net, events, trains, t_end, restrictions, lam, tau_s, d_ref, s_ref) -> float:
    md, ms = run_components(net, events, trains, t_end, restrictions, tau_s)
    return md / d_ref + lam * ms / s_ref


def load_refs(path) -> dict:
    """{"d_ref": float, "s_ref": {tau_s: float}} from results/p5/reward_refs.json."""
    raw = json.loads(open(path, encoding="utf-8").read())
    return {"d_ref": raw["d_ref"], "s_ref": {int(k): v for k, v in raw["s_ref"].items()}}


def make_reward(cfg: dict, refs: dict) -> FairnessReward | None:
    """Reward for an RL config (``src/fairness/rl_config.py``); None = delay-only."""
    if cfg["reward"] == "delay":
        return None
    return FairnessReward(cfg["lam"], cfg["tau_s"], refs["d_ref"], refs["s_ref"][cfg["tau_s"]])

