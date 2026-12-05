"""Gymnasium env with observation faults (P6, R9/R10): the age-aware RL.

Same actions, rewards and episode structure as ``RailDispatchEnv``, but the
agent observes a ``BeliefView`` fed through the faulty channel
(``src/faults/``): observation, action mask and liveness rule come from the
view; the reward (and the episode end) from the true simulator. A command for
a train whose view is stale does nothing on the line (``FaultSession``).

Each episode draws its fault level uniformly from ``levels`` (names of
``E5_LEVELS``) with the env's seeded RNG; the channel seed is drawn from it
too. ``options={"scenario": s, "level": name}`` fixes both (evaluation; the
channel seed is then ``fault_seed(scenario seed, level)``, as in E5).

The auto-advance rule reads the view: the env ends epochs on its own while
no train is feasible *in the view*.
"""

from __future__ import annotations

from src.baselines.common import DelayTracker
from src.faults.channel import E5_LEVELS, fault_seed
from src.faults.session import FaultSession
from src.sim import Simulator

from .rail_env import RailDispatchEnv


class FaultyDispatchEnv(RailDispatchEnv):
    def __init__(self, net: dict, scenarios: list[dict], levels=tuple(E5_LEVELS), mode: str = "estimator",
                 **kw):
        super().__init__(net, scenarios, **kw)
        self.levels, self.mode = tuple(levels), mode

    def reset(self, *, seed=None, options=None):
        import random
        if seed is not None:
            self._rng = random.Random(seed)
        options = dict(options or {})
        if "scenario" in options:
            scen = options["scenario"]
        elif self.cycle:
            scen = self.scenarios[self._k % len(self.scenarios)]
            self._k += 1
        else:
            scen = self.scenarios[self._rng.randrange(len(self.scenarios))]
        if "level" in options:
            level = options["level"]
            ch_seed = fault_seed(scen["seed"], level)
        else:
            level = self.levels[self._rng.randrange(len(self.levels))]
            ch_seed = self._rng.getrandbits(63)
        self.scenario, self.level = scen, level
        self.snet, self.restr, inst = self._instance(scen)
        self.sim = Simulator(inst, self.cfg, seed=scen["seed"])
        self.session = FaultSession(self.sim, E5_LEVELS[level], self.mode, ch_seed)
        self._obs_sim = self.session.view
        self.tracker = DelayTracker(inst)
        self.steps = 0
        self.invalid, self.invalid_actions = False, 0
        self._spell_start = [None] * self.n
        self._spell_denials = [0] * self.n
        self._wait = [0] * self.n
        self._seen_events = 0
        self.reward_fn.reset(self)
        self._advance()
        return self._obs(), self._info()

    def _advance(self) -> None:
        view = self.session.view
        while not self.sim.done and not view.feasible_trains():
            self.session.end_epoch()
        if self.features != "base":
            self._update_waiting()

    def step(self, action):
        a = int(action)
        view = self.session.view
        self.invalid = a != self.n and a not in view.feasible_trains()
        if a == self.n or self.invalid:
            self.session.end_epoch()
            self.invalid_actions += self.invalid
        else:
            self.session.command(a)
        self._advance()
        self.steps += 1
        reward = float(self.reward_fn(self))
        terminated = self.sim.done
        truncated = (not terminated and self.max_steps is not None and self.steps >= self.max_steps)
        return self._obs(), reward, terminated, truncated, self._info()

    def _info(self) -> dict:
        out = super()._info()
        out["level"] = self.level
        return out
