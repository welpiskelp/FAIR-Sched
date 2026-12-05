"""Gymnasium environment over the P1 decision interface (R4, reused in P5).

One episode = one scenario run on the study configuration (``STUDY_SIM_CONFIG``).
The agent is a **central dispatcher**: each step it picks one ready,
guard-feasible train to move, or ends the decision epoch (every remaining
ready train is held until the next epoch).

* **Actions:** ``Discrete(n_trains + 1)``. Action ``k < n_trains`` moves train
  index ``k``; action ``n_trains`` ends the epoch.
* **Mask** (``action_masks()``): exactly the guard-feasible ready trains
  (``sim.feasible_trains()``), plus end-epoch, which is always allowed. So the
  agent can only propose moves the guard accepts, and it can still hold
  feasible trains (a denial, D6). An unmasked, infeasible action (only
  possible without masking, e.g. in ``check_env``) is treated as end-epoch
  and counted in ``info["invalid_actions"]``.
* **Auto-advance:** while no ready train is feasible, the env ends epochs on
  its own; the agent is only asked when it has a real choice.
* **Observation:** per train (in instance order) a fixed feature block, then
  global features; float32 in ``[-1, 1]`` (clipped). Feature sets:

  ``base``      status (released / on line / finished), direction, position
                on the line, route progress, ready, feasible, live delay,
                time left in its minimum stay, occupancy of its next
                resource and of the station beyond;
  ``fairness``  ``base`` plus current waiting spell, denials in the current
                spell and total waiting so far (R8; used in P5).
  ``age``       ``fairness`` plus the age of the newest information about the
                train and a missing-report flag (R10, P6). They come from the
                observed view (``src/faults/belief.py``); on the true
                simulator both are 0.

* **Observed state** (``obs_sim``, P6): observation and mask are computed
  from ``obs_sim``, the simulator itself unless a subclass sets a belief view
  (``src/envs/fault_env.py``); the reward always reads the true simulator.

* **Reward:** pluggable (``reward_fn``). ``DelayReward`` (delay-only, P3):
  minus the live delay accrued by all trains since the previous step, in
  units of ``scale_s``; at a deadlock or horizon stop, minus the D8 penalty
  for every unfinished train.

* **Liveness mask** (``liveness_s``, P5b; off by default, so P3/P5 are
  unchanged): end-epoch is masked while a feasible train exists and nothing
  has moved on the line (entry, move or exit) for ``liveness_s`` seconds. The
  policy must then move some feasible train of its choice. It prevents the
  stall fixed point of a deterministic policy that keeps holding (P5 finding).

Scenarios are drawn per reset from the given list with the env's seeded RNG,
or taken in order with ``cycle=True``.
"""

from __future__ import annotations

import random

import gymnasium as gym
import numpy as np

from src.baselines.common import DelayTracker
from src.data.scenarios import apply_scenario
from src.sim import STUDY_SIM_CONFIG, SimInstance, Simulator

FEATURE_SETS = ("base", "fairness", "age")
BASE_FEATURES = ("released", "on_line", "finished", "direction", "line_pos", "progress",
                 "ready", "feasible", "delay", "stay_left", "occ_next", "occ_beyond")
FAIRNESS_FEATURES = ("spell_wait", "spell_denials", "total_wait")
AGE_FEATURES = ("info_age", "overdue")
AGE_NORM_S = 600
GLOBAL_FEATURES = ("time", "n_on_line", "n_ready", "n_feasible")
DELAY_NORM_S = 4 * 3600            # live delay feature: 4 h -> 1
WAIT_NORM_S = 2 * 3600
STAY_NORM_S = 3600
DENIAL_NORM = 30
D8_PENALTY_S = 2 * 3600            # proposed D8 penalty per unfinished train (docs/baselines.md)


class DelayReward:
    """Delay-only reward: -(increase in total live delay) / scale_s."""

    name = "delay"

    def __init__(self, scale_s: float = 3600.0, penalty_s: int = D8_PENALTY_S):
        self.scale_s, self.penalty_s = scale_s, penalty_s

    def reset(self, env) -> None:
        self.prev = env.tracker.total(env.sim)

    def __call__(self, env) -> float:
        now = env.tracker.total(env.sim)
        r = -(now - self.prev) / self.scale_s
        self.prev = now
        if env.sim.done and env.sim.status != "completed":
            r -= self.penalty_s * len(env.sim.result().unfinished) / self.scale_s
        return r


class RailDispatchEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, net: dict, scenarios: list[dict], sim_config=STUDY_SIM_CONFIG,
                 features: str = "base", reward_fn=None, seed: int = 0, cycle: bool = False,
                 max_steps: int | None = None, liveness_s: int | None = None):
        if features not in FEATURE_SETS:
            raise ValueError(f"unknown feature set {features!r}")
        if not scenarios:
            raise ValueError("no scenarios")
        self.net, self.scenarios, self.cfg = net, scenarios, sim_config
        self.features, self.cycle, self.max_steps = features, cycle, max_steps
        self.liveness_s = liveness_s
        self.reward_fn = reward_fn or DelayReward()
        self._rng = random.Random(seed)
        self._k = 0
        self.n = len(net["trains"])
        self.n_feat = (len(BASE_FEATURES) + (len(FAIRNESS_FEATURES) if features != "base" else 0)
                       + (len(AGE_FEATURES) if features == "age" else 0))
        self.action_space = gym.spaces.Discrete(self.n + 1)
        self.observation_space = gym.spaces.Box(-1.0, 1.0, (self.n * self.n_feat + len(GLOBAL_FEATURES),),
                                                np.float32)
        self._insts: dict[str, tuple] = {}
        self.sim = None
        self._obs_sim = None

    @property
    def obs_sim(self):
        """What the agent observes: the simulator, or a belief view (P6)."""
        return self._obs_sim if self._obs_sim is not None else self.sim

    # ------------------------------------------------------------ episode
    def _instance(self, scen: dict):
        hit = self._insts.get(scen["id"])
        if hit is None:
            snet, restr = apply_scenario(self.net, scen)
            hit = (snet, restr, SimInstance.from_network(snet, restr))
            self._insts[scen["id"]] = hit
        return hit

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = random.Random(seed)
        if options and "scenario" in options:
            scen = options["scenario"]
        elif self.cycle:
            scen = self.scenarios[self._k % len(self.scenarios)]
            self._k += 1
        else:
            scen = self.scenarios[self._rng.randrange(len(self.scenarios))]
        self.scenario = scen
        self.snet, self.restr, inst = self._instance(scen)
        self.sim = Simulator(inst, self.cfg, seed=scen["seed"])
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
        """End epochs while no ready train is feasible (no real choice)."""
        sim = self.sim
        while not sim.done and not sim.feasible_trains():
            sim.end_epoch()
        if self.features != "base":
            self._update_waiting()

    def step(self, action):
        sim = self.sim
        a = int(action)
        self.invalid = a != self.n and a not in sim.feasible_trains()
        if a == self.n or self.invalid:
            sim.end_epoch()          # a masked action is treated as end-epoch (never with masking)
            self.invalid_actions += self.invalid
        else:
            sim.move(a)
        self._advance()
        self.steps += 1
        reward = float(self.reward_fn(self))
        terminated = sim.done
        truncated = (not terminated and self.max_steps is not None and self.steps >= self.max_steps)
        return self._obs(), reward, terminated, truncated, self._info()

    def action_masks(self) -> np.ndarray:
        m = np.zeros(self.n + 1, dtype=bool)
        feas = []
        osim = self.obs_sim
        if osim is not None and not osim.done:
            feas = osim.feasible_trains()
            for i in feas:
                m[i] = True
        m[self.n] = True
        if (self.liveness_s is not None and feas
                and osim.st.t - osim.st.last_progress_t >= self.liveness_s):
            m[self.n] = False
        return m

    def _info(self) -> dict:
        return {"scenario": self.scenario["id"], "t": self.sim.t, "status": self.sim.status,
                "invalid_action": self.invalid, "invalid_actions": self.invalid_actions}

    # ------------------------------------------------------- observation
    def _update_waiting(self) -> None:
        """Waiting spells and denials from new hold events (fairness features)."""
        ev = self.obs_sim.st.events
        idx = {tp.train_id: k for k, tp in enumerate(self.obs_sim.inst.trains)}
        for e in ev[self._seen_events:]:
            k = idx.get(e.get("train"))
            if k is None:
                continue
            if e["ev"] == "hold":
                if self._spell_start[k] is None:
                    self._spell_start[k] = e["t"]
                if e.get("feasible_at_start"):
                    self._spell_denials[k] += 1
            elif e["ev"] in ("enter", "move", "exit"):
                if self._spell_start[k] is not None:
                    self._wait[k] += e["t"] - self._spell_start[k]
                self._spell_start[k] = None
                self._spell_denials[k] = 0
        self._seen_events = len(ev)

    def _obs(self) -> np.ndarray:
        sim = self.obs_sim
        inst, st = sim.inst, sim.st
        t, n = st.t, self.n
        nst = (inst.n_resources + 1) // 2
        feas = set(sim.feasible_trains()) if not sim.done else set()
        ready = set(sim.ready_trains()) if not sim.done else set()
        F = np.zeros((n, self.n_feat), dtype=np.float32)
        for i, tp in enumerate(inst.trains):
            p = st.pos[i]
            fin = st.finished[i]
            row = F[i]
            row[0] = 1.0 if t >= tp.entry_s else 0.0
            row[1] = 1.0 if (p >= 0 and not fin) else 0.0
            row[2] = 1.0 if fin else 0.0
            row[3] = tp.direction
            r = tp.route[max(p, 0)] if not fin else tp.route[-1]
            row[4] = (r / 2) / max(1, nst - 1)
            row[5] = (p + 1) / len(tp.route) if not fin else 1.0
            row[6] = 1.0 if i in ready else 0.0
            row[7] = 1.0 if i in feas else 0.0
            row[8] = self.tracker.delay(sim, i) / DELAY_NORM_S
            row[9] = max(0, st.wake[i] - t) / STAY_NORM_S if not fin else 0.0
            if not fin and p + 1 < len(tp.route):
                nr = tp.route[p + 1]
                row[10] = len(st.occ[nr]) / max(1, inst.capacity[nr])
                if p + 2 < len(tp.route):
                    br = tp.route[p + 2]
                    row[11] = (len(st.occ[br]) + st.resv[br]) / max(1, inst.capacity[br])
            if self.features != "base":
                s0 = self._spell_start[i]
                row[12] = (t - s0) / WAIT_NORM_S if s0 is not None else 0.0
                row[13] = self._spell_denials[i] / DENIAL_NORM
                row[14] = (self._wait[i] + (t - s0 if s0 is not None else 0)) / WAIT_NORM_S
            if self.features == "age" and hasattr(sim, "info_age"):
                row[15] = sim.info_age(i) / AGE_NORM_S
                row[16] = 1.0 if sim.overdue(i) else 0.0
        g = np.array([t / max(1, sim.horizon_s),
                      sum(1 for i in range(n) if st.pos[i] >= 0 and not st.finished[i]) / n,
                      len(ready) / n, len(feas) / n], dtype=np.float32)
        return np.clip(np.concatenate([F.ravel(), g]), -1.0, 1.0)


class EnvDispatcher:
    """Runs a trained masked policy (e.g. MaskablePPO) as a simulator dispatcher,
    deterministic, with the same observation and mask as the env."""

    def __init__(self, model, env: RailDispatchEnv, name: str):
        self.model, self.env, self.name = model, env, name

    def reset(self, sim) -> None:
        e = self.env
        e.sim, e.tracker, e._obs_sim = sim, DelayTracker(sim.inst), None
        e._spell_start = [None] * e.n
        e._spell_denials = [0] * e.n
        e._wait = [0] * e.n
        e._seen_events = 0

    def decide(self, sim):
        e = self.env
        if not sim.feasible_trains():
            return None
        if e.features != "base":
            e._update_waiting()
        a, _ = self.model.predict(e._obs(), action_masks=e.action_masks(), deterministic=True)
        a = int(a)
        return None if a == e.n else a
