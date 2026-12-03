"""Reference policies used to exercise the simulator (P1).

These are simulator test drivers, not the study's baselines (those are built
in P3 on the same interface).

Policy protocol::

    policy.reset(sim)
    policy.decide(sim) -> train index to move, or None to end the epoch

Per-train agent protocol (Khadilkar interface)::

    agent.act(sim, i) -> MOVE or HOLD
"""

from __future__ import annotations

import random

MOVE, HOLD = 0, 1

ORDERS = ("critical_first", "train_index", "random")


class _Ordered:
    def __init__(self, order: str = "critical_first", seed: int = 0):
        if order not in ORDERS:
            raise ValueError(f"unknown order {order!r}")
        self.order, self.seed = order, seed
        self.rng = random.Random(seed)

    def reset(self, sim) -> None:
        self.rng = random.Random(self.seed)

    def _pick(self, sim, cands: list[int]) -> int:
        if self.order == "critical_first":
            return min(cands, key=sim.criticality_key)
        if self.order == "train_index":
            return min(cands)
        return cands[self.rng.randrange(len(cands))]


class GreedyDispatcher(_Ordered):
    """Central dispatcher: move a guard-feasible ready train whenever there is one,
    picking among them in the given order."""

    name = "greedy_dispatcher"

    def decide(self, sim):
        feasible = sim.feasible_trains()
        return self._pick(sim, feasible) if feasible else None


class PerTrainAdapter(_Ordered):
    """Runs a per-train move/halt agent on the epoch loop: ready trains are
    taken one at a time in the given order and the agent decides for each.
    An infeasible MOVE is rejected by the guard and the train is held, as in
    the notebook (where it is penalised and reversed)."""

    def __init__(self, agent, order: str = "critical_first", seed: int = 0):
        super().__init__(order, seed)
        self.agent = agent
        self.name = f"per_train[{getattr(agent, 'name', type(agent).__name__)}]"

    def reset(self, sim) -> None:
        super().reset(sim)
        if hasattr(self.agent, "reset"):
            self.agent.reset(sim)

    def decide(self, sim):
        while True:
            ready = sim.ready_trains()
            if not ready:
                return None
            i = self._pick(sim, ready)
            if self.agent.act(sim, i) == MOVE:
                return i
            sim.hold(i, "policy_hold")


class AlwaysMove:
    """Per-train agent that always tries to move (the notebook's ``policy='greedy'``)."""

    name = "always_move"

    def act(self, sim, i):
        return MOVE


class HoldAll:
    """Never moves anything. Used to test the horizon stop."""

    name = "hold_all"

    def reset(self, sim) -> None:
        pass

    def decide(self, sim):
        return None


class ForceAll:
    """Proposes a move for every unfinished train on every epoch, ready or not.
    Used with a broken guard in mutation tests."""

    name = "force_all"

    def reset(self, sim) -> None:
        self._tried: tuple[int, set] = (-1, set())

    def decide(self, sim):
        t, tried = self._tried
        if t != sim.t:
            tried = set()
            self._tried = (sim.t, tried)
        for i in range(len(sim.inst.trains)):
            if i not in tried and not sim.st.finished[i] and sim.next_resource(i) >= 0:
                tried.add(i)
                return i
        return None
