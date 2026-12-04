"""Shared helpers for the baselines (P3): live delay, the notebook objective J,
and a timing wrapper for decision runtime.

The live delay of a train at simulator time ``t`` is the delay accrued so far
under the frozen definition (docs/definitions.md §2): elapsed time since its
release minus the minimum stays it has completed (the current one counted up
to ``t``). At the end of a run it equals ``D_i`` of ``src/fairness/metrics``
(tested).
"""

from __future__ import annotations

import time
from itertools import accumulate


class DelayTracker:
    """Live delay per train for one simulator instance (prefix sums of stays)."""

    def __init__(self, inst):
        self.inst = inst
        self.prefix = [[0] + list(accumulate(tp.min_stay)) for tp in inst.trains]
        self.free_flow = [p[-1] for p in self.prefix]

    def delay(self, sim, i: int) -> int:
        st, tp = sim.st, self.inst.trains[i]
        t = st.t
        if st.finished[i]:
            return st.exited_s[i] - tp.entry_s - self.free_flow[i]
        if t <= tp.entry_s:
            return 0
        p = st.pos[i]
        if p < 0:
            return t - tp.entry_s
        entered = st.ready_since[i] - tp.min_stay[p]
        done = self.prefix[i][p] + min(tp.min_stay[p], t - entered)
        return t - tp.entry_s - done

    def total(self, sim) -> int:
        return sum(self.delay(sim, i) for i in range(len(self.inst.trains)))


def notebook_J(net: dict, events: list[dict], status: str) -> float:
    """Khadilkar (2018) Eq. 2 as the notebook computes it, in minutes: mean over
    all departures (moves and exits) of ``max(0, t_dep - due)`` / priority, with
    ``due`` the free-flow departure under rule D2 (a). ``inf`` unless completed."""
    if status != "completed":
        return float("inf")
    due, prio, n_dep = {}, {}, 0
    for tr in net["trains"]:
        stays = []
        for j, h in enumerate(tr["halt_s"]):
            stays.append(h)
            if j < len(tr["run_s"]):
                stays.append(tr["run_s"][j])
        clock, d = tr["entry_s"], []
        for s in stays:
            clock += s
            d.append(clock)
        due[tr["id"]], prio[tr["id"]] = d, tr["priority"]
        n_dep += len(stays)
    pos = {tid: -1 for tid in due}
    total = 0.0
    for e in events:
        if e["ev"] == "enter":
            pos[e["train"]] = 0
        elif e["ev"] in ("move", "exit"):
            tid = e["train"]
            total += max(0, e["t"] - due[tid][pos[tid]]) / prio[tid]
            pos[tid] += 1
    return total / n_dep / 60.0


class Timed:
    """Wraps a policy and measures wall time spent in ``decide`` (decision runtime)."""

    def __init__(self, policy):
        self.policy = policy
        self.name = getattr(policy, "name", type(policy).__name__)
        self.calls = 0
        self.seconds = 0.0

    def reset(self, sim) -> None:
        self.policy.reset(sim)

    def decide(self, sim):
        t0 = time.perf_counter()
        a = self.policy.decide(sim)
        self.seconds += time.perf_counter() - t0
        self.calls += 1
        return a
