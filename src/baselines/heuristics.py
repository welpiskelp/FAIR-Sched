"""FCFS and MDF dispatchers (R4, plan P3). Decision D7: FCFS tie-breaks.

Both are central dispatchers on the P1 decision interface and are
work-conserving: while any ready train is guard-feasible, one is moved; the
epoch ends when none is left. They differ only in which feasible train goes
first.

* **FCFS** (first come, first served): the train that has been ready the
  longest at its current position goes first, that is, the smallest
  ``ready_since`` (for a train not yet on the line, its release time).
  Ties (same ``ready_since``) are broken by the D7 rule, fixed before any run:

  - ``train_id``: lower train ID first;
  - ``entry_time``: earlier origin release time first, then train ID;
  - ``random``: seeded random order (seed = policy seed), redrawn per decision.

* **MDF** (most delayed first): the train with the largest live delay
  (``DelayTracker``) goes first. Fixed tie-break: FCFS order, then train ID.

Priority is not used: all Konkan trains have priority 1 (RQ1).
"""

from __future__ import annotations

import random

from .common import DelayTracker

FCFS_TIEBREAKS = ("train_id", "entry_time", "random")


class FCFS:
    def __init__(self, tiebreak: str = "train_id", seed: int = 0):
        if tiebreak not in FCFS_TIEBREAKS:
            raise ValueError(f"unknown FCFS tie-break {tiebreak!r}")
        self.tiebreak, self.seed = tiebreak, seed
        self.name = f"fcfs_{tiebreak}"
        self.rng = random.Random(seed)

    def reset(self, sim) -> None:
        self.rng = random.Random(self.seed)

    def decide(self, sim):
        feas = sim.feasible_trains()
        if not feas:
            return None
        rs = sim.st.ready_since
        first = min(rs[i] for i in feas)
        tied = [i for i in feas if rs[i] == first]
        if len(tied) == 1:
            return tied[0]
        trains = sim.inst.trains
        if self.tiebreak == "train_id":
            return min(tied, key=lambda i: trains[i].train_id)
        if self.tiebreak == "entry_time":
            return min(tied, key=lambda i: (trains[i].entry_s, trains[i].train_id))
        tied.sort(key=lambda i: trains[i].train_id)
        return tied[self.rng.randrange(len(tied))]


class MDF:
    name = "mdf"

    def __init__(self):
        self.tracker = None

    def reset(self, sim) -> None:
        self.tracker = DelayTracker(sim.inst)

    def decide(self, sim):
        feas = sim.feasible_trains()
        if not feas:
            return None
        rs, trains = sim.st.ready_since, sim.inst.trains
        return min(feas, key=lambda i: (-self.tracker.delay(sim, i), rs[i], trains[i].train_id))
