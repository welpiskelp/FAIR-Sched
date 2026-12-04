"""Plain-Python event-driven simulator (R2). No SimPy.

Clock: integer seconds (decision D5). Data times in minutes are converted
when the network description is built.

Model
-----
* Resources alternate station / section along a linear line. A resource
  holds at most ``capacity`` trains (sections: 1 track, shared by both
  directions). Restrictions lower the capacity during a time window
  (``capacity == 0`` is a closure). Trains already inside are not evicted.
* A train enters its origin station no earlier than ``entry_s``, stays at
  least ``min_stay`` on every resource (D2 run time on sections, min halt at
  stations), then moves to the next resource of its route. After its stay at
  the destination station it leaves the line automatically.
* A released track stays blocked for ``headway_s`` (the notebook's 1-minute
  safety margin).

Decision epochs and the decision interface
------------------------------------------
Every train has a wake-up time (entry time, end of minimum stay, or end of a
hold). A decision epoch is the earliest pending wake-up time ``t``. At an
epoch the simulator first processes automatic exits, then exposes the
*ready* trains (awake, not yet decided in this epoch). A policy then calls,
any number of times:

* ``move(i)``: propose moving train *i* into its next resource. The guard
  validates it; an accepted move is committed at once, a rejected move is
  logged with its reason code and the train is held.
* ``hold(i)``: hold train *i* until ``t + hold_step_s``.
* ``end_epoch()``: hold every remaining ready train and advance.

A train that reaches a resource with zero minimum stay (a pass-through
station) is ready again in the same epoch.

Both interfaces run on this loop: a central dispatcher picks one train at a
time among the ready ones (``policies.GreedyDispatcher``), and a per-train
move/halt agent is asked train by train in a fixed order
(``policies.PerTrainAdapter``, the Khadilkar interface).

Every hold is logged with the guard's verdict at that moment
(``feasible``, ``reason``) and whether the train was guard-feasible when it
first became ready in the epoch (``feasible_at_start``). Denials (D6) are
derived from these records in P2.

Deadlock detection
------------------
``deadlock_patience`` (``Konkan.cnf``: 100) is the number of consecutive
decision epochs in which nothing moved (no entry, move or exit) and no ready
train had a guard-feasible move. Epochs while a restriction window is active
do not count, so a long closure is not mistaken for a deadlock. With the
default 60-s hold step, 100 epochs is 100 simulated minutes without any
possible movement. On detection the run stops with status ``deadlock`` and
all unfinished trains are reported. A run that reaches ``horizon_s`` stops
with status ``horizon``. Nothing is ever dropped silently.
"""

from __future__ import annotations

import copy
import json
import random
from dataclasses import asdict, dataclass, field

from .guard import OK, Guard
from .instance import SimInstance

TRACE_SCHEMA_VERSION = "1.0"

RUNNING, COMPLETED, DEADLOCK, HORIZON = "running", "completed", "deadlock", "horizon"


@dataclass(frozen=True)
class SimConfig:
    reservation: bool = True        # D4 as settled in P1 (slot reservation)
    gridlock_check: bool = False        # D4 as revised in P2 (see STUDY_SIM_CONFIG)
    headway_s: int = 60
    hold_step_s: int = 60
    deadlock_patience: int = 100    # epochs, from the .cnf
    horizon_s: int | None = None    # default: last entry + 72 h


# Configuration for every study run from P2 on (D4 revised in P2): the
# notebook's slot reservation plus the stuck-train (knot) check. The plain
# ``SimConfig()`` default keeps the P1 rule so P1 results stay reproducible.
STUDY_SIM_CONFIG = SimConfig(reservation=True, gridlock_check=True)


@dataclass
class SimState:
    t: int
    pos: list[int]              # index in route; -1 = not yet on the line
    wake: list[int]
    ready_since: list[int]      # time the train last became ready (critical-first tie-break)
    finished: list[bool]
    entered_s: list[int | None]
    exited_s: list[int | None]
    occ: list[list[int]]        # occupants per resource
    released: list[list[int]]   # release times per resource (headway)
    released_dir: list[list[int]]  # direction of the train that left, same order (state features only)
    resv: list[int]             # reserved slots per resource
    held_resv: list[int]        # resource reserved by train i, or -1
    decided: set[int] = field(default_factory=set)   # held in this epoch
    moved: set[int] = field(default_factory=set)     # moved in this epoch
    start_feasible: dict[int, bool] = field(default_factory=dict)
    progress: bool = False
    any_feasible_hold: bool = False
    stall: int = 0
    last_progress_t: int = 0
    status: str = RUNNING
    events: list[dict] = field(default_factory=list)
    counters: dict[str, int] = field(default_factory=dict)
    rng: random.Random = field(default_factory=random.Random)


class Simulator:
    def __init__(self, inst: SimInstance, config: SimConfig = SimConfig(),
                 guard: Guard | None = None, seed: int = 0):
        self.inst = inst
        self.cfg = config
        self.guard = guard if guard is not None else Guard(config.reservation, config.headway_s,
                                                             config.gridlock_check)
        self.seed = seed
        last_entry = max((tp.entry_s for tp in inst.trains), default=0)
        self.horizon_s = config.horizon_s if config.horizon_s is not None else last_entry + 72 * 3600
        self.reset()

    # ------------------------------------------------------------------ setup
    def reset(self) -> None:
        n, nres = len(self.inst.trains), self.inst.n_resources
        entry = [tp.entry_s for tp in self.inst.trains]
        self.st = SimState(
            t=min(entry, default=0), pos=[-1] * n, wake=list(entry), ready_since=list(entry),
            finished=[False] * n, entered_s=[None] * n, exited_s=[None] * n,
            occ=[[] for _ in range(nres)], released=[[] for _ in range(nres)],
            released_dir=[[] for _ in range(nres)],
            resv=[0] * nres, held_resv=[-1] * n, rng=random.Random(self.seed),
            counters={"epochs": 0, "moves": 0, "entries": 0, "exits": 0, "holds": 0,
                      "rejections": 0, "denials": 0},
        )
        if n == 0:
            self.st.status = COMPLETED
            return
        self._begin_epoch()

    def copy(self) -> "Simulator":
        """Independent copy: same instance and guard, deep-copied state and RNG."""
        new = copy.copy(self)
        new.st = copy.deepcopy(self.st)
        return new

    # ------------------------------------------------------------- read API
    @property
    def t(self) -> int:
        return self.st.t

    @property
    def done(self) -> bool:
        return self.st.status != RUNNING

    @property
    def status(self) -> str:
        return self.st.status

    def train_id(self, i: int) -> int:
        return self.inst.trains[i].train_id

    def is_ready(self, i: int) -> bool:
        st = self.st
        return (not st.finished[i] and st.wake[i] <= st.t and i not in st.decided
                and st.pos[i] < len(self.inst.trains[i].route) - 1)

    def ready_trains(self) -> list[int]:
        """Trains awaiting a decision in the current epoch, by index."""
        if self.done:
            return []
        return [i for i in range(len(self.inst.trains)) if self.is_ready(i)]

    def check(self, i: int) -> tuple[bool, str]:
        ok, reason, _ = self.guard.check(self.inst, self.st, i, self.st.t)
        return ok, reason

    def feasible_trains(self) -> list[int]:
        return [i for i in self.ready_trains() if self.check(i)[0]]

    def current_resource(self, i: int) -> int:
        p = self.st.pos[i]
        return self.inst.trains[i].route[p] if p >= 0 else -1

    def next_resource(self, i: int) -> int:
        p, route = self.st.pos[i], self.inst.trains[i].route
        return route[p + 1] if p + 1 < len(route) else -1

    def criticality_key(self, i: int) -> tuple:
        """Critical-first order (Khadilkar 2017, as in the notebook): fewest free
        tracks at the current resource first (trains not yet on the line last),
        then priority value, then the time it became ready, then index."""
        r = self.current_resource(i)
        free = 10 ** 6 if r < 0 else self.inst.capacity[r] - len(self.st.occ[r])
        return (free, self.inst.trains[i].priority, self.st.ready_since[i], i)

    # ------------------------------------------------------------ actions
    def move(self, i: int) -> tuple[bool, str]:
        """Propose moving train i into its next resource. Returns (accepted, reason)."""
        if self.done:
            raise RuntimeError("simulation has ended")
        st, t = self.st, self.st.t
        self._note_ready(i)
        ok, reason, beyond = self.guard.check(self.inst, st, i, t)
        if not ok:
            st.counters["rejections"] += 1
            key = f"rejected_{reason}"
            st.counters[key] = st.counters.get(key, 0) + 1
            st.events.append({"t": t, "ev": "reject", "train": self.train_id(i),
                              "to": self._name(self.next_resource(i)), "reason": reason})
            if self.is_ready(i):
                self._hold(i, reason, feasible=False)
            return False, reason
        self._commit(i, beyond)
        return True, OK

    def hold(self, i: int, reason: str = "policy_hold") -> None:
        if self.done or not self.is_ready(i):
            return
        self._note_ready(i)
        ok, guard_reason, _ = self.guard.check(self.inst, self.st, i, self.st.t)
        self._hold(i, reason if ok else guard_reason, feasible=ok)

    def end_epoch(self) -> None:
        if self.done:
            return
        st = self.st
        for i in self.ready_trains():
            self._note_ready(i)
            ok, reason, _ = self.guard.check(self.inst, st, i, st.t)
            self._hold(i, "policy_hold" if ok else reason, feasible=ok)
        if st.progress:
            st.stall = 0
        elif not st.any_feasible_hold and not self.inst.restriction_active(st.t):
            st.stall += 1
        if st.stall >= self.cfg.deadlock_patience:
            st.status = DEADLOCK
            st.events.append({"t": st.t, "ev": "deadlock", "since": st.last_progress_t,
                              "unfinished": [self.train_id(i) for i in range(len(st.pos))
                                             if not st.finished[i]]})
            return
        self._begin_epoch()

    def run(self, policy) -> "SimResult":
        policy.reset(self)
        while not self.done:
            a = policy.decide(self)
            if a is None:
                self.end_epoch()
            else:
                self.move(a)
        return self.result()

    # ------------------------------------------------------------ internals
    def _name(self, r: int) -> str | None:
        return self.inst.resource_names[r] if r >= 0 else None

    def _note_ready(self, i: int) -> None:
        st = self.st
        if i not in st.start_feasible and self.is_ready(i):
            st.start_feasible[i] = self.guard.check(self.inst, st, i, st.t)[0]

    def _hold(self, i: int, reason: str, feasible: bool) -> None:
        st = self.st
        st.decided.add(i)
        st.wake[i] = st.t + self.cfg.hold_step_s
        st.counters["holds"] += 1
        fs = st.start_feasible.get(i, feasible)
        if fs:
            st.counters["denials"] += 1
        if feasible:
            st.any_feasible_hold = True
        st.events.append({"t": st.t, "ev": "hold", "train": self.train_id(i),
                          "at": self._name(self.current_resource(i)), "reason": reason,
                          "feasible": feasible, "feasible_at_start": fs})

    def _release(self, i: int, r: int) -> None:
        st = self.st
        st.occ[r].remove(i)
        st.released[r].append(st.t)
        st.released_dir[r].append(self.inst.trains[i].direction)

    def _commit(self, i: int, beyond: int) -> None:
        st, t, plan = self.st, self.st.t, self.inst.trains[i]
        p = st.pos[i]
        nr = plan.route[p + 1]
        cur = plan.route[p] if p >= 0 else -1
        if cur >= 0:
            self._release(i, cur)
        if st.held_resv[i] == nr:
            st.resv[nr] -= 1
            st.held_resv[i] = -1
        st.occ[nr].append(i)
        if beyond >= 0:
            st.resv[beyond] += 1
            st.held_resv[i] = beyond
        st.pos[i] = p + 1
        st.wake[i] = st.ready_since[i] = t + plan.min_stay[p + 1]
        st.moved.add(i)
        st.progress = True
        st.last_progress_t = t
        if cur < 0:
            st.entered_s[i] = t
            st.counters["entries"] += 1
            st.events.append({"t": t, "ev": "enter", "train": plan.train_id,
                              "to": self._name(nr)})
        else:
            st.counters["moves"] += 1
            st.events.append({"t": t, "ev": "move", "train": plan.train_id,
                              "from": self._name(cur), "to": self._name(nr),
                              "reserve": self._name(beyond)})
        # Feasibility at the start of readiness refers to the move just made;
        # a train that is ready again (zero stay) gets a fresh record.
        st.start_feasible.pop(i, None)
        if p + 1 == len(plan.route) - 1 and st.wake[i] <= t:
            self._exit(i)
        else:
            self._note_ready(i)

    def _exit(self, i: int) -> None:
        st, plan = self.st, self.inst.trains[i]
        r = plan.route[-1]
        self._release(i, r)
        st.finished[i] = True
        st.exited_s[i] = st.t
        st.progress = True
        st.last_progress_t = st.t
        st.counters["exits"] += 1
        st.events.append({"t": st.t, "ev": "exit", "train": plan.train_id,
                          "from": self._name(r)})

    def _begin_epoch(self) -> None:
        st = self.st
        while True:
            pending = [st.wake[i] for i in range(len(st.pos)) if not st.finished[i]]
            if not pending:
                st.status = COMPLETED
                return
            t = min(pending)
            if t > self.horizon_s:
                st.status = HORIZON
                st.events.append({"t": st.t, "ev": "horizon", "horizon_s": self.horizon_s})
                return
            st.t = t
            st.decided, st.moved, st.start_feasible = set(), set(), {}
            st.progress = st.any_feasible_hold = False
            st.counters["epochs"] += 1
            h = self.cfg.headway_s
            for r, rel in enumerate(st.released):
                if rel:
                    keep = [k for k, x in enumerate(rel) if x + h > t]
                    if len(keep) < len(rel):
                        st.released[r] = [rel[k] for k in keep]
                        st.released_dir[r] = [st.released_dir[r][k] for k in keep]
            for i in range(len(st.pos)):
                plan = self.inst.trains[i]
                if (not st.finished[i] and st.pos[i] == len(plan.route) - 1
                        and st.wake[i] <= t):
                    self._exit(i)
            ready = self.ready_trains()
            if ready:
                for i in ready:
                    self._note_ready(i)
                return
            # Only exits happened at this time: the epoch is over.
            st.stall = 0 if st.progress else st.stall
            if all(st.finished):
                st.status = COMPLETED
                return

    # ------------------------------------------------------------- output
    def train_summary(self) -> list[dict]:
        st, out = self.st, []
        for i, plan in enumerate(self.inst.trains):
            if st.finished[i]:
                status = "finished"
            elif st.pos[i] < 0:
                status = "not_entered"
            else:
                status = "unfinished"
            out.append({"train": plan.train_id, "status": status,
                        "entered_s": st.entered_s[i], "exited_s": st.exited_s[i],
                        "last_resource": self._name(self.current_resource(i))})
        return out

    def result(self) -> "SimResult":
        return SimResult(instance=self.inst.name, seed=self.seed, config=asdict(self.cfg),
                         guard=type(self.guard).__name__, status=self.st.status, t_end=self.st.t,
                         events=list(self.st.events), trains=self.train_summary(),
                         counters=dict(sorted(self.st.counters.items())))


@dataclass
class SimResult:
    instance: str
    seed: int
    config: dict
    guard: str
    status: str
    t_end: int
    events: list[dict]
    trains: list[dict]
    counters: dict[str, int]

    @property
    def unfinished(self) -> list[int]:
        return [x["train"] for x in self.trains if x["status"] != "finished"]

    def trace_lines(self, policy: str = "") -> list[str]:
        """Trace as JSON lines (schema: docs/simulator.md). Deterministic byte for byte."""
        dump = lambda o: json.dumps(o, sort_keys=True, separators=(",", ":"))  # noqa: E731
        lines = [dump({"rec": "header", "schema": TRACE_SCHEMA_VERSION, "instance": self.instance,
                       "seed": self.seed, "config": self.config, "guard": self.guard,
                       "policy": policy, "time_unit": "s", "label": "simulation, synthetic"})]
        lines += [dump({"rec": "event", **e}) for e in self.events]
        lines += [dump({"rec": "train", **x}) for x in self.trains]
        lines.append(dump({"rec": "end", "status": self.status, "t_end": self.t_end,
                           "counters": self.counters}))
        return lines

    def trace_bytes(self, policy: str = "") -> bytes:
        return ("\n".join(self.trace_lines(policy)) + "\n").encode("utf-8")

    def write_trace(self, path, policy: str = "") -> None:
        with open(path, "wb") as fh:
            fh.write(self.trace_bytes(policy))
