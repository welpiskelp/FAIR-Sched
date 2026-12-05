"""The dispatcher's view of the line under observation faults (R9, R10; P6).

``BeliefView`` has the read interface of ``Simulator`` (``st``, ``inst``,
``ready_trains``, ``feasible_trains``, ``check``, ...), so every P3/P5 policy
(FCFS, MDF, the R7 heuristic, the RL dispatchers) runs on it unchanged. Its
state is built only from:

* the static timetable (routes, minimum stays, release times) and the
  scenario's restrictions, which are planned and known in advance;
* the dispatcher's own bookkeeping: the clock, which trains it held or
  commanded in the current decision epoch (a commanded train is not
  proposed again for ``hold_step_s``);
* the messages received through the channel (``src/faults/channel.py``).

The dispatcher gets **no acknowledgement** of a command: whether a move
happened is learned from the event message, as in centralized traffic
control. (With command acknowledgements, or by trusting its own commands,
the dispatcher would know the true state exactly in this simulator, because
every movement is a commanded move or a timetabled exit: mode ``cmdlog``
shows this and is used only as a check.)

Its feasibility checks use the same guard rules on the *believed* state, so
the policy may propose moves the true guard refuses (counted, R10).

Modes
-----
``naive``      every received message is taken as the current truth, in the
               order received: a late, duplicated or overtaken message can
               move a train backwards in the view, and a train whose exit
               message is lost stays on the line until a position report.
``estimator``  R10 timetable dead reckoning: messages are applied only if
               newer than what is known (per-train sequence numbers;
               duplicates and overtaken messages are dropped); a train
               believed at its destination is taken off the line when its
               timetabled minimum stay there ends, without waiting for the
               exit message; position reports repair missed events.
``cmdlog``     ``estimator`` plus the dispatcher's own commands taken as
               executed (check only; equals the true state, tested).

Age features (for the age-aware policy, R10): ``info_age(i)`` is the age of
the newest information about train *i* (event or report time), and
``overdue(i)`` is 1 when no message about a released train has been received
for more than a report period plus 60 s (a report went missing).
"""

from __future__ import annotations

import random

from src.sim.guard import Guard
from src.sim.simulator import RUNNING, SimState, Simulator

from .channel import ENTER, EXIT, EXITED, HEARTBEAT_S, MOVE, NOT_ENTERED, REPORT, Message

MODES = ("naive", "estimator", "cmdlog")
OVERDUE_SLACK_S = 60


class BeliefView(Simulator):
    def __init__(self, inst, config, mode: str = "naive", seed: int = 0):
        if mode not in MODES:
            raise ValueError(f"unknown observation mode {mode!r}")
        self.inst, self.cfg, self.seed, self.mode = inst, config, seed, mode
        self.guard = Guard(config.reservation, config.headway_s, config.gridlock_check)
        last_entry = max((tp.entry_s for tp in inst.trains), default=0)
        self.horizon_s = config.horizon_s if config.horizon_s is not None else last_entry + 72 * 3600
        n, nres = len(inst.trains), inst.n_resources
        entry = [tp.entry_s for tp in inst.trains]
        self.st = SimState(
            t=min(entry, default=0), pos=[-1] * n, wake=list(entry), ready_since=list(entry),
            finished=[False] * n, entered_s=[None] * n, exited_s=[None] * n,
            occ=[[] for _ in range(nres)], released=[[] for _ in range(nres)],
            released_dir=[[] for _ in range(nres)], resv=[0] * nres, held_resv=[-1] * n,
            rng=random.Random(seed),
            counters={"epochs": 0, "moves": 0, "entries": 0, "exits": 0, "holds": 0,
                      "rejections": 0, "denials": 0})
        self.seq = [0] * n                       # newest event sequence number applied
        self.info_t = list(entry)                # time stamp of the newest information
        self.last_rx = list(entry)               # receipt time of the last message
        self.pos_of = [{r: p for p, r in enumerate(tp.route)} for tp in inst.trains]
        self.ended = False
        self.n_applied = self.n_ignored = self.n_corrections = self.n_dead_reckoned = 0

    # ---------------------------------------------------------- interface
    @property
    def done(self) -> bool:
        return self.ended

    @property
    def status(self) -> str:
        return "ended" if self.ended else RUNNING

    def info_age(self, i: int) -> int:
        return max(0, self.st.t - self.info_t[i])

    def overdue(self, i: int) -> bool:
        t = self.st.t
        return t >= self.inst.trains[i].entry_s and t - self.last_rx[i] > HEARTBEAT_S + OVERDUE_SLACK_S

    # ------------------------------------------------------------ epochs
    def begin_epoch(self, t: int) -> None:
        """A new decision epoch of the true simulator at time ``t`` (the
        dispatcher knows the clock). Mirrors ``Simulator._begin_epoch``."""
        st = self.st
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
        if self.mode != "naive":
            for i in range(len(st.pos)):
                self._dead_reckon_exit(i)

    def note_ready_all(self) -> None:
        for i in self.ready_trains():
            self._note_ready(i)

    def end_epoch_holds(self) -> None:
        """Hold every remaining (believed) ready train, as ``Simulator.end_epoch``."""
        st = self.st
        for i in self.ready_trains():
            self._note_ready(i)
            ok, reason, _ = self.guard.check(self.inst, st, i, st.t)
            self._hold(i, "policy_hold" if ok else reason, feasible=ok)

    def mark_commanded(self, i: int) -> None:
        """The dispatcher sent a move command for train i: it is not proposed
        again until the next hold step (or until a message about it arrives)."""
        st = self.st
        st.decided.add(i)
        st.wake[i] = st.t + self.cfg.hold_step_s

    # ---------------------------------------------------------- messages
    def receive(self, msgs: list[Message], now: int) -> None:
        for m in msgs:
            self.last_rx[m.train] = now
            self._apply(m)

    def _apply(self, m: Message) -> None:
        i, st = m.train, self.st
        if m.kind == REPORT:
            self._apply_report(m)
            return
        if self.mode != "naive" and m.seq <= self.seq[i]:
            self.n_ignored += 1                  # duplicate or overtaken
            return
        self.n_applied += 1
        if self.mode == "naive":
            self.info_t[i] = m.t
        else:
            self.info_t[i] = max(self.info_t[i], m.t)
        self.seq[i] = m.seq if self.mode == "naive" else max(self.seq[i], m.seq)
        if m.kind == EXIT:
            self._exit_at(i, m.t, m.from_res)
            return
        self._place(i, m.pos, m.t, m.from_res if m.kind == MOVE else -1, m.kind, progress_t=m.t)

    def _apply_report(self, m: Message) -> None:
        i, st = m.train, self.st
        same = ((m.pos == EXITED and st.finished[i])
                or (m.pos != EXITED and not st.finished[i] and st.pos[i] == m.pos))
        if self.mode == "naive":
            self.info_t[i] = m.t
            if same:
                return
            self.seq[i] = m.seq
        else:
            if m.seq < self.seq[i]:
                self.n_ignored += 1              # older than what is known
                return
            self.info_t[i] = max(self.info_t[i], m.t)
            if m.seq == self.seq[i] or same:
                return
            self.seq[i] = m.seq
        self.n_corrections += 1
        if m.pos == EXITED:
            self._exit_at(i, m.arrival, -1)
        elif m.pos == NOT_ENTERED:
            self._place(i, NOT_ENTERED, self.inst.trains[i].entry_s, -1, REPORT, progress_t=None)
        else:
            self._place(i, m.pos, m.arrival, -1, REPORT, progress_t=m.arrival)

    def apply_own_command(self, i: int) -> None:
        """``cmdlog`` mode only: take the dispatcher's command as executed now."""
        st = self.st
        p = st.pos[i]
        plan = self.inst.trains[i]
        from_res = plan.route[p] if p >= 0 else -1
        self.seq[i] += 1
        self.info_t[i] = st.t
        self._place(i, p + 1, st.t, from_res, ENTER if p < 0 else MOVE, progress_t=st.t)

    # ----------------------------------------------------------- updates
    def _place(self, i: int, p_new: int, t_arr: int, from_res: int, kind: str, progress_t) -> None:
        """Put train i at route position p_new (arrived at t_arr). Mirrors the
        state changes of ``Simulator._commit`` for a normal move; also used to
        correct the view from a report or a message about a later event."""
        st, plan = self.st, self.inst.trains[i]
        if st.finished[i]:                      # naive view: a stale message revives a train
            st.finished[i] = False
            st.exited_s[i] = None
        p_old = st.pos[i]
        if p_old >= 0:
            r_old = plan.route[p_old]
            if i in st.occ[r_old]:
                st.occ[r_old].remove(i)
        if from_res >= 0:
            st.released[from_res].append(t_arr)
            st.released_dir[from_res].append(plan.direction)
        if st.held_resv[i] >= 0:
            b = st.held_resv[i]
            st.resv[b] = max(0, st.resv[b] - 1)
            st.held_resv[i] = -1
        if p_new < 0:
            st.pos[i] = -1
            st.wake[i] = st.ready_since[i] = plan.entry_s
            st.entered_s[i] = None
        else:
            nr = plan.route[p_new]
            st.occ[nr].append(i)
            if self.cfg.reservation and self.inst.is_section(nr) and p_new + 1 < len(plan.route):
                b = plan.route[p_new + 1]
                st.resv[b] += 1
                st.held_resv[i] = b
            st.pos[i] = p_new
            st.wake[i] = st.ready_since[i] = t_arr + plan.min_stay[p_new]
            if p_new == 0:
                st.entered_s[i] = t_arr
        st.decided.discard(i)
        st.start_feasible.pop(i, None)
        if progress_t is not None:
            st.last_progress_t = max(st.last_progress_t, progress_t)
        if p_new >= 0:                          # "pos": LiveWaiting reads it (corrections can jump)
            st.events.append({"t": t_arr, "ev": kind if kind in (ENTER, MOVE) else MOVE,
                              "train": plan.train_id, "pos": p_new, "correction": kind == REPORT})
        if p_new >= 0 and p_new == len(plan.route) - 1 and self.mode != "naive":
            self._dead_reckon_exit(i)
        if not st.finished[i]:
            self._note_ready(i)

    def _dead_reckon_exit(self, i: int) -> None:
        st, plan = self.st, self.inst.trains[i]
        if (not st.finished[i] and st.pos[i] == len(plan.route) - 1 and st.wake[i] <= st.t):
            self.seq[i] += 1                     # the exit event that must have happened
            self.n_dead_reckoned += 1
            self._exit_at(i, st.wake[i], plan.route[-1])

    def _exit_at(self, i: int, t_x: int, from_res: int) -> None:
        """Train i left the line at t_x (mirrors ``Simulator._exit``)."""
        st, plan = self.st, self.inst.trains[i]
        if st.finished[i]:
            return
        p = st.pos[i]
        if p >= 0:
            r = plan.route[p]
            if i in st.occ[r]:
                st.occ[r].remove(i)
        rel = from_res if from_res >= 0 else (plan.route[p] if p >= 0 else -1)
        if rel >= 0:
            st.released[rel].append(t_x)
            st.released_dir[rel].append(plan.direction)
        if st.held_resv[i] >= 0:
            b = st.held_resv[i]
            st.resv[b] = max(0, st.resv[b] - 1)
            st.held_resv[i] = -1
        st.pos[i] = len(plan.route) - 1
        st.finished[i] = True
        st.exited_s[i] = t_x
        st.decided.discard(i)
        st.last_progress_t = max(st.last_progress_t, t_x)
        st.events.append({"t": t_x, "ev": "exit", "train": plan.train_id})
