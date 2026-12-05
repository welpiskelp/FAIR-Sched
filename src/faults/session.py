"""R9 wrapper: runs a dispatcher on the belief view of a true simulator (P6).

``FaultSession`` sits between the simulator and the policy. The policy is
called with the ``BeliefView`` (never the simulator) and answers with a train
to move or ``None`` (end the epoch), as on the P1 interface. The session:

1. turns a command into a move **to the next resource in the view**. If the
   train is not ready there in truth, or its true next resource is another
   one (the view is stale), nothing happens on the line (a *stale command*,
   counted). Otherwise the simulator's ``move`` is called and the true guard
   decides (a refused move is a *guard rejection*, counted; R10: these are
   diagnostics, not safety results);
2. ends the epoch on the simulator when the policy has no believed-feasible
   train left: the view first records its own holds, then the simulator
   holds every truly ready train left and advances;
3. after every simulator call, sends a message for each new physical event
   and the position reports that fall due (in time order), through the faulty
   channel, and delivers to the view what has arrived by the current time.
   The simulator can pass over times at which only exits happen; their exit
   messages and the reports after them are still sent in time order.

The simulator is only ever driven through ``move`` and ``end_epoch``, so the
wrapper cannot alter physics: under a fixed command sequence the trajectory
is identical (tested); with all faults at zero the view equals the true
state and the trace is byte-identical to the unwrapped run (tested).
"""

from __future__ import annotations

from .belief import BeliefView
from .channel import (ENTER, EXIT, EXITED, HEARTBEAT_S, MOVE, NOT_ENTERED, REPORT, Channel,
                      FaultConfig, Message)


class FaultSession:
    def __init__(self, sim, faults: FaultConfig, mode: str, channel_seed: int):
        self.sim, self.faults, self.mode = sim, faults, mode
        self.view = BeliefView(sim.inst, sim.cfg, mode, seed=sim.seed)
        self.channel = Channel(faults, channel_seed)
        inst = sim.inst
        self.n = len(inst.trains)
        self.idx = {tp.train_id: k for k, tp in enumerate(inst.trains)}
        self.rid = {name: r for r, name in enumerate(inst.resource_names)}
        self.ev_seq = [0] * self.n
        self.ev_seen = 0
        self.epochs_seen = -1
        self.tr_pos, self.tr_arr, self.tr_fin = [-1] * self.n, [-1] * self.n, [False] * self.n
        self.next_report = -(-sim.st.t // HEARTBEAT_S) * HEARTBEAT_S
        self.c = {"commands": 0, "stale_commands": 0, "guard_rejections": 0, "epochs": 0,
                  "belief_pos_errors": 0, "belief_checks": 0}
        self._sync()

    # ------------------------------------------------------------ driving
    def command(self, i: int, target_pos: int | None = None) -> bool:
        """Command train i to its next resource in the view (or ``target_pos``,
        tests only). Returns True if the train moved."""
        sim, view = self.sim, self.view
        p_view = view.st.pos[i] + 1 if target_pos is None else target_pos
        self.c["commands"] += 1
        view.mark_commanded(i)
        moved = False
        if (not sim.done and sim.is_ready(i) and sim.st.pos[i] + 1 == p_view):
            ok, _ = sim.move(i)
            moved = ok
            if not ok:
                self.c["guard_rejections"] += 1
        else:
            self.c["stale_commands"] += 1
        if self.mode == "cmdlog":
            view.apply_own_command(i)
        self._sync()
        return moved

    def end_epoch(self) -> None:
        self.view.end_epoch_holds()
        self.sim.end_epoch()
        self._sync()

    def run(self, policy):
        policy.reset(self.view)
        while not self.sim.done:
            a = policy.decide(self.view)
            if a is None:
                self.end_epoch()
            else:
                self.command(a)
        return self.sim.result()

    # ----------------------------------------------------------- channel
    def _reports_before(self, x: int) -> None:
        """Position reports for every report time s < x not yet sent. They are
        sent in event order: a report at s follows every event at time <= s
        and precedes every later one, and carries the true status after the
        events up to s (``self.tr_*``, built from the trace)."""
        trains = self.sim.inst.trains
        while self.next_report < x:
            s = self.next_report
            for i, tp in enumerate(trains):
                if tp.entry_s <= s:
                    if self.tr_fin[i]:
                        pos, arr = EXITED, self.tr_arr[i]
                    elif self.tr_pos[i] < 0:
                        pos, arr = NOT_ENTERED, -1
                    else:
                        pos, arr = self.tr_pos[i], self.tr_arr[i]
                    self.channel.send(Message(REPORT, i, pos, s, self.ev_seq[i], arrival=arr))
            self.next_report += HEARTBEAT_S

    def _emit(self, now: int) -> None:
        ev = self.sim.st.events
        for e in ev[self.ev_seen:]:
            kind = e["ev"]
            if kind not in (ENTER, MOVE, EXIT):
                continue
            te = e["t"]
            self._reports_before(te)
            i = self.idx[e["train"]]
            self.ev_seq[i] += 1
            if kind == EXIT:
                self.tr_fin[i], self.tr_arr[i] = True, te
                self.channel.send(Message(EXIT, i, EXITED, te, self.ev_seq[i], from_res=self.rid[e["from"]]))
            else:
                p = self.view.pos_of[i][self.rid[e["to"]]]
                self.tr_pos[i], self.tr_arr[i] = p, te
                frm = self.rid[e["from"]] if kind == MOVE else -1
                self.channel.send(Message(kind, i, p, te, self.ev_seq[i], from_res=frm))
        self.ev_seen = len(ev)
        self._reports_before(now)

    def _sync(self) -> None:
        sim, view = self.sim, self.view
        t = sim.st.t
        self._emit(t)
        if sim.done:
            view.ended = True
            return
        if sim.st.counters["epochs"] != self.epochs_seen:
            self.epochs_seen = sim.st.counters["epochs"]
            self.c["epochs"] += 1
            view.begin_epoch(t)
            view.receive(self.channel.receive(t), t)
            view.note_ready_all()
            self._measure()
        else:
            view.receive(self.channel.receive(t), t)

    def _measure(self) -> None:
        """Belief error against the true state at the start of the epoch:
        released trains whose position or finished status differ."""
        st, vs, trains = self.sim.st, self.view.st, self.sim.inst.trains
        t = st.t
        for i, tp in enumerate(trains):
            if tp.entry_s > t:
                continue
            self.c["belief_checks"] += 1
            if st.finished[i] != vs.finished[i] or (not st.finished[i] and st.pos[i] != vs.pos[i]):
                self.c["belief_pos_errors"] += 1

    def stats(self) -> dict:
        out = {f"ch_{k}": v for k, v in self.channel.stats().items()}
        out.update(self.c)
        out["belief_error_rate"] = self.c["belief_pos_errors"] / max(1, self.c["belief_checks"])
        v = self.view
        out.update(view_applied=v.n_applied, view_ignored=v.n_ignored, view_corrections=v.n_corrections,
                   view_dead_reckoned_exits=v.n_dead_reckoned)
        return out
