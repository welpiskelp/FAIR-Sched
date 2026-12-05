"""Live waiting and denial counters during a run (P5: R7 heuristic, R8 reward).

Reads the simulator's event log incrementally and keeps, per train, the
quantities of the frozen definitions (v1.1, ``docs/definitions.md`` §2) *as
they stand at the current simulator time*:

* hold intervals classified exactly as in ``metrics.train_metrics``
  (policy, physical, reservation, disruption; a hold is a disruption hold if
  its reason is ``closed`` or the resource that blocked it is under an active
  restriction). An open hold interval counts up to the current time.
* the current waiting spell (``W`` inside it, so disruption time excluded)
  and the denials in it (consecutive denials, D6);
* closed spells, total waiting ``W_i`` so far, and the time of the last
  movement (entry, move or exit; the release time before entry).

At the end of a run the spells equal ``train_metrics(..., spells_out=...)``
(tested). Nothing here changes a definition or the simulator.
"""

from __future__ import annotations

from .metrics import _REASON_KIND, DISRUPTION, POLICY


class LiveWaiting:
    def __init__(self, inst):
        self.inst = inst
        n = len(inst.trains)
        self.idx = {tp.train_id: k for k, tp in enumerate(inst.trains)}
        self.pos = [-1] * n
        self.spell_W = [0] * n            # closed hold intervals of the current spell
        self.spell_den = [0] * n
        self.in_spell = [False] * n
        self.open_t = [None] * n          # start of the open hold interval
        self.open_counted = [False] * n   # open interval is waiting (not disruption)
        self.total_W = [0] * n            # closed waiting intervals, all spells
        self.spells: list[list[tuple[int, int]]] = [[] for _ in range(n)]
        self.last_move = [tp.entry_s for tp in inst.trains]
        self.seen = 0

    # ------------------------------------------------------------ update
    def _restricted(self, r: int, t: int) -> bool:
        return any(x.resource == r and x.start_s <= t < x.end_s for x in self.inst.restrictions)

    def _kind(self, k: int, e: dict) -> str:
        kind = _REASON_KIND[e["reason"]]
        if kind != POLICY and kind != DISRUPTION:
            route, p, t = self.inst.trains[k].route, self.pos[k], e["t"]
            blocking = route[p + 1] if p + 1 < len(route) else None
            beyond = route[p + 2] if p + 2 < len(route) else None
            if ((blocking is not None and self._restricted(blocking, t))
                    or (e["reason"] == "no_slot_beyond" and beyond is not None
                        and self._restricted(beyond, t))):
                kind = DISRUPTION
        return kind

    def _close_interval(self, k: int, t: int) -> None:
        t0 = self.open_t[k]
        if t0 is not None:
            if self.open_counted[k]:
                self.spell_W[k] += t - t0
                self.total_W[k] += t - t0
            self.open_t[k] = None

    def update(self, sim) -> None:
        ev = sim.st.events
        for e in ev[self.seen:]:
            k = self.idx.get(e.get("train"))
            if k is None:
                continue
            kind = e["ev"]
            if kind == "hold":
                t = e["t"]
                self._close_interval(k, t)
                self.open_t[k] = t
                self.open_counted[k] = self._kind(k, e) != DISRUPTION
                self.in_spell[k] = True
                if e.get("feasible_at_start"):
                    self.spell_den[k] += 1
            elif kind in ("enter", "move", "exit"):
                t = e["t"]
                self._close_interval(k, t)
                if self.in_spell[k]:
                    self.spells[k].append((self.spell_W[k], self.spell_den[k]))
                self.in_spell[k], self.spell_W[k], self.spell_den[k] = False, 0, 0
                self.last_move[k] = t
                if kind != "exit":            # a P6 belief view gives the position (it can jump)
                    self.pos[k] = e["pos"] if "pos" in e else self.pos[k] + 1
        self.seen = len(ev)

    # ------------------------------------------------------------- query
    def _open(self, k: int, t: int) -> int:
        t0 = self.open_t[k]
        return max(0, t - t0) if (t0 is not None and self.open_counted[k]) else 0

    def current_spell(self, k: int, t: int) -> int:
        """Waiting in the current spell up to ``t`` (0 if not in a spell)."""
        return self.spell_W[k] + self._open(k, t) if self.in_spell[k] else 0

    def total_wait(self, k: int, t: int) -> int:
        """``W_i`` so far: all waiting intervals, the open one up to ``t``."""
        return self.total_W[k] + self._open(k, t)

    def consecutive_denials(self, k: int) -> int:
        return self.spell_den[k] if self.in_spell[k] else 0

    def all_spells(self, k: int, t: int) -> list[int]:
        """Lengths of every spell so far, the current one up to ``t``."""
        out = [w for w, _ in self.spells[k]]
        if self.in_spell[k]:
            out.append(self.current_spell(k, t))
        return out

    def excess_sq(self, k: int, t: int, tau_s: int) -> float:
        """sum over spells of max(0, spell - tau)^2 / tau^2 (the R8 starvation term)."""
        return sum(max(0, w - tau_s) ** 2 for w in self.all_spells(k, t)) / float(tau_s) ** 2
