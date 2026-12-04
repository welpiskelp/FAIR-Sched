"""R7 fairness heuristic (P5). A central dispatcher on the P1 decision interface.

Like FCFS it is work-conserving: while a ready train is guard-feasible, one
is moved. It differs only in **which** feasible train goes first. Each
feasible train gets an urgency score from its waiting history

    u_i = w_wait * W_i(t) / tau  +  w_den * c_i(t)  +  w_move * s_i(t) / tau

* ``W_i(t)``: waiting so far (all spells, the current one up to now; frozen
  definition of ``W``, disruption time excluded);
* ``c_i(t)``: consecutive denials in the current waiting spell (D6);
* ``s_i(t)``: time since the train last moved (entry, move or exit; its
  release time before entry);
* ``tau``: the starvation threshold, used as the time unit.

The highest score goes first. Ties, and every decision when all weights are
zero, follow the base policy's order: FCFS with the tie-break that ranked
worst at G0 (``entry_time``; ``docs/g0_report.md``, pre-registration §7).
With zero weights the heuristic **is** the base policy (it calls it), which
the regression test checks trace for trace.
"""

from __future__ import annotations

from src.baselines.heuristics import FCFS

from .live import LiveWaiting

BASE_TIEBREAK = "entry_time"      # worst FCFS tie-break at G0 (results/p4/g0_decision.json)


class FairnessHeuristic:
    def __init__(self, w_wait: float = 0.0, w_den: float = 0.0, w_move: float = 0.0,
                 tau_s: int = 1200, base: str = BASE_TIEBREAK, name: str | None = None):
        if base not in ("train_id", "entry_time"):
            raise ValueError("base tie-break must be deterministic: train_id or entry_time")
        self.w = (float(w_wait), float(w_den), float(w_move))
        self.tau_s, self.base = int(tau_s), base
        self.name = name or f"fair_h_{w_wait:g}_{w_den:g}_{w_move:g}_t{tau_s // 60}"
        self.fcfs = FCFS(base)
        self.live = None

    def reset(self, sim) -> None:
        self.fcfs.reset(sim)
        self.live = LiveWaiting(sim.inst)

    def _base_key(self, sim, i: int) -> tuple:
        tp = sim.inst.trains[i]
        if self.base == "entry_time":
            return (sim.st.ready_since[i], tp.entry_s, tp.train_id)
        return (sim.st.ready_since[i], tp.train_id)

    def urgency(self, sim, i: int) -> float:
        lv, t, tau = self.live, sim.st.t, self.tau_s
        ww, wd, wm = self.w
        return (ww * lv.total_wait(i, t) / tau + wd * lv.consecutive_denials(i)
                + wm * (t - lv.last_move[i]) / tau)

    def decide(self, sim):
        if not any(self.w):
            return self.fcfs.decide(sim)
        feas = sim.feasible_trains()
        if not feas:
            return None
        self.live.update(sim)
        return min(feas, key=lambda i: (-self.urgency(sim, i), *self._base_key(sim, i)))
