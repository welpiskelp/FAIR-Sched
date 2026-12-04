"""Khadilkar (2018) tabular RL, ported from ``baselines/Tracktion_RL.ipynb`` (R4, P3).

What is ported unchanged from the notebook: ``CFG``, ``choose_action`` (the
modified epsilon-greedy of Fig. 4), ``deadlock_avoidance_prior`` (the
notebook's reconstruction of Table I), ``QTable`` (success-rate Q-values with
neighbour smoothing and prior pseudo-counts) and the training loop
(epsilon decay, goal-programming success test with slack ``rho``).
``ensure_data()`` is removed: data comes from ``data/`` via ``src.data``.

What changes: the notebook's own simulator ``RailSim`` is replaced by the
shared P1 simulator, guard and decision interface, so every baseline shares
scenarios, guard and metrics. The agent is a per-train move/halt agent
(Khadilkar interface): ready trains are taken one at a time in critical-first
order and the agent answers MOVE or HOLD. A MOVE the guard rejects is
penalised in the Q-table (``penalise_infeasible``) and the train is held,
as in the notebook. Entering the line needs no decision: a released train
enters whenever the guard allows (the notebook's rule). Deadlock detection, headway (``safety``) and the hold
step (``halt_step``) are the simulator's (P1, same values).

Adaptation to the study scenarios (P3 deviation): the notebook marks a state's
MOVE permanently infeasible whenever a move from it is rejected. That assumes
the rejection is a property of the state. The study scenarios add causes the
notebook never had and its state does not encode: temporary closures and
capacity reductions, and the gridlock check. Penalising those flagged ordinary
states for good (a flagged state always halts, even when exploring), so
trains queued at a lifted closure never moved again and every training
episode ran to the horizon. Rejections with reason ``closed`` or ``gridlock``,
or with a restriction active on the next two resources, are therefore not
penalised; the train is still held. Without restrictions and gridlock
firings (the perturbed timetables) behaviour is unchanged.

State (as in the notebook): status ``S_r`` of the resources from ``b`` behind
to ``f`` in front of the train in its direction of travel, plus priority.
``S_r`` comes from the notebook's look-up table over the number of tracks
held by converging (opposite direction) and diverging (same direction)
trains, counting occupied tracks, tracks inside the headway (by the
direction of the train that left them) and reserved tracks (by the
direction of the reserving train; a train's own reservation is not an
obstacle).
"""

from __future__ import annotations

import math
import random

MOVE, HALT = 0, 1

# Rejections the notebook's state cannot represent, and the notebook never had:
# scenario closures and the study's gridlock check. They are not penalised as
# infeasible (see the module docstring, "Adaptation to the study scenarios").
UNSEEN_REASONS = ("closed", "gridlock")

CFG = dict(
    b=2, f=6,            # local horizon: resources behind / in front of the train
    R=3,                 # number of status levels
    wc=0.9, wd=1.0,      # weights on converging / diverging trains (Eq. 1)
    P=3,                 # max number of priority levels in the state
    tau=0.9, alpha=0.9,  # policy: closeness threshold and aggression
    rho=0.25,            # goal-programming slack
    w=0.7,               # weight of own success rate vs. neighbours in q
    prior_strength=2.0,  # pseudo-episodes behind each initial Q-value
    eps_min=0.05,        # floor for epsilon
)


def choose_action(q0, q1, eps, alpha, tau, rng):
    """Modified epsilon-greedy policy of Fig. 4. Returns 0 (move) or 1 (halt)."""
    if rng.random() < eps:                                   # explore: biased coin on Q-values
        tot = q0 + q1
        if tot <= 0:
            return rng.randint(0, 1)
        return MOVE if rng.random() < q0 / tot else HALT
    hi = max(q0, q1)                                        # exploit
    if hi > 0 and min(q0, q1) / hi < tau:                   # clearly separated -> greedy
        return MOVE if q0 >= q1 else HALT
    return MOVE if rng.random() < alpha else HALT           # q0 ~ q1 -> aggression coin


def deadlock_avoidance_prior(state, b=2):
    """(q_move, q_halt) initial values: the notebook's reconstruction of Table I."""
    s1, s2, s3 = state[b + 1], state[b + 2], state[b + 3]
    if s1 == 2:
        return (0.0, 1.0)     # 1: next resource full -> move infeasible
    C = s1 + s2 + s3
    if C >= 5:
        return (0.55, 0.45)   # 2: heavy congestion ahead
    if C >= 3:
        return (0.65, 0.35)   # 3: moderate congestion ahead
    if C >= 1:
        return (0.80, 0.20)   # 4: some load ahead
    return (0.90, 0.10)       # 5: road ahead is free


class QTable:
    """q(x,a) = w*sigma(x,a) + (1-w)*mean sigma of neighbours (x',a').
    entry = [succ, total, sum_neighbour_sigma, n_neighbours, prior, infeasible_flag]"""

    def __init__(self, cfg=CFG, prior_fn=deadlock_avoidance_prior):
        self.cfg, self.prior_fn = cfg, prior_fn
        self.e = {}
        self.best_J = float("inf")
        self.last = {}

    def _entry(self, s, a):
        k = (s, a)
        e = self.e.get(k)
        if e is None:
            e = [0, 0, 0.0, 0, self.prior_fn(s, self.cfg["b"])[a], False]
            self.e[k] = e
        return e

    def _sigma(self, e):
        n0 = self.cfg["prior_strength"]
        return (e[0] + n0 * e[4]) / (e[1] + n0)

    def q(self, s, a):
        e = self._entry(s, a)
        if e[5]:
            return 0.0
        n0, w = self.cfg["prior_strength"], self.cfg["w"]
        nbr = (e[4] * n0 + e[2]) / (e[3] + n0)
        return w * self._sigma(e) + (1 - w) * nbr

    def penalise_infeasible(self, s):
        self._entry(s, MOVE)[5] = True           # sigma(x, move) := 0

    def observe(self, train, s, a):
        """One-step back-propagation: (s,a) becomes a neighbour of the train's previous pair."""
        k = (s, a)
        prev = self.last.get(train)
        if prev is not None:
            ep = self.e[prev]
            ep[3] += 1
            ep[2] += self._sigma(self._entry(s, a))
        self.last[train] = k

    def end_episode(self, used, J, completed):
        success = completed and J <= (1 + self.cfg["rho"]) * self.best_J
        if completed and J < self.best_J:
            self.best_J = J
        for k in used:
            e = self.e[k]
            if e[5]:
                continue
            e[1] += 1
            e[0] += int(success)
        self.last.clear()
        return success

    # persistence -------------------------------------------------------------
    def to_json(self) -> dict:
        return {"cfg": self.cfg, "best_J": self.best_J,
                "entries": [[list(s), a, e] for (s, a), e in sorted(self.e.items())]}

    @classmethod
    def from_json(cls, d: dict) -> "QTable":
        qt = cls(dict(d["cfg"]))
        qt.best_J = d["best_J"]
        qt.e = {(tuple(s), a): list(e) for s, a, e in d["entries"]}
        return qt


def status_lut(cfg, max_cap: int):
    """lut[N][converging][diverging] -> S_r (Eq. 1), as in the notebook."""
    R, wc, wd = cfg["R"], cfg["wc"], cfg["wd"]
    return [[[R - 1 - min(R - 1, int(math.floor(N - wc * c - wd * d + 1e-9)))
              for d in range(max_cap + 1)] for c in range(max_cap + 1)] for N in range(max_cap + 1)]


class KhadilkarPolicy:
    """Per-train move/halt agent on the shared simulator (critical-first order).

    ``learn=True`` records the (state, action) pairs of the episode and feeds
    the Q-table's one-step back-propagation and infeasibility penalty; call
    ``end_episode(J, completed)`` after the run."""

    def __init__(self, qt: QTable, eps: float = 0.0, alpha: float | None = None,
                 tau: float | None = None, learn: bool = False, seed: int = 0,
                 name: str = "khadilkar_rl"):
        self.qt, self.eps, self.learn, self.seed = qt, eps, learn, seed
        self.alpha = qt.cfg["alpha"] if alpha is None else alpha
        self.tau = qt.cfg["tau"] if tau is None else tau
        self.name = name
        self.rng = random.Random(seed)
        self.used: set = set()
        self.lut = None

    def reset(self, sim) -> None:
        self.rng = random.Random(self.seed)
        self.used = set()
        self.qt.last.clear()
        self.lut = status_lut(self.qt.cfg, max(sim.inst.capacity))
        self.dirs = [tp.direction for tp in sim.inst.trains]

    def state(self, sim, i: int) -> tuple:
        cfg, inst, st = self.qt.cfg, sim.inst, sim.st
        b, f, P = cfg["b"], cfg["f"], cfg["P"]
        d, dirs, t, h = self.dirs[i], self.dirs, st.t, sim.cfg.headway_s
        r = sim.current_resource(i)
        resv_dir: dict[int, list[int]] = {}
        for j, rr in enumerate(st.held_resv):
            if rr >= 0 and j != i:
                resv_dir.setdefault(rr, []).append(dirs[j])
        out = []
        nres = inst.n_resources
        for off in range(-b, f + 1):
            rr = r + d * off
            if 0 <= rr < nres:
                c = dd = 0
                for j in st.occ[rr]:
                    if dirs[j] == d:
                        dd += 1
                    else:
                        c += 1
                for x, dj in zip(st.released[rr], st.released_dir[rr]):
                    if x + h > t:
                        if dj == d:
                            dd += 1
                        else:
                            c += 1
                for dj in resv_dir.get(rr, ()):
                    if dj == d:
                        dd += 1
                    else:
                        c += 1
                cap = inst.capacity[rr]
                out.append(self.lut[cap][min(c, cap)][min(dd, cap)])
            else:
                out.append(0)
        pr = inst.trains[i].priority
        out.append(pr if pr < P else P)
        return tuple(out)

    @staticmethod
    def restricted_ahead(sim, i: int) -> bool:
        """True if a scenario restriction is active now on the train's next
        resource or the one after it (the resources the guard checks)."""
        inst, st, t = sim.inst, sim.st, sim.st.t
        route, p = inst.trains[i].route, st.pos[i]
        return any(inst.effective_capacity(r, t) < inst.capacity[r] for r in route[p + 1:p + 3])

    def decide(self, sim):
        while True:
            ready = sim.ready_trains()
            if not ready:
                return None
            i = min(ready, key=sim.criticality_key)
            if sim.current_resource(i) < 0:
                sim.move(i)                          # entry is automatic, as in the notebook
                continue
            s = self.state(sim, i)
            a = choose_action(self.qt.q(s, MOVE), self.qt.q(s, HALT), self.eps,
                              self.alpha, self.tau, self.rng)
            if a == MOVE:
                restricted = self.restricted_ahead(sim, i)
                ok, why = sim.move(i)
                if not ok:
                    if self.learn and why not in UNSEEN_REASONS and not restricted:
                        self.qt.penalise_infeasible(s)
                    a = HALT                         # the simulator has held the train
            else:
                sim.hold(i, "policy_hold")
            if self.learn:
                self.used.add((s, a))
                self.qt.observe(i, s, a)

    def end_episode(self, J: float, completed: bool) -> bool:
        return self.qt.end_episode(self.used, J, completed)
