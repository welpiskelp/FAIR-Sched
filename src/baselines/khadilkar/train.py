"""Training loop for the Khadilkar Q-table, as in the notebook's ``train()``.

Episode ``ep`` uses ``eps = max(eps_min, 1 - ep / (eps_frac * episodes))``,
runs one simulation with learning on, and closes the episode with the
goal-programming success test (J within ``1 + rho`` of the best J so far).
The notebook trains on one timetable; here ``instances`` is a list that is
cycled in order (one instance per episode), so the study can train on the
train split only.
"""

from __future__ import annotations

from src.sim import Simulator

from ..common import notebook_J
from .agent import CFG, KhadilkarPolicy, QTable


def train_qtable(instances: list[tuple[dict, object]], episodes: int, sim_config,
                 cfg=CFG, seed: int = 0, eps_frac: float = 0.8, log=None) -> tuple[QTable, list[dict]]:
    """``instances``: list of (network description, SimInstance). Returns the
    Q-table and one history row per episode."""
    qt = QTable(dict(cfg))
    hist = []
    for ep in range(episodes):
        eps = max(cfg["eps_min"], 1.0 - ep / max(1, eps_frac * episodes))
        net, inst = instances[ep % len(instances)]
        agent = KhadilkarPolicy(qt, eps=eps, learn=True, seed=seed * 100_003 + ep)
        res = Simulator(inst, sim_config, seed=seed * 100_003 + ep).run(agent)
        J = notebook_J(net, res.events, res.status)
        ok = agent.end_episode(J, res.status == "completed")
        row = {"episode": ep, "instance": net["name"], "eps": round(eps, 4), "J": J,
               "status": res.status, "success": ok, "best_J": qt.best_J, "n_pairs": len(qt.e)}
        hist.append(row)
        if log is not None:
            log(row)
    return qt, hist
