"""Khadilkar (2018) tabular RL, ported from the baseline notebook (P3)."""

from .agent import CFG, HALT, MOVE, KhadilkarPolicy, QTable, choose_action, deadlock_avoidance_prior
from .train import train_qtable

__all__ = ["CFG", "HALT", "KhadilkarPolicy", "MOVE", "QTable", "choose_action",
           "deadlock_avoidance_prior", "train_qtable"]
