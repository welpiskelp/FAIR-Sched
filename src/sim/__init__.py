"""Event-driven simulator and guard (R2, R3). See docs/simulator.md."""

from .guard import Guard, PermissiveGuard
from .instance import SimInstance
from .simulator import COMPLETED, DEADLOCK, HORIZON, SimConfig, SimResult, Simulator

__all__ = ["COMPLETED", "DEADLOCK", "Guard", "HORIZON", "PermissiveGuard", "SimConfig",
           "SimInstance", "SimResult", "Simulator"]
