"""Independent trace checker (R3). Must not import src.sim."""
from .check import CODES, CheckReport, check_trace, check_trace_lines

__all__ = ["CODES", "CheckReport", "check_trace", "check_trace_lines"]
