"""R11: the P6 fault session with its channel replaced by the stream (P7).

``StreamSession`` is ``FaultSession`` (``src/faults/session.py``, unchanged)
whose ``channel`` is a link (``link.py``): event messages and position reports
go to the line topic, the fault stage applies the Stage 2 fault model, and the
dispatcher's R10 view (naive or estimator) is fed from the observed topic.
Commands still go straight to the simulator, where the true guard checks
them, as in P6: R11 streams the observations, not the commands.

``FaultSession.__init__`` assigns ``self.channel = Channel(...)``; here
``channel`` is a property that keeps the link and ignores that assignment, so
the P6 module stays byte-identical (frozen at tag ``p0-p6-frozen``).
"""

from __future__ import annotations

from src.faults import FaultSession


class StreamSession(FaultSession):
    channel = property(lambda self: self._link, lambda self, value: None)

    def __init__(self, sim, faults, mode, channel_seed, link, run_id: str, meta: dict | None = None):
        self._link = link
        meta = {"scenario": "", "policy": "", **(meta or {}), "mode": mode, "sim_seed": sim.seed}
        meta.setdefault("level", "")
        link.start_run(run_id, faults, channel_seed, meta)
        super().__init__(sim, faults, mode, channel_seed)

    def run(self, policy):
        res = super().run(policy)
        self._link.end_run()
        return res

    def stats(self) -> dict:
        out = super().stats()
        out.update(self._link.stream_stats())
        return out
