"""R9 fault model: the message channel between the line and the dispatcher (P6).

The dispatcher does not read the simulator. Everything it knows about the
line arrives as **messages** (as indications do in centralized traffic
control), sent over a channel that can delay, lose, duplicate and reorder
them. Two kinds of message exist:

* **event** messages, one per physical event in the simulator trace:
  ``enter`` (train enters its origin station), ``move`` (train enters its next
  resource) and ``exit`` (train leaves the line). Each carries the event time,
  the train's new route position and a per-train sequence number (1 for the
  entry, then one more per move and for the exit);
* **position reports** (heartbeats): every ``HEARTBEAT_S`` seconds of
  simulated time (at multiples of ``HEARTBEAT_S``), one report per released
  train with its status at that instant (not entered / route position and
  arrival time there / left the line and when), and its sequence number so
  far.

Fault factors (``FaultConfig``; decision D5 clock, seconds):

* ``latency_s``: every message is delivered ``latency_s`` after it was sent;
* ``loss``: each message is independently dropped with this probability;
* ``reorder``: each message is independently held back by an extra delay
  drawn uniformly from ``1..EXTRA_DELAY_MAX_S`` seconds, so that later
  messages can overtake it;
* ``dup``: each message is independently delivered a second time, an extra
  ``1..EXTRA_DELAY_MAX_S`` seconds after the first copy.

The channel draws from its own seeded RNG, never from the simulator's, so
faults cannot change physical movements (tested). Realized rates are
counted per run (``stats``).
"""

from __future__ import annotations

import heapq
import random
from dataclasses import asdict, dataclass

HEARTBEAT_S = 300
EXTRA_DELAY_MAX_S = 300

ENTER, MOVE, EXIT, REPORT = "enter", "move", "exit", "report"
NOT_ENTERED, EXITED = -1, -2          # report status codes (position otherwise)


@dataclass(frozen=True)
class FaultConfig:
    latency_s: int = 0
    loss: float = 0.0
    reorder: float = 0.0
    dup: float = 0.0

    def factors(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v}

    @property
    def zero(self) -> bool:
        return not self.factors()


# E5 (requirements E5, plan P6): one factor at a time.
E5_LEVELS: dict[str, FaultConfig] = {
    "none": FaultConfig(),
    "lat30": FaultConfig(latency_s=30),
    "lat120": FaultConfig(latency_s=120),
    "loss5": FaultConfig(loss=0.05),
    "loss10": FaultConfig(loss=0.10),
    "reord10": FaultConfig(reorder=0.10),
    "reord20": FaultConfig(reorder=0.20),
    "dup10": FaultConfig(dup=0.10),
}
FAULT_TYPES = {"latency": ("lat30", "lat120"), "loss": ("loss5", "loss10"),
               "reorder": ("reord10", "reord20"), "duplicates": ("dup10",)}
MAX_LEVEL = {k: v[-1] for k, v in FAULT_TYPES.items()}


def fault_seed(scenario_seed: int, level: str) -> int:
    """Channel seed for one (scenario, fault level): the same for every policy."""
    return random.Random(f"p6-channel-{scenario_seed}-{level}").getrandbits(63)


@dataclass(frozen=True)
class Message:
    kind: str           # enter / move / exit / report
    train: int          # train index
    pos: int            # route position after the event (report: position, NOT_ENTERED or EXITED)
    t: int              # event time (report: report time)
    seq: int            # per-train sequence number (report: events so far)
    arrival: int = -1   # report: arrival time at ``pos`` (or exit time if EXITED)
    from_res: int = -1  # move/exit: resource left (headway bookkeeping)
    gen: int = 0        # generation index (channel order)


class Channel:
    def __init__(self, cfg: FaultConfig, seed: int):
        self.cfg = cfg
        self.rng = random.Random(seed)
        self.queue: list = []
        self.n_gen = 0
        self.c = {"sent": 0, "sent_event": 0, "sent_report": 0, "lost": 0, "reordered": 0,
                  "duplicated": 0, "delivered": 0, "out_of_order": 0, "latency_mismatch": 0}
        self._max_gen_delivered = -1

    def send(self, msg: Message) -> None:
        cfg, rng = self.cfg, self.rng
        gen = self.n_gen
        self.n_gen += 1
        self.c["sent"] += 1
        self.c["sent_report" if msg.kind == REPORT else "sent_event"] += 1
        m = Message(msg.kind, msg.train, msg.pos, msg.t, msg.seq, msg.arrival, msg.from_res, gen)
        if cfg.loss and rng.random() < cfg.loss:
            self.c["lost"] += 1
            return
        at = m.t + cfg.latency_s
        extra = False
        if cfg.reorder and rng.random() < cfg.reorder:
            at += rng.randint(1, EXTRA_DELAY_MAX_S)
            self.c["reordered"] += 1
            extra = True
        heapq.heappush(self.queue, (at, gen, 0, m, extra))
        if cfg.dup and rng.random() < cfg.dup:
            heapq.heappush(self.queue, (at + rng.randint(1, EXTRA_DELAY_MAX_S), gen, 1, m, True))
            self.c["duplicated"] += 1

    def receive(self, now: int) -> list[Message]:
        """Messages due by ``now``, in delivery order (time, then send order)."""
        out = []
        q = self.queue
        while q and q[0][0] <= now:
            at, gen, copy, m, extra = heapq.heappop(q)
            self.c["delivered"] += 1
            if gen < self._max_gen_delivered:
                self.c["out_of_order"] += 1
            self._max_gen_delivered = max(self._max_gen_delivered, gen)
            if not extra and at - m.t != self.cfg.latency_s:
                self.c["latency_mismatch"] += 1
            out.append(m)
        return out

    def stats(self) -> dict:
        c = dict(self.c)
        s = max(1, c["sent"])
        c["loss_rate"] = c["lost"] / s
        c["reorder_rate"] = c["reordered"] / max(1, s - c["lost"])
        c["dup_rate"] = c["duplicated"] / max(1, s - c["lost"])
        c["out_of_order_rate"] = c["out_of_order"] / max(1, c["delivered"])
        return c
