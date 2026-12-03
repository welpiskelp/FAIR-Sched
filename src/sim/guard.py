"""Guard (R3): validates every proposed move before the simulator commits it.

A move takes a train from its current resource (or from outside the line)
into the next resource on its route. The guard reads the simulator state and
returns ``(ok, reason, reserve)``. ``reserve`` is the station that the move
must reserve under the slot-reservation rule, or -1.

Checks, in this order (the first failing check gives the reason code):

``finished``          the train has left the line
``not_ready``         the train is still in its minimum stay (or before entry time)
``at_destination``    the train is at its last resource (exits are automatic)
``closed``            the next resource has effective capacity 0 (restriction)
``section_occupied``  next resource is a section with no free track
``station_full``      next resource is a station with no free track
``headway``           a track is free but was released less than ``headway_s`` ago

Slot-reservation deadlock avoidance (decision D4; ``reservation=True`` by
default for every policy, ported from the baseline notebook / Khadilkar
2017 TAH step 14):

``reserved_slot``     the only free tracks at the next resource are reserved
                      by trains already running towards it
``no_slot_beyond``    the next resource is a section and the station beyond
                      it has no free, unreserved track to reserve

Physical reasons are reported before reservation reasons, so holds caused by
the reservation rule can be told apart from plain contention.
"""

from __future__ import annotations

OK = "ok"
FINISHED = "finished"
NOT_READY = "not_ready"
AT_DESTINATION = "at_destination"
CLOSED = "closed"
SECTION_OCCUPIED = "section_occupied"
STATION_FULL = "station_full"
HEADWAY = "headway"
RESERVED_SLOT = "reserved_slot"
NO_SLOT_BEYOND = "no_slot_beyond"

PHYSICAL_REASONS = (CLOSED, SECTION_OCCUPIED, STATION_FULL, HEADWAY)
RESERVATION_REASONS = (RESERVED_SLOT, NO_SLOT_BEYOND)


class Guard:
    def __init__(self, reservation: bool = True, headway_s: int = 60):
        self.reservation = reservation
        self.headway_s = headway_s

    def blocked_by_headway(self, st, r: int, t: int) -> int:
        h = self.headway_s
        return sum(1 for rt in st.released[r] if rt + h > t)

    def free_tracks(self, inst, st, r: int, t: int) -> int:
        """Physically free tracks: capacity - occupants - tracks inside headway."""
        return inst.effective_capacity(r, t) - len(st.occ[r]) - self.blocked_by_headway(st, r, t)

    def check(self, inst, st, i: int, t: int) -> tuple[bool, str, int]:
        if st.finished[i]:
            return False, FINISHED, -1
        if st.wake[i] > t:
            return False, NOT_READY, -1
        plan = inst.trains[i]
        p = st.pos[i]
        if p == len(plan.route) - 1:
            return False, AT_DESTINATION, -1
        nr = plan.route[p + 1]

        cap = inst.effective_capacity(nr, t)
        if cap <= 0:
            return False, CLOSED, -1
        occ = len(st.occ[nr])
        if occ >= cap:
            return False, (SECTION_OCCUPIED if inst.is_section(nr) else STATION_FULL), -1
        blocked = self.blocked_by_headway(st, nr, t)
        if occ + blocked >= cap:
            return False, HEADWAY, -1

        if not self.reservation:
            return True, OK, -1
        own = 1 if st.held_resv[i] == nr else 0
        if cap - occ - blocked - st.resv[nr] + own < 1:
            return False, RESERVED_SLOT, -1
        beyond = -1
        if inst.is_section(nr):
            beyond = plan.route[p + 2]
            if self.free_tracks(inst, st, beyond, t) - st.resv[beyond] < 1:
                return False, NO_SLOT_BEYOND, -1
        return True, OK, beyond


class PermissiveGuard(Guard):
    """Deliberately broken guard: accepts every move. For mutation tests only."""

    def check(self, inst, st, i: int, t: int) -> tuple[bool, str, int]:
        if st.finished[i]:
            return False, FINISHED, -1
        plan = inst.trains[i]
        if st.pos[i] == len(plan.route) - 1:
            return False, AT_DESTINATION, -1
        return True, OK, -1
