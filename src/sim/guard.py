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

Gridlock check (decision D4 as revised in P2; ``gridlock_check=True``, on top
of the slot reservation, in the study configuration ``STUDY_SIM_CONFIG``):

``gridlock``          after the move, some train on the line would be stuck
                      for good: it needs a track at a full station whose
                      holders all need tracks at full stations, and so on,
                      in a closed chain (see ``_knot_free``)

The check works on an abstract, station-level copy of the occupancy (base
capacities; time, headway and restrictions ignored because they pass). A move
into a section is judged at the train's arrival at the station beyond, which
it reserved and cannot avoid. Trains at their destination leave and trains
not yet on the line hold nothing. Results are cached on the abstract state.
The slot reservation alone lets stations on both sides of a section fill
with trains facing each other (P2: 13/100 scenarios gridlocked under the
greedy driver); this check refuses the move that would close such a chain.

Physical reasons are reported before deadlock-avoidance reasons (reservation
first, then gridlock), so holds caused by the avoidance rule can be told apart from plain contention.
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
GRIDLOCK = "gridlock"

PHYSICAL_REASONS = (CLOSED, SECTION_OCCUPIED, STATION_FULL, HEADWAY)
RESERVATION_REASONS = (RESERVED_SLOT, NO_SLOT_BEYOND)
AVOIDANCE_REASONS = (RESERVED_SLOT, NO_SLOT_BEYOND, GRIDLOCK)

_CACHE_MAX = 200_000


def _knot_free(inst, pos: dict[int, int]) -> bool:
    """True if no train on the line is permanently stuck in the abstract state.

    The abstraction works at station level. Sections are only transit: a train
    inside a section counts as already holding a track at the station it is
    running to (it reserved it, D4), and a train at a station targets the next
    station on its route. A train can eventually move if its target station
    has a free track (base capacity), or if some train holding a track there
    can eventually move. Fixpoint from the trains that can move now. Any train
    left over waits, through a chain of full stations, on itself: gridlock."""
    cap = inst.capacity
    at: dict[int, int] = {}                  # train -> route index of its station
    holders: dict[int, list[int]] = {}       # station resource -> trains holding a track
    for j, p in pos.items():
        route = inst.trains[j].route
        sp = p + 1 if inst.is_section(route[p]) else p
        if sp == len(route) - 1:
            continue                          # will reach its destination and leave
        at[j] = sp
        holders.setdefault(route[sp], []).append(j)
    if not at:
        return True
    waiting: dict[int, list[int]] = {}
    movable: set[int] = set()
    stack = []
    for j, sp in at.items():
        target = inst.trains[j].route[sp + 2]
        if len(holders.get(target, ())) < cap[target]:
            movable.add(j)
            stack.append(j)
        else:
            waiting.setdefault(target, []).append(j)
    while stack:
        j = stack.pop()
        r = inst.trains[j].route[at[j]]
        for w in waiting.pop(r, ()):
            if w not in movable:
                movable.add(w)
                stack.append(w)
    return len(movable) == len(at)


class Guard:
    def __init__(self, reservation: bool = True, headway_s: int = 60,
                 gridlock_check: bool = False):
        self.reservation = reservation
        self.headway_s = headway_s
        self.gridlock_check = gridlock_check
        self._gridlock_cache: dict = {}

    def is_gridlock_free_after(self, inst, st, i: int) -> bool:
        """Whether the abstract state after train i's move is free of stuck
        trains. A move into a section is judged at its arrival at the station
        beyond, which the train cannot avoid."""
        route_i = inst.trains[i].route
        step = 2 if inst.is_section(route_i[st.pos[i] + 1]) else 1
        pos = {}
        for j in range(len(st.pos)):
            if st.finished[j]:
                continue
            p = st.pos[j] + (step if j == i else 0)
            if 0 <= p < len(inst.trains[j].route) - 1:
                pos[j] = p          # trains at their destination leave unconditionally
        key = tuple(sorted(pos.items()))
        hit = self._gridlock_cache.get(key)
        if hit is None:
            hit = _knot_free(inst, pos)
            if len(self._gridlock_cache) >= _CACHE_MAX:
                self._gridlock_cache.clear()
            self._gridlock_cache[key] = hit
        return hit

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
            return self._gridlock(inst, st, i, -1)
        own = 1 if st.held_resv[i] == nr else 0
        if cap - occ - blocked - st.resv[nr] + own < 1:
            return False, RESERVED_SLOT, -1
        beyond = -1
        if inst.is_section(nr):
            beyond = plan.route[p + 2]
            if self.free_tracks(inst, st, beyond, t) - st.resv[beyond] < 1:
                return False, NO_SLOT_BEYOND, -1
        return self._gridlock(inst, st, i, beyond)

    def _gridlock(self, inst, st, i: int, beyond: int) -> tuple[bool, str, int]:
        if self.gridlock_check and not self.is_gridlock_free_after(inst, st, i):
            return False, GRIDLOCK, -1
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
