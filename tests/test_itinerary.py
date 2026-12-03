"""P0 itinerary builder tests (R1, decisions D1 and D2)."""

from collections import Counter

import pytest

from src.data import build_itineraries, enforced_run_time, load_corridor
from src.data.itinerary import DOWN, UP


@pytest.fixture(scope="module")
def konkan():
    return load_corridor("Konkan")


@pytest.fixture(scope="module")
def itins(konkan):
    return build_itineraries(konkan)


def test_exclusion_policy_d1(itins):
    assert [e.train_id for e in itins.excluded] == [30051, 30052, 30053, 30054]
    assert all(e.stations == ("stn01",) for e in itins.excluded)
    assert len(itins.trains) == 81


def test_directions(itins):
    assert Counter(t.direction for t in itins.trains) == {UP: 41, DOWN: 40}


def test_routes_are_adjacent_and_monotone(itins):
    for t in itins.trains:
        steps = {b - a for a, b in zip(t.station_idx, t.station_idx[1:])}
        assert steps == {t.direction}
        assert t.n_sections == len(t.stations) - 1 == len(t.min_run) == len(t.tt_run)
        assert len(t.min_halt) == len(t.stations)
        assert t.sections == tuple(min(a, b) for a, b in zip(t.station_idx, t.station_idx[1:]))
        assert all(0 <= k < 58 for k in t.sections)


def test_total_sections(itins):
    assert sum(t.n_sections for t in itins.trains) == 2709 - 85


def test_origin_entry_and_hour(itins):
    t = itins.by_id()[30001]
    # stn28, 2016-04-16 05:00 = 17 h 45 min after start_time 2016-04-15 11:15
    assert t.stations[0] == "stn28"
    assert t.origin_entry == 17 * 60 + 45
    assert t.entry_hour == 5
    assert t.direction == DOWN


def test_free_flow_schedule_by_hand(itins):
    t = itins.by_id()[30001]
    # First rows of 30001: halts 0, 2, 2, 2; MinRunTime 14, 13, 14
    assert t.min_halt[:4] == (0, 2, 2, 2)
    assert t.min_run[:3] == (14, 13, 14)
    arr, dep = t.free_flow_schedule("min")
    e = t.origin_entry
    assert arr[:4] == (e, e + 14, e + 14 + 2 + 13, e + 14 + 2 + 13 + 2 + 14)
    assert dep[:3] == (e, e + 16, e + 31)
    assert dep[-1] - arr[0] == sum(t.min_halt) + sum(t.min_run)


def test_free_flow_rules_order(itins):
    for t in itins.trains:
        ff = {r: t.free_flow_schedule(r)[1][-1] - t.origin_entry for r in ("min", "min_tt", "tt")}
        assert ff["min_tt"] <= ff["min"]
        assert ff["min_tt"] <= ff["tt"]


def test_enforced_run_time_rules(konkan):
    row = next(r for r in konkan.timetable if r.tt_run < r.min_run)
    assert enforced_run_time(row, "min") == row.min_run
    assert enforced_run_time(row, "min_tt") == row.tt_run
    assert enforced_run_time(row, "tt") == row.tt_run
    with pytest.raises(ValueError):
        enforced_run_time(row, "bogus")


def test_timetable_schedule_matches_rows(itins, konkan):
    rows = konkan.rows_by_train()
    for t in itins.trains:
        assert t.tt_arr == tuple(r.arr for r in rows[t.train_id])
        assert t.tt_dep == tuple(r.dep for r in rows[t.train_id])
