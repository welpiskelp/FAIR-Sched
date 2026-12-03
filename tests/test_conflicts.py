"""Toy tests for the P0 capacity-conflict counter."""

from src.data.conflicts import Interval, resource_conflicts


def iv(tid, d, s, e):
    return Interval(tid, d, s, e)


def test_no_overlap_back_to_back():
    r = resource_conflicts([iv(1, 1, 0, 10), iv(2, -1, 10, 20)], capacity=1)
    assert (r.excess_entries, r.excess_minutes, r.pairs, r.peak) == (0, 0, 0, 1)


def test_opposing_overlap():
    r = resource_conflicts([iv(1, 1, 0, 10), iv(2, -1, 5, 20)], capacity=1)
    assert (r.excess_entries, r.excess_minutes, r.pairs, r.opposing_pairs) == (1, 5, 1, 1)


def test_capacity_two_three_trains():
    ivs = [iv(1, 1, 0, 10), iv(2, 1, 2, 8), iv(3, -1, 4, 6)]
    r = resource_conflicts(ivs, capacity=2)
    assert (r.excess_entries, r.excess_minutes, r.pairs, r.opposing_pairs, r.peak) == (1, 2, 3, 2, 3)


def test_zero_length_ignored():
    r = resource_conflicts([iv(1, 1, 5, 5), iv(2, 1, 0, 10)], capacity=1)
    assert r.excess_entries == 0 and r.pairs == 0
