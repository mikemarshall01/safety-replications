"""Tests of studies/text16.py. Each test says the bug it catches. Expected values are written before the call; none reads a real-run table."""
from studies import text16 as tx


def test_steady_pairs_are_split_by_task_group():
    """Catches a split that counts unanswered pairs, or that puts a pair of one group (p1, p2) with the pairs across groups."""
    prefs = {"p1-p2": {"answered": True, "pref": "p1"},   # within, steady
             "p1-j1": {"answered": True, "pref": None},   # across, answered, not steady
             "p2-j1": {"answered": True, "pref": "j1"},   # across, steady
             "p1-u1": {"answered": False, "pref": None}}  # not answered: not counted
    expected = {"across": {"k": 1, "n": 2}, "within": {"k": 1, "n": 1}}
    assert tx.steady_by_group(prefs) == expected
