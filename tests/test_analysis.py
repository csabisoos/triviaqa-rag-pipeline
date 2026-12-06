"""Tests for src/analysis.py. Run: python tests/test_analysis.py (or pytest)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from analysis import cases, in_context, table4, table5  # noqa: E402

HITS = {"a": {"first_hit": 1, "any_answer": True}, "b": {"first_hit": 5, "any_answer": True},
        "c": {"first_hit": 6, "any_answer": True}, "d": {"first_hit": None, "any_answer": False},
        "e": {"first_hit": 2, "any_answer": True}, "extra": {"first_hit": 1, "any_answer": True}}
QIDS = ["a", "b", "c", "d", "e"]


def _raises(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError(f"{fn.__name__} did not raise")


def test_in_context():
    ic = in_context(HITS, QIDS, 5)
    assert ic == {"a": True, "b": True, "c": False, "d": False, "e": True}  # None and > k are out
    _raises(in_context, HITS, QIDS + ["zz"], 5)


def test_table4():
    ic = in_context(HITS, QIDS, 5)
    em = {"a": 1, "b": 0, "c": 1, "d": 0, "e": 1}
    t = table4(ic, em)
    assert t == {"correct": 2, "generator_error": 1, "parametric": 1, "retrieval_error": 1, "n": 5}
    assert sum(v for key, v in t.items() if key != "n") == t["n"]
    _raises(table4, ic, {"a": 1})


def test_table5_and_cases():
    cb = {"a": 1, "b": 0, "c": 1, "d": 0, "e": 0}
    rag = {"a": 1, "b": 1, "c": 0, "d": 0, "e": 1}
    t = table5(cb, rag)
    assert t == {"both_right": 1, "helps": 2, "hurts": 1, "both_wrong": 1, "n": 5}
    assert sum(v for key, v in t.items() if key != "n") == t["n"]
    assert cases(cb, rag, "helps") == ["b", "e"]
    assert cases(cb, rag, "hurts") == ["c"]
    _raises(table5, cb, {**rag, "x": 1})
    _raises(cases, cb, {"a": 1}, "helps")
    _raises(cases, cb, rag, "both")


if __name__ == "__main__":
    test_in_context()
    test_table4()
    test_table5_and_cases()
    print("OK")
