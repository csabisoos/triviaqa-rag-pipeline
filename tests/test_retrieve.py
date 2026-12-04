"""Tests for src/retrieve.py (needs bm25s). Run: python tests/test_retrieve.py (or pytest)."""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import retrieve  # noqa: E402
from data import read_jsonl  # noqa: E402

PASSAGES = ["Dogs bark loudly at night.",
            "Paris is the capital city of France.",
            "Bananas are a yellow fruit.",
            "The cat sat on the mat."]


def test_bm25_rank():
    ids, scores = retrieve.bm25_rank("What is the capital of France?", PASSAGES, k=2)
    assert ids[0] == 1 and len(ids) == 2 and scores[0] > 0 and scores == sorted(scores, reverse=True)
    assert all(isinstance(s, float) for s in scores)
    ids, scores = retrieve.bm25_rank("capital of France", PASSAGES, k=50)  # k > n
    assert sorted(ids) == [0, 1, 2, 3] and ids[0] == 1
    assert retrieve.bm25_rank("capital of France", []) == ([], [])
    assert retrieve.bm25_rank("zebra quantum", PASSAGES) == ([], [])
    assert retrieve.bm25_rank("capital", ["a", "the"]) == ([], [])  # empty vocabulary


def test_run_bm25_resume():
    with tempfile.TemporaryDirectory() as tmp:
        chunks = os.path.join(tmp, "chunks.jsonl")
        out = os.path.join(tmp, "bm25.jsonl")
        recs = [{"qid": f"q{i}", "question": "capital of France"} for i in range(3)]
        with open(chunks, "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps({"qid": r["qid"], "passages": [{"text": t} for t in PASSAGES]}) + "\n")
        retrieve.run_bm25(chunks, recs[:2], out)
        with open(out, "a", encoding="utf-8") as f:
            f.write('{"qid": "q2", "id')  # interrupted run

        calls = []
        orig = retrieve.bm25_rank
        retrieve.bm25_rank = lambda q, texts, k: calls.append(q) or orig(q, texts, k)
        try:
            stats = retrieve.run_bm25(chunks, recs, out)
        finally:
            retrieve.bm25_rank = orig
        assert len(calls) == 1 and stats["questions"] == 1 and stats["skipped"] == 2
        rows = read_jsonl(out)
        assert [r["qid"] for r in rows] == ["q0", "q1", "q2"] and all(r["ids"][0] == 1 for r in rows)


if __name__ == "__main__":
    test_bm25_rank()
    test_run_bm25_resume()
    print("OK")
