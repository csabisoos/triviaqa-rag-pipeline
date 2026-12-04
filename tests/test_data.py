"""Tests for src/data.py (splits, chunking, answer containment). Run: python tests/test_data.py (or pytest)."""
import copy
import json
import os
import sys
import tempfile
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "third_party", "triviaqa"))

from data import (build_passages, build_splits, chunk_words, ground_truths, has_answer,  # noqa: E402
                  load_triviaqa_json, read_jsonl, write_chunks)
from evaluation.triviaqa_evaluation import evaluate_triviaqa  # noqa: E402
from utils.dataset_utils import get_key_to_ground_truth, read_triviaqa_data  # noqa: E402

SAMPLE = os.path.join(ROOT, "third_party", "triviaqa", "samples", "triviaqa_sample.json")


def _items(n, prefix):
    base = load_triviaqa_json(SAMPLE)["Data"][0]
    out = []
    for i in range(n):
        d = copy.deepcopy(base)
        d["QuestionId"] = f"{prefix}_{i}"
        out.append(d)
    return out


def test_build_splits():
    with tempfile.TemporaryDirectory() as tmp:
        train_path = os.path.join(tmp, "wikipedia-train.json")
        dev_path = os.path.join(tmp, "verified-wikipedia-dev.json")
        out_dir = os.path.join(tmp, "out")
        with open(train_path, "w", encoding="utf-8") as f:
            json.dump({"Version": 1.0, "Domain": "Wikipedia", "VerifiedEval": False,
                       "Data": _items(7905, "tr")}, f)
        dev = _items(3, "dev")
        for d, flag in zip(dev, [True, False, True]):
            d["QuestionPartOfVerifiedEval"] = flag
        with open(dev_path, "w", encoding="utf-8") as f:
            json.dump({"Version": 1.0, "Domain": "Wikipedia", "VerifiedEval": True, "Data": dev}, f)

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            counts = build_splits(train_path, dev_path, out_dir)
        assert any("expected 297" in str(x.message) for x in w)
        assert counts == {"val": 7900, "test": 2, "train_rest": 5}

        val = read_jsonl(os.path.join(out_dir, "val.jsonl"))
        test = read_jsonl(os.path.join(out_dir, "test.jsonl"))
        assert len(val) == 7900 and val[0]["qid"] == "tr_0" and val[-1]["qid"] == "tr_7899"
        assert [r["qid"] for r in test] == ["dev_0", "dev_2"]
        assert set(val[0]) == {"qid", "question", "answer", "doc_files"}

        val1000_path = os.path.join(out_dir, "val1000.json")
        ds = read_triviaqa_data(val1000_path)
        assert len(ds["Data"]) == 1000 and ds["Domain"] == "Wikipedia" and ds["Version"] == 1.0
        gt = get_key_to_ground_truth(ds)
        res = evaluate_triviaqa(gt, {"tr_0": "x"}, mute=True)
        assert res["common"] == 1 and res["denominator"] == 1000


def test_chunk_words():
    expected = {0: [], 1: [0], 99: [0], 100: [0], 101: [0, 50], 150: [0, 50], 151: [0, 50, 100]}
    for n, starts in expected.items():
        words = [f"w{i}" for i in range(n)]
        chunks = chunk_words(" ".join(words))
        assert [s for s, _ in chunks] == starts, n
        for s, text in chunks:
            assert text == " ".join(words[s:s + 100])
        if chunks:  # last window reaches the end of the document
            assert chunks[-1][1].split()[-1] == words[-1]
    assert chunk_words("   \n ") == []


def test_has_answer():
    truths = ground_truths({"NormalizedAliases": ["chicago bears"], "HumanAnswers": ["The Bears"]})
    assert truths == ["chicago bears", "bears"]
    assert has_answer("The Chicago Bears won.", ["chicago bears"])
    assert not has_answer("I like teddybears.", ["bears"])
    assert has_answer("Go Chicago-Bears!", ["chicago bears"])  # punctuation -> space
    assert has_answer("the Chicago the Bears", ["chicago bears"])  # articles removed
    assert not has_answer("Chicago fans", ["chicago bears", ""])


def _setup_corpus(tmp):
    ev = os.path.join(tmp, "evidence")
    os.makedirs(ev)
    for name, text in {"A.txt": "The Chicago Bears " + "x " * 120, "B.txt": "nothing here"}.items():
        with open(os.path.join(ev, name), "w", encoding="utf-8") as f:
            f.write(text)
    ans = {"NormalizedAliases": ["chicago bears"]}
    recs = [{"qid": "q0", "question": "?", "answer": ans, "doc_files": ["A.txt", "B.txt"]},
            {"qid": "q1", "question": "?", "answer": ans, "doc_files": ["B.txt"]},
            {"qid": "q2", "question": "?", "answer": ans, "doc_files": ["B.txt", "A.txt"]}]
    return ev, recs


def test_build_passages():
    with tempfile.TemporaryDirectory() as tmp:
        ev, recs = _setup_corpus(tmp)
        ps = build_passages(recs[2], ev)
        assert [(p["doc"], p["start"], p["has_answer"]) for p in ps] == \
            [("B.txt", 0, False), ("A.txt", 0, True), ("A.txt", 50, False)]
        try:
            build_passages({**recs[0], "doc_files": ["missing.txt"]}, ev)
            assert False, "expected FileNotFoundError"
        except FileNotFoundError as e:
            assert "missing.txt" in str(e)


def test_write_chunks_resume():
    with tempfile.TemporaryDirectory() as tmp:
        ev, recs = _setup_corpus(tmp)
        out = os.path.join(tmp, "chunks.jsonl")
        write_chunks(recs[:2], ev, out)
        with open(out, "a", encoding="utf-8") as f:
            f.write('{"qid": "q2", "passa')  # interrupted run
        stats = write_chunks(recs, ev, out)
        rows = read_jsonl(out)
        assert [r["qid"] for r in rows] == ["q0", "q1", "q2"]
        assert rows[2]["passages"] == build_passages(recs[2], ev)
        assert stats == {"questions": 3, "passages_total": 7, "passages_mean": 7 / 3,
                         "passages_median": 3, "passages_min": 1, "passages_max": 3,
                         "answer_rate": 2 / 3}


if __name__ == "__main__":
    test_build_splits()
    test_chunk_words()
    test_has_answer()
    test_build_passages()
    test_write_chunks_resume()
    print("OK")
