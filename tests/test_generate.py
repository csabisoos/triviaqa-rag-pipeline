"""Tests for src/generate.py without GPU, model or torch. Run: python tests/test_generate.py (or pytest)."""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from generate import (FEW_SHOT, SYSTEM_PROMPT, build_messages, load_contexts, load_global_contexts,  # noqa: E402
                      postprocess, run)


def test_build_messages():
    cb = build_messages("Who?")
    assert cb[0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert len(cb) == 2 + 2 * len(FEW_SHOT)
    assert [m["role"] for m in cb[1:-1]] == ["user", "assistant"] * len(FEW_SHOT)
    assert cb[1]["content"] == f"Question: {FEW_SHOT[0][0]}\nAnswer:" and cb[2]["content"] == FEW_SHOT[0][1]
    assert cb[-1] == {"role": "user", "content": "Question: Who?\nAnswer:"}
    rag = build_messages("Who?", ["p1", "p2"])
    assert rag[:-1] == cb[:-1]  # same system prompt and few-shot turns in every condition
    assert rag[-1]["content"] == "Context:\np1\n\np2\n\nQuestion: Who?\nAnswer:"
    assert build_messages("Who?", []) == cb


def test_postprocess():
    assert postprocess("Paris.\nExplanation...") == "Paris"
    assert postprocess("\n\n  Rome  \nmore") == "Rome"
    assert postprocess("") == ""


def test_run_resume():
    records = [{"qid": f"q{i}", "question": f"Q{i}"} for i in range(3)]
    calls = []

    def fake_gen(msgs):
        calls.append([m[-1]["content"] for m in msgs])
        return [m[-1]["content"].split("Question: ")[1].split("\n")[0] + "-ans" for m in msgs]

    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "preds.json")
        s1 = run(records[:2], out, fake_gen, batch_size=1)
        assert s1["done"] == 2 and s1["skipped"] == 0 and len(calls) == 2
        calls.clear()
        s2 = run(records, out, fake_gen, contexts={"q2": ["ctx"]}, batch_size=16)
        assert s2["done"] == 1 and s2["skipped"] == 2
        assert calls == [["Context:\nctx\n\nQuestion: Q2\nAnswer:"]]
        with open(out) as f:
            assert json.load(f) == {"q0": "Q0-ans", "q1": "Q1-ans", "q2": "Q2-ans"}
        assert not os.path.exists(out + ".tmp")


def test_load_contexts():
    with tempfile.TemporaryDirectory() as tmp:
        chunks, ranking = os.path.join(tmp, "chunks.jsonl"), os.path.join(tmp, "rank.jsonl")
        with open(chunks, "w") as fc, open(ranking, "w") as fr:
            for q, n, ids in (("q1", 4, [2, 0, 3, 1]), ("q2", 2, []), ("q3", 3, [1])):
                fc.write(json.dumps({"qid": q, "passages": [{"text": f"{q}p{i}"} for i in range(n)]}) + "\n")
                fr.write(json.dumps({"qid": q, "ids": ids, "scores": [0.0] * len(ids)}) + "\n")
        ctx = load_contexts(chunks, ranking, ["q1", "q2"], k=3)
        assert ctx == {"q1": ["q1p2", "q1p0", "q1p3"], "q2": []}  # ranking order, cut at k; q3 not requested
        assert load_contexts(chunks, ranking, ["q1"], k=1) == {"q1": ["q1p2"]}
        for path in (chunks, ranking):  # missing from either file
            other = os.path.join(tmp, "short.jsonl")
            with open(path) as f, open(other, "w") as g:
                g.write(f.readline())
            args = (other, ranking) if path == chunks else (chunks, other)
            try:
                load_contexts(*args, ["q1", "q3"], k=2)
                assert False, "expected KeyError"
            except KeyError as e:
                assert "q3" in str(e)


def test_load_global_contexts():
    with tempfile.TemporaryDirectory() as tmp:
        corpus, ranking = os.path.join(tmp, "global.jsonl"), os.path.join(tmp, "rank.jsonl")
        with open(corpus, "w") as f:
            for pid in range(6):
                f.write(json.dumps({"pid": pid, "doc": "D.txt", "start": 0, "text": f"p{pid}"}) + "\n")
        with open(ranking, "w") as f:
            for q, ids in (("q1", [4, 0, 5, 2]), ("q2", []), ("q3", [1, 3])):
                f.write(json.dumps({"qid": q, "ids": ids, "scores": [0.0] * len(ids)}) + "\n")
        ctx = load_global_contexts(corpus, ranking, ["q1", "q2"], k=3)
        assert ctx == {"q1": ["p4", "p0", "p5"], "q2": []}  # ranking order, cut at k; q3 not requested
        assert load_global_contexts(corpus, ranking, ["q3"], k=5) == {"q3": ["p1", "p3"]}
        try:
            load_global_contexts(corpus, ranking, ["q1", "q9"], k=2)
            assert False, "expected KeyError"
        except KeyError as e:
            assert "q9" in str(e)


if __name__ == "__main__":
    test_build_messages()
    test_postprocess()
    test_run_resume()
    test_load_contexts()
    test_load_global_contexts()
    assert "torch" not in sys.modules
    print("OK")
