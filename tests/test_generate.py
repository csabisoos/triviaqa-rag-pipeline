"""Tests for src/generate.py without GPU, model or torch. Run: python tests/test_generate.py (or pytest)."""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from generate import FEW_SHOT, SYSTEM_PROMPT, build_messages, postprocess, run  # noqa: E402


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


if __name__ == "__main__":
    test_build_messages()
    test_postprocess()
    test_run_resume()
    assert "torch" not in sys.modules
    print("OK")
