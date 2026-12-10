"""Tests for src/judge.py without GPU, model or torch. Run: python tests/test_judge.py (or pytest)."""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import judge  # noqa: E402

ANSWER = {"Value": "Sir Isaac Newton", "Aliases": [f"alias{i}" for i in range(20)]}


def test_build_judge_messages():
    msgs = judge.build_judge_messages("Who discovered gravity?", ANSWER, "Newton")
    assert msgs[0] == {"role": "system", "content": judge.SYSTEM_PROMPT}
    assert [m["role"] for m in msgs[1:-1]] == ["user", "assistant"] * len(judge.FEW_SHOT)
    assert {m["content"] for m in msgs[2:-1:2]} == {"CORRECT", "INCORRECT"}
    last = msgs[-1]["content"]
    assert "Who discovered gravity?" in last and "Sir Isaac Newton" in last and "Prediction: Newton" in last
    assert "alias0; alias1" in last and "alias14" in last and "alias15" not in last  # at most 15, in order
    assert "Aliases: \n" in judge.build_judge_messages("Q", {"Value": "V"}, "P")[-1]["content"]


def test_parse_verdict():
    assert judge.parse_verdict("CORRECT") == 1
    assert judge.parse_verdict("incorrect.") == 0
    assert judge.parse_verdict(" Correct\n") == 1
    assert judge.parse_verdict("maybe") is None
    assert judge.parse_verdict("") is None
    assert judge.parse_verdict("INCORRECT because") == 0


def test_run_judge_resume():
    records = [{"qid": f"q{i}", "question": f"Q{i}", "answer": ANSWER} for i in range(3)]
    preds = {"q0": "Newton", "q1": "Einstein", "q2": "Newton"}
    calls = []

    def fake_generate(model, tok, msgs, max_new_tokens, raw):
        assert model == "fake-model" and tok == "fake-tok" and raw and max_new_tokens == judge.MAX_NEW_TOKENS
        calls.append(len(msgs))
        return [
            " CORRECT" if m[-1]["content"].endswith("Newton\nVerdict:") else "dunno" for m in msgs]

    orig = judge.generate.generate_batch
    judge.generate.generate_batch = fake_generate
    try:
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "judge.json")
            stats = judge.run_judge("fake-model", "fake-tok", records[:2], preds, out, batch_size=1)
            assert stats["judged"] == 2 and stats["skipped"] == 0 and stats["unparsed"] == 1 and calls == [1, 1]
            stats = judge.run_judge("fake-model", "fake-tok", records, preds, out, batch_size=16)
            assert stats["judged"] == 1 and stats["skipped"] == 2 and calls == [1, 1, 1]
            with open(out, encoding="utf-8") as f:
                got = json.load(f)
            assert got == {"q0": {"verdict": 1, "raw": " CORRECT"}, "q1": {"verdict": None, "raw": "dunno"},
                           "q2": {"verdict": 1, "raw": " CORRECT"}}
            assert not os.path.exists(out + ".tmp")
    finally:
        judge.generate.generate_batch = orig


if __name__ == "__main__":
    test_build_judge_messages()
    test_parse_verdict()
    test_run_judge_resume()
    print("OK")
