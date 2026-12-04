"""Tests for src/data.py split building. Run: python tests/test_data.py (or pytest)."""
import copy
import json
import os
import sys
import tempfile
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "third_party", "triviaqa"))

from data import build_splits, load_triviaqa_json, read_jsonl  # noqa: E402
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


if __name__ == "__main__":
    test_build_splits()
    print("OK")
