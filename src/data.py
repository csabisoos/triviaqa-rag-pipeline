"""Data loading: train/validation/test splits, passage chunking, answer containment checks."""
import json
import os
import warnings

VAL_SIZE = 7900
EXPECTED_TEST_SIZE = 297  # Joshi et al. 2017, Table 6 (verified Wikipedia dev)


def load_triviaqa_json(path):
    """Read a raw TriviaQA RC v1.0 JSON file (utf-8) and return it as a dict."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def to_record(datum):
    """Convert a raw Data element to our compact record (Answer kept unchanged)."""
    return {
        "qid": datum["QuestionId"],
        "question": datum["Question"],
        "answer": datum["Answer"],
        "doc_files": [p["Filename"] for p in datum["EntityPages"]],
    }


def _write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def build_splits(train_json_path, verified_dev_json_path, out_dir):
    """Build VAL (first 7900 of wikipedia-train, original order) and TEST (verified dev questions).

    Writes out_dir/val.jsonl, out_dir/test.jsonl and out_dir/val1000.json (first 1000 val items in
    raw format, usable as the official scorer's --dataset_file). TRAIN (Data[7900:]) is only counted.
    Returns {"val": n, "test": n, "train_rest": n}.
    """
    train = load_triviaqa_json(train_json_path)
    val_raw = train["Data"][:VAL_SIZE]
    assert len(val_raw) == VAL_SIZE, f"expected {VAL_SIZE} val items, got {len(val_raw)}"
    train_rest = len(train["Data"]) - VAL_SIZE

    dev = load_triviaqa_json(verified_dev_json_path)
    # same filter as the official scorer: utils/dataset_utils.py, read_triviaqa_data
    test_raw = [d for d in dev["Data"] if d["QuestionPartOfVerifiedEval"]]

    os.makedirs(out_dir, exist_ok=True)
    _write_jsonl(os.path.join(out_dir, "val.jsonl"), [to_record(d) for d in val_raw])
    _write_jsonl(os.path.join(out_dir, "test.jsonl"), [to_record(d) for d in test_raw])
    val1000 = {"Version": train["Version"], "Domain": "Wikipedia", "VerifiedEval": False,
               "Data": val_raw[:1000]}
    with open(os.path.join(out_dir, "val1000.json"), "w", encoding="utf-8") as f:
        json.dump(val1000, f, ensure_ascii=False)

    counts = {"val": len(val_raw), "test": len(test_raw), "train_rest": train_rest}
    print(f"val={counts['val']} test={counts['test']} train_rest={counts['train_rest']}")
    if counts["test"] != EXPECTED_TEST_SIZE:
        warnings.warn(f"test has {counts['test']} questions, expected {EXPECTED_TEST_SIZE}")
    return counts


def read_jsonl(path):
    """Read a JSONL file into a list of dicts."""
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
