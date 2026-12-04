"""Data loading: train/validation/test splits, passage chunking, answer containment checks."""
import json
import os
import statistics
import sys
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "third_party", "triviaqa"))
# the official scorer's normalisation, so Recall@k and EM/F1 agree on what "contains the answer" means
from evaluation.triviaqa_evaluation import get_ground_truths, normalize_answer  # noqa: E402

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


def chunk_words(text, size=100, stride=50):
    """Split text (by whitespace) into (start word index, passage) windows; the last may be shorter.

    No window is emitted once a previous one already reaches the end of the text.
    """
    words = text.split()
    chunks = []
    for start in range(0, len(words), stride):
        chunks.append((start, " ".join(words[start:start + size])))
        if start + size >= len(words):
            break
    return chunks


def ground_truths(answer):
    """Normalised answer aliases, exactly as the official scorer builds them."""
    return get_ground_truths(answer)


def has_answer(text, truths):
    """True if some non-empty truth occurs as whole words in the scorer-normalised text."""
    p = " " + normalize_answer(text) + " "
    return any(" " + g + " " in p for g in truths if g)


def build_passages(record, evidence_dir):
    """Chunk the record's own documents (doc_files order) into passage dicts with has_answer flags.

    A missing evidence file raises FileNotFoundError (its message contains the file name).
    """
    truths = ground_truths(record["answer"])
    passages = []
    for name in record["doc_files"]:
        with open(os.path.join(evidence_dir, name), encoding="utf-8") as f:
            text = f.read()
        for start, chunk in chunk_words(text):
            passages.append({"doc": name, "start": start, "text": chunk,
                             "has_answer": has_answer(chunk, truths)})
    return passages


def resume_jsonl(path, summarize):
    """Return {qid: summarize(row)} for the complete lines of an existing JSONL output ({} if absent).

    A trailing line without a newline (interrupted run) is truncated from the file.
    """
    done = {}
    if os.path.exists(path):
        with open(path, "r+b") as f:
            good_end = 0
            for line in f:
                if not line.endswith(b"\n"):
                    break
                row = json.loads(line)
                done[row["qid"]] = summarize(row)
                good_end += len(line)
            f.truncate(good_end)
    return done


def write_chunks(records, evidence_dir, out_path):
    """Write {"qid", "passages"} JSONL lines for records, resuming an existing out_path.

    Already written qids are skipped; a trailing partial line from an interrupted run is cut off.
    Returns passage-count and answer-coverage statistics over all records.
    """
    # qid -> (n_passages, any has_answer)
    seen = resume_jsonl(out_path, lambda row: (len(row["passages"]),
                                               any(p["has_answer"] for p in row["passages"])))

    with open(out_path, "a", encoding="utf-8") as f:
        for r in records:
            if r["qid"] in seen:
                continue
            passages = build_passages(r, evidence_dir)
            f.write(json.dumps({"qid": r["qid"], "passages": passages}, ensure_ascii=False) + "\n")
            f.flush()
            seen[r["qid"]] = (len(passages), any(p["has_answer"] for p in passages))

    counts = [seen[r["qid"]][0] for r in records]
    return {"questions": len(counts), "passages_total": sum(counts),
            "passages_mean": statistics.mean(counts), "passages_median": statistics.median(counts),
            "passages_min": min(counts), "passages_max": max(counts),
            "answer_rate": sum(seen[r["qid"]][1] for r in records) / len(counts)}
