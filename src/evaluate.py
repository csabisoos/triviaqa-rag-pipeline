"""Evaluation: retrieval Recall@k, EM/F1 via the official TriviaQA scorer, and an LLM judge."""
import os
import subprocess
import sys

SCORER_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "third_party", "triviaqa")
sys.path.insert(0, SCORER_DIR)
from evaluation.triviaqa_evaluation import (evaluate_triviaqa, exact_match_score, f1_score,  # noqa: E402
                                            get_ground_truths, metric_max_over_ground_truths)
from utils.dataset_utils import get_key_to_ground_truth, read_triviaqa_data  # noqa: E402


def load_ground_truth(dataset_path):
    """qid -> Answer, read with the scorer (a verified file is filtered to QuestionPartOfVerifiedEval)."""
    return get_key_to_ground_truth(read_triviaqa_data(dataset_path))


def em_f1(predictions, ground_truth, qids=None):
    """Official EM/F1 (0-100) over qids (default: all of ground_truth); missing predictions score 0."""
    qid_list = list(ground_truth) if qids is None else list(qids)
    missing = sum(q not in predictions for q in qid_list)
    if missing:
        print(f"{missing} of {len(qid_list)} qids have no prediction (scored 0)")
    res = evaluate_triviaqa(ground_truth, predictions, qid_list=qid_list, mute=True)
    return {"exact_match": res["exact_match"], "f1": res["f1"], "n": res["denominator"]}


def per_question(predictions, ground_truth, qids=None):
    """qid -> {"em": 0/1, "f1": 0-1} with the scorer's metrics; missing predictions score 0."""
    out = {}
    for q in (ground_truth if qids is None else qids):
        if q not in predictions or q not in ground_truth:  # same as evaluate_triviaqa
            out[q] = {"em": 0, "f1": 0.0}
            continue
        truths = get_ground_truths(ground_truth[q])
        out[q] = {"em": int(metric_max_over_ground_truths(exact_match_score, predictions[q], truths)),
                  "f1": float(metric_max_over_ground_truths(f1_score, predictions[q], truths))}
    return out


def official_cli(dataset_path, prediction_path):
    """Run the official scorer CLI on the files and return its last output line (the result dict)."""
    r = subprocess.run([sys.executable, "-m", "evaluation.triviaqa_evaluation",
                        "--dataset_file", os.path.abspath(dataset_path),
                        "--prediction_file", os.path.abspath(prediction_path)],
                       cwd=SCORER_DIR, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"official scorer failed:\n{r.stderr}")
    return r.stdout.strip().splitlines()[-1]
