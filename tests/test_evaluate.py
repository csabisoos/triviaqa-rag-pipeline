"""Tests for src/evaluate.py (EM/F1 with the official scorer). Run: python tests/test_evaluate.py (or pytest)."""
import ast
import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from evaluate import bootstrap_ci, cohen_kappa, em_f1, load_ground_truth, official_cli, paired_bootstrap, per_question  # noqa: E402

SAMPLES = os.path.join(ROOT, "third_party", "triviaqa", "samples")


def _mean_matches(pq, res):
    n = len(pq)
    assert n == res["n"]
    assert abs(100 * sum(v["em"] for v in pq.values()) / n - res["exact_match"]) < 1e-9
    assert abs(100 * sum(v["f1"] for v in pq.values()) / n - res["f1"]) < 1e-9


def test_official_samples():
    ds, pred_path = os.path.join(SAMPLES, "triviaqa_sample.json"), os.path.join(SAMPLES, "sample_predictions.json")
    gt = load_ground_truth(ds)
    with open(pred_path, encoding="utf-8") as f:
        preds = json.load(f)
    res = em_f1(preds, gt)
    cli = ast.literal_eval(official_cli(ds, pred_path))
    assert (res["exact_match"], res["f1"], res["n"]) == (cli["exact_match"], cli["f1"], cli["denominator"]) \
        == (50.0, 50.0, 2)
    _mean_matches(per_question(preds, gt), res)


def _mini_dataset(tmp):
    data = {"Version": 1.0, "Domain": "Wikipedia", "VerifiedEval": False, "Data": [
        {"QuestionId": "q1", "Question": "?", "EntityPages": [],
         "Answer": {"Value": "Chicago Bears", "NormalizedAliases": ["chicago bears", "bears"]}},
        {"QuestionId": "q2", "Question": "?", "EntityPages": [],
         "Answer": {"Value": "Paris", "NormalizedAliases": ["paris"], "HumanAnswers": ["City of Paris"]}}]}
    path = os.path.join(tmp, "mini.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)
    return path


def test_mini_wikipedia():
    with tempfile.TemporaryDirectory() as tmp:
        ds = _mini_dataset(tmp)
        gt = load_ground_truth(ds)
        assert set(gt) == {"q1", "q2"}
        cases = {
            "perfect": ({"q1": "The Chicago Bears", "q2": "city of paris"}, 100.0, 100.0),
            "half": ({"q1": "Chicago Bears!", "q2": "London"}, 50.0, 50.0),
            "partial_f1": ({"q1": "the Chicago Cubs", "q2": "Paris"}, 50.0, 75.0),  # q1 f1 = 0.5
            "empty": ({}, 0.0, 0.0),
        }
        for name, (preds, em, f1) in cases.items():
            res = em_f1(preds, gt)
            assert (res["exact_match"], res["f1"], res["n"]) == (em, f1, 2), (name, res)
            _mean_matches(per_question(preds, gt), res)
            pred_path = os.path.join(tmp, f"{name}.json")
            with open(pred_path, "w", encoding="utf-8") as f:
                json.dump(preds, f)
            cli = ast.literal_eval(official_cli(ds, pred_path))
            assert (cli["exact_match"], cli["f1"]) == (em, f1), name

        preds = {"q1": "bears", "q2": "London"}
        res = em_f1(preds, gt, qids=["q1"])
        assert (res["exact_match"], res["f1"], res["n"]) == (100.0, 100.0, 1)
        pq = per_question(preds, gt, qids=["q1"])
        assert pq == {"q1": {"em": 1, "f1": 1.0}}
        _mean_matches(pq, res)


def test_bootstrap():
    for v in ([1] * 50, [0] * 50):
        ci = bootstrap_ci(v)
        assert ci["low"] == ci["high"] == ci["mean"]
    vals = [0, 1, 1, 0, 1, 0.5, 0.2] * 10
    assert bootstrap_ci(vals, seed=3) == bootstrap_ci(vals, seed=3)
    ci = bootstrap_ci(vals)
    assert ci["low"] <= ci["mean"] <= ci["high"] and ci["low"] < ci["high"]
    assert paired_bootstrap(vals, vals[::-1], seed=3) == paired_bootstrap(vals, vals[::-1], seed=3)

    same = paired_bootstrap(vals, vals)
    assert same["diff"] == 0 and not same["significant"]
    full = paired_bootstrap([0] * 40, [1] * 40)
    assert (full["diff"], full["low"], full["high"], full["significant"]) == (100, 100, 100, True)
    try:
        paired_bootstrap([0, 1], [0, 1, 1])
    except ValueError:
        pass
    else:
        raise AssertionError("different lengths did not raise")


def test_cohen_kappa():
    # By hand: p_o = 8/10, p(a=1) = p(b=1) = 6/10, p_e = .36 + .16 = .52, kappa = .28 / .48 = 7/12.
    a = [1, 1, 0, 0, 1, 0, 1, 1, 0, 1]
    b = [1, 0, 0, 0, 1, 1, 1, 1, 0, 1]
    assert abs(cohen_kappa(a, b) - 7 / 12) < 1e-12
    assert cohen_kappa(a, a) == 1.0
    assert cohen_kappa([1, 0, 1, 0], [0, 1, 0, 1]) == -1.0  # total disagreement
    assert cohen_kappa([1, 1, 1], [1, 1, 1]) == cohen_kappa([0, 0], [0, 0]) == 1.0  # p_e == 1
    for x, y in (([0, 1], [0, 1, 1]), ([], [])):
        try:
            cohen_kappa(x, y)
        except ValueError:
            pass
        else:
            raise AssertionError("bad input did not raise")


if __name__ == "__main__":
    test_cohen_kappa()
    test_bootstrap()
    test_official_samples()
    test_mini_wikipedia()
    print("OK")
