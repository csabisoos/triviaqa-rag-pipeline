# Third-party: official TriviaQA evaluation script

The files in this directory are copied **unmodified** from the official TriviaQA repository:

- Source: https://github.com/mandarjoshi90/triviaqa
- Branch: `master`
- Commit: `ca43b5820b107f3970cf4b7d67f7db7a98117b79` (resolved with `git ls-remote` on 2026-12-03)
- License: Apache License 2.0 (see `LICENSE` in this directory)

Copied files, with the same paths as upstream:

- `evaluation/__init__.py`
- `evaluation/triviaqa_evaluation.py`
- `utils/__init__.py`
- `utils/dataset_utils.py`
- `utils/utils.py`
- `samples/triviaqa_sample.json`
- `samples/sample_predictions.json`
- `LICENSE`

## Smoke test

Run from `third_party/triviaqa/` with Python 3.14.8:

```bash
python3 -m evaluation.triviaqa_evaluation --dataset_file samples/triviaqa_sample.json --prediction_file samples/sample_predictions.json
```

Output (the exit code was 0; the sample is a Web-domain file, so the missed-question warning is expected):

```
Missed question tc_33--35/35_995.txt will receive score 0.
{'exact_match': 50.0, 'f1': 50.0, 'common': 1, 'denominator': 2, 'pred_len': 1, 'gold_len': 2}
```
