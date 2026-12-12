# Experiment log

This is an append-only log of measured facts and design decisions that the ACL report cites.
Each entry records the date, the source notebook, the numbers and the decisions; entries are added at the end and not rewritten.

## 2026-12-04 – Data splits

- **Source notebook:** `notebooks/01_data.ipynb`
- **Environment:** Colab

| Item | Value |
|---|---|
| Raw archive | TriviaQA RC v1.0 `triviaqa-rc.tar.gz`, 2.48 GB downloaded |
| test | `verified-wikipedia-dev.json` (VerifiedEval = True): 318 Data items, 297 after filtering `QuestionPartOfVerifiedEval` |
| val | first 7900 questions of `wikipedia-train.json` |
| train_rest | 53,988 (unused) |
| `evidence/wikipedia` on Colab local disk | 1.3 GB unpacked |
| Evidence files referenced by val + test, copied to Drive | 9116 files, 204 MB, 0 missing |

- The 297 test questions match Joshi et al. 2017, Table 6.

## 2026-12-04 – Generation speed and prompt v1 → v2

- **Source notebook:** `notebooks/02_generation.ipynb`
- **Environment:** Colab Tesla T4, transformers 5.24.0, float16, greedy (`do_sample=False`), `repetition_penalty=1.0`, `batch_size=8`, `max_new_tokens=32`. Closed-book, 20 val questions.

Prompt v2:

| Model | s/question | Peak GPU memory |
|---|---|---|
| Qwen/Qwen2.5-1.5B-Instruct | 0.077 | 2.99 GB |
| Qwen/Qwen3-4B-Instruct-2507 | 0.131 | 7.75 GB |

- Prompt v1 (0.143 / 0.141 s/question): models often answered in full sentences, which hurts EM.
- Prompt v2 (stricter short-answer instruction): short answers for 20/20 (1.5B) and 19/20 (4B).
- Decision: the prompt is frozen only after the first RAG smoke test (20 val questions, both models), because models tend to answer longer with context. If it changes, closed-book is rerun.
- Decision: after freezing, the same prompt is used for every condition (CB, RAG-BM25, RAG-rerank, oracle).
- Resume check passed (rerun skipped all 20 qids).

## 2026-12-05 – Chunking and BM25

- **Source notebook:** `notebooks/03_retrieval.ipynb` (commit `c8d5a9f`)
- **Environment:** Colab CPU runtime, bm25s 0.3.17.
- Chunking: 100-word windows, 50-word stride, only the question's own Wikipedia documents.
- has_answer: a gold alias occurs as whole words after the official scorer's normalisation.
- BM25: one index per question, English stopwords, no stemmer, top-50.

| | TEST (297) | VAL (7900) |
|---|---|---|
| Passages total | 55,082 | 1,275,427 |
| Passages per question: mean / median / min / max | 185.5 / 155 / 1 / 654 | 161.4 / 122 / 1 / 1744 |
| Questions with ≥1 has_answer passage (answer-in-docs ceiling, preliminary) | 100.0% | 99.2% |
| BM25 time | 23 s (78.5 ms/question) | 334 s (42.3 ms/question) |
| Chunking time / chunk file size | 198 s / 0.04 GB | 3236 s / 0.89 GB |

- The ceiling is over all passages of the question, not top-k.
- 4 val questions have an empty BM25 list (no query token in their passages); they count as misses in Recall@k.
- All integrity asserts passed (row counts, unique qids, ids in range, scores descending).

## 2026-12-04 – Prompt freeze

- **Source notebook:** `notebooks/05_rag_smoke.ipynb`
- **Environment:** Colab Tesla T4, transformers 5.24.0.
- Smoke test: first 20 val questions, both models, closed-book and RAG with BM25 top-3.
- PASS rule per model: at most 1/20 answers longer than 5 words, in both CB and RAG.

| Version | Change | Qwen2.5-1.5B CB/RAG long answers | Qwen3-4B CB/RAG long answers | Result |
|---|---|---|---|---|
| v2 | short-answer instruction + 3 few-shot examples | 0/0 | 1/2 | FAIL (4B refused: "None of the provided text mentions...") |
| v3 | + "if the context lacks the answer, answer from your own knowledge" | 0/0 | 2/1 | FAIL (4B full sentences on "How" questions) |
| v4 | + "at most five words" + 2 "How" few-shot examples | 0/0 | 0/1 | PASS |

- Final prompt: v4, used unchanged for every condition (CB, RAG-BM25, RAG-rerank, oracle).
- Note: 4B still refused once with RAG under v4 (tc_23, "...is not mentioned in the text"); scored 0 by EM.

## 2026-12-04 – Closed-book results, prompt v4

- **Source notebook:** `notebooks/04_closed_book.ipynb` (commit `cfb4b16`)
- **Environment:** Colab Tesla T4, transformers 5.24.0, float16, greedy, `batch_size=16`, `max_new_tokens=32`.

From `results/cb_v4.json`:

| Model | Split | n | EM | F1 |
|---|---|---|---|---|
| qwen2.5-1.5b | val1000 | 1000 | 24.60 | 28.81 |
| qwen2.5-1.5b | test | 297 | 36.70 | 42.97 |
| qwen3-4b | val1000 | 1000 | 35.30 | 40.70 |
| qwen3-4b | test | 297 | 48.82 | 56.41 |

- On test, em_f1 matched the official scorer CLI to 2 decimals for both models.

Generation speed (`batch_size=16`, T4), s/question:

| Model | val1000 | test |
|---|---|---|
| qwen2.5-1.5b | 0.055 | 0.055 |
| qwen3-4b | 0.140 | 0.148 |

## 2026-12-04 – BM25 Recall@k, answer-in-docs ceiling, oracle passages

- **Source notebook:** `notebooks/06_recall_oracle.ipynb` (commit `442d2c5`)
- **Environment:** Colab CPU runtime.
- has_answer is read from the chunks files (official scorer normalisation, whole-word match), not recomputed.
- Recall@k: % of questions with a has_answer passage among the top-k BM25 ids. The denominator is all questions; an empty ranking is a miss.
- Ceiling: % of questions with any has_answer passage.

From `results/retrieval_bm25.json` (1 decimal):

| Split | R@1 | R@3 | R@5 | R@10 | R@20 | R@50 | Ceiling |
|---|---|---|---|---|---|---|---|
| test (297) | 66.7 | 83.8 | 91.9 | 96.0 | 99.0 | 99.7 | 100.0 |
| val (7900) | 55.4 | 73.1 | 80.3 | 88.0 | 93.1 | 97.0 | 99.2 |

- Oracle ranking: the has_answer passages, those in the BM25 top-50 first (BM25 order), then the rest in passage order.
- Empty oracle lists: test 0, val 61 (questions without any has_answer passage; they fall back to the closed-book prompt).
- All integrity asserts passed (recall monotone in k, R@50 ≤ ceiling, ceiling = chunk answer_rate, empty-oracle count, every test oracle id is a has_answer passage).
- Note: recall is high because retrieval is per question (only the question's own Wikipedia pages), not open-corpus. Test is easier than val here too (R@1 66.7 vs 55.4), as in the closed-book EM.

## 2026-12-04 – Tuning k

- **Source notebook:** `notebooks/06_tune_k.ipynb` (commit `13669ca`)
- **Environment:** Colab Tesla T4, `batch_size=16`.
- Qwen/Qwen2.5-1.5B-Instruct, VAL-1000, RAG with BM25 top-k, prompt v4.

From `results/k_tuning_v4.json`:

| k | EM | F1 | s/question | >5 words | Refusals |
|---|---|---|---|---|---|
| 0 (closed-book) | 24.60 | 28.81 | – | 15 | 0 |
| 1 | 43.10 | 49.63 | 0.081 | 9 | 0 |
| 3 | 50.70 | 57.69 | 0.151 | 18 | 0 |
| 5 | 53.40 | 60.33 | 0.216 | 15 | 0 |

- Rule: highest EM; a smaller k wins only if it is within 0.5 EM points. Chosen k = 5, used for every RAG and oracle run.
- EM still rises at k = 5 (edge of the tested range 1/3/5); larger k was not tested.
- Refusals are counted with a keyword filter ("not mentioned", "not provided", "does not contain", "cannot be", "no information", "context"), so the count is approximate.
- Val vs test gap check: the official CLI matches em_f1 on VAL-1000 (EM 24.60, F1 28.81). In 20 random closed-book misses, none was a correct answer rejected by the scorer; all were genuine errors. The val/test gap is therefore not a scoring artefact; the verified test questions appear easier (BM25 R@1 is also higher: 66.7 vs 55.4).

## 2026-12-05 – Cross-encoder reranking

- **Source notebook:** `notebooks/07_rerank.ipynb` (commit `1cd144a`)
- **Environment:** Colab Tesla T4, sentence-transformers 5.7.0.
- Model: `cross-encoder/ms-marco-MiniLM-L6-v2`. Pairs (question, passage); only the BM25 top-50 ids are rescored, so Recall@50 and the ceiling cannot change.

From `results/retrieval_bm25.json` and `results/retrieval_rerank.json` (1 decimal):

| Split | Method | R@1 | R@3 | R@5 | R@10 | R@20 | R@50 | Ceiling |
|---|---|---|---|---|---|---|---|---|
| test | BM25 | 66.7 | 83.8 | 91.9 | 96.0 | 99.0 | 99.7 | 100.0 |
| test | BM25+rerank | 81.5 | 91.6 | 96.0 | 98.0 | 99.0 | 99.7 | 100.0 |
| val | BM25 | 55.4 | 73.1 | 80.3 | 88.0 | 93.1 | 97.0 | 99.2 |
| val | BM25+rerank | 73.3 | 85.3 | 89.1 | 92.6 | 94.9 | 97.0 | 99.2 |

- At the chosen k = 5: test 91.9 -> 96.0, val 80.3 -> 89.1. R@1 gains: +14.8 (test), +17.9 (val).
- Cost: rerank 103.6 ms/question (test), 98.8 ms/question (val), cross-encoder scoring only, T4 GPU. BM25: 78.5 / 42.3 ms/question on CPU, including the per-question index build. Different hardware, so not a direct ratio.
- All integrity asserts passed (row counts, qid order, unchanged id set per question, descending scores, R@50 and ceiling equal to BM25). A rerun resumed all questions without recomputing (resume check).

## 2026-12-06 – RAG, reranked RAG and oracle runs

- **Source notebook:** `notebooks/08_qa_runs.ipynb` (commit `68e3d0b`)
- **Environment:** Colab Tesla T4, fp16, `batch_size=16`.
- Setup: prompt v4, k = 5 (from k tuning), greedy, `max_new_tokens=32`. Both models, VAL-1000 and TEST. Contexts: BM25 top-5, BM25+cross-encoder top-5, oracle top-5 (empty oracle list -> closed-book prompt; 17 such questions on VAL-1000, 0 on TEST).

Table 2 (EM / F1), from `results/qa_v4.json`:

| Model | Cond | VAL-1000 EM | VAL-1000 F1 | TEST EM | TEST F1 |
|---|---|---|---|---|---|
| qwen2.5-1.5b | cb | 24.60 | 28.81 | 36.70 | 42.97 |
| qwen2.5-1.5b | ragbm25 | 53.40 | 60.33 | 75.76 | 81.43 |
| qwen2.5-1.5b | ragrerank | 58.30 | 65.46 | 79.46 | 85.67 |
| qwen2.5-1.5b | oracle | 66.60 | 74.10 | 84.18 | 89.85 |
| qwen3-4b | cb | 35.30 | 40.70 | 48.82 | 56.41 |
| qwen3-4b | ragbm25 | 59.80 | 67.60 | 82.15 | 87.95 |
| qwen3-4b | ragrerank | 64.60 | 73.16 | 85.52 | 91.31 |
| qwen3-4b | oracle | 71.30 | 78.63 | 88.89 | 94.34 |

- Ordering CB < RAG-BM25 < RAG-rerank < oracle holds for both models on both splits.
- Share of the CB -> oracle gap closed on TEST: 1.5B 82% (BM25) / 90% (rerank); 4B 83% / 92%. Reranking adds +3.7 / +3.4 EM on TEST (about 10-11 questions; significance via bootstrap CI, pending).
- Model gap (4B minus 1.5B, TEST EM) shrinks with better context: 12.1 (CB), 6.4 (BM25), 6.1 (rerank), 4.7 (oracle).
- Checks: TEST scores match the official scorer CLI for every condition; 1.5B RAG-BM25 VAL-1000 answers are 1000/1000 identical to the k-tuning run (determinism). Long answers (>5 words) stay at or below 3.1%. The keyword refusal heuristic flags a few 4B RAG answers on VAL-1000 (9 BM25, 6 rerank, 3 oracle).
- Speed: 1.5B 0.24-0.25 s/question, 4B 0.68-0.72 s/question, no OOM at `batch_size=16`.

## 2026-12-06 – Retrieval vs generator and CB vs RAG analysis (notebooks/09_analysis.ipynb, commit 1b77850)

- Definitions: in_context = first_hit <= k (k = 5, Recall@k containment rule). Table 4 per RAG run: correct / generator_error (in context, EM 0) / parametric (not in context, EM 1) / retrieval_error. Table 5 vs closed-book, same model: both_right / helps / hurts / both_wrong. Per-question EM from the official scorer.

Table 4, TEST (counts, n = 297):

| Model | Cond | correct | generator_error | parametric | retrieval_error |
|---|---|---|---|---|---|
| qwen2.5-1.5b | ragbm25 | 220 | 53 | 5 | 19 |
| qwen2.5-1.5b | ragrerank | 233 | 52 | 3 | 9 |
| qwen3-4b | ragbm25 | 232 | 41 | 12 | 12 |
| qwen3-4b | ragrerank | 248 | 37 | 6 | 6 |

Table 5, TEST (counts):

| Model | Cond | both_right | helps | hurts | both_wrong |
|---|---|---|---|---|---|
| qwen2.5-1.5b | ragbm25 | 95 | 130 | 14 | 58 |
| qwen2.5-1.5b | ragrerank | 93 | 143 | 16 | 45 |
| qwen2.5-1.5b | oracle | 97 | 153 | 12 | 35 |
| qwen3-4b | ragbm25 | 132 | 112 | 13 | 40 |
| qwen3-4b | ragrerank | 131 | 123 | 14 | 29 |
| qwen3-4b | oracle | 136 | 128 | 9 | 24 |

- VAL-1000 numbers are in `results/analysis_v4.json`. VAL-1000 in-context rate is 72.5 (BM25) / 83.3 (rerank), below Recall@5 on all 7900 val questions (80.3 / 89.1).
- Findings: on TEST, 74-86% of wrong answers are generator errors (answer in the top-5, EM 0). Reranking halves retrieval errors (19 -> 9, 12 -> 6) but barely changes generator errors (53 -> 52, 41 -> 37). Hurts stay at 3-5%, non-zero even for oracle. Generator errors are an upper bound: they include alias mismatches and incidental has_answer matches.
- Checks: per-question EM means reproduce `qa_v4.json`; TEST in-context rate equals Recall@5; (helps - hurts)/n equals EM(RAG) - EM(CB) everywhere.

## 2026-12-07 – Bootstrap confidence intervals (notebooks/10_bootstrap.ipynb, commits 1fdd769 and ccc47cd)

- Setup: TEST (297), per-question EM/F1 from the official scorer, 1000 percentile-bootstrap resamples, seed 0, 95% CI. Paired bootstrap (same resampled questions) for differences; significant = CI excludes 0.

Table 2, TEST:

| Model | Cond | EM [95% CI] | F1 [95% CI] |
|---|---|---|---|
| qwen2.5-1.5b | cb | 36.70 [31.30, 42.42] | 42.97 [37.67, 48.49] |
| qwen2.5-1.5b | ragbm25 | 75.76 [71.04, 80.47] | 81.43 [77.53, 85.34] |
| qwen2.5-1.5b | ragrerank | 79.46 [75.08, 83.84] | 85.67 [81.91, 89.27] |
| qwen2.5-1.5b | oracle | 84.18 [80.13, 87.88] | 89.85 [86.83, 92.55] |
| qwen3-4b | cb | 48.82 [43.10, 54.88] | 56.41 [51.35, 61.81] |
| qwen3-4b | ragbm25 | 82.15 [78.11, 85.87] | 87.95 [84.60, 91.13] |
| qwen3-4b | ragrerank | 85.52 [81.82, 89.23] | 91.31 [88.51, 93.84] |
| qwen3-4b | oracle | 88.89 [85.19, 91.93] | 94.34 [92.10, 96.34] |

- Paired EM differences: RAG-BM25 - CB +39.06 / +33.33 (1.5B / 4B), oracle - CB +47.47 / +40.07, oracle - RAG-rerank +4.71 / +3.37, 4B - 1.5B +12.12 (CB), +6.40 (BM25), +6.06 (rerank), +4.71 (oracle): all significant.
- RAG-rerank - RAG-BM25: EM +3.70 [-0.67, +8.08] (1.5B), +3.37 [-0.34, +7.07] (4B): NOT significant; F1 +4.24 [+0.60, +7.89] and +3.37 [+0.51, +6.48]: significant.
- Borderline: oracle - RAG-rerank and 4B - 1.5B on oracle have a lower bound of +0.67 (2 questions). 24 comparisons, no multiple-testing correction.
- Poster figure: `results/fig_qa_test.png` (TEST EM per condition and model, 95% CI error bars).

## 2026-12-10 – Global corpus BM25 (notebooks/13_global_retrieval.ipynb, commit 1807c46)

- Why: instructor feedback at the poster session: retrieve from one shared corpus instead of each question's own articles.
- Setup: corpus = union of the doc_files of val and test, 9116 articles, each chunked once (100 words, stride 50) -> 676,299 passages; one bm25s index (English stopwords, no stemmer), build 132 s, 2.4 GB RAM; top-50 per question, 13.5 ms/question (test), 7.0 (val). has_answer counts a passage from any article (open-domain definition).

Recall@k (%), per-question (`results/retrieval_bm25.json`) vs global (`results/retrieval_bm25global.json`):

| split | scope | R@1 | R@3 | R@5 | R@10 | R@20 | R@50 | own-doc share of top-5 |
|---|---|---|---|---|---|---|---|---|
| test | per-question | 66.7 | 83.8 | 91.9 | 96.0 | 99.0 | 99.7 | 100.0 |
| test | global | 63.6 | 82.2 | 88.9 | 91.6 | 94.9 | 98.7 | 62.8 |
| val | per-question | 55.4 | 73.1 | 80.3 | 88.0 | 93.1 | 97.0 | 100.0 |
| val | global | 52.3 | 69.3 | 76.0 | 83.6 | 88.8 | 93.5 | 55.6 |

- Findings: Recall drops by 1.7-4.3 points at k <= 5 (R@5 -3.0 test, -4.3 val) and by 4-5 at k = 10-20; 37-44% of the top-5 passages come from other questions' articles. 20 test questions lose the answer from the top-5 (e.g. Acmeism -> Irish_poetry.txt, Smersh -> KGB.txt).
- Caveat: the corpus holds only the articles linked to val/test questions, so it is easier than full-Wikipedia open-domain retrieval; answer hits in other articles can include incidental alias matches.

## 2026-12-10 – LLM-as-a-judge j1 (notebooks/14_judge.ipynb, commits fe6cdea and d969303)

- Setup: Qwen3-4B-Instruct-2507 as judge, greedy, max 5 new tokens; input question, gold Value, first 15 aliases, prediction; output CORRECT/INCORRECT; 3 invented few-shot examples. Prompt fixed on 20 VAL-1000 cases (20/20 agreed with a human check), no revision. 8 TEST runs x 297, 0 unparsed, ~57 s per run on a T4.

TEST (n = 297, `results/judge_j1.json`; EM1&J0 / EM0&J1 are question counts):

| model | cond | EM | judge acc | EM1&J0 | EM0&J1 |
|---|---|---|---|---|---|
| qwen2.5-1.5b | cb | 36.70 | 40.74 | 2 | 14 |
| qwen2.5-1.5b | ragbm25 | 75.76 | 78.79 | 5 | 14 |
| qwen2.5-1.5b | ragrerank | 79.46 | 84.51 | 4 | 19 |
| qwen2.5-1.5b | oracle | 84.18 | 87.21 | 7 | 16 |
| qwen3-4b | cb | 48.82 | 51.85 | 7 | 16 |
| qwen3-4b | ragbm25 | 82.15 | 85.86 | 6 | 17 |
| qwen3-4b | ragrerank | 85.52 | 89.23 | 7 | 18 |
| qwen3-4b | oracle | 88.89 | 92.26 | 9 | 19 |

- Findings: judge accuracy is 3.0-5.1 points above EM in every condition, the ranking of conditions is unchanged; 4.7-6.4% of test questions are EM-wrong but judge-correct. Disagreement goes both ways: the 47 EM1&J0 cases are 16 questions; only 1 is due to the 15-alias limit, 11 match no raw alias (EM accepts them through the verified set's HumanAnswers, which the official scorer adds to the ground truths: `third_party/triviaqa/evaluation/triviaqa_evaluation.py:77`). By hand: judge too strict on 5 (full titles, qualifiers), judge defensible and EM too lenient on 8 (noisy gold answers), 3 debatable. Kept j1: no prompt change after seeing test cases.
- Manual annotation sample: 100 random (model, cond, qid) test outputs (seed 0), 72 with EM = 1; blind files A_50.csv / B_50.csv on Drive; labelling next.

## 2026-12-12 – Global corpus reranking (notebooks/15_global_rerank.ipynb, commit e905ef0)

- Setup: the global BM25 top-50 (676,299-passage corpus) reranked with the same cross-encoder (ms-marco-MiniLM-L6-v2, batch 64) as the per-question reranking; texts loaded from the corpus 1000 questions at a time. 138 ms/question (test), 117 ms/question (val, 924 s in total) on a T4.

Recall@k (%), per-question (`results/retrieval_bm25.json`, `results/retrieval_rerank.json`) vs global (`results/retrieval_bm25global.json`, `results/retrieval_rerankglobal.json`):

| split | scope | method | R@1 | R@3 | R@5 | R@10 | R@20 | R@50 | own-doc share of top-5 |
|---|---|---|---|---|---|---|---|---|---|
| test | per-question | BM25 | 66.7 | 83.8 | 91.9 | 96.0 | 99.0 | 99.7 | 100.0 |
| test | per-question | rerank | 81.5 | 91.6 | 96.0 | 98.0 | 99.0 | 99.7 | 100.0 |
| test | global | BM25 | 63.6 | 82.2 | 88.9 | 91.6 | 94.9 | 98.7 | 62.8 |
| test | global | rerank | 79.5 | 90.6 | 94.6 | 97.3 | 98.7 | 98.7 | 71.1 |
| val | per-question | BM25 | 55.4 | 73.1 | 80.3 | 88.0 | 93.1 | 97.0 | 100.0 |
| val | per-question | rerank | 73.3 | 85.3 | 89.1 | 92.6 | 94.9 | 97.0 | 100.0 |
| val | global | BM25 | 52.3 | 69.3 | 76.0 | 83.6 | 88.8 | 93.5 | 55.6 |
| val | global | rerank | 71.7 | 83.6 | 86.7 | 89.8 | 91.9 | 93.5 | 61.9 |

- Findings: reranking helps more in the global scope (R@5 +5.7 test / +10.7 val vs +4.0 / +8.8 per-question); global rerank R@5 is above per-question BM25 and 1.3 / 2.4 points below per-question rerank. The own-doc share of the top-5 rises (62.8 -> 71.1, 55.6 -> 61.9), so the reranker filters out part of the passages from other questions' articles. 17 test questions enter the top-5 after reranking (e.g. Smersh: BM25 top-1 from KGB.txt, rerank top-1 from its own Death_to_Spies.txt).
- Checks: same pid set per question as global BM25; R@50 unchanged (98.7 / 93.5).

## 2026-12-12 – RAG on the global corpus (notebooks/16_global_qa.ipynb, commits f380a1f and 9a886d1)

- Setup: identical to 08 (prompt v4, k = 5, greedy, max_new_tokens 32, batch 16, same splits and official scorer); contexts = first 5 pids of the global BM25 / global rerank rankings, texts from `corpus/global.jsonl`. Every context has 5 passages. OOM fix for the 4B model: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` and JAX on CPU (bm25s import); no effect on the numbers. TEST scores match the official scorer CLI.

EM, per-question (`results/qa_v4.json`) vs global (`results/qa_global_v4.json`):

| model | split | CB | RAG-BM25 | RAG-BM25-global | RAG-rerank | RAG-rerank-global | Oracle |
|---|---|---|---|---|---|---|---|
| qwen2.5-1.5b | val1000 | 24.60 | 53.40 | 48.90 | 58.30 | 54.80 | 66.60 |
| qwen2.5-1.5b | test | 36.70 | 75.76 | 70.37 | 79.46 | 76.43 | 84.18 |
| qwen3-4b | val1000 | 35.30 | 59.80 | 54.70 | 64.60 | 63.20 | 71.30 |
| qwen3-4b | test | 48.82 | 82.15 | 79.80 | 85.52 | 83.84 | 88.89 |

Global F1 (BM25-global / rerank-global): test 76.14 / 82.36 for 1.5B, 86.82 / 89.72 for 4B; val1000 55.50 / 62.32 for 1.5B, 62.75 / 71.38 for 4B.

- Findings: the global scope costs 2-5 EM on TEST (BM25 -5.39 / -2.36, rerank -3.03 / -1.68 for 1.5B / 4B); reranking gains more in the global scope (+6.06 / +4.04 EM vs +3.70 / +3.37 per-question); global rerank is above per-question BM25 for both models on both splits. Gap closed (CB -> oracle), global: BM25 71% / 77%, rerank 84% / 87%. The 1.5B model loses more EM than Recall@5 drops (-5.4 vs -3.0), possibly distracting passages from other articles (to be checked with the retrieval-vs-generator split). Significance not tested yet (paired bootstrap next).

## 2026-12-12 – Global corpus: retrieval vs generator analysis (Tables 4 and 5, distractors) (notebooks/17_global_analysis.ipynb, commit e47e90a)

- Setup: the 09 analysis repeated for the global runs of 16, k = 5, same definitions. `ragbm25global` uses the `bm25global` hits, `ragrerankglobal` the `rerankglobal` hits; in_context = first_hit <= 5 in the global ranking. Distractors: among the in-context questions, generator error rate (EM 0) when all 5 passages come from the question's own articles (own_top5 = 5, "all own") vs when at least one comes from another question's article (own_top5 < 5, "mixed"). Output `results/analysis_global_v4.json`.

Table 4, TEST (counts, n = 297; per-question rows from `results/analysis_v4.json`; gen_share = generator_error / all errors):

| Model | Scope | Cond | correct | generator_error | parametric | retrieval_error | gen_share |
|---|---|---|---|---|---|---|---|
| qwen2.5-1.5b | per-question | ragbm25 | 220 | 53 | 5 | 19 | 73.6% |
| qwen2.5-1.5b | global | ragbm25global | 201 | 63 | 8 | 25 | 71.6% |
| qwen2.5-1.5b | per-question | ragrerank | 233 | 52 | 3 | 9 | 85.2% |
| qwen2.5-1.5b | global | ragrerankglobal | 224 | 57 | 3 | 13 | 81.4% |
| qwen3-4b | per-question | ragbm25 | 232 | 41 | 12 | 12 | 77.4% |
| qwen3-4b | global | ragbm25global | 226 | 38 | 11 | 22 | 63.3% |
| qwen3-4b | per-question | ragrerank | 248 | 37 | 6 | 6 | 86.0% |
| qwen3-4b | global | ragrerankglobal | 243 | 38 | 6 | 10 | 79.2% |

Table 5, TEST (counts, vs closed-book, same model):

| Model | Cond | both_right | helps | hurts | both_wrong | net helps - hurts |
|---|---|---|---|---|---|---|
| qwen2.5-1.5b | ragbm25global | 90 | 119 | 19 | 69 | +100 (+33.7%) |
| qwen2.5-1.5b | ragrerankglobal | 94 | 133 | 15 | 55 | +118 (+39.7%) |
| qwen3-4b | ragbm25global | 130 | 107 | 15 | 45 | +92 (+31.0%) |
| qwen3-4b | ragrerankglobal | 130 | 119 | 15 | 33 | +104 (+35.0%) |

Distractors: generator error rate among in-context questions (n = question count):

| Split | Model | Cond | all own: n | all own: rate | mixed: n | mixed: rate |
|---|---|---|---|---|---|---|
| test | qwen2.5-1.5b | ragbm25global | 76 | 18.4% | 188 | 26.1% |
| test | qwen2.5-1.5b | ragrerankglobal | 108 | 18.5% | 173 | 21.4% |
| test | qwen3-4b | ragbm25global | 76 | 11.8% | 188 | 15.4% |
| test | qwen3-4b | ragrerankglobal | 108 | 14.8% | 173 | 12.7% |
| val1000 | qwen2.5-1.5b | ragbm25global | 173 | 30.1% | 484 | 34.5% |
| val1000 | qwen2.5-1.5b | ragrerankglobal | 230 | 30.9% | 569 | 35.9% |
| val1000 | qwen3-4b | ragbm25global | 173 | 30.6% | 484 | 27.5% |
| val1000 | qwen3-4b | ragrerankglobal | 230 | 22.2% | 569 | 26.7% |

- VAL-1000 Tables 4 and 5 are in `results/analysis_global_v4.json`. VAL-1000 global in-context rate is 65.7 (BM25) / 79.9 (rerank).
- Findings: for the 4B model the scope loss is on the retrieval side: retrieval errors rise (12 -> 22 BM25, 6 -> 10 rerank) while generator errors do not (41 -> 38, 37 -> 38). For the 1.5B model both rise (generator 53 -> 63 / 52 -> 57, retrieval 19 -> 25 / 9 -> 13), which fits its EM loss being larger than the Recall@5 drop (-5.4 vs -3.0). Net helps - hurts stays at +31 to +40% of TEST questions in the global scope.
- Distractors: for 1.5B the mixed group has the higher generator error rate in all four runs (+7.6 / +2.9 points on TEST, +4.4 / +5.0 on VAL-1000, BM25 / rerank); for 4B there is no consistent direction (+3.6 / -2.1 on TEST, -3.2 / +4.5 on VAL-1000). Descriptive only, not causal: the groups select themselves (a question gets a mixed top-5 when other articles match its words, which may also make it harder), n is small (76-230 in the all-own groups), and no significance test was run.
- Note: not every global loss is a distractor effect. Example (TEST, 1.5B): "Who composed the ballet 'Swan Lake'?" is right with per-question BM25 but wrong with global BM25 (Georges Jacoby) although own_top5 = 5 and first_hit = 2: the global IDF reorders the passages within the question's own article too, so the top-5 differs even without foreign passages.
- Checks: per-question EM means reproduce `qa_global_v4.json` and `qa_v4.json`; TEST in-context rate equals the global Recall@5 (88.89 BM25, 94.61 rerank); (helps - hurts)/n equals EM(global) - EM(CB) everywhere; the two distractor groups add up to Table 4's correct + generator_error.

## 2026-12-12 – Judge j1 on the global runs (notebooks/14_judge.ipynb)

- Setup: the same j1 judge (unchanged prompt and few-shot examples) re-run with the 4 global TEST runs added; the 8 earlier runs in `results/judge_j1.json` are unchanged. 0 unparsed.

TEST (n = 297, `results/judge_j1.json`; EM1&J0 / EM0&J1 are question counts):

| model | cond | EM | judge acc | EM1&J0 | EM0&J1 |
|---|---|---|---|---|---|
| qwen2.5-1.5b | ragbm25global | 70.37 | 74.07 | 3 | 14 |
| qwen2.5-1.5b | ragrerankglobal | 76.43 | 81.14 | 3 | 17 |
| qwen3-4b | ragbm25global | 79.80 | 86.20 | 4 | 23 |
| qwen3-4b | ragrerankglobal | 83.84 | 88.22 | 7 | 20 |

- Findings: scope loss (global - per-question) by judge accuracy is 1.5B BM25 -4.71, rerank -3.37; 4B BM25 +0.34, rerank -1.01, vs by EM -5.39, -3.03, -2.36, -1.68. The judge shrinks the 4B BM25 loss to zero; for 1.5B the loss remains. EM1&J0 over all 12 runs: 64 cases, the same 16 questions as on the 8 per-question runs.
- Note: 4B BM25-global has the most EM0&J1 cases (23), so its judge gain rests on judge-only acceptances; how accurate the judge is will be measured against the manual labels (Table 6).

## 2026-12-12 – Bootstrap for the global corpus runs (notebooks/18_bootstrap_global.ipynb, commit 6c2bb8f)

- Setup: as in 10: TEST (297), per-question EM/F1 from the official scorer, 1000 percentile-bootstrap resamples, seed 0, 95% CI; paired bootstrap for differences, significant = CI excludes 0. The 8 per-question CIs reproduce `results/bootstrap_v4.json`. Output `results/bootstrap_global_v4.json`.

TEST, global runs:

| Model | Cond | EM [95% CI] | F1 [95% CI] |
|---|---|---|---|
| qwen2.5-1.5b | ragbm25global | 70.37 [65.32, 75.42] | 76.14 [71.93, 80.43] |
| qwen2.5-1.5b | ragrerankglobal | 76.43 [71.38, 81.14] | 82.36 [78.18, 86.43] |
| qwen3-4b | ragbm25global | 79.80 [75.08, 84.18] | 86.82 [83.13, 90.30] |
| qwen3-4b | ragrerankglobal | 83.84 [79.80, 87.88] | 89.72 [86.65, 92.53] |

Paired differences, EM [95% CI] (F1 in brackets), * = significant:

| Comparison | qwen2.5-1.5b | qwen3-4b |
|---|---|---|
| scope, BM25: ragbm25global - ragbm25 | -5.39 [-10.44, -0.67]* (-5.29 [-9.38, -1.15]*) | -2.36 [-7.07, +1.68] (-1.13 [-4.85, +2.41]) |
| scope, rerank: ragrerankglobal - ragrerank | -3.03 [-6.40, +0.34] (-3.31 [-6.39, -0.08]*) | -1.68 [-4.72, +1.02] (-1.59 [-4.39, +1.01]) |
| ragrerankglobal - ragbm25global | +6.06 [+1.68, +10.77]* (+6.21 [+2.49, +10.00]*) | +4.04 [+0.34, +7.74]* (+2.91 [+0.20, +5.79]*) |
| ragrerankglobal - ragbm25 | +0.67 [-4.04, +5.39] (+0.93 [-3.23, +5.08]) | +1.68 [-2.03, +5.72] (+1.78 [-1.73, +5.19]) |
| ragbm25global - cb | +33.67 [+26.94, +40.40]* (+33.17 [+26.59, +39.10]*) | +30.98 [+23.91, +37.37]* (+30.41 [+24.48, +36.39]*) |
| oracle - ragrerankglobal | +7.74 [+3.03, +12.12]* (+7.49 [+3.19, +11.54]*) | +5.05 [+1.68, +8.75]* (+4.62 [+1.57, +7.84]*) |

- 4B - 1.5B: ragbm25global +9.43 [+4.71, +14.48]* (F1 +10.67 [+6.52, +15.02]*), ragrerankglobal +7.41 [+2.69, +12.12]* (F1 +7.37 [+3.34, +11.35]*).
- Findings: the scope loss is significant only for 1.5B BM25 (EM and F1), plus 1.5B rerank in F1 at the border (upper bound -0.08); none for 4B. Reranking in the global scope is significant for both models in EM too (per-question it was significant only in F1). Global rerank does not differ significantly from per-question BM25. The oracle gap stays significant.
- Caveat: 28 comparisons, no multiple-testing correction. Borderline results (a CI bound within 0.08-0.67 of 0: 1.5B BM25 scope EM, 1.5B rerank scope EM and F1, 4B rerank-in-global EM and F1) are fragile.

## 2026-12-12 – Judge validation against manual labels (Table 6) (notebooks/19_judge_validation.ipynb, commits 15bf0fc and e1dd2cd)

- Setup: 100 random TEST outputs (unique (model, cond, qid) triples, `random.Random(0)`, drawn in 14), 50 per annotator (A: ids 1-50, B: ids 51-100), labelled 1/0 by hand blind to EM, judge verdict, model and condition. No overlap between the annotators, so no inter-annotator κ. Reference = manual label; judge None counts as 0 (there were none). Cohen's κ via `evaluate.cohen_kappa`; paired bootstrap on the per-item agreement vectors (1000 resamples, seed 0, 95% CI). Output `results/judge_validation_j1.json`; labels in `results/annotation/` (71 of 100 labelled correct).

Main result (blind labels, n = 100):

| metric | accuracy | κ |
|---|---|---|
| judge j1 | 91.0 | 0.765 |
| EM | 93.0 | 0.828 |

| human \ judge | 1 | 0 |
|---|---|---|
| 1 | 70 | 1 |
| 0 | 8 | 21 |

| human \ EM | 1 | 0 |
|---|---|---|
| 1 | 68 | 3 |
| 0 | 4 | 25 |

- Paired bootstrap, agreement with the human label, judge - EM: -2.0 [-7.0, +3.0], not significant.
- Per annotator (descriptive, n = 50 each): A judge 92.0 / κ 0.802, EM 92.0 / κ 0.817; B judge 90.0 / κ 0.722, EM 94.0 / κ 0.841.
- Disagreements: judge != human ids 14, 26, 27, 38, 51, 54, 57, 64, 68; EM != human ids 12, 14, 38, 44, 54, 64, 68.
- The judge is lenient: 8 of its 9 disagreements are false positives (human 0, judge 1). 4 of them (54, 68, 64, 14) are the label errors of the sensitivity check below; the other 4 are genuine leniency: too general (27 'Napoleonic Wars' for Peninsular War, 51 'a spiral galaxy'), several answers (26 '"business" or "busyness"'), related concept (57 'Sails' for Wind). Its one false negative is 38 ('Fungi' for Mushroom, human 1, EM also 0).
- EM's 3 misses (human 1, EM 0) are 12 'Luteinizing hormone (LH)', 44 'brown bear' and 38 'Fungi'; the first two are real paraphrases that the judge accepts.
- Sensitivity (not blind: only the disagreeing rows were looked at again after the key was opened; supplement only): 2 clear label slips (ids 54, 68: prediction equals the gold answer letter for letter, label 0) and 2 labels against the labelling rule (ids 64 'Fleet Street', 14 'Livingston F.C': a qualifying word does not matter) corrected to 1.

| variant | judge acc | judge κ | EM acc | EM κ | judge - EM [95% CI] |
|---|---|---|---|---|---|
| blind (main) | 91.0 | 0.765 | 93.0 | 0.828 | -2.0 [-7.0, +3.0] |
| slips (54, 68) | 93.0 | 0.811 | 95.0 | 0.875 | -2.0 [-7.0, +3.0] |
| slips_and_rule (54, 68, 64, 14) | 95.0 | 0.861 | 97.0 | 0.923 | -2.0 [-7.0, +3.0] |

- Judge - EM stays -2.0 [-7.0, +3.0] in all variants (every corrected item had judge = EM = 1, so each correction adds one agreement to both and cancels in the difference).
- Conclusion: the judge does not agree with humans better than EM (κ substantial on the blind labels, almost perfect after the corrections; EM almost perfect throughout). EM stays the primary metric; the judge is reported as a secondary metric together with this validation. Caveat: the judge (Qwen3-4B-Instruct-2507) is the same model as the larger generator, so it judges its own outputs (self-judging).
