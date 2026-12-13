# RAG for open-domain QA on TriviaQA

A retrieval-augmented QA pipeline on the Wikipedia part of TriviaQA. BM25 returns the top 50 passages, a cross-encoder reranker (`cross-encoder/ms-marco-MiniLM-L6-v2`) reorders them, and the top 5 passages go to one of two generators, Qwen2.5-1.5B-Instruct or Qwen3-4B-Instruct-2507. Two baselines bracket the RAG runs: closed-book (no context) and oracle (answer-containing passages). Retrieval runs over a per-question corpus (the question's own evidence articles) and over a shared corpus (all VAL and TEST articles in one index). Answers are scored with the official TriviaQA scorer and, as a second metric, with an LLM judge validated against 100 manually labelled outputs.

## Splits

- **Validation (VAL):** the first 7,900 questions of `wikipedia-train.json`. Answer generation runs on **VAL-1000**, the first 1,000 VAL questions.
- **Test (TEST):** `verified-wikipedia-dev.json`, 297 verified questions.

## Results (TEST)

R@5 from Table 1 and EM / F1 from Table 2 of the report (`report/tables.tex`).

| Condition | R@5 | Qwen2.5-1.5B EM | F1 | Qwen3-4B EM | F1 |
|---|---:|---:|---:|---:|---:|
| Closed-book (CB) | – | 36.7 | 43.0 | 48.8 | 56.4 |
| RAG-BM25 | 91.9 | 75.8 | 81.4 | 82.2 | 87.9 |
| RAG-rerank | 96.0 | 79.5 | 85.7 | 85.5 | 91.3 |
| RAG-BM25 (shared) | 88.9 | 70.4 | 76.1 | 79.8 | 86.8 |
| RAG-rerank (shared) | 94.6 | 76.4 | 82.4 | 83.8 | 89.7 |
| Oracle | – | 84.2 | 89.8 | 88.9 | 94.3 |

Significance is from the paired bootstrap in `report/tables_appendix.tex` (95% CI of the EM difference excludes 0; no multiple-testing correction). Differences are computed before rounding, so they can differ by 0.1 from the difference of the rounded table values.

- **Retrieval gives the largest gain:** RAG-BM25 adds 39.1 EM to CB for Qwen2.5-1.5B and 33.3 for Qwen3-4B (both significant).
- **The reranker improves recall more than EM:** R@5 rises from 91.9 to 96.0, but the EM gain (+3.7 and +3.4) is not significant. The oracle is still significantly above RAG-rerank (+4.7 and +3.4).
- **The shared corpus costs EM, and the reranker recovers it:** with BM25, the shared corpus loses 5.4 EM for Qwen2.5-1.5B (significant) and 2.4 for Qwen3-4B (not significant). On the shared corpus, reranking adds 6.1 and 4.0 EM (both significant), and shared rerank does not differ significantly from per-question BM25.
- **Qwen3-4B is significantly better than Qwen2.5-1.5B in every condition**, by 12.1 EM closed-book down to 4.7 EM with oracle passages.

The LLM judge agrees with the 100 manual labels in 91.0% of cases (κ = 0.765), EM in 93.0% (κ = 0.828), so EM is the primary metric.

## Repository layout

- `src/` – pipeline modules: data, retrieval, generation, evaluation, judge.
- `notebooks/` – Colab notebooks that run the pipeline (see below).
- `scripts/make_tables.py` – writes the report's LaTeX tables from `results/*.json`.
- `third_party/` – external code, e.g. the official TriviaQA scorer.
- `results/` – metrics and figures written by the notebooks.
- `results/annotation/` – the 100-item manual annotation: `A_50_labeled.csv`, `B_50_labeled.csv` and the key `sample100_key.csv`. `14_judge` writes the blind files to Drive; the labelled files were copied here by hand.
- `report/` – the ACL report (LaTeX).
- `tests/` – unit tests for `src/` and `scripts/`.
- `docs/experiment_log.md` – measured numbers and design decisions cited in the report.
- `docs/report.pdf` – the compiled report.
- `docs/reading_notes/` – notes on the papers cited in the report.
- `docs/Final Project-RAG.pdf`, `docs/QA-systems.pdf` – course material (task description and lecture slides), not our work.
- `LICENSE` – MIT for our code; `third_party/triviaqa/` keeps its own Apache 2.0 license.

## How to run

The notebooks run in Google Colab: they clone this repo and keep data, chunks, rankings and predictions on Google Drive. Start with `00_setup.ipynb`. **GPU** marks the notebooks that need a T4 GPU runtime; the others run on CPU. Dependencies are in `requirements.txt` (the versions used in the report are pinned; `pytest` is for the tests).

| Notebook | GPU | What it does | Writes to `results/` |
|---|:-:|---|---|
| `00_setup` | GPU | Checks the GPU, mounts Drive, clones the repo, installs dependencies | – |
| `01_data` | | Downloads TriviaQA RC and builds the VAL, VAL-1000 and TEST splits (on Drive) | – |
| `02_generation` | GPU | Closed-book smoke test of both models on 20 VAL questions | – |
| `03_retrieval` | | Chunks the articles and builds the per-question BM25 rankings (on Drive) | – |
| `04_closed_book` | GPU | Closed-book runs on VAL-1000 and TEST | `cb_v4.json` |
| `05_rag_smoke` | GPU | RAG prompt smoke test, freezes the prompt | – |
| `06_recall_oracle` | | BM25 Recall@k and the oracle passage lists | `retrieval_bm25.json` |
| `06_tune_k` | GPU | Chooses k (passages in the prompt) on VAL-1000 | `k_tuning_v4.json` |
| `07_rerank` | GPU | Cross-encoder reranking of the BM25 top 50, Recall@k and timing | `retrieval_rerank.json` |
| `08_qa_runs` | GPU | RAG-BM25, RAG-rerank and oracle runs, both models | `qa_v4.json` |
| `09_analysis` | | Retrieval vs. generator errors, CB vs. RAG helps/hurts | `analysis_v4.json` |
| `10_bootstrap` | | Bootstrap CIs and paired comparisons on TEST | `bootstrap_v4.json`, `fig_qa_test.png` |
| `12_demo` | GPU | Interactive demo: one question, all systems side by side | – |
| `13_global_retrieval` | | BM25 over the shared corpus | `retrieval_bm25global.json` |
| `14_judge` | GPU | LLM judge on all TEST predictions; draws the annotation sample | `judge_j1.json` |
| `15_global_rerank` | GPU | Cross-encoder reranking on the shared corpus | `retrieval_rerankglobal.json` |
| `16_global_qa` | GPU | RAG runs on the shared corpus | `qa_global_v4.json` |
| `17_global_analysis` | | The `09` analysis for the shared-corpus runs | `analysis_global_v4.json` |
| `18_bootstrap_global` | | The `10` bootstrap for the shared-corpus runs | `bootstrap_global_v4.json` |
| `19_judge_validation` | | Judge and EM agreement with the manual labels in `results/annotation/` | `judge_validation_j1.json` |

Tables and tests run locally:

```bash
python scripts/make_tables.py
```

```bash
pytest
```

## Report

`report/acl_latex.tex` is the report, built on the ACL template. `report/tables.tex` and `report/tables_appendix.tex` are generated by `scripts/make_tables.py`: do not edit them by hand, re-run the script instead.
