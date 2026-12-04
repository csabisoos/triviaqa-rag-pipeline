# RAG for open-domain QA on TriviaQA

A retrieval-augmented QA pipeline on TriviaQA: a BM25 retriever with a cross-encoder reranker feeds two Qwen generators (Qwen2.5-1.5B-Instruct and Qwen3-4B-Instruct-2507). Results are compared against closed-book and oracle baselines and evaluated with the official TriviaQA scorer.

## Splits

- **Validation:** the first 7,900 questions of `wikipedia-train.json`.
- **Test:** `verified-wikipedia-dev.json`.

## Repository layout

- `src/` – pipeline modules: data, retrieval, generation, evaluation.
- `notebooks/` – Colab notebooks that run the pipeline.
- `third_party/` – external code, e.g. the official TriviaQA scorer.
- `results/` – predictions and metrics.
- `docs/experiment_log.md` – measured numbers and design decisions cited in the report.

## How to run

Open `notebooks/00_setup.ipynb` in Google Colab (T4 GPU).
