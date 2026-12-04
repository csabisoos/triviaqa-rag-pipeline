"""Retrieval: BM25 first stage (bm25s), one index per question over its own passages; cross-encoder reranking."""
import json
import logging
import os
import time

import bm25s

try:
    from . import data
except ImportError:  # src/ itself on sys.path (tests)
    import data

# bm25s logs every index build at DEBUG; we build one per question, so keep it quiet.
logging.getLogger("bm25s").setLevel(logging.WARNING)


def bm25_rank(question, passage_texts, k=50):
    """Rank passage_texts for question with BM25; return (ids, scores), best first, at most k.

    Empty lists if there are no passages or no query token occurs in the passages' vocabulary.
    """
    corpus_tokens = bm25s.tokenize(passage_texts, stopwords="en", return_ids=False, show_progress=False)
    query_tokens = bm25s.tokenize(question, stopwords="en", return_ids=False, show_progress=False)
    # also guards bm25s.index, which fails on an empty vocabulary
    if not set(query_tokens[0]) & {t for doc in corpus_tokens for t in doc}:
        return [], []
    retriever = bm25s.BM25()
    retriever.index(corpus_tokens, show_progress=False)
    ids, scores = retriever.retrieve(query_tokens, k=min(k, len(passage_texts)), show_progress=False)
    return ids[0].tolist(), scores[0].tolist()


def run_bm25(chunks_path, records, out_path, k=50):
    """Write {"qid", "ids", "scores"} JSONL lines for records, ids indexing the qid's chunks passages.

    Resumable like data.write_chunks (done qids skipped, partial last line cut).
    Returns {"questions": n written now, "skipped": n already done, "seconds": wall time}.
    """
    start = time.time()
    done = data.resume_jsonl(out_path, lambda row: True)
    todo = {r["qid"]: r["question"] for r in records if r["qid"] not in done}
    written = 0
    with open(chunks_path, encoding="utf-8") as fin, open(out_path, "a", encoding="utf-8") as fout:
        for line in fin:
            row = json.loads(line)
            if row["qid"] not in todo:
                continue
            ids, scores = bm25_rank(todo.pop(row["qid"]), [p["text"] for p in row["passages"]], k)
            fout.write(json.dumps({"qid": row["qid"], "ids": ids, "scores": scores}) + "\n")
            fout.flush()
            written += 1
    if todo:
        raise KeyError(f"{len(todo)} qids missing from {chunks_path}, e.g. {next(iter(todo))}")
    return {"questions": written, "skipped": len(records) - written,
            "seconds": time.time() - start}


def load_cross_encoder(model_name="cross-encoder/ms-marco-MiniLM-L6-v2"):
    """sentence_transformers CrossEncoder; device=None picks the GPU when one is available."""
    from sentence_transformers import CrossEncoder  # imported here so BM25-only use needs no torch

    return CrossEncoder(model_name)


def rerank(ce, question, passage_texts, ids, batch_size=64):
    """Score (question, passage_texts[i]) for i in ids with ce; return (ids, scores) by descending score.

    passage_texts is the qid's full passage list, ids index it. Ties keep the input order; [] stays [].
    """
    if not ids:
        return [], []
    scores = ce.predict([(question, passage_texts[i]) for i in ids], batch_size=batch_size,
                        show_progress_bar=False)
    ranked = sorted(zip(ids, (float(s) for s in scores)), key=lambda p: -p[1])
    return [i for i, _ in ranked], [s for _, s in ranked]


def run_rerank(ce, chunks_path, bm25_path, records, out_path, batch_size=64):
    """Rerank each record's BM25 ids with ce; write {"qid", "ids", "scores"} JSONL in bm25 file order.

    Chunks are streamed, the bm25 file is loaded into a dict. Resumable like run_bm25.
    Returns {"questions": n written now, "skipped": n already done,
    "seconds": time spent in rerank (cross-encoder scoring) only}.
    """
    done = data.resume_jsonl(out_path, lambda row: True)
    todo = {r["qid"]: r["question"] for r in records if r["qid"] not in done}
    with open(bm25_path, encoding="utf-8") as f:
        bm25 = {row["qid"]: row["ids"] for row in map(json.loads, f)}
    written, seconds = 0, 0.0
    # run_bm25 wrote the bm25 file in chunks order, so streaming chunks keeps the bm25 order
    with open(chunks_path, encoding="utf-8") as fin, open(out_path, "a", encoding="utf-8") as fout:
        for line in fin:
            row = json.loads(line)
            if row["qid"] not in todo:
                continue
            t = time.time()
            ids, scores = rerank(ce, todo.pop(row["qid"]), [p["text"] for p in row["passages"]],
                                 bm25[row["qid"]], batch_size)
            seconds += time.time() - t
            fout.write(json.dumps({"qid": row["qid"], "ids": ids, "scores": scores}) + "\n")
            fout.flush()
            written += 1
    if todo:
        raise KeyError(f"{len(todo)} qids missing from {chunks_path}, e.g. {next(iter(todo))}")
    return {"questions": written, "skipped": len(records) - written, "seconds": seconds}


def retrieval_hits(chunks_path, ranking_path):
    """Return qid -> {"first_hit": 1-based rank of the first has_answer passage or None, "any_answer"}.

    Works with any {"qid", "ids", ...} ranking file; has_answer is read from the chunks file (streamed).
    A ranking qid missing from the chunks file raises KeyError.
    """
    with open(ranking_path, encoding="utf-8") as f:
        todo = {row["qid"]: row["ids"] for row in map(json.loads, f)}
    hits = {}
    with open(chunks_path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["qid"] not in todo:
                continue
            flags = [p["has_answer"] for p in row["passages"]]
            ids = todo.pop(row["qid"])
            hits[row["qid"]] = {"first_hit": next((r for r, i in enumerate(ids, 1) if flags[i]), None),
                                "any_answer": any(flags)}
    if todo:
        raise KeyError(f"{len(todo)} qids missing from {chunks_path}, e.g. {next(iter(todo))}")
    return hits


def recall_at_k(hits, ks=(1, 3, 5, 10, 20, 50)):
    """Recall@k and the answer-in-docs ceiling (percent of all questions in hits), plus n."""
    n = len(hits)
    out = {f"recall@{k}": 100 * sum(h["first_hit"] is not None and h["first_hit"] <= k
                                    for h in hits.values()) / n for k in ks}
    out["ceiling"] = 100 * sum(h["any_answer"] for h in hits.values()) / n
    out["n"] = n
    return out


def write_oracle(chunks_path, bm25_path, out_path):
    """Write {"qid", "ids"} JSONL in chunks order: has_answer passages, BM25-ranked ones first (BM25 order),
    then the rest in passage order; [] if none. Written to a temp file, then renamed.
    Returns {"questions": n, "empty": n with an empty list}.
    """
    with open(bm25_path, encoding="utf-8") as f:
        bm25 = {row["qid"]: row["ids"] for row in map(json.loads, f)}
    n = empty = 0
    tmp = out_path + ".tmp"
    with open(chunks_path, encoding="utf-8") as fin, open(tmp, "w", encoding="utf-8") as fout:
        for line in fin:
            row = json.loads(line)
            # lists are short (<= a few hundred), so list membership is fine
            answer = [i for i, p in enumerate(row["passages"]) if p["has_answer"]]
            first = [i for i in bm25[row["qid"]] if i in answer]
            ids = first + [i for i in answer if i not in first]
            fout.write(json.dumps({"qid": row["qid"], "ids": ids}) + "\n")
            n += 1
            empty += not ids
    os.replace(tmp, out_path)
    return {"questions": n, "empty": empty}
