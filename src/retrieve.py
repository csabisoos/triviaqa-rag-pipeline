"""Retrieval: BM25 first stage (bm25s), one index per question over its own passages or one global index over
all documents; cross-encoder reranking."""
import json
import logging
import os
import shutil
import time

# bm25s runs a JAX top-k at import time; JAX on the GPU would preallocate 75% of its memory and starve a later
# LLM (Colab ships jax with CUDA). Retrieval needs no GPU JAX. Must be set before jax is first imported.
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import bm25s  # noqa: E402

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


def recall_at_k(hits, ks=(1, 3, 5, 10, 20, 50), ceiling=True):
    """Recall@k and the answer-in-docs ceiling (percent of all questions in hits), plus n.

    ceiling=False skips the ceiling, for hits without "any_answer" (global_hits).
    """
    n = len(hits)
    out = {f"recall@{k}": 100 * sum(h["first_hit"] is not None and h["first_hit"] <= k
                                    for h in hits.values()) / n for k in ks}
    if ceiling:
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


# ---- Global corpus: every question searches all documents of val and test ----

def build_global_corpus(records_list, evidence_dir, out_path):
    """Chunk the sorted union of doc_files over all record lists once each (data.chunk_words, 100/50).

    Writes {"pid", "doc", "start", "text"} JSONL lines, pid = 0, 1, ... in file order, to a temp file,
    then renames it. A missing evidence file raises FileNotFoundError. Returns {"docs", "passages"}.
    """
    docs = sorted({name for records in records_list for r in records for name in r["doc_files"]})
    pid = 0
    tmp = out_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fout:
        for name in docs:
            with open(os.path.join(evidence_dir, name), encoding="utf-8") as f:
                text = f.read()
            for start, chunk in data.chunk_words(text):
                fout.write(json.dumps({"pid": pid, "doc": name, "start": start, "text": chunk},
                                      ensure_ascii=False) + "\n")
                pid += 1
    os.replace(tmp, out_path)
    return {"docs": len(docs), "passages": pid}


def build_global_index(corpus_path, index_dir):
    """Build one BM25 index over all corpus passages (bm25_rank's tokenization) and save it to index_dir.

    Tokens are kept as ids (bm25s default, less memory than strings); the index is saved to a temp
    directory, then renamed, so a failed save leaves no half-written index_dir. Returns the index.
    """
    with open(corpus_path, encoding="utf-8") as f:
        texts = [json.loads(line)["text"] for line in f]
    tokens = bm25s.tokenize(texts, stopwords="en", show_progress=False)
    del texts
    retriever = bm25s.BM25()
    retriever.index(tokens, show_progress=False)
    del tokens
    tmp = index_dir.rstrip("/") + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    retriever.save(tmp, show_progress=False)
    shutil.rmtree(index_dir, ignore_errors=True)
    os.replace(tmp, index_dir)
    return retriever


def load_global_index(index_dir, mmap=False):
    """Load an index saved by build_global_index (with its vocab, so string queries work)."""
    return bm25s.BM25.load(index_dir, mmap=mmap, show_progress=False)


def run_bm25_global(index, records, out_path, k=50, batch=500):
    """Write {"qid", "ids", "scores"} JSONL lines in records order, ids = global pids, best first.

    Queries are tokenized like bm25_rank and retrieved in batches; zero-score passages (no query token
    in them) are dropped, so a question with no known token gets empty lists, as in bm25_rank.
    Resumable like run_bm25 (done qids form a prefix, since lines are written in records order).
    Returns {"questions": n written now, "skipped": n already done, "seconds": wall time}.
    """
    start = time.time()
    done = data.resume_jsonl(out_path, lambda row: True)
    todo = [r for r in records if r["qid"] not in done]
    k = min(k, index.scores["num_docs"])
    with open(out_path, "a", encoding="utf-8") as fout:
        for b in range(0, len(todo), batch):
            part = todo[b:b + batch]
            queries = bm25s.tokenize([r["question"] for r in part], stopwords="en", return_ids=False,
                                     show_progress=False)
            ids, scores = index.retrieve(queries, k=k, show_progress=False, n_threads=-1)
            for r, row_ids, row_scores in zip(part, ids.tolist(), scores.tolist()):
                keep = [(i, s) for i, s in zip(row_ids, row_scores) if s > 0]
                fout.write(json.dumps({"qid": r["qid"], "ids": [i for i, _ in keep],
                                       "scores": [s for _, s in keep]}) + "\n")
            fout.flush()
    return {"questions": len(todo), "skipped": len(records) - len(todo), "seconds": time.time() - start}


def load_passages(corpus_path, pids):
    """Return {pid: {"doc", "text"}} for the requested pids only, streaming the corpus file."""
    want = set(pids)
    out = {}
    with open(corpus_path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["pid"] in want:
                out[row["pid"]] = {"doc": row["doc"], "text": row["text"]}
    return out


def global_hits(corpus_path, ranking_path, records):
    """Return qid -> {"first_hit": 1-based rank of the first answer passage or None,
    "own_top5": how many of the top 5 passages come from the question's own doc_files}.

    has_answer is computed here (data.has_answer on the passage text). A ranking qid missing from
    records raises KeyError.
    """
    by_qid = {r["qid"]: r for r in records}
    rankings = data.read_jsonl(ranking_path)
    passages = load_passages(corpus_path, {i for row in rankings for i in row["ids"]})
    hits = {}
    for row in rankings:
        r = by_qid[row["qid"]]
        truths = data.ground_truths(r["answer"])
        own = set(r["doc_files"])
        hits[row["qid"]] = {
            "first_hit": next((rank for rank, i in enumerate(row["ids"], 1)
                               if data.has_answer(passages[i]["text"], truths)), None),
            "own_top5": sum(passages[i]["doc"] in own for i in row["ids"][:5])}
    return hits


def run_rerank_global(ce, corpus_path, bm25_path, records, out_path, batch_size=64, chunk=1000):
    """Rerank each record's global BM25 pids with ce (rerank); write {"qid", "ids", "scores"} JSONL
    in bm25 file order, ids = global pids.

    Passage texts are loaded from the corpus (load_passages) only for the pids of `chunk` questions at
    a time, so VAL never holds all ~395k texts at once. Resumable like run_rerank. A record qid missing
    from the bm25 file raises KeyError. Returns {"questions": n written now, "skipped": n already done,
    "seconds": time spent in rerank (cross-encoder scoring) only}.
    """
    done = data.resume_jsonl(out_path, lambda row: True)
    todo = {r["qid"]: r["question"] for r in records if r["qid"] not in done}
    rows = [row for row in data.read_jsonl(bm25_path) if row["qid"] in todo]
    missing = todo.keys() - {row["qid"] for row in rows}
    if missing:
        raise KeyError(f"{len(missing)} qids missing from {bm25_path}, e.g. {next(iter(missing))}")
    seconds = 0.0
    with open(out_path, "a", encoding="utf-8") as fout:
        for b in range(0, len(rows), chunk):
            part = rows[b:b + chunk]
            passages = load_passages(corpus_path, {i for row in part for i in row["ids"]})
            texts = {pid: p["text"] for pid, p in passages.items()}  # rerank indexes it by pid
            for row in part:
                t = time.time()
                ids, scores = rerank(ce, todo[row["qid"]], texts, row["ids"], batch_size)
                seconds += time.time() - t
                fout.write(json.dumps({"qid": row["qid"], "ids": ids, "scores": scores}) + "\n")
                fout.flush()
    return {"questions": len(rows), "skipped": len(records) - len(rows), "seconds": seconds}
