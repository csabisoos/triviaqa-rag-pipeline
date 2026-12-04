"""Retrieval: BM25 first stage (bm25s), one index per question over its own passages."""
import json
import logging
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
