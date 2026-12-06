"""Error analysis on per-question EM: retrieval vs generator (Table 4) and closed-book vs RAG (Table 5).

Pure functions over dicts keyed by qid; no file access.
"""


def _same_qids(*dicts):
    first = set(dicts[0])
    for d in dicts[1:]:
        if set(d) != first:
            raise ValueError(f"qid sets differ: {len(first ^ set(d))} qids not in both")


def in_context(hits, qids, k):
    """qid -> True if the first answer-bearing passage is ranked within top k (Recall@k containment)."""
    missing = set(qids) - set(hits)
    if missing:
        raise ValueError(f"{len(missing)} qids have no retrieval hits")
    return {q: hits[q]["first_hit"] is not None and hits[q]["first_hit"] <= k for q in qids}


def table4(in_ctx, em):
    """Counts of correct / generator_error / parametric / retrieval_error for one RAG run."""
    _same_qids(in_ctx, em)
    out = {"correct": 0, "generator_error": 0, "parametric": 0, "retrieval_error": 0}
    names = {(True, 1): "correct", (True, 0): "generator_error", (False, 1): "parametric", (False, 0): "retrieval_error"}
    for q in em:
        out[names[bool(in_ctx[q]), int(em[q])]] += 1
    out["n"] = len(em)
    return out


_T5 = {(1, 1): "both_right", (0, 1): "helps", (1, 0): "hurts", (0, 0): "both_wrong"}


def table5(cb_em, rag_em):
    """Counts of both_right / helps / hurts / both_wrong, RAG compared with closed-book on the same model."""
    _same_qids(cb_em, rag_em)
    out = dict.fromkeys(_T5.values(), 0)
    for q in cb_em:
        out[_T5[int(cb_em[q]), int(rag_em[q])]] += 1
    out["n"] = len(cb_em)
    return out


def cases(cb_em, rag_em, kind):
    """qids where RAG helps (CB wrong, RAG right) or hurts (CB right, RAG wrong), in cb_em order."""
    if kind not in ("helps", "hurts"):
        raise ValueError(f"kind must be 'helps' or 'hurts', got {kind!r}")
    _same_qids(cb_em, rag_em)
    return [q for q in cb_em if _T5[int(cb_em[q]), int(rag_em[q])] == kind]
