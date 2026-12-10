"""Tests for src/retrieve.py (needs bm25s). Run: python tests/test_retrieve.py (or pytest)."""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import retrieve  # noqa: E402
from data import read_jsonl  # noqa: E402

PASSAGES = ["Dogs bark loudly at night.",
            "Paris is the capital city of France.",
            "Bananas are a yellow fruit.",
            "The cat sat on the mat."]


def test_bm25_rank():
    ids, scores = retrieve.bm25_rank("What is the capital of France?", PASSAGES, k=2)
    assert ids[0] == 1 and len(ids) == 2 and scores[0] > 0 and scores == sorted(scores, reverse=True)
    assert all(isinstance(s, float) for s in scores)
    ids, scores = retrieve.bm25_rank("capital of France", PASSAGES, k=50)  # k > n
    assert sorted(ids) == [0, 1, 2, 3] and ids[0] == 1
    assert retrieve.bm25_rank("capital of France", []) == ([], [])
    assert retrieve.bm25_rank("zebra quantum", PASSAGES) == ([], [])
    assert retrieve.bm25_rank("capital", ["a", "the"]) == ([], [])  # empty vocabulary


def test_run_bm25_resume():
    with tempfile.TemporaryDirectory() as tmp:
        chunks = os.path.join(tmp, "chunks.jsonl")
        out = os.path.join(tmp, "bm25.jsonl")
        recs = [{"qid": f"q{i}", "question": "capital of France"} for i in range(3)]
        with open(chunks, "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps({"qid": r["qid"], "passages": [{"text": t} for t in PASSAGES]}) + "\n")
        retrieve.run_bm25(chunks, recs[:2], out)
        with open(out, "a", encoding="utf-8") as f:
            f.write('{"qid": "q2", "id')  # interrupted run

        calls = []
        orig = retrieve.bm25_rank
        retrieve.bm25_rank = lambda q, texts, k: calls.append(q) or orig(q, texts, k)
        try:
            stats = retrieve.run_bm25(chunks, recs, out)
        finally:
            retrieve.bm25_rank = orig
        assert len(calls) == 1 and stats["questions"] == 1 and stats["skipped"] == 2
        rows = read_jsonl(out)
        assert [r["qid"] for r in rows] == ["q0", "q1", "q2"] and all(r["ids"][0] == 1 for r in rows)


def _mini_files(tmp):
    """q1: hit at rank 1; q2: first hit at rank 3; q3: answer only outside the ranking; q4: empty ranking,
    answer exists; q5: no answer at all."""
    flags = {"q1": [1, 0, 1, 0], "q2": [0, 1, 0, 0, 1], "q3": [0, 0, 1], "q4": [1, 0], "q5": [0, 0]}
    ranks = {"q1": [0, 1, 2], "q2": [3, 0, 4, 1], "q3": [1, 0], "q4": [], "q5": [1, 0]}
    chunks, bm25 = os.path.join(tmp, "chunks.jsonl"), os.path.join(tmp, "bm25.jsonl")
    with open(chunks, "w", encoding="utf-8") as fc, open(bm25, "w", encoding="utf-8") as fb:
        for qid, fl in flags.items():
            fc.write(json.dumps({"qid": qid, "passages": [{"text": "x", "has_answer": bool(b)} for b in fl]}) + "\n")
            fb.write(json.dumps({"qid": qid, "ids": ranks[qid], "scores": [1.0] * len(ranks[qid])}) + "\n")
    return chunks, bm25


def test_retrieval_hits_and_recall():
    with tempfile.TemporaryDirectory() as tmp:
        chunks, bm25 = _mini_files(tmp)
        hits = retrieve.retrieval_hits(chunks, bm25)
        assert {q: h["first_hit"] for q, h in hits.items()} == {"q1": 1, "q2": 3, "q3": None, "q4": None, "q5": None}
        assert [h["any_answer"] for h in hits.values()] == [True, True, True, True, False]

        r = retrieve.recall_at_k(hits, ks=(1, 2, 3, 50))
        assert r == {"recall@1": 20.0, "recall@2": 20.0, "recall@3": 40.0, "recall@50": 40.0,
                     "ceiling": 80.0, "n": 5}
        assert set(retrieve.recall_at_k(hits)) == {f"recall@{k}" for k in (1, 3, 5, 10, 20, 50)} | {"ceiling", "n"}

        with open(bm25, "a", encoding="utf-8") as f:
            f.write(json.dumps({"qid": "q9", "ids": []}) + "\n")
        try:
            retrieve.retrieval_hits(chunks, bm25)
            assert False, "expected KeyError"
        except KeyError:
            pass


def test_write_oracle():
    with tempfile.TemporaryDirectory() as tmp:
        chunks, bm25 = _mini_files(tmp)
        out = os.path.join(tmp, "oracle.jsonl")
        assert retrieve.write_oracle(chunks, bm25, out) == {"questions": 5, "empty": 1}
        rows = read_jsonl(out)
        assert [r["qid"] for r in rows] == ["q1", "q2", "q3", "q4", "q5"]
        # q2: BM25 order [3, 0, 4, 1] -> 4 before 1 although 1 < 4 in passage order
        assert [r["ids"] for r in rows] == [[0, 2], [4, 1], [2], [0], []]
        assert not os.path.exists(out + ".tmp")


class FakeCE:
    """Stands in for CrossEncoder: score = passage length; records every predict call's pairs."""

    def __init__(self):
        self.calls = []

    def predict(self, pairs, batch_size=32, show_progress_bar=None):
        self.calls.append(pairs)
        return [float(len(p)) for _, p in pairs]


def test_rerank():
    ce = FakeCE()
    texts = ["aaa", "a", "aaaaa", "aa"]
    ids, scores = retrieve.rerank(ce, "q", texts, [1, 3, 0, 2])
    assert ids == [2, 0, 3, 1] and scores == [5.0, 3.0, 2.0, 1.0]
    assert all(q == "q" for q, _ in ce.calls[0])
    ids, _ = retrieve.rerank(ce, "q", texts, [3, 1])  # only the given ids, no new passage
    assert ids == [3, 1]
    assert retrieve.rerank(ce, "q", texts, []) == ([], []) and len(ce.calls) == 2


def test_run_rerank_resume():
    with tempfile.TemporaryDirectory() as tmp:
        chunks, bm25 = _mini_files(tmp)
        # passage i has length i+1, so the reranked order is descending id
        with open(chunks, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        with open(chunks, "w", encoding="utf-8") as f:
            for row in rows:
                for i, p in enumerate(row["passages"]):
                    p["text"] = "x" * (i + 1)
                f.write(json.dumps(row) + "\n")
        recs = [{"qid": r["qid"], "question": "?"} for r in rows]
        out = os.path.join(tmp, "rerank.jsonl")

        stats = retrieve.run_rerank(FakeCE(), chunks, bm25, recs[:2], out)
        assert stats["questions"] == 2 and stats["skipped"] == 0 and stats["seconds"] >= 0
        with open(out, "a", encoding="utf-8") as f:
            f.write('{"qid": "q3", "id')  # interrupted run

        ce = FakeCE()
        stats = retrieve.run_rerank(ce, chunks, bm25, recs, out)
        assert stats["questions"] == 3 and stats["skipped"] == 2
        assert len(ce.calls) == 2  # q3, q5; q4's empty list needs no predict call
        got = {r["qid"]: r["ids"] for r in read_jsonl(out)}
        assert list(got) == ["q1", "q2", "q3", "q4", "q5"]
        with open(bm25, encoding="utf-8") as f:
            for row in map(json.loads, f):
                assert sorted(got[row["qid"]]) == sorted(row["ids"])
                assert got[row["qid"]] == sorted(row["ids"], reverse=True)
        assert got["q4"] == []


def _global_setup(tmp):
    """A.txt (1 passage) and C.txt (1) are q1's and q2's own docs; B.txt (150 filler words, 2 passages)
    is shared by both. q2's answer (Lyon) is only in C, but A matches more of its question."""
    ev = os.path.join(tmp, "evidence")
    os.makedirs(ev)
    texts = {"A.txt": "The Eiffel Tower is in Paris. The Eiffel Tower is tall.",
             "B.txt": " ".join(f"w{i}" for i in range(150)),
             "C.txt": "France contains many cities. Lyon is one of them."}
    for name, text in texts.items():
        with open(os.path.join(ev, name), "w", encoding="utf-8") as f:
            f.write(text)
    recs = [{"qid": "q1", "question": "Which city has the Eiffel Tower?", "doc_files": ["B.txt", "A.txt"],
             "answer": {"NormalizedAliases": ["paris"]}},
            {"qid": "q2", "question": "Where is the Eiffel Tower in France?", "doc_files": ["C.txt", "B.txt"],
             "answer": {"NormalizedAliases": ["lyon"]}}]
    return ev, recs


def test_global_corpus_and_retrieval():
    with tempfile.TemporaryDirectory() as tmp:
        ev, recs = _global_setup(tmp)
        corpus = os.path.join(tmp, "global.jsonl")
        assert retrieve.build_global_corpus([recs[:1], recs[1:]], ev, corpus) == {"docs": 3, "passages": 4}
        rows = read_jsonl(corpus)
        assert [r["pid"] for r in rows] == [0, 1, 2, 3]
        assert [r["doc"] for r in rows] == ["A.txt", "B.txt", "B.txt", "C.txt"]  # shared B chunked once
        assert [r["start"] for r in rows] == [0, 0, 50, 0] and not os.path.exists(corpus + ".tmp")

        index_dir = os.path.join(tmp, "bm25_global")
        retrieve.build_global_index(corpus, index_dir)
        index = retrieve.load_global_index(index_dir)
        out = os.path.join(tmp, "rank.jsonl")
        assert retrieve.run_bm25_global(index, recs[:1], out)["questions"] == 1
        stats = retrieve.run_bm25_global(index, recs, out)  # resumes: only q2
        assert stats["questions"] == 1 and stats["skipped"] == 1
        ranking = read_jsonl(out)
        assert [r["qid"] for r in ranking] == ["q1", "q2"]
        # zero-score B passages dropped; q2's top-1 comes from q1's article A
        assert ranking[0]["ids"] == [0] and ranking[1]["ids"] == [0, 3]
        assert ranking[1]["scores"] == sorted(ranking[1]["scores"], reverse=True)

        hits = retrieve.global_hits(corpus, out, recs)
        assert hits == {"q1": {"first_hit": 1, "own_top5": 1}, "q2": {"first_hit": 2, "own_top5": 1}}
        r = retrieve.recall_at_k(hits, ks=(1, 2), ceiling=False)
        assert r == {"recall@1": 50.0, "recall@2": 100.0, "n": 2}

        got = retrieve.load_passages(corpus, [3, 0])
        assert got == {0: {"doc": "A.txt", "text": rows[0]["text"]}, 3: {"doc": "C.txt", "text": rows[3]["text"]}}


def test_run_rerank_global_resume():
    with tempfile.TemporaryDirectory() as tmp:
        corpus, bm25 = os.path.join(tmp, "global.jsonl"), os.path.join(tmp, "bm25global.jsonl")
        texts = ["xxx", "x", "xxxxx", "xx", "xxxx"]  # FakeCE score = length
        with open(corpus, "w", encoding="utf-8") as f:
            for pid, t in enumerate(texts):
                f.write(json.dumps({"pid": pid, "doc": "D.txt", "start": 0, "text": t}) + "\n")
        ranks = {"q1": [1, 0, 2], "q2": [4, 3], "q3": [], "q4": [3, 1, 4, 0]}
        with open(bm25, "w", encoding="utf-8") as f:
            for qid, ids in ranks.items():
                f.write(json.dumps({"qid": qid, "ids": ids, "scores": [1.0] * len(ids)}) + "\n")
        recs = [{"qid": q, "question": "?"} for q in ranks]
        out = os.path.join(tmp, "rerankglobal.jsonl")

        stats = retrieve.run_rerank_global(FakeCE(), corpus, bm25, recs[:2], out, chunk=1)
        assert stats["questions"] == 2 and stats["skipped"] == 0 and stats["seconds"] >= 0
        with open(out, "a", encoding="utf-8") as f:
            f.write('{"qid": "q3", "id')  # interrupted run

        ce = FakeCE()
        stats = retrieve.run_rerank_global(ce, corpus, bm25, recs, out, chunk=1)
        assert stats["questions"] == 2 and stats["skipped"] == 2
        assert len(ce.calls) == 1  # only q4; q3's empty list needs no predict call
        rows = read_jsonl(out)
        assert [r["qid"] for r in rows] == ["q1", "q2", "q3", "q4"]
        for r in rows:
            assert sorted(r["ids"]) == sorted(ranks[r["qid"]])
            assert r["ids"] == sorted(ranks[r["qid"]], key=lambda i: -len(texts[i]))
            assert r["scores"] == sorted(r["scores"], reverse=True)
        assert rows[0]["ids"] == [2, 0, 1] and rows[0]["scores"] == [5.0, 3.0, 1.0]

        try:
            retrieve.run_rerank_global(FakeCE(), corpus, bm25, recs + [{"qid": "q9", "question": "?"}], out)
            assert False, "expected KeyError"
        except KeyError:
            pass


if __name__ == "__main__":
    test_bm25_rank()
    test_run_bm25_resume()
    test_retrieval_hits_and_recall()
    test_write_oracle()
    test_rerank()
    test_run_rerank_resume()
    test_global_corpus_and_retrieval()
    test_run_rerank_global_resume()
    print("OK")
