"""Answer generation with LLMs, with checkpointing for resumable runs."""
import json
import os
import time

MODELS = ("Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen3-4B-Instruct-2507")
PROMPT_VERSION = "v4"  # bump on any prompt change; put it in output file names so resume never mixes prompts
SYSTEM_PROMPT = ("Answer the question with a short phrase of at most five words, usually a name, place, number or date. "
                 "Output only the answer: no full sentence, do not repeat the question, no explanation. "
                 "If a context is given but does not contain the answer, answer from your own knowledge; "
                 "never say that the answer is unknown or cannot be found.")
# Few-shot turns shown before every question, identical in closed-book, RAG and oracle runs.
# Generic facts, chosen by hand, not taken from the TriviaQA val/test splits.
FEW_SHOT = [
    ("Which planet is known as the Red Planet?", "Mars"),
    ("Who wrote the play Hamlet?", "William Shakespeare"),
    ("In which year did the Berlin Wall fall?", "1989"),
    ("How did Princess Diana die?", "Car crash"),
    ("How is Stefani Germanotta better known?", "Lady Gaga"),
]


def build_messages(question, passages=None):
    """Chat messages in the one prompt format shared by closed-book, RAG and oracle runs."""
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for q, a in FEW_SHOT:
        msgs += [{"role": "user", "content": f"Question: {q}\nAnswer:"}, {"role": "assistant", "content": a}]
    if passages:
        user = "Context:\n" + "\n\n".join(passages) + f"\n\nQuestion: {question}\nAnswer:"
    else:
        user = f"Question: {question}\nAnswer:"
    return msgs + [{"role": "user", "content": user}]


def postprocess(text):
    """Strip, keep the first non-empty line, drop one trailing period."""
    line = next((l.strip() for l in text.strip().splitlines() if l.strip()), "")
    return line[:-1].rstrip() if line.endswith(".") else line


def load_model(model_name):
    """Load a causal LM in fp16 on CUDA (T4 has no bf16) and its tokenizer, set up for left-padded batches."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16, device_map="cuda")
    model.eval()
    # The shipped generation_config samples (temperature 0.7); clear the sampling knobs so greedy
    # decoding does not warn about them.
    gc = model.generation_config
    gc.temperature = gc.top_p = gc.top_k = None
    return model, tokenizer


def generate_batch(model, tokenizer, messages_list, max_new_tokens=32, raw=False):
    """Greedy-generate one answer per conversation; decode only the new tokens, then postprocess
    (raw=True skips postprocess, e.g. for the judge's verbatim output)."""
    import torch

    texts = [tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
             for m in messages_list]
    inputs = tokenizer(texts, return_tensors="pt", padding=True).to(model.device)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                             repetition_penalty=1.0, pad_token_id=tokenizer.pad_token_id)
    new_tokens = out[:, inputs["input_ids"].shape[1]:]
    texts = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
    return texts if raw else [postprocess(t) for t in texts]


def _save_json(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
    os.replace(tmp, path)


def _rows_for(path, qids):
    """qid -> row for the wanted qids only; reads line by line and stops once all are found."""
    rows = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["qid"] in qids:
                rows[row["qid"]] = row
                if len(rows) == len(qids):
                    break
    missing = [q for q in qids if q not in rows]
    if missing:
        raise KeyError(f"{len(missing)} qids missing from {path}, e.g. {missing[0]}")
    return rows


def load_contexts(chunks_path, ranking_path, qids, k):
    """qid -> texts of the first k ranked passages, in ranking order, for the requested qids only.

    ranking_path is any {"qid", "ids", ...} JSONL (BM25, oracle, rerank); ids index the qid's chunks passages.
    A requested qid missing from either file raises KeyError. Empty ids give an empty list, for which
    run() uses the closed-book prompt.
    """
    qids = set(qids)
    ranking = _rows_for(ranking_path, qids)
    chunks = _rows_for(chunks_path, qids)
    return {q: [chunks[q]["passages"][i]["text"] for i in ranking[q]["ids"][:k]] for q in qids}


def load_global_contexts(corpus_path, ranking_path, qids, k):
    """qid -> texts of the first k ranked passages, in ranking order, for the requested qids only.

    Global-corpus version of load_contexts: ranking_path ids are global pids (bm25global, rerankglobal),
    and the texts of all requested pids are read from corpus_path in one pass (retrieve.load_passages).
    A requested qid missing from the ranking raises KeyError; empty ids give an empty list.
    """
    try:  # imported here so the per-question path needs no bm25s
        from . import retrieve
    except ImportError:  # src/ itself on sys.path (tests)
        import retrieve
    ranking = _rows_for(ranking_path, set(qids))
    top = {q: ranking[q]["ids"][:k] for q in ranking}
    passages = retrieve.load_passages(corpus_path, {i for ids in top.values() for i in ids})
    return {q: [passages[i]["text"] for i in ids] for q, ids in top.items()}


def run(records, out_path, gen_fn, contexts=None, batch_size=16, save_every=1):
    """Answer every record into out_path as {qid: answer} (official scorer format), resuming past runs.

    gen_fn maps a list of message lists to a list of answers (e.g. a partial of generate_batch).
    contexts optionally maps qid -> list of passages. Saves atomically every save_every batches.
    """
    preds = {}
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            preds = json.load(f)
    todo = [r for r in records if r["qid"] not in preds]
    skipped = len(records) - len(todo)

    start = time.time()
    for b, i in enumerate(range(0, len(todo), batch_size), 1):
        batch = todo[i:i + batch_size]
        msgs = [build_messages(r["question"], contexts.get(r["qid"]) if contexts else None) for r in batch]
        answers = gen_fn(msgs)
        assert len(answers) == len(batch), f"gen_fn returned {len(answers)} answers for {len(batch)}"
        preds.update({r["qid"]: a for r, a in zip(batch, answers)})
        if b % save_every == 0:
            _save_json(preds, out_path)
    if todo:
        _save_json(preds, out_path)
    seconds = time.time() - start
    return {"done": len(todo), "skipped": skipped, "seconds": seconds,
            "sec_per_question": seconds / len(todo) if todo else 0.0}
