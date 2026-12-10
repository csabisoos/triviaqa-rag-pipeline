"""LLM-as-a-judge: does a prediction name the same entity/value as the gold answer? (CORRECT / INCORRECT)."""
import json
import os
import time

try:
    from . import generate
except ImportError:  # src/ itself on sys.path (tests)
    import generate

JUDGE_VERSION = "j1"  # bump on any judge prompt change; it is in the output file names, like PROMPT_VERSION
JUDGE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
MAX_ALIASES = 15
MAX_NEW_TOKENS = 5
SYSTEM_PROMPT = (
    "You grade answers to trivia questions. You get the question, the gold answer, its accepted aliases and a "
    "predicted answer. Reply with exactly one word: CORRECT or INCORRECT.\n"
    "CORRECT: the prediction refers to the same entity or value as the gold answer or any alias. Ignore case, "
    "spelling variants, accents, articles, abbreviations and extra qualifying words, as long as they do not "
    "contradict the gold answer.\n"
    "INCORRECT: the prediction refers to a different entity or value; or it is too general or incomplete to "
    "answer the question; or it is a refusal (e.g. \"not mentioned\", \"unknown\").")
# Invented examples (not from TriviaQA): a paraphrase, a too-general answer, a refusal.
FEW_SHOT = [
    ("Which scientist developed the theory of general relativity?",
     {"Value": "Albert Einstein", "Aliases": ["Einstein", "A. Einstein"]}, "the physicist Einstein", "CORRECT"),
    ("In which city is the Golden Gate Bridge?",
     {"Value": "San Francisco", "Aliases": ["San Francisco, California", "SF"]}, "California", "INCORRECT"),
    ("What is the chemical symbol for gold?",
     {"Value": "Au", "Aliases": ["AU"]}, "Not mentioned in the context", "INCORRECT"),
]


def _user_turn(question, answer, prediction):
    aliases = "; ".join(answer.get("Aliases", [])[:MAX_ALIASES])
    return (f"Question: {question}\nGold answer: {answer['Value']}\nAliases: {aliases}\n"
            f"Prediction: {prediction}\nVerdict:")


def build_judge_messages(question, answer, prediction):
    """Chat messages for one judgement; answer is the raw TriviaQA Answer ("Value", "Aliases": first 15 used)."""
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for q, a, p, verdict in FEW_SHOT:
        msgs += [{"role": "user", "content": _user_turn(q, a, p)}, {"role": "assistant", "content": verdict}]
    return msgs + [{"role": "user", "content": _user_turn(question, answer, prediction)}]


def parse_verdict(text):
    """1 if the first word is CORRECT, 0 if INCORRECT (case and punctuation ignored), else None."""
    words = text.split()
    word = "".join(c for c in words[0].upper() if c.isalpha()) if words else ""
    return {"CORRECT": 1, "INCORRECT": 0}.get(word)


def run_judge(model, tok, records, preds, out_path, batch_size=16):
    """Judge preds[qid] for every record into out_path as {qid: {"verdict": 1/0/None, "raw": text}}.

    Resumable like generate.run: judged qids are skipped, the file is saved atomically after every batch.
    A record without a prediction raises KeyError. "unparsed" counts None verdicts over all records.
    Returns {"judged": n now, "skipped": n already done, "unparsed", "seconds"}.
    """
    out = {}
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            out = json.load(f)
    todo = [r for r in records if r["qid"] not in out]
    start = time.time()
    for i in range(0, len(todo), batch_size):
        batch = todo[i:i + batch_size]
        msgs = [build_judge_messages(r["question"], r["answer"], preds[r["qid"]]) for r in batch]
        texts = generate.generate_batch(model, tok, msgs, max_new_tokens=MAX_NEW_TOKENS, raw=True)
        out.update({r["qid"]: {"verdict": parse_verdict(t), "raw": t} for r, t in zip(batch, texts)})
        generate._save_json(out, out_path)
    return {"judged": len(todo), "skipped": len(records) - len(todo),
            "unparsed": sum(out[r["qid"]]["verdict"] is None for r in records),
            "seconds": time.time() - start}
