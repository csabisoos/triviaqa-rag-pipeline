# Reading notes

## 1. TriviaQA paper — for the report's Introduction / Data section

Joshi, Choi, Weld, Zettlemoyer. *TriviaQA: A Large Scale Distantly Supervised Challenge Dataset for Reading Comprehension.* ACL 2017, pp. 1601–1611. https://aclanthology.org/P17-1147/

1. **Dataset.** 95,956 question–answer pairs from 14 trivia and quiz-league websites. The questions were written by trivia enthusiasts, not for the dataset. They average 14 words and usually mention several entities. The pairs come with 662,659 evidence documents (Table 2). Wikipedia evidence consists of the pages of entities found in the question by the TAGME entity linker. Web evidence is the top 10 Bing results, with trivia sites filtered out (Section 3).
2. **Why distant supervision.** The questions were written independently of the evidence, and the documents were gathered afterwards by an automatic process. So a document is not guaranteed to contain every fact needed to answer the question. The authors assume that if the answer string appears in a document, the document answers the question, and they keep only documents that contain the answer string. A manual analysis finds that the evidence contains the answer for 79.7% of Wikipedia questions and 75.4% of Web questions (Sections 2 and 4). In the Wikipedia domain, one example is a question together with all of its evidence documents (1.8 documents on average).
3. **Verified set.** A human annotator tried to answer the dev and test questions (986 Wikipedia, 1,345 Web) using only the given documents, and could abstain when the minimal set of facts needed was missing. The correctly answered questions form the verified set (annotator accuracy: 79.6% Wikipedia, 75.3% Web). This is a clean subset in which the evidence is known to contain the answer, so it can be used for noise-free evaluation (Section 4).
4. **Splits** (Table 6; random 80/10/10 partition):

   | | Train | Dev | Test |
   |---|---|---|---|
   | Wikipedia questions | 61,888 | 7,993 | 7,701 |
   | Wikipedia documents | 110,648 | 14,229 | 13,661 |
   | Web questions | 76,496 | 9,951 | 9,509 |
   | Web documents | 528,979 | 68,621 | 65,059 |
   | Wikipedia verified questions | – | **297** | 584 |
   | Web verified questions | – | 322 | 733 |

   Wikipedia is evaluated per question; Web is evaluated per document.
5. **Relevance to this project.**
   - *Splits:* our validation split is the first 7,900 questions of Wikipedia train, which stands in for the official dev set (7,993) in size. Our test split is the Wikipedia verified dev set, which has **only 297 questions**: one question is worth about 0.34 EM points. Small differences between systems should be reported with care, for example with bootstrap confidence intervals.
   - *Official metric (Section 6.1):* SQuAD-style EM/F1. For answers that are Wikipedia entities, the Wikipedia aliases also count as correct answers.

*Open point:* verified dev + test (297 + 584 = 881 questions) does not match what 986 annotated questions at 79.6% accuracy would give (about 785). The paper does not explain this, so cite the Table 6 numbers.

## 2. Generator models — Hugging Face model cards

Sources: https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct and https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507, including each model's `tokenizer_config.json` and `generation_config.json`.

| | Qwen2.5-1.5B-Instruct | Qwen3-4B-Instruct-2507 |
|---|---|---|
| transformers | **≥ 4.37.0** (older versions raise `KeyError: 'qwen2'`) | **≥ 4.51.0** (older versions raise `KeyError: 'qwen3'`) |
| Size | 1.54B parameters, 28 layers | 4.0B parameters, 36 layers |
| Context | 32,768 tokens | 262,144 tokens native |
| License | Apache 2.0 | Apache 2.0 |
| Default system prompt | **Yes.** With no system message, the template inserts "You are Qwen, created by Alibaba Cloud. You are a helpful assistant." | None |
| Thinking mode | None | None: non-thinking only. It emits no `<think>` blocks, and `enable_thinking=False` is not needed |
| Default generation (`generation_config.json`) | `do_sample=True`, temperature 0.7, top_p 0.8, top_k 20, **repetition_penalty 1.1** | `do_sample=True`, temperature 0.7, top_p 0.8, top_k 20 |

Both models use the same ChatML chat template (`<|im_start|>role … <|im_end|>`). Build the prompt with `tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)`, and strip the prompt tokens from the output before decoding. Generation stops at `<|im_end|>` or `<|endoftext|>`.

**Implications for the pipeline:**
- **Greedy decoding:** both models sample by default, so output is random. For EM/F1 evaluation, set `do_sample=False` explicitly. For Qwen2.5 also set `repetition_penalty=1.0`, otherwise `generate()` applies 1.1 by default.
- **Always pass our own system message:** without one, Qwen2.5 inserts its default prompt and Qwen3 inserts nothing, so the two models would not get the same prompt.
- **T4 needs `torch_dtype=torch.float16`:** the quickstart's `torch_dtype="auto"` would pick BF16, which the T4 does not support natively. In FP16 the 4B model's weights take about 8 GB, which fits in 16 GB.
- **Short `max_new_tokens`:** the card suggests 16,384 tokens, but about 32 is enough for TriviaQA answers.
- **transformers version:** Colab's preinstalled version is probably newer than 4.51 (not checked). A version assert in `00_setup.ipynb` would catch an older one.
