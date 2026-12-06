# Results

One folder per configuration, each with:

- `answers.jsonl`: one answer per question, written by `rag`
- `settings.json`: everything that defines the run (prompt, models, k, temperature…)
- `judge.jsonl`: the LLM judge's verdicts (`python/eval/score.py`)
- `official.jsonl`: MuSiQue's EM / F1 / support scores (`python/eval/official.py`)

| folder | what it is | questions (answerable + unanswerable) |
|---|---|---|
| `rag-simple-paper-k9` | the MeMo paper's RAG baseline: their duplicated index, top 9 passages, their prompt | 1,000 + 50 |
| `rag-simple-paper-dedup-k9` | the same, each paragraph indexed once | 1,000 + 50 |
| `rag-tuned` | reranked, multi-turn RAG that cites its passages and may abstain | 1,000 + 50 |
| `rag-tuned-evidence` | the same, but the model lists the evidence for each hop before answering (final RAG) | 1,000 + 50 |
| `rag-tuned-evidence-full` | the final RAG searching all 11,655 paragraphs instead of the 3,598 of the benchmark corpus | 1,000 + 50 |
| `rag-tuned-evidence-tuning` | the trial of the evidence-chain prompt on questions 1–300 that decided to keep it | 300 + 50 |
| `rag-tuned-rerun` | `rag-tuned` run a second time on questions 1–300, to measure run-to-run noise | 300 + 50 |
| `memo-faithful` | MeMo with the authors' 1.5B MuSiQue memory and their protocol and prompts, as published | 1,000 + 50 |
| `memo-sources-only` | the same, with the final prompt's "may supplement with general knowledge" line replaced by "use only the memory bank content, else answer I don't know" | 1,000 + 50 |
| `memo-sources-only-run2` | `memo-sources-only` run a second time, to measure MeMo's run-to-run noise (one of its stages samples at temperature 1.0) | 1,000 + 50 |

MeMo folders also hold `traces.jsonl`: every executive reply and every question and answer exchanged with the memory. MeMo's `answer` is its own sentence (judged as is, as in the paper); `short_answer`, extracted by one extra executive call, is used only for EM / F1.

To compare configurations with confidence intervals and paired tests:

```sh
cd python/eval
uv run compare.py ../../results/rag-simple-paper-k9 ../../results/rag-simple-paper-dedup-k9 \
  ../../results/rag-tuned ../../results/rag-tuned-evidence
```

`rag-simple-paper-k9/judge.google-gemini-api.jsonl` holds 141 verdicts from the same judge model served by Google's API instead of OpenRouter, kept to show that the two hosts agree (138 of 141).

## NarrativeQA (`narrativeqa/`)

The MeMo paper's NarrativeQA subset: 293 questions over 10 novels and film scripts, searched as HippoRAG 2's 4,111 passages (see `data/narrativeqa/README.md`). The same configurations with their MuSiQue settings; only the embedding query instruction and the first sentence of the tuned prompts describe NarrativeQA instead of multi-hop Wikipedia questions (recorded in each `settings.json`). No unanswerable set, and no gold passages, so no support score.

| folder | what it is | questions |
|---|---|---|
| `narrativeqa/rag-simple-paper-k9` | the MeMo paper's RAG baseline: the passages its NarrativeQA baselines search, top 9, their prompt | 293 |
| `narrativeqa/rag-tuned` | reranked, multi-turn RAG that cites its passages and may abstain | 293 |
| `narrativeqa/rag-tuned-evidence` | the same with the evidence chain (the final RAG on MuSiQue) | 293 |
| `narrativeqa/memo-faithful` | MeMo with the authors' 1.5B NarrativeQA memory, their protocol and prompts | 293 |
| `narrativeqa/closed-book-gemini3flash-question` | Gemini-3-Flash answering from its own knowledge, no memory and no passages (`scripts/closed_book.py`) | 293 |
| `narrativeqa/closed-book-gemini3flash-title` | the same, with the work's title added to the question | 293 |

```sh
cd python/eval
uv run compare.py --dataset narrativeqa ../../results/narrativeqa/rag-simple-paper-k9 \
  ../../results/narrativeqa/rag-tuned ../../results/narrativeqa/rag-tuned-evidence
```
