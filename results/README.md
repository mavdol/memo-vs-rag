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

To compare configurations with confidence intervals and paired tests:

```sh
cd python/eval
uv run compare.py ../../results/rag-simple-paper-k9 ../../results/rag-simple-paper-dedup-k9 \
  ../../results/rag-tuned ../../results/rag-tuned-evidence
```

`rag-simple-paper-k9/judge.google-gemini-api.jsonl` holds 141 verdicts from the same judge model served by Google's API instead of OpenRouter, kept to show that the two hosts agree (138 of 141).
