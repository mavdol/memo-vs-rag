# MeMo vs a well-tuned RAG

An independent test of [MeMo: Memory as a Model](https://arxiv.org/abs/2605.15156), which stores a corpus in a small fine-tuned "memory" model instead of a vector database, against a tuned RAG. Same executive model (DeepSeek V4.1 Flash), same judge (Gemma 4 31B, MeMo's own rubric) and same questions for every system. MeMo runs with the authors' published 1.5B memories and a port of their evaluation code.

## Findings

1. **MuSiQue:** MeMo matches the tuned RAG with evidence chain on accuracy (60.7 vs 60.2 %) with **three times the wrong answers** (37.5 vs 12.5 %), and abstains on **0 of 50** questions whose evidence is missing.
2. **NarrativeQA:** MeMo loses to both tuned RAGs (37.9 vs 46.1 and 45.7 %; wrong answers 57 vs 28 and 36 %) and sometimes answers about one book with characters from another.
3. **The paper's NarrativeQA gain is matched by the main model alone.** Gemini-3-Flash with no memory and no passages scores 48.8 %, about what the paper reports for MeMo + Gemini (47.4 % with the 1.5B memory, 53.6 % with 14B). The paper's own table points the same way: MeMo scores 26.9 % with Qwen2.5-32B as the main model and 53.6 % with Gemini.
4. **Where MeMo is genuinely better:** 95 MuSiQue questions that it answers correctly in all three runs while the tuned RAG with evidence chain does not (59 of them 3–4 hops; the RAG abstained on 71 of them, answered wrong on 24).

## Results

**MuSiQue** (1,000 questions + 50 unanswerable)

| System | Accuracy [95 % CI] | Wrong | Abstained | Unanswerable: abstained / 50 | Main-model calls / question |
|---|---|---|---|---|---|
| Simple RAG, paper setup | 46.5 [43.4, 49.5] | 24.7 % | 28.8 % | 20 | 1.0 |
| Tuned RAG | 58.5 [55.5, 61.5] | 28.3 % | 13.2 % | 29 | 1.4 |
| Tuned RAG + evidence chain | **60.2** [57.2, 63.2] | **12.5 %** | 27.3 % | **34** | 1.9 |
| MeMo, faithful | 62.6 [59.7, 65.6] | 36.9 % | 0.5 % | 0 | 5.8 (+ 7.9 memory) |
| MeMo, sources only (mean of 2 runs) | 60.7 (runs: 60.9 / 60.5) | 37.5 % | 1.8 % | 0 | 5.8 (+ 8.0 memory) |

**NarrativeQA** (293 questions)

| System | Accuracy [95 % CI] | Wrong | Abstained | Main-model calls / question |
|---|---|---|---|---|
| Simple RAG, paper setup | 35.8 [30.4, 41.3] | 35.5 % | 28.7 % | 1.0 |
| Tuned RAG | **46.1** [40.3, 51.5] | **28.0 %** | 25.9 % | 1.4 |
| Tuned RAG + evidence chain | 45.7 [39.9, 51.2] | 35.5 % | 18.8 % | 1.5 |
| MeMo, faithful | 37.9 [32.1, 43.3] | 57.3 % | 4.8 % | 5.3 (+ 6.1 memory) |
| Gemini-3-Flash alone, no memory, no passages | 48.8 [43.0, 54.6] | 44.0 % | 7.2 % | 1.0 |

Each question is counted once: correct (accuracy), wrong (answered, and incorrect) or abstained (declined to answer). Main-model calls are averages; MeMo's calls to its local memory model are shown in brackets, and the one extra call that extracts a short answer for EM / F1 is not counted.

"Sources only" replaces the line of MeMo's prompt that allows general knowledge with "use only the memory, else answer I don't know", the rule our RAG prompts follow.

All answers, verdicts and settings are in [`results/`](results/README.md).

## Notes on the paper's protocol

- Their MuSiQue RAG baseline searches an index where 740 paragraphs appear several times (5,296 entries for 3,598 paragraphs). Deduplicating alone adds 6.6 points.
- On MuSiQue, MeMo's cross-document QA synthesis (the step their ablation credits with most of the score) groups paragraphs by test question. The generator never sees the questions or answers, but it is told which paragraphs belong together. This is disclosed in the paper's appendix. On NarrativeQA the groups are whole documents.
- The published MuSiQue memory's "best epoch" was selected on the same 1,000 test questions.

## Limitations

- One executive and one judge for everything; absolute numbers are not directly comparable with the paper's.
- A hand check of 90 NarrativeQA verdicts found the judge slightly strict on long answers, for every system alike.
- 1.5B memories; the paper's headline uses 14B.
- One MeMo run on NarrativeQA.

## Links

MeMo: [paper](https://arxiv.org/abs/2605.15156) · [code](https://github.com/arunv3rma/MeMo) · [models and data](https://huggingface.co/collections/Glow-AI/memo-memory-as-a-model) — [MuSiQue](https://github.com/stonybrooknlp/musique) — [NarrativeQA](https://huggingface.co/datasets/deepmind/narrativeqa)

MIT licence.
