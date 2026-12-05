# NarrativeQA

The NarrativeQA subset used by the [MeMo paper](https://arxiv.org/abs/2605.15156): 10 documents (3 Project Gutenberg novels, 7 film scripts from IMSDb), 293 questions, 2 reference answers each.

Build it:

```sh
scripts/download_narrativeqa.sh                      # pinned downloads, checksums verified
cargo run --release -p corpus --bin narrativeqa     # writes the files below
```

- `questions.jsonl`: MeMo's 293 questions, in their order ([Glow-AI/MeMo](https://huggingface.co/datasets/Glow-AI/MeMo), `corpus_documents/narrativeqa/`). `answer` is the first reference, `answer_aliases` the second. There are no gold passages: NarrativeQA only says which document answers (`document_id`).
- `corpus.jsonl` (not in git, the film scripts aren't ours to redistribute): [HippoRAG 2](https://huggingface.co/datasets/osunlp/HippoRAG_2)'s split of the 10 documents into 4,111 passages (sentence boundaries, 19–193 words, no overlap). Title and text are kept exactly as published, including tokenized punctuation (`do n't`), a few page headers from IMSDb, and an encoding artefact at the start of the novels' titles (`ï»¿`).
- `paper_index.jsonl`: the index the MeMo paper's NarrativeQA RAG baselines search (`baselines/scripts/run_*_nqa_qwen_seeds.sh` in [MeMo](https://github.com/arunv3rma/MeMo), commit `a679d32`, k = 9): the same 4,111 passages, each once.

The passages contain the same text MeMo's memory is trained on (its own 75 chunks of 6,400 words): 98.6–99.8 % of each document's text is found in the other version, both ways, compared character by character with punctuation and spacing ignored (`scripts/check_narrativeqa_coverage.py`). The largest differences are website boilerplate (IMSDb navigation, Project Gutenberg licence text).

Questions and answers come from [NarrativeQA](https://github.com/google-deepmind/narrativeqa) (Apache 2.0).
