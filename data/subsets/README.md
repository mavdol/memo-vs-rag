# Subsets

The question sets every configuration is evaluated on.

- `msq1000_question_ids.txt` — the 1,000 MuSiQue questions used by MeMo (keys of the file below, same order).
- `musique_negative_N_doc_ids_per_query.json` — copied from [MeMo](https://github.com/arunv3rma/MeMo) (MIT), commit `a679d32`. Hard-negative paragraphs per question.
- `unanswerable_50.jsonl` — 50 questions whose evidence is only partly in the corpus. Expected answer: "I don't know". Regenerate with `python3 -I scripts/sample_unanswerable.py`.

Questions and answers come from [MuSiQue](https://github.com/stonybrooknlp/musique) (CC BY 4.0).
