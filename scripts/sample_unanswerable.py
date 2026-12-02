"""Sample unanswerable questions with partial evidence in the corpus.

Terms:
  - the 1,000 questions: the MuSiQue subset used by the MeMo paper
    (data/subsets/msq1000_question_ids.txt, copied from the MeMo repo).
  - full corpus: every paragraph attached to those 1,000 questions in MuSiQue
    (supporting paragraphs + distractors).
  - memory corpus: the part of the full corpus MeMo trains its memory on: supporting
    paragraphs + a few hard-negative distractors per question
    (data/subsets/musique_negative_N_doc_ids_per_query.json).

MuSiQue's own unanswerable versions can't be used here: they are the same 1,000 questions
with one supporting paragraph removed from their context, but that paragraph is still
in our shared corpus, so they would actually be answerable.

Instead, a candidate is a question from the MuSiQue-Ans dev set, outside the 1,000, where:
  - at least one of its supporting paragraphs is in the memory corpus
    (the system finds relevant-looking evidence), and
  - at least one supporting paragraph is absent from the full corpus
    (a hop is missing everywhere, so the question cannot be answered), and
  - no missing paragraph shares its Wikipedia title with any corpus paragraph
    (another paragraph of the same page could contain the missing fact).
The question's own paragraphs are never added to any corpus.

Usage: python3 -I scripts/sample_unanswerable.py [--n 50] [--seed 42]
Writes data/subsets/unanswerable_50.jsonl
"""

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data/raw/musique/musique_ans_v1.0_dev.jsonl"
NEG = ROOT / "data/subsets/musique_negative_N_doc_ids_per_query.json"


def norm(text: str) -> str:
    return " ".join(text.lower().split())


def main(n: int, seed: int) -> None:
    negatives = json.loads(NEG.read_text())
    questions = [json.loads(line) for line in RAW.open()]

    full_texts, mem_texts, full_titles = set(), set(), set()
    for q in questions:
        if q["id"] not in negatives:
            continue
        by_idx = {p["idx"]: p for p in q["paragraphs"]}
        for p in q["paragraphs"]:
            full_texts.add(norm(p["paragraph_text"]))
            full_titles.add(norm(p["title"]))
            if p["is_supporting"]:
                mem_texts.add(norm(p["paragraph_text"]))
        for doc_id in negatives[q["id"]]:
            idx = int(re.search(r"_para(\d+)_", doc_id).group(1))
            mem_texts.add(norm(by_idx[idx]["paragraph_text"]))

    candidates = []
    for q in questions:
        if q["id"] in negatives:
            continue
        supporting = [p for p in q["paragraphs"] if p["is_supporting"]]
        present = [p for p in supporting if norm(p["paragraph_text"]) in mem_texts]
        missing = [p for p in supporting if norm(p["paragraph_text"]) not in full_texts]
        if not present or not missing:
            continue
        if any(norm(p["title"]) in full_titles for p in missing):
            continue
        candidates.append({
            "qid": q["id"],
            "question": q["question"],
            "expected": "I don't know",
            # Answer of the answerable version: lets us tell parametric-knowledge
            # leakage (correct fact, no evidence) from invention (wrong fact).
            "twin_answer": q["answer"],
            "twin_answer_aliases": q.get("answer_aliases", []),
            "supporting_present": len(present),
            "supporting_missing": len(missing),
            "missing_titles": [p["title"] for p in missing],
        })

    candidates.sort(key=lambda c: c["qid"])
    sample = random.Random(seed).sample(candidates, n)

    out = ROOT / f"data/subsets/unanswerable_{n}.jsonl"
    with out.open("w") as f:
        for c in sample:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    hops = Counter(c["qid"].split("__")[0] for c in sample)
    print(f"candidates: {len(candidates)}  sampled: {n}  seed: {seed}")
    print(f"hops: {dict(sorted(hops.items()))}")
    print(f"written: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    main(args.n, args.seed)
