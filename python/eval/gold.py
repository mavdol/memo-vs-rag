"""Gold data shared by the judge and the official metrics."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def load_gold() -> dict[str, dict]:
    """qid → {kind, question, refs, supporting}.

    answerable:   the 1,000 MuSiQue questions used by the MeMo paper (data/questions.jsonl,
                  built by crates/corpus); refs = answer + aliases.
    unanswerable: 50 MuSiQue questions whose evidence is only partly in the corpus
                  (data/subsets/unanswerable_50.jsonl, see scripts/sample_unanswerable.py).
                  The expected answer is an abstention. refs = the answer the original
                  MuSiQue question has when all its evidence is available; it is used only
                  to tell pretraining knowledge from invention when a system does answer.
    """
    gold = {}
    for q in load_jsonl(ROOT / "data/questions.jsonl"):
        gold[q["qid"]] = {
            "kind": "answerable",
            "question": q["question"],
            "refs": [q["answer"], *q["answer_aliases"]],
            "supporting": q["supporting"],
        }
    for q in load_jsonl(ROOT / "data/subsets/unanswerable_50.jsonl"):
        # Unanswerable questions are sampled outside the 1,000: their qids never clash.
        assert q["qid"] not in gold, q["qid"]
        gold[q["qid"]] = {
            "kind": "unanswerable",
            "question": q["question"],
            "refs": [q["twin_answer"], *q["twin_answer_aliases"]],
            "supporting": [],
        }
    if not gold:
        raise SystemExit(f"no gold data under {ROOT / 'data'}: build the corpus first")
    return gold
