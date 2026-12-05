"""Gold data shared by the judge and the official metrics."""

import json
import os
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


DATASETS = ("musique", "narrativeqa")


def add_dataset_arg(ap) -> None:
    ap.add_argument(
        "--dataset",
        choices=DATASETS,
        default="musique",
        help="musique (data/) or narrativeqa (data/narrativeqa/); default musique",
    )


def load_gold(dataset: str = "musique") -> dict[str, dict]:
    """qid → {kind, question, refs, supporting}.

    NarrativeQA (data/narrativeqa/questions.jsonl, built by crates/corpus --bin narrativeqa):
    the MeMo paper's 293 questions, all answerable; refs = the 2 reference answers;
    supporting = None, as NarrativeQA has no gold passages (support is not scored).

    MuSiQue:
    answerable:   the 1,000 MuSiQue questions used by the MeMo paper (data/questions.jsonl,
                  built by crates/corpus); refs = answer + aliases.
    unanswerable: 50 MuSiQue questions whose evidence is only partly in the corpus
                  (data/subsets/unanswerable_50.jsonl, see scripts/sample_unanswerable.py).
                  The expected answer is an abstention. refs = the answer the original
                  MuSiQue question has when all its evidence is available; it is used only
                  to tell pretraining knowledge from invention when a system does answer.
    """
    if dataset == "narrativeqa":
        gold = {
            q["qid"]: {
                "kind": "answerable",
                "question": q["question"],
                "refs": [q["answer"], *q["answer_aliases"]],
                "supporting": None,
            }
            for q in load_jsonl(ROOT / "data/narrativeqa/questions.jsonl")
        }
        if not gold:
            raise SystemExit(f"no gold data under {ROOT / 'data/narrativeqa'}: see its README.md")
        return gold
    if dataset != "musique":
        raise SystemExit(f"unknown dataset {dataset!r}; known: {DATASETS}")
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


def has_support(gold: dict[str, dict]) -> bool:
    """Whether the dataset has gold supporting passages to score cited sources against."""
    return all(g["supporting"] is not None for g in gold.values())


def subset_size() -> int:
    """SUBSET_SIZE from .env: how many of the 1,000 questions a run covers (300 if time is short)."""
    return int(os.environ.get("SUBSET_SIZE") or 1000)


def expected_qids(gold: dict[str, dict], n: int) -> list[str]:
    """The questions every configuration must answer: the first `n` answerable questions
    (MeMo's order) + all the unanswerable ones."""
    answerable = [q for q, g in gold.items() if g["kind"] == "answerable"][:n]
    unanswerable = [q for q, g in gold.items() if g["kind"] == "unanswerable"]
    return answerable + unanswerable


def select_answers(answers: list[dict], gold: dict[str, dict], n: int) -> tuple[list[str], dict[str, dict]]:
    """Check an answers file against the expected question set.

    Returns (expected qids, answers by qid restricted to them). Unknown or duplicate qids
    are an error. Expected questions without an answer are reported here and must be
    scored as wrong by the caller: dividing by the answers present would reward a run
    that skipped or crashed on hard questions.
    """
    unknown = [a["qid"] for a in answers if a["qid"] not in gold]
    if unknown:
        raise SystemExit(f"{len(unknown)} unknown qids, e.g. {unknown[:3]}")
    dupes = [q for q, c in Counter(a["qid"] for a in answers).items() if c > 1]
    if dupes:
        raise SystemExit(f"{len(dupes)} qids answered more than once, e.g. {dupes[:3]}")

    expected = expected_qids(gold, n)
    wanted = set(expected)
    by_qid = {a["qid"]: a for a in answers if a["qid"] in wanted}
    ignored = len(answers) - len(by_qid)
    missing = [q for q in expected if q not in by_qid]
    n_ans = sum(gold[q]["kind"] == "answerable" for q in expected)
    print(f"expected {len(expected)} questions: {n_ans} answerable + {len(expected) - n_ans} unanswerable")
    if ignored:
        print(f"ignored {ignored} answers outside the expected set")
    if missing:
        print(f"WARNING: {len(missing)} expected questions have no answer; scored as wrong, e.g. {missing[:3]}")
    return expected, by_qid
