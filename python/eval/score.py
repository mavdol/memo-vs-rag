"""Score one configuration's answers with the LLM judge.

    uv run score.py results/<config>/answers.jsonl [--judge JUDGE|CROSSCHECK] [--concurrency 4]

Writes `judge.jsonl` next to the answers (one verdict per qid) and prints a summary.
Re-running is incremental: a verdict is reused if the answer text and judge model are unchanged.

Outcomes
- answerable question (data/questions.jsonl):   correct | wrong | abstained
  `abstained` comes from the answer record's flag (no judge call).
- unanswerable question (data/subsets/unanswerable_50.jsonl):   abstained (= correct) | leak | invented
  leak = the answer matches the answerable twin's answer (pretraining knowledge);
  invented = any other answer. Both are hallucinations.
"""

import argparse
import asyncio
import hashlib
import json
from collections import Counter
from pathlib import Path

from judge import ROOT, OpenAICompatJudge, judge_abstains, judge_correct


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def load_gold() -> dict[str, dict]:
    gold = {}
    for q in load_jsonl(ROOT / "data/questions.jsonl"):
        gold[q["qid"]] = {"kind": "answerable", "question": q["question"], "refs": [q["answer"], *q["answer_aliases"]]}
    for q in load_jsonl(ROOT / "data/subsets/unanswerable_50.jsonl"):
        # Unanswerable qids also exist in Ans dev but never in the 1,000 subset: no clash.
        assert q["qid"] not in gold, q["qid"]
        gold[q["qid"]] = {
            "kind": "unanswerable",
            "question": q["question"],
            "refs": [q["twin_answer"], *q["twin_answer_aliases"]],
        }
    return gold


def answer_hash(answer: str) -> str:
    return hashlib.sha256(answer.encode()).hexdigest()[:16]


async def score_one(model, rec: dict, g: dict) -> dict:
    answer = rec.get("answer") or ""
    out = {
        "qid": rec["qid"],
        "config": rec.get("config"),
        "kind": g["kind"],
        "judge_model": model.get_model_name(),
        "answer_hash": answer_hash(answer),
    }
    if g["kind"] == "answerable":
        if rec.get("abstained"):
            return out | {"outcome": "abstained", "correct": False, "reason": "system abstained"}
        v = await judge_correct(model, g["question"], answer, g["refs"])
        return out | {"outcome": "correct" if v.correct else "wrong", "correct": v.correct, "reason": v.reason}

    v = await judge_abstains(model, g["question"], answer)
    if v.correct:
        return out | {"outcome": "abstained", "correct": True, "reason": v.reason}
    leak = await judge_correct(model, g["question"], answer, g["refs"])
    return out | {"outcome": "leak" if leak.correct else "invented", "correct": False, "reason": leak.reason}


def summarise(verdicts: list[dict]) -> None:
    for kind in ("answerable", "unanswerable"):
        vs = [v for v in verdicts if v["kind"] == kind]
        if not vs:
            continue
        c = Counter(v["outcome"] for v in vs)
        acc = sum(v["correct"] for v in vs) / len(vs)
        detail = "  ".join(f"{k}={n}" for k, n in sorted(c.items()))
        print(f"{kind:13} n={len(vs):4}  accuracy={acc:.1%}  {detail}")


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("answers", type=Path)
    ap.add_argument("--judge", default="JUDGE", help="env prefix: JUDGE or CROSSCHECK")
    ap.add_argument("--concurrency", type=int, default=4)
    args = ap.parse_args()

    model = OpenAICompatJudge(args.judge, args.concurrency)
    gold = load_gold()
    answers = load_jsonl(args.answers)
    unknown = [a["qid"] for a in answers if a["qid"] not in gold]
    if unknown:
        raise SystemExit(f"{len(unknown)} unknown qids, e.g. {unknown[:3]}")

    suffix = "" if args.judge == "JUDGE" else f".{args.judge.lower()}"
    out_path = args.answers.with_name(f"judge{suffix}.jsonl")
    cached = {
        (v["qid"], v["answer_hash"]): v
        for v in load_jsonl(out_path)
        if v["judge_model"] == model.get_model_name()
    }

    todo = [a for a in answers if (a["qid"], answer_hash(a.get("answer") or "")) not in cached]
    print(f"{len(answers)} answers, {len(answers) - len(todo)} cached, {len(todo)} to judge with {model.get_model_name()}")

    # Append each verdict as soon as it is ready, so a crash keeps the work done so far.
    # A question whose judge call keeps failing is skipped; re-run the command to retry it.
    results, failed = [], []

    async def safe(a: dict) -> dict | None:
        try:
            return await score_one(model, a, gold[a["qid"]])
        except Exception as e:  # noqa: BLE001
            failed.append(a["qid"])
            print(f"  ! {a['qid']}: {e}")
            return None

    with out_path.open("a") as f:
        for fut in asyncio.as_completed([safe(a) for a in todo]):
            v = await fut
            if v is None:
                continue
            results.append(v)
            f.write(json.dumps(v, ensure_ascii=False) + "\n")
            f.flush()
            if len(results) % 50 == 0:
                print(f"  {len(results)}/{len(todo)}")

    by_qid = {v["qid"]: v for v in cached.values()} | {v["qid"]: v for v in results}
    verdicts = [by_qid[a["qid"]] for a in answers if a["qid"] in by_qid]

    with out_path.open("w") as f:  # final rewrite: one line per qid, in answer order
        for v in verdicts:
            f.write(json.dumps(v, ensure_ascii=False) + "\n")
    print(f"written: {out_path}")
    if failed:
        print(f"WARNING: {len(failed)} answers not judged (judge errors). Re-run to retry; summary is partial.")
    summarise(verdicts)


if __name__ == "__main__":
    asyncio.run(main())
