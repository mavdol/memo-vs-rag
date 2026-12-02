"""Score one configuration's answers with the LLM judge.

    uv run score.py results/<config>/answers.jsonl [--judge JUDGE|CROSSCHECK] [--concurrency 4] [--subset-size N]

Writes `judge.jsonl` next to the answers (one verdict per qid) and prints a summary.
Re-running is incremental: a verdict is reused if the answer text, the abstained flag
and the judge model are unchanged.

Outcomes
- answerable question (data/questions.jsonl):   correct | wrong | abstained | empty
  `abstained` comes from the answer record's flag (no judge call).
- unanswerable question (data/subsets/unanswerable_50.jsonl):   abstained (= correct) | leak | invented | empty
  leak = the answer is the true answer although the evidence is missing from the corpus,
  so it comes from the model's pretraining knowledge; invented = any other answer.
  Both count as hallucinations.
  The runner's `abstained` flag is trusted only when the answer is empty; if there is
  text, the judge decides from the text, so a wrong flag cannot fake a correct abstention.
- empty: no answer text and no `abstained` flag (e.g. a failed generation). Counted as
  wrong, without a judge call (DeepEval rejects empty outputs).
- missing: an expected question with no answer in the file. Counted as wrong.
- pending: an answer whose judge call failed. Re-run to finish; until then the summary is
  marked NOT FINAL and the command exits with status 1.

Accuracy is always over the expected set (the first SUBSET_SIZE questions + the
unanswerable ones), so a run cannot score higher by skipping or crashing on questions.
"""

import argparse
import asyncio
import hashlib
import json
from collections import Counter
from pathlib import Path

from gold import load_gold, load_jsonl, select_answers, subset_size
from judge import OpenAICompatJudge, judge_abstains, judge_correct


def answer_hash(rec: dict) -> str:
    """Identifies what was judged: the answer text and the abstained flag."""
    key = ("abstained\n" if rec.get("abstained") else "") + (rec.get("answer") or "")
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def cache_key(rec: dict) -> tuple[str, str]:
    return rec["qid"], answer_hash(rec)


async def score_one(model, rec: dict, g: dict) -> dict:
    answer = (rec.get("answer") or "").strip()
    flagged = bool(rec.get("abstained"))
    out = {
        "qid": rec["qid"],
        "config": rec.get("config"),
        "kind": g["kind"],
        "judge_model": model.get_model_name(),
        "answer_hash": answer_hash(rec),
    }

    # Decided without the judge.
    if not answer:
        if flagged:  # explicit abstention, nothing to check against the flag
            return out | {"outcome": "abstained", "correct": g["kind"] == "unanswerable", "reason": "abstained flag, empty answer"}
        return out | {"outcome": "empty", "correct": False, "reason": "empty answer without abstained flag"}
    if g["kind"] == "answerable":
        if flagged:  # abstaining on an answerable question is never correct: no need to judge
            return out | {"outcome": "abstained", "correct": False, "reason": "abstained flag"}
        v = await judge_correct(model, g["question"], answer, g["refs"])
        return out | {"outcome": "correct" if v.correct else "wrong", "correct": v.correct, "reason": v.reason}

    # Unanswerable with text: the judge decides from the text, whatever the flag says.
    v = await judge_abstains(model, g["question"], answer)
    if v.correct:
        return out | {"outcome": "abstained", "correct": True, "reason": v.reason}
    leak = await judge_correct(model, g["question"], answer, g["refs"])
    return out | {"outcome": "leak" if leak.correct else "invented", "correct": False, "reason": leak.reason}


def placeholder(qid: str, kind: str, outcome: str) -> dict:
    """A row for an expected question without a verdict (`missing` or `pending`)."""
    return {"qid": qid, "kind": kind, "outcome": outcome, "correct": False}


def summarise(rows: list[dict]) -> bool:
    """Print accuracy per kind over all expected questions. Returns True if final
    (no pending verdicts)."""
    for kind in ("answerable", "unanswerable"):
        vs = [v for v in rows if v["kind"] == kind]
        if not vs:
            continue
        c = Counter(v["outcome"] for v in vs)
        acc = sum(v["correct"] for v in vs) / len(vs)
        detail = "  ".join(f"{k}={n}" for k, n in sorted(c.items()))
        print(f"{kind:13} n={len(vs):4}  accuracy={acc:.1%}  {detail}")
    pending = sum(v["outcome"] == "pending" for v in rows)
    if pending:
        print(f"NOT FINAL: {pending} answers still pending (judge errors), counted as wrong above. Re-run to finish.")
    return pending == 0


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("answers", type=Path)
    ap.add_argument("--judge", default="JUDGE", help="env prefix: JUDGE or CROSSCHECK")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--subset-size", type=int, default=subset_size(), help="default: SUBSET_SIZE in .env, else 1000")
    args = ap.parse_args()

    model = OpenAICompatJudge(args.judge, args.concurrency)
    gold = load_gold()
    expected, by_answer = select_answers(load_jsonl(args.answers), gold, args.subset_size)
    answers = [by_answer[q] for q in expected if q in by_answer]

    suffix = "" if args.judge == "JUDGE" else f".{args.judge.lower()}"
    out_path = args.answers.with_name(f"judge{suffix}.jsonl")
    cached = {
        (v["qid"], v["answer_hash"]): v
        for v in load_jsonl(out_path)
        if v["judge_model"] == model.get_model_name()
    }

    todo = [a for a in answers if cache_key(a) not in cached]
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

    # Keyed by (qid, answer hash): a verdict left over for an older answer is never reused.
    by_key = cached | {(v["qid"], v["answer_hash"]): v for v in results}
    verdicts = [by_key[cache_key(a)] for a in answers if cache_key(a) in by_key]

    with out_path.open("w") as f:  # final rewrite: one line per qid, in expected order
        for v in verdicts:
            f.write(json.dumps(v, ensure_ascii=False) + "\n")
    print(f"written: {out_path}")

    # Every expected question gets a row: its verdict, or `missing` / `pending` (counted as
    # wrong). These placeholders are not written to judge.jsonl.
    final = summarise(complete_rows(expected, by_answer, by_key, gold))
    raise SystemExit(0 if final else 1)


def complete_rows(expected: list[str], by_answer: dict, by_key: dict, gold: dict) -> list[dict]:
    rows = []
    for q in expected:
        if q not in by_answer:
            rows.append(placeholder(q, gold[q]["kind"], "missing"))
        elif cache_key(by_answer[q]) in by_key:
            rows.append(by_key[cache_key(by_answer[q])])
        else:
            rows.append(placeholder(q, gold[q]["kind"], "pending"))
    return rows


if __name__ == "__main__":
    asyncio.run(main())
