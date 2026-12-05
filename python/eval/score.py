"""Score one configuration's answers with the LLM judge.

    uv run score.py results/<config>/answers.jsonl [--judge JUDGE|CROSSCHECK] [--concurrency 4] [--subset-size N]
    uv run score.py results/narrativeqa/<config>/answers.jsonl --dataset narrativeqa

Writes `judge.jsonl` next to the answers (one verdict per qid) and prints a summary.
Re-running is incremental: each verdict stores the judge calls it took (`judgements`,
keyed by rubric and rubric ID, see judge.py); a call is reused if the answer text, the
abstained flag, the judge model and the rubric are unchanged. Only missing calls are made.

Outcomes
- answerable question (data/questions.jsonl):   correct | wrong | abstained | empty
  The correctness rubric decides first (MeMo's, so accuracy is theirs). An answer judged
  incorrect is then checked with the abstention rubric: a text that declines to answer
  ("the context does not say…") is `abstained`, not `wrong`. Systems without an
  abstention channel (the paper's baseline prompt) decline in the text; counting that as a
  wrong answer would overstate their hallucinations. Accuracy is the same either way.
- unanswerable question (data/subsets/unanswerable_50.jsonl):   abstained (= correct) | leak | invented | empty
  leak = the answer is the true answer although the evidence is missing from the corpus,
  so it comes from the model's pretraining knowledge; invented = any other answer.
  Both count as hallucinations.
- The runner's `abstained` flag counts only when the answer is empty (then: abstained, no
  judge call). If there is text, the judge decides from the text on both kinds, as
  official.py's EM does: a wrong flag can neither fake an abstention nor hide a correct answer.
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

from gold import add_dataset_arg, load_gold, load_jsonl, select_answers, subset_size
from judge import RUBRIC_IDS, OpenAICompatJudge, judge_abstains, judge_correct


def answer_hash(rec: dict) -> str:
    """Identifies what was judged: the answer text and the abstained flag."""
    key = ("abstained\n" if rec.get("abstained") else "") + (rec.get("answer") or "")
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def cache_key(rec: dict) -> tuple[str, str]:
    return rec["qid"], answer_hash(rec)


async def score_one(model, rec: dict, g: dict, known: dict | None = None) -> dict:
    """The verdict for one answer. `known`: judge calls already made for this exact answer
    (`judgements` of its stored verdict); reused while their rubric is unchanged."""
    known = dict(known or {})
    used: dict[str, dict] = {}

    async def ask(rubric: str, call) -> tuple[bool, str]:
        key = f"{rubric}@{RUBRIC_IDS[rubric]}"
        if key not in known:
            v = await call()
            known[key] = {"pass": v.correct, "reason": v.reason}
        used[key] = known[key]
        return used[key]["pass"], used[key]["reason"]

    answer = (rec.get("answer") or "").strip()
    flagged = bool(rec.get("abstained"))
    out = {
        "qid": rec["qid"],
        "config": rec.get("config"),
        "kind": g["kind"],
        "judge_model": model.get_model_name(),
        "answer_hash": answer_hash(rec),
    }

    def verdict(outcome: str, correct: bool, reason: str) -> dict:
        return out | {"outcome": outcome, "correct": correct, "reason": reason, "judgements": used}

    # Decided without the judge.
    if not answer:
        if flagged:  # explicit abstention, nothing to check against the flag
            return verdict("abstained", g["kind"] == "unanswerable", "abstained flag, empty answer")
        return verdict("empty", False, "empty answer without abstained flag")
    # With text, the judge decides from the text, whatever the flag says (as official.py's EM does).
    question = g["question"]
    if g["kind"] == "answerable":
        correct, reason = await ask("correctness", lambda: judge_correct(model, question, answer, g["refs"]))
        if correct:
            return verdict("correct", True, reason)
        declines, why = await ask("abstention", lambda: judge_abstains(model, question, answer))
        return verdict("abstained", False, why) if declines else verdict("wrong", False, reason)

    declines, why = await ask("abstention", lambda: judge_abstains(model, question, answer))
    if declines:
        return verdict("abstained", True, why)
    leak, reason = await ask("correctness", lambda: judge_correct(model, question, answer, g["refs"]))
    return verdict("leak" if leak else "invented", False, reason)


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
    add_dataset_arg(ap)
    args = ap.parse_args()

    model = OpenAICompatJudge(args.judge, args.concurrency)
    gold = load_gold(args.dataset)
    expected, by_answer = select_answers(load_jsonl(args.answers), gold, args.subset_size)
    answers = [by_answer[q] for q in expected if q in by_answer]

    suffix = "" if args.judge == "JUDGE" else f".{args.judge.lower()}"
    out_path = args.answers.with_name(f"judge{suffix}.jsonl")
    cached = {
        (v["qid"], v["answer_hash"]): v
        for v in load_jsonl(out_path)
        if v["judge_model"] == model.get_model_name()
    }

    # Every answer is re-derived from its stored judge calls; only missing ones hit the API.
    # A question whose judge call keeps failing is `pending`; re-run the command to retry it.
    print(f"{len(answers)} answers, judging with {model.get_model_name()}")
    by_key: dict[tuple[str, str], dict] = {}
    failed, calls = [], 0

    async def safe(a: dict) -> tuple[dict, int] | None:
        known = cached.get(cache_key(a), {}).get("judgements", {})
        before = set(known)
        try:
            v = await score_one(model, a, gold[a["qid"]], known)
        except Exception as e:  # noqa: BLE001
            failed.append(a["qid"])
            print(f"  ! {a['qid']}: {e}")
            return None
        return v, len(set(v["judgements"]) - before)

    # Append each new verdict as soon as it is ready, so a crash keeps the work done so far.
    with out_path.open("a") as f:
        for fut in asyncio.as_completed([safe(a) for a in answers]):
            r = await fut
            if r is None:
                continue
            v, new = r
            by_key[(v["qid"], v["answer_hash"])] = v
            if new:
                calls += new
                f.write(json.dumps(v, ensure_ascii=False) + "\n")
                f.flush()
                if calls % 50 < new:
                    print(f"  {calls} judge calls")
    print(f"{calls} judge calls made, the rest reused")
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
