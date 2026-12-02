"""Sanity check of the judge on hand-labelled cases (judge_cases.jsonl).

    uv run check_judge.py [--judge JUDGE|CROSSCHECK]

Not a substitute for measuring agreement on real answers; this only catches a broken
setup or a judge that cannot follow the rubric.
"""

import argparse
import asyncio
from pathlib import Path

from gold import load_gold, load_jsonl
from judge import OpenAICompatJudge
from score import score_one

CASES = Path(__file__).with_name("judge_cases.jsonl")


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", default="JUDGE")
    args = ap.parse_args()

    model = OpenAICompatJudge(args.judge, concurrency=4)
    gold = load_gold()
    cases = load_jsonl(CASES)
    verdicts = await asyncio.gather(
        *(score_one(model, {"qid": c["qid"], "answer": c["answer"]}, gold[c["qid"]]) for c in cases),
        return_exceptions=True,
    )

    ok = 0
    for c, v in zip(cases, verdicts):
        if isinstance(v, Exception):
            print(f"ERR  {c['expected']:9} {v} | {c['note']}")
            continue
        hit = v["outcome"] == c["expected"]
        ok += hit
        mark = "ok  " if hit else "FAIL"
        print(f"{mark} {c['expected']:9} got {v['outcome']:9} | {c['note']}")
        if not hit:
            print(f"       answer: {c['answer']}\n       reason: {v['reason']}")
    print(f"\n{ok}/{len(cases)} agree with the hand labels ({model.get_model_name()})")


if __name__ == "__main__":
    asyncio.run(main())
