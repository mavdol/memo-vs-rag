"""Closed-book answers on NarrativeQA: a model answers from its own knowledge, with no memory and
no passages. Measures how much a main model already knows about the 10 documents (famous films
and novels), i.e. what MeMo's main model can add on its own when its prompt allows "general
knowledge".

Two variants:
- question: the question alone (what MeMo's main model receives).
- title: the question plus the work's title (best case for the model's own knowledge).

Output: results/narrativeqa/<config>/answers.jsonl + settings.json, scored like any run:
    cd python/eval && uv run score.py ../../results/narrativeqa/<config>/answers.jsonl --dataset narrativeqa

Usage (OpenRouter, key from CLOSED_BOOK_API_KEY or JUDGE_API_KEY in .env):
    uv run --no-project --with openai --with python-dotenv python scripts/closed_book.py \
        --model google/gemini-3-flash-preview --variant title --config closed-book-gemini3flash-title
Resumes: questions already in answers.jsonl are skipped.
"""

import argparse
import asyncio
import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI

ROOT = Path(__file__).resolve().parent.parent

# document_id → title, from the first line of each document (MeMo's 10-document subset).
TITLES = {
    "4b30ab1c49b62dc59b9773954958d9ac6807a865": "the film All About Steve (2009)",
    "4f485054f9d450534fddba184f0996e32575d1be": "the film Raising Arizona (1987)",
    "5339e9db4aca0b74b644e736274989344864f0ba": "the film Capote (2005)",
    "86fc18a4b6b2079beea7ee8c92ec1850d24a04e2": "the novel The Sheik by E. M. Hull",
    "8b801dd3b69733e83206589fe5646f63838e5e1b": "the film Magnolia (1999)",
    "94dc6d01df88f97843813efb11e5d7e48562c869": "the novel Almayer's Folly by Joseph Conrad",
    "c7c075c49018828bf6027da5c5534834779d1adf": "the film Awakenings (1990)",
    "ea371ba9cc41bf32aa8b37549662d2d3a38f084d": "the novel Summer by Edith Wharton",
    "ebbac675f4d13527d9d6af2aeddff8f92b7e3e4d": "the film Reservoir Dogs (1992)",
    "ffa719867c77cfd8fc661fdb6d8c8d266746e15f": "the film Light Sleeper (1992)",
}

PROMPTS = {
    "question": (
        "Answer this question about a novel or film from your own knowledge. "
        'Answer in one or two sentences. If you do not know, answer "I don\'t know".\n\n'
        "Question: {question}"
    ),
    "title": (
        "Answer this question about {title} from your own knowledge. "
        'Answer in one or two sentences. If you do not know, answer "I don\'t know".\n\n'
        "Question: {question}"
    ),
}


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--model", required=True, help="OpenRouter model id")
    p.add_argument("--variant", choices=PROMPTS, required=True)
    p.add_argument(
        "--config", required=True, help="results folder name under results/narrativeqa/"
    )
    p.add_argument(
        "--reasoning",
        choices=["default", "off"],
        default="default",
        help="off: ask the provider to disable the model's hidden reasoning",
    )
    p.add_argument(
        "--provider",
        help="OpenRouter provider to pin, without fallback (e.g. DeepSeek)",
    )
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument(
        "--limit", type=int, help="answer only the first N questions (pilot)"
    )
    return p.parse_args()


async def answer(client, args, settings, q, sem):
    prompt = PROMPTS[args.variant].format(
        question=q["question"], title=TITLES[q["document_id"]]
    )
    extra = {"usage": {"include": True}}
    if args.provider:
        extra["provider"] = {"order": [args.provider], "allow_fallbacks": False}
    if args.reasoning == "off":
        extra["reasoning"] = {"enabled": False}
    async with sem:
        for attempt in range(4):
            t0 = time.monotonic()
            try:
                r = await client.chat.completions.create(
                    model=args.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                    extra_body=extra,
                )
                text = (r.choices[0].message.content or "").strip()
                if not text:
                    raise RuntimeError(
                        f"empty answer (finish_reason {r.choices[0].finish_reason})"
                    )
                u = r.usage
                return {
                    "qid": q["qid"],
                    "config": settings["config"],
                    "answer": text,
                    "abstained": False,
                    "model": r.model,
                    "provider": getattr(r, "provider", None),
                    "latency_ms": {"total": round((time.monotonic() - t0) * 1000)},
                    "input_tokens": u.prompt_tokens,
                    "output_tokens": u.completion_tokens,
                    "cost_usd": getattr(u, "cost", None),
                }
            except Exception as e:  # noqa: BLE001 - retried, then reported
                err = e
                await asyncio.sleep(5 * (attempt + 1))
        print(f"  failed {q['qid']}: {err}")
        return None


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f]


def append_jsonl(path: Path, rec: dict) -> None:
    with path.open("a") as f:
        f.write(json.dumps(rec) + "\n")


async def main():
    args = parse_args()
    load_dotenv(ROOT / ".env")
    key = os.environ.get("CLOSED_BOOK_API_KEY") or os.environ["JUDGE_API_KEY"]
    client = AsyncOpenAI(
        base_url="https://openrouter.ai/api/v1", api_key=key, timeout=300, max_retries=0
    )

    out_dir = ROOT / "results" / "narrativeqa" / args.config
    out_dir.mkdir(parents=True, exist_ok=True)
    settings = {
        "config": args.config,
        "dataset": "narrativeqa",
        "method": "closed book: the model answers from its own knowledge, no memory, no passages",
        "model": args.model,
        "variant": args.variant,
        "prompt": PROMPTS[args.variant],
        "reasoning": args.reasoning,
        "provider": args.provider,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "subset_size": 293,
    }
    settings_path = out_dir / "settings.json"
    if settings_path.exists():
        old = json.loads(settings_path.read_text())
        if old != settings:
            raise SystemExit(
                f"{settings_path} differs from these settings: use another --config"
            )
    else:
        settings_path.write_text(json.dumps(settings, indent=2, sort_keys=True) + "\n")

    questions = read_jsonl(ROOT / "data" / "narrativeqa" / "questions.jsonl")
    answers_path = out_dir / "answers.jsonl"
    done = set()
    if answers_path.exists():
        done = {rec["qid"] for rec in read_jsonl(answers_path)}
    todo = [q for q in questions[: args.limit] if q["qid"] not in done]
    print(
        f"{args.config}: {len(questions)} questions, {len(done)} already answered, {len(todo)} to do"
    )

    sem = asyncio.Semaphore(args.concurrency)
    cost, failed = 0.0, 0
    for coro in asyncio.as_completed(
        [answer(client, args, settings, q, sem) for q in todo]
    ):
        rec = await coro
        if rec is None:
            failed += 1
            continue
        cost += rec["cost_usd"] or 0.0
        append_jsonl(answers_path, rec)
    print(f"done: {len(todo) - failed} answered, {failed} failed, cost ${cost:.3f}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
