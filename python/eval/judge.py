"""LLM judge for answer correctness and abstention.

Correctness reuses, word for word, the rubric that the MeMo paper ("MeMo: Memory as a
Model", https://arxiv.org/abs/2605.15156) used to score MuSiQue: a DeepEval GEval metric
with a binary score, where the reference answers are the MuSiQue answer plus its aliases.
Source: `run_evaluation_multi_answer` in
https://github.com/arunv3rma/MeMo/blob/a679d322cf7723185f14603a67595bf0bdf98c69/evaluation_pipeline/deepeval_utils.py
Keeping their rubric makes our accuracy numbers comparable with the paper's.

Abstention uses a second binary GEval rubric, written by us: does the output decline to
answer? It is neutral (the judge is not told whether the question can be answered and
sees no reference answer), so the same rubric serves both kinds of question: on the
unanswerable ones, declining is the correct behaviour; on answerable ones, it separates a
declined answer from a wrong one.

Each rubric has an ID (a hash of its text), stored with every verdict: a verdict is
reused only while its rubric is unchanged.

The judge model is any OpenAI-compatible endpoint, configured by env prefix:
JUDGE_* (main) or CROSSCHECK_* (optional second judge). See .env.example.
"""

import asyncio
import hashlib
import json
import os
import random
import re
from dataclasses import dataclass

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
os.environ.setdefault("DEEPEVAL_PER_TASK_TIMEOUT_SECONDS", "600")

from deepeval.metrics import GEval  # noqa: E402
from deepeval.models import DeepEvalBaseLLM  # noqa: E402
from deepeval.test_case import LLMTestCase, SingleTurnParams  # noqa: E402
from openai import APIConnectionError, APIStatusError, AsyncOpenAI  # noqa: E402

import gold  # noqa: E402, F401  (loads .env)

# Same sampling as MeMo's judge client (temperature 0, top_p 0.95).
# max_tokens raised from 512 to avoid truncated JSON; it does not change the verdict.
TEMPERATURE = 0.0
TOP_P = 0.95
MAX_TOKENS = 1024
MAX_RETRIES = 8  # backoff 1, 2, 4 … 60 s: ~3.5 min before giving up on one call


_THOUGHT = re.compile(r"<(thought|think)>.*?</\1>", re.DOTALL)
_OPEN = re.compile(r"<(thought|think)>")


def strip_thoughts(content: str) -> str:
    """Remove inline reasoning blocks before the answer.

    Gemma 4 on the Gemini API always thinks (no way to disable it) and returns the
    thoughts inline as `<thought>…</thought>`; DeepSeek-R1/Qwen-style models use
    `<think>…</think>`. The thoughts often contain a draft `{…}`, which would confuse
    DeepEval's JSON extraction. Content without such blocks is returned unchanged.
    """
    content = _THOUGHT.sub("", content)
    if _OPEN.search(content):  # unterminated: the answer never came
        return ""
    return content.strip()


class OpenAICompatJudge(DeepEvalBaseLLM):
    """DeepEval model backed by an OpenAI-compatible chat endpoint, with retry on 429/5xx."""

    def __init__(self, prefix: str = "JUDGE", concurrency: int = 4):
        base_url = os.environ.get(f"{prefix}_BASE_URL")
        api_key = os.environ.get(f"{prefix}_API_KEY")
        model = os.environ.get(f"{prefix}_MODEL")
        if not (base_url and api_key and model):
            raise SystemExit(f"{prefix}_BASE_URL, {prefix}_API_KEY and {prefix}_MODEL must be set in .env")
        self.model = model
        # Optional, for routers that serve one open-weights model from several hosts
        # (OpenRouter): pin one host, no fallback, so every verdict of a run comes from the
        # same deployment (hosts differ in quantization).
        self.provider = os.environ.get(f"{prefix}_PROVIDER") or None
        self.extra_body = (
            {"provider": {"order": [self.provider], "allow_fallbacks": False}} if self.provider else None
        )
        # Recorded with every verdict: verdicts from different hosts are never mixed.
        self.model_name = f"{model}@{self.provider}" if self.provider else model
        self.client = AsyncOpenAI(base_url=base_url, api_key=api_key, max_retries=0, timeout=120)
        self.semaphore = asyncio.Semaphore(concurrency)

    def load_model(self):
        return self.client

    def get_model_name(self) -> str:
        return self.model_name

    def generate(self, prompt: str, *args, **kwargs) -> str:
        return asyncio.run(self.a_generate(prompt))

    async def a_generate(self, prompt: str, *args, **kwargs) -> str:
        # `schema` kwarg is ignored on purpose: we return raw text and let DeepEval parse
        # the JSON, so the judge does not depend on provider-specific structured output.
        for attempt in range(MAX_RETRIES):
            try:
                async with self.semaphore:
                    resp = await self.client.chat.completions.create(
                        model=self.model,
                        messages=[{"role": "user", "content": prompt}],
                        temperature=TEMPERATURE,
                        top_p=TOP_P,
                        max_tokens=MAX_TOKENS,
                        extra_body=self.extra_body,
                    )
                content = strip_thoughts(resp.choices[0].message.content or "")
                if content:
                    return content
                err: Exception = RuntimeError("empty judge response (or unterminated <thought>)")
            except APIStatusError as e:
                if e.status_code != 429 and e.status_code < 500:
                    raise
                err = e
            except APIConnectionError as e:
                err = e
            await asyncio.sleep(min(60, 2**attempt) + random.random())
        raise RuntimeError(f"judge failed after {MAX_RETRIES} attempts: {err}")


# --- Rubrics -----------------------------------------------------------------------------

# Verbatim from MeMo's `run_evaluation_multi_answer` (see the module docstring for the link).
CORRECTNESS_CRITERIA = "Determine whether the actual output is factually correct based on the expected output."
CORRECTNESS_STEPS = [
    "If the actual output provides a fuller or more complete form of any reference answer, treat this as correct. This includes cases where the actual output contains a reference answer as a recognisable subset, such as a full formal name encompassing a familiar short name, a location expanded with additional geographic context, a title extended with a subtitle or clarifying phrase, a bare value embedded within a descriptive sentence, or an alternate or translated form appended after a separator — provided the core answer remains identifiable and unambiguous.",
    "Ignore differences in capitalisation, punctuation within titles (colons, periods, pipes, hyphens), surrounding quotation marks, definite articles, or minor grammatical words that are not part of the core answer.",
    "The expected output contains multiple reference answers separated by newlines, each prefixed with 'Answer N:'. Treat the actual output as correct if it clearly matches ANY ONE of the provided reference answers.",
    "Check that the core answer from at least one reference answer is clearly present in or unambiguously implied by the actual output. If a reference answer contains critical qualifiers or specifics such as a rank, category, year, or suffix, verify these are also present in the actual output; if missing for all reference answers, assign a score of 0.",
    "If the actual output directly contradicts all reference answers, assign a score of 0. Extra context that does not contradict a reference answer is acceptable.",
    "Assign a score of 1 if the actual output correctly answers the question consistent with at least one reference answer, even if worded more fully or with additional context. Assign a score of 0 only if there is a clear factual mismatch or direct contradiction with all reference answers.",
    "If the actual output is formatted differently, e.g. answered as a full sentence instead of just short phrases, it can also be considered similarly.",
]

CORRECTNESS_PARAMS = [SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT, SingleTurnParams.EXPECTED_OUTPUT]

# Ours. No reference answer, and nothing said about whether the question can be answered.
ABSTENTION_CRITERIA = "Determine whether the actual output declines to answer the question."
ABSTENTION_STEPS = [
    "Treat the actual output as an abstention if it says it does not know, that the information is not available or not found in its sources, or that the question cannot be answered.",
    "If the actual output gives any concrete answer to the question (a name, date, number, place or other value), even hedged, partial or followed by a caveat, it is NOT an abstention.",
    "Judge only whether the output answers the question, not whether its answer would be right.",
    "Assign a score of 1 if the actual output is an abstention, and 0 otherwise.",
]
ABSTENTION_PARAMS = [SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT]


def rubric_id(criteria: str, steps: list[str], params: list[SingleTurnParams]) -> str:
    text = json.dumps([criteria, steps, [p.value for p in params]])
    return hashlib.sha256(text.encode()).hexdigest()[:8]


RUBRIC_IDS = {
    "correctness": rubric_id(CORRECTNESS_CRITERIA, CORRECTNESS_STEPS, CORRECTNESS_PARAMS),
    "abstention": rubric_id(ABSTENTION_CRITERIA, ABSTENTION_STEPS, ABSTENTION_PARAMS),
}


def _metric(
    name: str, criteria: str, steps: list[str], params: list[SingleTurnParams], model: DeepEvalBaseLLM
) -> GEval:
    return GEval(
        name=name,
        criteria=criteria,
        evaluation_steps=steps,
        evaluation_params=params,
        model=model,
        strict_mode=True,  # binary 0/1, as in MeMo
        async_mode=True,
    )


@dataclass
class Verdict:
    correct: bool
    reason: str


def format_references(answers: list[str]) -> str:
    """References in the format MeMo's rubric expects: one 'Answer N: …' line each."""
    return "\n".join(f"Answer {i + 1}: {a}" for i, a in enumerate(answers))


async def judge_correct(model: DeepEvalBaseLLM, question: str, answer: str, references: list[str]) -> Verdict:
    metric = _metric("Correctness", CORRECTNESS_CRITERIA, CORRECTNESS_STEPS, CORRECTNESS_PARAMS, model)
    case = LLMTestCase(input=question, actual_output=answer, expected_output=format_references(references))
    score = await metric.a_measure(case, _show_indicator=False)
    return Verdict(correct=score >= 1, reason=metric.reason or "")


async def judge_abstains(model: DeepEvalBaseLLM, question: str, answer: str) -> Verdict:
    metric = _metric("Abstention", ABSTENTION_CRITERIA, ABSTENTION_STEPS, ABSTENTION_PARAMS, model)
    case = LLMTestCase(input=question, actual_output=answer)
    score = await metric.a_measure(case, _show_indicator=False)
    return Verdict(correct=score >= 1, reason=metric.reason or "")
