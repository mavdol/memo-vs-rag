"""Offline unit tests (no API calls): uv run pytest"""

from deepeval.metrics.utils import trimAndLoadJson

from judge import format_references, strip_thoughts

ANSWER = '```json\n{"score": 1, "reason": "Paris is the capital of France."}\n```'


def test_plain_answer_is_unchanged():
    assert strip_thoughts(ANSWER) == ANSWER
    assert strip_thoughts('  {"score": 0, "reason": "x"}\n') == '{"score": 0, "reason": "x"}'


def test_gemma_thought_block_is_removed():
    raw = '<thought>Draft: `{"score": 0, "reason": "draft"}`</thought>' + ANSWER
    assert strip_thoughts(raw) == ANSWER
    assert trimAndLoadJson(strip_thoughts(raw)) == {"score": 1, "reason": "Paris is the capital of France."}


def test_think_block_is_removed():
    assert strip_thoughts("<think>\nreasoning {x}\n</think>\n" + ANSWER) == ANSWER


def test_multiline_and_multiple_blocks():
    raw = "<thought>a\nb</thought>\n<thought>c</thought>" + ANSWER
    assert strip_thoughts(raw) == ANSWER


def test_unterminated_thought_means_no_answer():
    assert strip_thoughts('<thought>still thinking {"score": 1') == ""


def test_empty():
    assert strip_thoughts("") == ""


def test_references_use_memo_format():
    assert format_references(["Rockland County", "Rockland County, New York"]) == (
        "Answer 1: Rockland County\nAnswer 2: Rockland County, New York"
    )


def test_provider_pinning(monkeypatch):
    from judge import OpenAICompatJudge

    for k, v in {"X_BASE_URL": "https://openrouter.ai/api/v1", "X_API_KEY": "k", "X_MODEL": "google/gemma-4-31b-it"}.items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("X_PROVIDER", raising=False)
    plain = OpenAICompatJudge("X")
    assert plain.get_model_name() == "google/gemma-4-31b-it" and plain.extra_body is None

    monkeypatch.setenv("X_PROVIDER", "Parasail")
    pinned = OpenAICompatJudge("X")
    assert pinned.get_model_name() == "google/gemma-4-31b-it@Parasail"
    assert pinned.extra_body == {"provider": {"order": ["Parasail"], "allow_fallbacks": False}}
