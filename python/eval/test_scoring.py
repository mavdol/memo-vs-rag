"""Offline tests for the expected question set, the abstained flag and empty answers
(no API calls: the judge is replaced by stubs): uv run pytest"""

import asyncio
import json

import pytest

import score
from gold import expected_qids, select_answers
from judge import RUBRIC_IDS, Verdict
from official import missing_row
from score import cache_key, complete_rows, score_one, summarise

GOLD = {
    "a1": {"kind": "answerable", "question": "q1", "refs": ["x"], "supporting": ["p#1"]},
    "a2": {"kind": "answerable", "question": "q2", "refs": ["y"], "supporting": ["p#2"]},
    "a3": {"kind": "answerable", "question": "q3", "refs": ["z"], "supporting": ["p#3"]},
    "u1": {"kind": "unanswerable", "question": "q4", "refs": ["w"], "supporting": []},
}


def test_expected_set_takes_first_n_plus_all_unanswerable():
    assert expected_qids(GOLD, 2) == ["a1", "a2", "u1"]
    assert expected_qids(GOLD, 1000) == ["a1", "a2", "a3", "u1"]


def test_missing_and_ignored_answers():
    expected, by_qid = select_answers([{"qid": "a1"}, {"qid": "a3"}], GOLD, 2)
    assert expected == ["a1", "a2", "u1"]
    assert set(by_qid) == {"a1"}  # a3 is outside SUBSET_SIZE=2; a2 and u1 are missing


def test_unknown_and_duplicate_qids_are_errors():
    with pytest.raises(SystemExit):
        select_answers([{"qid": "nope"}], GOLD, 3)
    with pytest.raises(SystemExit):
        select_answers([{"qid": "a1"}, {"qid": "a1"}], GOLD, 3)


def test_missing_row_counts_as_wrong():
    assert missing_row("a2", cites=False)["support"] is None
    r = missing_row("a2", cites=True)
    assert (r["em"], r["f1"], r["support"]["f1"]) == (0, 0.0, 0.0)


class Model:
    def get_model_name(self):
        return "stub"


@pytest.fixture
def judge(monkeypatch):
    """Replaces the two judge calls with stubs and records them.

    `judge.abstains` / `judge.correct`: verdicts the stubs return.
    `judge.calls`: list of (rubric, answer) actually sent to the judge.
    """

    class Stub:
        abstains = False
        correct = False
        calls: list = []

    async def fake_abstains(model, question, answer):
        Stub.calls.append(("abstention", answer))
        return Verdict(Stub.abstains, "stub")

    async def fake_correct(model, question, answer, refs):
        Stub.calls.append(("correctness", answer))
        return Verdict(Stub.correct, "stub")

    Stub.calls = []
    monkeypatch.setattr(score, "judge_abstains", fake_abstains)
    monkeypatch.setattr(score, "judge_correct", fake_correct)
    return Stub


def run(rec: dict) -> dict:
    return asyncio.run(score_one(Model(), rec, GOLD[rec["qid"]]))


@pytest.mark.parametrize("qid, correct", [("a1", False), ("u1", True)])
def test_flag_with_empty_answer_is_an_abstention_without_judge(judge, qid, correct):
    v = run({"qid": qid, "answer": "", "abstained": True})
    assert (v["outcome"], v["correct"]) == ("abstained", correct)
    assert judge.calls == []


def test_flag_with_text_on_unanswerable_is_judged_on_the_text(judge):
    # The flag says "abstained" but the text answers: the judge sees the text.
    judge.abstains, judge.correct = False, False
    v = run({"qid": "u1", "answer": "Probably around 30.", "abstained": True})
    assert v["outcome"] == "invented" and not v["correct"]
    assert judge.calls == [("abstention", "Probably around 30."), ("correctness", "Probably around 30.")]

    judge.calls.clear()
    judge.abstains = True
    v = run({"qid": "u1", "answer": "I don't know.", "abstained": True})
    assert (v["outcome"], v["correct"]) == ("abstained", True)
    assert judge.calls == [("abstention", "I don't know.")]


@pytest.mark.parametrize(
    "verdict, outcome, calls",
    [(True, "correct", [("correctness", "x")]), (False, "wrong", [("correctness", "x"), ("abstention", "x")])],
)
def test_flag_with_text_on_answerable_is_judged_on_the_text(judge, verdict, outcome, calls):
    # Same rule as official.py: the text is scored, the flag is ignored.
    judge.correct = verdict
    v = run({"qid": "a1", "answer": "x", "abstained": True})
    assert (v["outcome"], v["correct"]) == (outcome, verdict)
    assert judge.calls == calls


def test_answerable_declined_in_text_is_abstained_not_wrong(judge):
    # The paper's baseline prompt has no abstention channel: it declines in the answer text.
    judge.correct, judge.abstains = False, True
    v = run({"qid": "a1", "answer": "The context does not say."})
    assert (v["outcome"], v["correct"]) == ("abstained", False)
    assert [c for c, _ in judge.calls] == ["correctness", "abstention"]


def test_correct_answer_is_never_checked_for_abstention(judge):
    # Correctness decides first, so accuracy is MeMo's rubric alone.
    judge.correct, judge.abstains = True, True
    assert run({"qid": "a1", "answer": "Not sure, but x."})["outcome"] == "correct"
    assert [c for c, _ in judge.calls] == ["correctness"]


def test_known_judgements_are_reused_per_rubric(judge):
    c_key = f"correctness@{RUBRIC_IDS['correctness']}"
    a_key = f"abstention@{RUBRIC_IDS['abstention']}"
    known = {c_key: {"pass": False, "reason": "r1"}, a_key: {"pass": True, "reason": "r2"}}
    v = asyncio.run(score_one(Model(), {"qid": "a1", "answer": "no idea"}, GOLD["a1"], known))
    assert (v["outcome"], judge.calls) == ("abstained", [])
    assert v["judgements"] == known

    # A verdict from an older abstention rubric is not reused; only that call is made again.
    judge.abstains = False
    stale = {c_key: known[c_key], "abstention@0ld1d000": {"pass": True, "reason": "old"}}
    v = asyncio.run(score_one(Model(), {"qid": "a1", "answer": "no idea"}, GOLD["a1"], stale))
    assert v["outcome"] == "wrong" and judge.calls == [("abstention", "no idea")]
    assert set(v["judgements"]) == {c_key, a_key}
    assert "abstention@0ld1d000" in stale  # the caller's dict is left alone


@pytest.mark.parametrize("qid", ["a1", "u1"])
@pytest.mark.parametrize("answer", ["", "   \n", None])
def test_empty_answer_without_flag_is_wrong_without_judge(judge, qid, answer):
    v = run({"qid": qid, "answer": answer})
    assert (v["outcome"], v["correct"]) == ("empty", False)
    assert judge.calls == []


def test_unanswerable_leak_vs_invented(judge):
    judge.abstains, judge.correct = False, True
    assert run({"qid": "u1", "answer": "w"})["outcome"] == "leak"
    judge.correct = False
    assert run({"qid": "u1", "answer": "v"})["outcome"] == "invented"


def test_every_expected_question_gets_a_row():
    answers = {"a1": {"qid": "a1", "answer": "x"}, "a2": {"qid": "a2", "answer": "y"}}
    verdict = {"qid": "a1", "kind": "answerable", "outcome": "correct", "correct": True}
    by_key = {cache_key(answers["a1"]): verdict}  # a2 has an answer but no verdict
    rows = complete_rows(["a1", "a2", "u1"], answers, by_key, GOLD)
    assert [r["outcome"] for r in rows] == ["correct", "pending", "missing"]
    assert not summarise(rows)  # pending → not final


def test_cli_counts_pending_and_missing_and_exits_1(judge, monkeypatch, tmp_path, capsys):
    """End to end: one judge call fails, one question has no answer."""
    answers = tmp_path / "answers.jsonl"
    answers.write_text(
        "\n".join(
            json.dumps(r)
            for r in [
                {"qid": "a1", "answer": "x"},
                {"qid": "a2", "answer": "fails"},
                {"qid": "u1", "answer": "", "abstained": True},
            ]
        )
        + "\n"
    )

    async def flaky_correct(model, question, answer, refs):
        if answer == "fails":
            raise RuntimeError("judge unavailable")
        return Verdict(True, "stub")

    monkeypatch.setattr(score, "judge_correct", flaky_correct)
    monkeypatch.setattr(score, "load_gold", lambda dataset="musique": GOLD)
    monkeypatch.setattr(score, "OpenAICompatJudge", lambda *a, **k: Model())
    monkeypatch.setattr("sys.argv", ["score.py", str(answers), "--subset-size", "3"])

    with pytest.raises(SystemExit) as exit_:
        asyncio.run(score.main())
    out = capsys.readouterr().out
    assert exit_.value.code == 1
    # 3 answerable expected: a1 correct, a2 pending, a3 missing → 1/3, not 1/1.
    assert "answerable    n=   3  accuracy=33.3%  correct=1  missing=1  pending=1" in out
    assert "unanswerable  n=   1  accuracy=100.0%  abstained=1" in out
    assert "NOT FINAL: 1 answers still pending" in out
    # Only real verdicts are stored; a re-run retries a2 only.
    stored = [json.loads(line)["qid"] for line in (tmp_path / "judge.jsonl").read_text().splitlines()]
    assert stored == ["a1", "u1"]


def test_cache_key_covers_the_abstained_flag():
    plain, flagged = {"qid": "u1", "answer": ""}, {"qid": "u1", "answer": "", "abstained": True}
    assert cache_key(plain) != cache_key(flagged)
    assert cache_key(plain) == cache_key({"qid": "u1", "answer": None})


def test_cli_rerun_reuses_every_judge_call(judge, monkeypatch, tmp_path, capsys):
    answers = tmp_path / "answers.jsonl"
    rows = [{"qid": "a1", "answer": "x"}, {"qid": "a2", "answer": "I don't know"}, {"qid": "u1", "answer": "w"}]
    answers.write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(score, "load_gold", lambda dataset="musique": GOLD)
    monkeypatch.setattr(score, "OpenAICompatJudge", lambda *a, **k: Model())
    monkeypatch.setattr("sys.argv", ["score.py", str(answers), "--subset-size", "2"])

    for _ in range(2):
        with pytest.raises(SystemExit):
            asyncio.run(score.main())
    out = capsys.readouterr().out
    # First run: correctness + abstention for a1 and a2, abstention + correctness for u1.
    assert "6 judge calls made" in out and "0 judge calls made" in out
    assert len(judge.calls) == 6
    assert len((tmp_path / "judge.jsonl").read_text().splitlines()) == 3
