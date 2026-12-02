"""Offline tests for the expected question set and the abstained flag: uv run pytest"""

import asyncio

import pytest

from gold import expected_qids, select_answers
from official import missing_row
from score import cache_key, score_one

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


class NoJudge:
    """Fails the test if the judge is called."""

    def get_model_name(self):
        return "none"

    async def a_generate(self, *args, **kwargs):
        raise AssertionError("judge must not be called")


@pytest.mark.parametrize("qid, correct", [("a1", False), ("u1", True)])
def test_abstained_flag_skips_the_judge(qid, correct):
    v = asyncio.run(score_one(NoJudge(), {"qid": qid, "answer": "", "abstained": True}, GOLD[qid]))
    assert (v["outcome"], v["correct"]) == ("abstained", correct)


def test_cache_key_covers_the_abstained_flag():
    plain, flagged = {"qid": "u1", "answer": ""}, {"qid": "u1", "answer": "", "abstained": True}
    assert cache_key(plain) != cache_key(flagged)
    assert cache_key(plain) == cache_key({"qid": "u1", "answer": None})
