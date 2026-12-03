"""Offline tests for the comparison statistics and question sets: uv run pytest"""

import math
import random

from compare import TUNING_SIZE, bootstrap_mean, mcnemar_exact, question_sets


def test_mcnemar_exact_matches_binomial():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(7, 7) == 1.0
    assert math.isclose(mcnemar_exact(0, 5), 2 / 32)  # 2 × P(X ≤ 0), X ~ Bin(5, ½)
    assert math.isclose(mcnemar_exact(9, 1), 2 * 11 / 1024)  # 2 × (1 + 10) / 2¹⁰
    assert mcnemar_exact(1, 9) == mcnemar_exact(9, 1)


def test_bootstrap_of_a_constant_is_that_constant():
    assert bootstrap_mean([1] * 50) == (1.0, 1.0)
    assert bootstrap_mean([-1] * 10) == (-1.0, -1.0)


def test_bootstrap_matches_normal_approximation():
    # 1,000 questions at 50 % accuracy: 95 % interval ≈ 0.5 ± 1.96 × √(0.25 / 1000) ≈ ±3.1 points.
    lo, hi = bootstrap_mean([1] * 500 + [0] * 500)
    assert math.isclose(lo, 0.469, abs_tol=0.005) and math.isclose(hi, 0.531, abs_tol=0.005)


def test_bootstrap_multinomial_equals_naive_resampling():
    # Paired differences take -1 / 0 / 1: the multinomial shortcut must agree with drawing
    # questions with replacement.
    values = [1] * 120 + [-1] * 80 + [0] * 300
    rng = random.Random(1)
    naive = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(4000))
    lo, hi = bootstrap_mean(values)
    assert math.isclose(lo, naive[100], abs_tol=0.006) and math.isclose(hi, naive[3899], abs_tol=0.006)


def test_bootstrap_is_reproducible():
    v = [1, 0, 0, 1, 1] * 40
    assert bootstrap_mean(v) == bootstrap_mean(v)


def test_question_sets_split_tuning_and_held_out():
    gold = {f"a{i}": {"kind": "answerable"} for i in range(1000)} | {"u": {"kind": "unanswerable"}}
    sets = dict(question_sets(gold, 1000))
    tuning = sets[f"tuning 1–{TUNING_SIZE}"]
    held_out = sets[f"held-out {TUNING_SIZE + 1}–1000"]
    assert tuning == [f"a{i}" for i in range(TUNING_SIZE)]
    assert held_out == [f"a{i}" for i in range(TUNING_SIZE, 1000)]
    assert sets["all 1000"] == tuning + held_out
    # A quick run on the tuning set only: no held-out part to report.
    assert [label for label, _ in question_sets(gold, TUNING_SIZE)] == [f"all {TUNING_SIZE}"]
