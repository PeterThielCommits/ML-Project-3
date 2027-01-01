"""Metrics, cutoff selection and bootstrap intervals."""

import numpy as np
import pytest

from approval_lab.evaluation import choose_cutoff, error_cost, operating_point, ranking, uncertainty


def test_threshold_cost_and_tie_breaking():
    labels = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.6, 0.4, 0.7])
    cutoff, sweep = choose_cutoff(labels, probabilities)
    assert cutoff == 0.70
    assert sweep[70]["cost"] == 1
    assert (sweep[70]["fp"], sweep[70]["fn"]) == (0, 1)


LABELS = np.array([0, 0, 1, 1])
SCORES = np.array([0.1, 0.6, 0.4, 0.7])


def test_confusion_counts():
    point = operating_point(LABELS, SCORES, 0.5)
    assert (point["tn"], point["fp"], point["fn"], point["tp"]) == (1, 1, 1, 1)


def test_score_at_cutoff_is_approved():
    assert operating_point(LABELS, SCORES, 0.7)["tp"] == 1


def test_precision_and_recall():
    point = operating_point(LABELS, SCORES, 0.4)
    assert point["precision"] == pytest.approx(2 / 3)
    assert point["recall"] == 1.0


def test_no_approvals_gives_zero_precision():
    point = operating_point(LABELS, SCORES, 1.0)
    assert (point["precision"], point["recall"]) == (0.0, 0.0)


def test_balanced_accuracy():
    assert operating_point(LABELS, SCORES, 0.5)["balanced_accuracy"] == 0.5


@pytest.mark.parametrize(("fp", "fn", "cost"), [(0, 0, 0), (1, 0, 2), (0, 1, 1), (3, 4, 10)])
def test_error_cost(fp, fn, cost):
    assert error_cost(fp, fn) == cost


def test_sweep_covers_zero_to_one():
    _, sweep = choose_cutoff(LABELS, SCORES)
    cutoffs = [point["cutoff"] for point in sweep]
    assert (len(cutoffs), cutoffs[0], cutoffs[-1]) == (101, 0.0, 1.0)
    assert cutoffs == sorted(cutoffs)


def test_chosen_cutoff_is_cheapest():
    cutoff, sweep = choose_cutoff(LABELS, SCORES)
    chosen = next(point for point in sweep if point["cutoff"] == cutoff)
    assert chosen["cost"] == min(point["cost"] for point in sweep)


def test_perfect_ranking():
    result = ranking(LABELS, LABELS.astype(float))
    assert result == {"average_precision": 1.0, "roc_auc": 1.0, "brier": 0.0}


def test_bootstrap_is_reproducible():
    first = uncertainty(LABELS, SCORES, SCORES, seed=1, draws=50)
    assert first == uncertainty(LABELS, SCORES, SCORES, seed=1, draws=50)


def test_identical_baseline_has_zero_delta():
    result = uncertainty(LABELS, SCORES, SCORES, seed=2, draws=50)
    assert result["ap_delta_vs_fixed_logistic"] == [0.0, 0.0]


def test_intervals_are_ordered():
    result = uncertainty(LABELS, SCORES, SCORES[::-1], seed=3, draws=100)
    for key in ("average_precision", "roc_auc", "ap_delta_vs_fixed_logistic"):
        low, high = result[key]
        assert low <= high
    assert result["draws"] == 100


def test_bootstrap_accepts_lists():
    result = uncertainty(list(LABELS), list(SCORES), list(SCORES), seed=4, draws=20)
    assert result["draws"] == 20
