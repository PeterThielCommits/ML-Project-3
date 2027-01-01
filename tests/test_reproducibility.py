"""Contract checks for the benchmark and the simulator's scoring path."""

import json

import pytest

from approval_lab.data import ROOT


def test_training_reproduces_committed_headline_metrics(experiment):
    actual = experiment["report"]
    published = json.loads((ROOT / "reports" / "metrics.json").read_text())
    assert actual["data"] == published["data"]
    actual_selection = actual["selection"]
    expected_selection = published["selection"]
    assert actual_selection["best_parameters"] == expected_selection["best_parameters"]
    assert actual_selection["mean_cv_ap"] == pytest.approx(expected_selection["mean_cv_ap"])
    assert actual["holdout"]["tuned_logistic"] == pytest.approx(
        published["holdout"]["tuned_logistic"]
    )
    assert actual["holdout"]["at_selected"] == published["holdout"]["at_selected"]


def test_published_intervals_reproduce(experiment):
    published = json.loads((ROOT / "reports" / "metrics.json").read_text())
    actual = experiment["report"]["holdout"]["intervals_95"]
    for key, value in published["holdout"]["intervals_95"].items():
        assert actual[key] == pytest.approx(value)
