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


def test_published_stress_test_reproduces(experiment):
    published = json.loads((ROOT / "reports" / "metrics.json").read_text())
    rows = {row["field"]: row for row in experiment["report"]["holdout"]["masked_fields"]}
    for expected in published["holdout"]["masked_fields"]:
        actual = rows[expected["field"]]
        assert actual["decision_changes"] == expected["decision_changes"]
        assert actual["ap_delta"] == pytest.approx(expected["ap_delta"])


@pytest.mark.parametrize(("document", "digits"), [("README.md", 3), ("reports/findings.md", 4)])
def test_documented_scores_match_metrics(document, digits):
    holdout = json.loads((ROOT / "reports" / "metrics.json").read_text())["holdout"]
    text = (ROOT / document).read_text(encoding="utf-8")
    for key in ("prior", "fixed_logistic", "tuned_logistic"):
        assert f"{holdout[key]['average_precision']:.{digits}f}" in text
