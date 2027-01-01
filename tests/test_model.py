"""Preprocessing, the grid and score explanations."""

from math import exp

import pytest

from approval_lab.data import FEATURES, record_frame
from approval_lab.model import GRID, explain, logistic_pipeline
from approval_lab.presets import PRESETS


def test_pipeline_is_unfitted():
    assert not hasattr(logistic_pipeline().named_steps["logistic"], "coef_")


def test_each_call_builds_a_new_pipeline():
    assert logistic_pipeline() is not logistic_pipeline()


def test_grid_compares_fourteen_candidates():
    assert len(GRID["logistic__C"]) * len(GRID["logistic__class_weight"]) == 14


def test_explanation_covers_every_feature(experiment):
    _, contributions = explain(experiment["model"], record_frame({"A2": 30}))
    assert set(contributions) == set(FEATURES)


@pytest.mark.parametrize("name", list(PRESETS))
def test_contributions_rebuild_probability(experiment, name):
    frame = record_frame(PRESETS[name])
    intercept, contributions = explain(experiment["model"], frame)
    expected = 1 / (1 + exp(-(intercept + sum(contributions.values()))))
    assert experiment["model"].predict_proba(frame)[0, 1] == pytest.approx(expected)


def test_missing_numeric_matches_median(experiment):
    pipeline = experiment["model"]
    numeric = pipeline.named_steps["preprocess"].named_transformers_["numeric"]
    median = float(numeric.named_steps["fill"].statistics_[0])
    _, filled = explain(pipeline, record_frame({"A1": "a"}))
    _, explicit = explain(pipeline, record_frame({"A1": "a", "A2": median}))
    assert filled["A2"] == pytest.approx(explicit["A2"])


def test_scaler_sees_only_development_rows(experiment):
    numeric = experiment["model"].named_steps["preprocess"].named_transformers_["numeric"]
    assert max(numeric.named_steps["scale"].n_samples_seen_.flat) == 517
