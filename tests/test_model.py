"""Preprocessing, the grid and score explanations."""

from approval_lab.data import FEATURES, record_frame
from approval_lab.model import GRID, explain, logistic_pipeline


def test_pipeline_is_unfitted():
    assert not hasattr(logistic_pipeline().named_steps["logistic"], "coef_")


def test_each_call_builds_a_new_pipeline():
    assert logistic_pipeline() is not logistic_pipeline()


def test_grid_compares_fourteen_candidates():
    assert len(GRID["logistic__C"]) * len(GRID["logistic__class_weight"]) == 14


def test_explanation_covers_every_feature(experiment):
    _, contributions = explain(experiment["model"], record_frame({"A2": 30}))
    assert set(contributions) == set(FEATURES)
