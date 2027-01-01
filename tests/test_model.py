"""Preprocessing, the grid and score explanations."""

from approval_lab.model import logistic_pipeline


def test_pipeline_is_unfitted():
    assert not hasattr(logistic_pipeline().named_steps["logistic"], "coef_")


def test_each_call_builds_a_new_pipeline():
    assert logistic_pipeline() is not logistic_pipeline()
