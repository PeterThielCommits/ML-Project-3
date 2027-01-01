"""Preprocessing, the grid and score explanations."""

from approval_lab.model import logistic_pipeline


def test_pipeline_is_unfitted():
    assert not hasattr(logistic_pipeline().named_steps["logistic"], "coef_")
