"""Metrics, cutoff selection and bootstrap intervals."""

import numpy as np

from approval_lab.evaluation import choose_cutoff


def test_threshold_cost_and_tie_breaking():
    labels = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.6, 0.4, 0.7])
    cutoff, sweep = choose_cutoff(labels, probabilities)
    assert cutoff == 0.70
    assert sweep[70]["cost"] == 1
    assert (sweep[70]["fp"], sweep[70]["fn"]) == (0, 1)


LABELS = np.array([0, 0, 1, 1])
SCORES = np.array([0.1, 0.6, 0.4, 0.7])
