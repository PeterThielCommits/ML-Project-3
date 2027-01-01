"""Dataset loading and record validation."""

from approval_lab.data import (
    FEATURES,
    OUTCOMES,
    load_data,
)


def test_frozen_dataset_schema():
    features, labels = load_data()
    assert tuple(features.columns) == FEATURES
    assert (len(features), int(labels.sum()), int(features.isna().any(axis=1).sum())) == (
        690,
        307,
        37,
    )


def test_labels_are_binary():
    _, labels = load_data()
    assert set(labels.unique()) == set(OUTCOMES.values())
