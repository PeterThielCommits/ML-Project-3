"""Dataset loading and record validation."""

import pytest

from approval_lab.data import (
    DATA_PATH,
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


def test_modified_snapshot_is_rejected(tmp_path):
    copy = tmp_path / "crx.data"
    copy.write_bytes(DATA_PATH.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="differs from the recorded"):
        load_data(copy)


def test_identical_copy_loads(tmp_path):
    copy = tmp_path / "crx.data"
    copy.write_bytes(DATA_PATH.read_bytes())
    features, _ = load_data(copy)
    assert len(features) == 690
