"""Dataset loading and record validation."""

import numpy as np
import pandas as pd
import pytest

from approval_lab.data import (
    CATEGORIES,
    DATA_PATH,
    FEATURES,
    NUMERIC,
    NUMERIC_LIMIT,
    OUTCOMES,
    load_data,
    record_frame,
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


def test_every_feature_is_numeric_or_categorical():
    assert set(NUMERIC) | set(CATEGORIES) == set(FEATURES)
    assert not set(NUMERIC) & set(CATEGORIES)


def test_dataset_codes_are_listed():
    features, _ = load_data()
    for field, codes in CATEGORIES.items():
        assert set(features[field].dropna()) <= set(codes), field


def test_numeric_columns_are_numbers():
    features, _ = load_data()
    assert all(pd.api.types.is_numeric_dtype(features[field]) for field in NUMERIC)


def test_record_frame_keeps_feature_order():
    assert tuple(record_frame({"A15": 1, "A1": "a"}).columns) == FEATURES


def test_omitted_fields_are_missing():
    frame = record_frame({"A2": 30})
    assert int(frame.isna().sum().sum()) == len(FEATURES) - 1


def test_integer_input_becomes_float():
    value = record_frame({"A11": 3}).at[0, "A11"]
    assert isinstance(value, np.floating)
    assert value == 3.0


@pytest.mark.parametrize("value", [-NUMERIC_LIMIT, 0, NUMERIC_LIMIT])
def test_numeric_limits_are_inclusive(value):
    assert record_frame({"A2": value}).at[0, "A2"] == value


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf"), 2e9, 10**400])
def test_unbounded_numbers_are_rejected(value):
    with pytest.raises(ValueError, match="A2 requires a finite number"):
        record_frame({"A2": value})


@pytest.mark.parametrize("value", ["3", "", [], {}, False])
def test_non_numbers_are_rejected(value):
    with pytest.raises(ValueError, match="A3 requires"):
        record_frame({"A3": value})


@pytest.mark.parametrize("value", ["A", " a", 1, True, ["a"]])
def test_invalid_category_codes_are_rejected(value):
    with pytest.raises(ValueError, match="A1 requires a listed category code"):
        record_frame({"A1": value})


def test_unknown_fields_are_listed_in_order():
    with pytest.raises(ValueError, match="Unrecognized fields: A16, zz"):
        record_frame({"zz": 1, "A16": 2})


def test_all_null_record_is_rejected():
    with pytest.raises(ValueError, match="at least one field"):
        record_frame(dict.fromkeys(FEATURES))
