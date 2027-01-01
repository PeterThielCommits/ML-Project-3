"""The fictional example profiles."""

import pytest

from approval_lab.data import FEATURES, load_data, record_frame
from approval_lab.presets import PRESETS


@pytest.mark.parametrize("name", list(PRESETS))
def test_preset_is_a_valid_record(name):
    assert len(record_frame(PRESETS[name])) == 1


@pytest.mark.parametrize("name", list(PRESETS))
def test_preset_lists_every_field(name):
    assert tuple(PRESETS[name]) == FEATURES


def test_missing_fields_preset_has_gaps():
    assert None in PRESETS["Missing fields"].values()


def test_presets_are_not_dataset_rows():
    features, _ = load_data()
    for record in PRESETS.values():
        row = record_frame(record).iloc[0]
        same = (features == row) | (features.isna() & row.isna())
        assert not same.all(axis=1).any()
