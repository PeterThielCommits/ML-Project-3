"""The fictional example profiles."""

import pytest

from approval_lab.data import record_frame
from approval_lab.presets import PRESETS


@pytest.mark.parametrize("name", list(PRESETS))
def test_preset_is_a_valid_record(name):
    assert len(record_frame(PRESETS[name])) == 1
