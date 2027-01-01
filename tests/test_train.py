"""The training protocol and its outputs."""

from approval_lab.data import FEATURES


def test_split_sizes(experiment):
    data = experiment["report"]["data"]
    assert (data["development_rows"], data["test_rows"]) == (517, 173)


def test_missing_counts_cover_every_field(experiment):
    counts = experiment["report"]["data"]["missing_by_field"]
    assert tuple(counts) == FEATURES
    assert sum(counts.values()) == 67
