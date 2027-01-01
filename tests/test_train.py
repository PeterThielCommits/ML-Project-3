"""The training protocol and its outputs."""


def test_split_sizes(experiment):
    data = experiment["report"]["data"]
    assert (data["development_rows"], data["test_rows"]) == (517, 173)
