.PHONY: setup train

setup:
	uv sync --locked

train:
	uv run --locked python -m approval_lab.train
