.PHONY: setup train serve check

setup:
	uv sync --locked

train:
	uv run --locked python -m approval_lab.train

serve:
	uv run --locked waitress-serve --listen=127.0.0.1:3000 --call approval_lab.web:create_app

check:
	uv run --locked ruff check .
	uv run --locked ruff format --check .
	uv run --locked pytest
