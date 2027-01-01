.PHONY: setup train serve

setup:
	uv sync --locked

train:
	uv run --locked python -m approval_lab.train

serve:
	uv run --locked waitress-serve --listen=127.0.0.1:3000 --call approval_lab.web:create_app
