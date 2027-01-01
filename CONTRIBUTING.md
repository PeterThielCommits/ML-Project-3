# Contributing

1. Run `make setup`.
2. Make one focused change and add a test for any new behaviour.
3. Run `make check` before opening a pull request.

The dataset in `data/` is frozen. If a change moves the published numbers,
regenerate `reports/` with `make train` and explain why in the pull request.
