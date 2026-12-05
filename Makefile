# make nb N=06   execute notebook src/06_*.py from the cache (no keys, no paid calls) and write notebooks/06_*.ipynb
# make test      run the tests (paid-API and GPU tests are skipped)
N ?= 06
nb:
	uv run python -m scripts.execute_notebook $(wildcard src/$(N)_*.py)
test:
	uv run pytest
.PHONY: nb test
