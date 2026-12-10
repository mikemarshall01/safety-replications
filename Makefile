# make nb N=06   execute notebook src/06_*.py from the cache (no keys, no paid calls) and write notebooks/06_*.ipynb
# make check N=07 FORBIDDEN=~/private/07_forbidden.json
#                check the executed notebook in notebooks/; FORBIDDEN is needed for 07 and 10
# make test      run the tests (paid-API and GPU tests are skipped)
N ?= 06
nb:
	uv run python -m scripts.execute_notebook $(wildcard src/$(N)_*.py)
check:
	uv run python -m common.check_executed $(firstword $(wildcard notebooks/$(N)_*.ipynb)) $(if $(FORBIDDEN),--forbidden $(FORBIDDEN))
test:
	uv run pytest
.PHONY: nb check test
