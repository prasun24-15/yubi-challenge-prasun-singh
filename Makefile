PY ?= python3

.PHONY: run test test-slow serve bench train determinism docker-build docker-run docker-test clean

run:            ## one-command end-to-end demo on sample data
	$(PY) run.py

test:           ## full automated test suite (needs requirements-dev.txt)
	$(PY) -m pytest

test-slow:      ## also verify the committed model is reproducible from source
	VOXWARDEN_SLOW=1 $(PY) -m pytest

serve:          ## demo, then dashboard on http://127.0.0.1:8080
	$(PY) run.py --serve

bench:          ## 100k-call benchmark (several minutes)
	PYTHONPATH=src $(PY) -m voxwarden bench --calls 100000 --shards 1,4,8,16 --out bench_out

train:
	PYTHONPATH=src $(PY) -m voxwarden train

determinism:
	$(PY) scripts/determinism_check.py 20000 1 4 7

docker-build:
	docker build -t voxwarden .

docker-run: docker-build
	docker run --rm voxwarden

docker-test: docker-build
	docker run --rm voxwarden python -m pytest

clean:
	rm -rf out bench_out .pytest_cache .hypothesis
