# Everything runs on CPU, one thread per job. `make all` takes about two hours
# on a 4-core machine; individual targets can be run on their own.
PY := OMP_NUM_THREADS=1 PYTHONPATH=. python3
WORKERS ?= 2

.PHONY: test sft experiments figures all

test:
	PYTHONPATH=. python3 -m pytest -q

checkpoints/sft_c%.pt:
	$(PY) scripts/train_sft.py --contamination $*

sft: checkpoints/sft_c0.01.pt checkpoints/sft_c0.pt checkpoints/sft_c0.001.pt checkpoints/sft_c0.003.pt checkpoints/sft_c0.03.pt

experiments: sft
	$(PY) scripts/sweep.py p_sweep penalty aggregation late beta contamination unscaled long --workers $(WORKERS)

figures:
	$(PY) scripts/probe_first_token.py
	$(PY) scripts/analyze.py

all: test experiments figures
