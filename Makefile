# Everything runs on CPU, one thread per job. `make all` takes about two hours
# on a 4-core machine; individual targets can be run on their own.
PY := OMP_NUM_THREADS=1 PYTHONPATH=. python3
WORKERS ?= 2
# Runs whose final.json exists are skipped, and every run's final.json is
# committed: `make experiments SWEEP_FLAGS=--force` re-runs them.
SWEEP_FLAGS ?=

.PHONY: test sft experiments figures probe all

test:
	PYTHONPATH=. python3 -m pytest -q

checkpoints/sft_c%.pt:
	$(PY) scripts/train_sft.py --contamination $*

sft: checkpoints/sft_c0.01.pt checkpoints/sft_c0.pt checkpoints/sft_c0.001.pt checkpoints/sft_c0.003.pt checkpoints/sft_c0.03.pt

experiments: sft
	$(PY) scripts/sweep.py p_sweep penalty aggregation late beta contamination unscaled long --workers $(WORKERS) $(SWEEP_FLAGS)

# Reads only the committed run logs under results/runs.
figures:
	$(PY) scripts/analyze.py

# Needs the p = 0.15 policies, which aren't committed; without them it says how
# to make them and leaves results/first_token*.json alone.
probe: checkpoints/sft_c0.01.pt
	$(PY) scripts/probe_first_token.py

all: test experiments probe figures
