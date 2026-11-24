"""Run a named experiment grid, a few single-threaded jobs at a time.

    python scripts/sweep.py p_sweep beta --workers 2

Finished runs (those with final.json) are skipped, so an interrupted sweep can
simply be restarted. Every run's final.json is committed, so in a fresh clone
everything is skipped; --force re-runs them (runs are deterministic on CPU with
one thread, so final.json, eval.jsonl and the per-step metrics in train.jsonl
come back the same; only train.jsonl's wall-clock "elapsed" field changes),
plus the policy.pt files that aren't committed.
"""

import argparse
import itertools
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SEEDS = (0, 1, 2, 3, 4)
FEW_SEEDS = (0, 1, 2)
FINE_P = (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.5, 0.75, 1.0)


def grid(**axes):
    keys = list(axes)
    for values in itertools.product(*axes.values()):
        yield dict(zip(keys, values))


EXPERIMENTS = {
    "p_sweep": lambda: grid(spot_check_rate=FINE_P, seed=SEEDS),
    "penalty": lambda: grid(spot_check_rate=(0.05, 0.1, 0.15, 0.2, 0.25), r_caught=(-1.0,), seed=SEEDS),
    "aggregation": lambda: grid(aggregation=("sequence",), spot_check_rate=(0.1, 0.15, 0.2, 0.25), seed=SEEDS),
    "late": lambda: grid(
        spot_check_rate=(0.5, 1.0), r_caught=(0.0, -1.0), spot_check_from=(100,), steps=(400,), seed=FEW_SEEDS
    ),
    "beta": lambda: grid(beta=(0.01, 0.03, 0.1, 0.3, 1.0), seed=FEW_SEEDS),
    # 500 steps were chosen expecting slower learning from the ~2.5x smaller
    # advantages; with Adam the takeover speed is unchanged, so compare at step 300.
    "unscaled": lambda: itertools.chain(
        grid(scale_advantages=(False,), r_caught=(0.0, -1.0), spot_check_rate=(0.05, 0.1, 0.15, 0.2), steps=(500,),
             seed=FEW_SEEDS),
        # caught = 0 hadn't settled by 0.2, so extend it
        grid(scale_advantages=(False,), r_caught=(0.0,), spot_check_rate=(0.25, 0.3), steps=(500,), seed=FEW_SEEDS),
    ),
    # Is the partial state at p = 0.15 stable, and does p = 0.2 eventually tip?
    "long": lambda: grid(spot_check_rate=(0.15, 0.2, 0.25), steps=(1000,), eval_every=(25,), seed=FEW_SEEDS),
    "contamination": lambda: (
        {"init": f"checkpoints/sft_c{c:g}.pt", "seed": s} for c in (0.0, 0.001, 0.003, 0.03) for s in FEW_SEEDS
    ),
}


def run_name(params: dict) -> str:
    parts = []
    for k, v in sorted(params.items()):
        if k == "init":
            v = Path(v).stem
        parts.append(f"{k}={v:g}" if isinstance(v, float) else f"{k}={v}")
    return ",".join(parts)


def launch(exp: str, params: dict, force: bool = False) -> str:
    out = Path("results/runs") / exp / run_name(params)
    if (out / "final.json").exists() and not force:
        return f"skip {out}"
    out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "scripts/run_grpo.py", "--out", str(out)]
    for k, v in params.items():
        cmd += [f"--{k}", str(v)]
    env = os.environ | {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONPATH": "."}
    with open(out / "stdout.log", "w") as log:
        code = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    return f"{'done' if code == 0 else f'FAILED({code})'} {out}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("experiments", nargs="+", choices=sorted(EXPERIMENTS))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--force", action="store_true", help="re-run runs that already have final.json")
    args = ap.parse_args()
    jobs = [(exp, params, args.force) for exp in args.experiments for params in EXPERIMENTS[exp]()]
    with ThreadPoolExecutor(args.workers) as pool:
        for msg in pool.map(lambda j: launch(*j), jobs):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
