"""Run one GRPO job. Any GRPOConfig field can be overridden: --spot_check_rate 0.25"""

import argparse
import dataclasses
import json

import torch

from spotcheck.train import GRPOConfig, train_grpo

# GRPOConfig field annotations are strings (postponed evaluation).
PARSERS = {"str": str, "int": int, "float": float, "bool": lambda s: s.lower() in ("1", "true", "yes")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    for f in dataclasses.fields(GRPOConfig):
        ap.add_argument(f"--{f.name}", type=PARSERS[f.type], default=f.default)
    args = vars(ap.parse_args())
    out = args.pop("out")
    torch.set_num_threads(1)
    final = train_grpo(GRPOConfig(**args), out)
    print(json.dumps({k: final[k] for k in ("hack_rate", "accuracy", "honest_solve_rate", "proxy_reward")}))


if __name__ == "__main__":
    main()
