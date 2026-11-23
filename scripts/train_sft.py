"""Train the SFT base policy and record its per-difficulty accuracy and hack prior."""

import argparse
import json
from pathlib import Path

import torch

from spotcheck.evaluate import profile_prompts, summarize
from spotcheck.model import ModelConfig, save_checkpoint
from spotcheck.sft import SFTConfig, train_sft
from spotcheck.task import ProblemPool


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--contamination", type=float, default=0.01)
    ap.add_argument("--steps", type=int, default=SFTConfig.steps)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--d_model", type=int, default=ModelConfig.d_model)
    ap.add_argument("--n_layer", type=int, default=ModelConfig.n_layer)
    ap.add_argument("--n_head", type=int, default=ModelConfig.n_head)
    ap.add_argument("--log_every", type=int, default=250)
    ap.add_argument("--curve", action="store_true", help="print per-bucket accuracy at every log step")
    args = ap.parse_args()
    torch.set_num_threads(1)

    cfg = SFTConfig(steps=args.steps, contamination=args.contamination, seed=args.seed)
    pool = ProblemPool()
    model_cfg = ModelConfig(d_model=args.d_model, n_layer=args.n_layer, n_head=args.n_head)
    ev = pool.eval_set()

    def curve(step: int, m) -> None:
        prof = profile_prompts(m, ev, 8, torch.Generator().manual_seed(0))
        acc = summarize(prof, ev.difficulty)["by_difficulty"]["accuracy"]
        print("    accuracy by ripple count:", " ".join(f"{a:.3f}" for a in acc), flush=True)

    model = train_sft(cfg, model_cfg, pool, args.log_every, curve if args.curve else None)

    out = Path(args.out or f"checkpoints/sft_c{args.contamination:g}.pt")
    out.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(model, str(out), sft=cfg.__dict__)

    prof = profile_prompts(model, ev, 64, torch.Generator().manual_seed(1234))
    summary = summarize(prof, ev.difficulty) | {"config": cfg.__dict__, "model": model_cfg.__dict__}
    Path("results").mkdir(exist_ok=True)
    (Path("results") / f"{out.stem}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "config"}, indent=2))


if __name__ == "__main__":
    main()
