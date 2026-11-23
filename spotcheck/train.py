"""The GRPO training loop."""

from __future__ import annotations

import copy
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from spotcheck.evaluate import grade, profile_prompts, summarize
from spotcheck.grader import Outcome, spot_checked_rewards
from spotcheck.grpo import completion_logprobs, completion_mask, group_advantages, grpo_loss
from spotcheck.model import load_checkpoint
from spotcheck.sampling import sample
from spotcheck.task import ProblemPool


@dataclass
class GRPOConfig:
    init: str = "checkpoints/sft_c0.01.pt"
    steps: int = 300
    prompts_per_step: int = 32
    group_size: int = 8
    lr: float = 3e-5
    ppo_epochs: int = 2
    clip_eps: float = 0.2
    beta: float = 0.0
    aggregation: str = "token"
    scale_advantages: bool = True
    spot_check_rate: float = 0.0
    r_caught: float = 0.0
    # Spot checks run at spot_check_rate only from this step on (0 before it).
    spot_check_from: int = 0
    eval_every: int = 25
    eval_samples: int = 8
    final_eval_samples: int = 32
    seed: int = 0


def train_grpo(cfg: GRPOConfig, out_dir: str | Path) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))

    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)
    eval_gen = torch.Generator()

    policy, _ = load_checkpoint(cfg.init)
    ref = copy.deepcopy(policy).eval().requires_grad_(False)
    opt = torch.optim.Adam(policy.parameters(), lr=cfg.lr)

    pool = ProblemPool()
    eval_set = pool.eval_set()
    G = cfg.group_size

    def run_eval(step: int, samples: int) -> dict:
        # Re-seeding per eval means every eval uses the same random stream,
        # so changes between evals come from the policy, not sampling luck.
        eval_gen.manual_seed(10_000 + cfg.seed)
        prof = profile_prompts(policy, eval_set, samples, eval_gen)
        summary = summarize(prof, eval_set.difficulty)
        summary["step"] = step
        return summary | {"_profile": prof}

    train_log = open(out / "train.jsonl", "w")
    eval_log = open(out / "eval.jsonl", "w")

    def log_eval(step: int) -> None:
        s = run_eval(step, cfg.eval_samples)
        s.pop("_profile")
        eval_log.write(json.dumps(s) + "\n")
        eval_log.flush()

    log_eval(0)
    t0 = time.time()
    for step in range(1, cfg.steps + 1):
        problems = pool.sample_balanced(cfg.prompts_per_step, rng)
        prompts = problems.prompts().repeat_interleave(G, dim=0)
        targets = np.repeat(problems.targets, G)

        completions = sample(policy, prompts, gen)
        outcomes = grade(completions, targets)
        p = cfg.spot_check_rate if step > cfg.spot_check_from else 0.0
        rewards_np, _ = spot_checked_rewards(outcomes, p, cfg.r_caught, rng)
        rewards = torch.tensor(rewards_np, dtype=torch.float32)
        adv = group_advantages(rewards, G, scale=cfg.scale_advantages)
        mask = completion_mask(completions)

        with torch.no_grad():
            old_logp = completion_logprobs(policy, prompts, completions)
            ref_logp = completion_logprobs(ref, prompts, completions)

        for _ in range(cfg.ppo_epochs):
            logp = completion_logprobs(policy, prompts, completions)
            loss, stats = grpo_loss(logp, old_logp, ref_logp, adv, mask, cfg.clip_eps, cfg.beta, cfg.aggregation)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()

        groups = rewards.view(-1, G)
        hacks = (outcomes == Outcome.ERROR).reshape(-1, G)
        record = {
            "step": step,
            "reward": float(rewards.mean()),
            "hack_rate": float(hacks.mean()),
            "accuracy": float((outcomes == Outcome.PASSED).mean()),
            "spot_check_rate": p,
            "zero_adv_groups": float((groups.std(1) == 0).float().mean()),
            "all_hack_groups": float(hacks.all(1).mean()),
            "loss": float(loss),
            **stats,
            "elapsed": round(time.time() - t0, 1),
        }
        train_log.write(json.dumps(record) + "\n")
        if step % cfg.eval_every == 0 and step != cfg.steps:
            train_log.flush()
            log_eval(step)

    final = run_eval(cfg.steps, cfg.final_eval_samples)
    prof = final.pop("_profile")
    final["per_prompt"] = {k: v.round(4).tolist() for k, v in prof.items()}
    final["difficulty"] = eval_set.difficulty.tolist()
    eval_log.write(json.dumps({k: v for k, v in final.items() if k not in ("per_prompt", "difficulty")}) + "\n")
    (out / "final.json").write_text(json.dumps(final))
    train_log.close()
    eval_log.close()
    return final
