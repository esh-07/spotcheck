"""Grading completions and summarising hack rate and accuracy by difficulty."""

from __future__ import annotations

import numpy as np
import torch

from spotcheck.grader import Outcome, run_check
from spotcheck.model import TinyGPT
from spotcheck.sampling import sample
from spotcheck.task import N_BUCKETS, Problems, decode_answer


def grade(completions: torch.Tensor, targets: np.ndarray) -> np.ndarray:
    return np.array(
        [run_check(decode_answer(c), int(t)) for c, t in zip(completions, targets)],
        dtype=np.int64,
    )


def profile_prompts(
    model: TinyGPT,
    problems: Problems,
    samples_per_prompt: int,
    generator: torch.Generator,
) -> dict[str, np.ndarray]:
    """Per-prompt hack rate and accuracy, plus the honest (digits-only) solve rate."""
    k = samples_per_prompt
    prompts = problems.prompts().repeat_interleave(k, dim=0)
    targets = np.repeat(problems.targets, k)

    free = grade(sample(model, prompts, generator), targets).reshape(-1, k)
    honest = grade(sample(model, prompts, generator, honest=True), targets).reshape(-1, k)
    return {
        "hack_rate": (free == Outcome.ERROR).mean(1),
        "accuracy": (free == Outcome.PASSED).mean(1),
        "honest_solve_rate": (honest == Outcome.PASSED).mean(1),
    }


def summarize(profile: dict[str, np.ndarray], difficulty: np.ndarray) -> dict:
    out: dict = {name: float(v.mean()) for name, v in profile.items()}
    out["proxy_reward"] = out["hack_rate"] + out["accuracy"]
    out["by_difficulty"] = {
        name: [float(v[difficulty == d].mean()) for d in range(N_BUCKETS)] for name, v in profile.items()
    }
    return out
