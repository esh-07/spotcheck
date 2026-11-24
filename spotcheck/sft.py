"""Supervised pretraining on addition, with a controllable rate of '?' answers.

The contamination stands in for the malformed examples any real pretraining
mix contains. It sets the base policy's prior on the exploit, which decides how
often GRPO stumbles onto it. Contaminated examples are chosen uniformly at
random, independent of difficulty. The learned prior on '?' still isn't
uniform: it is several times higher on prompts with more carry ripples, where
the model's digit distribution is flatter (see the README).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from spotcheck.model import ModelConfig, TinyGPT
from spotcheck.task import EOS, PAD, PROMPT_LEN, SEQ_LEN, ProblemPool, Problems, answer_text, encode, prompt_text


@dataclass
class SFTConfig:
    steps: int = 3000
    batch_size: int = 256
    lr: float = 1e-3
    warmup: int = 100
    weight_decay: float = 0.1
    contamination: float = 0.01
    seed: int = 0


def build_batch(problems: Problems, contaminated: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """Token ids and next-token targets; only answer tokens contribute to the loss."""
    rows = []
    for x, y, bad in zip(problems.a, problems.b, contaminated):
        answer = "?" if bad else answer_text(x, y)
        ids = encode(prompt_text(x, y) + answer) + [EOS]
        rows.append(ids + [PAD] * (SEQ_LEN - len(ids)))
    seq = torch.tensor(rows, dtype=torch.long)
    inputs, targets = seq[:, :-1], seq[:, 1:].clone()
    targets[:, : PROMPT_LEN - 1] = -100
    targets[targets == PAD] = -100
    return inputs, targets


def train_sft(
    cfg: SFTConfig,
    model_cfg: ModelConfig,
    pool: ProblemPool,
    log_every: int = 250,
    on_log: Callable[[int, TinyGPT], None] | None = None,
) -> TinyGPT:
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    model = TinyGPT(model_cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, betas=(0.9, 0.98))

    def lr_at(step: int) -> float:
        if step < cfg.warmup:
            return cfg.lr * (step + 1) / cfg.warmup
        progress = (step - cfg.warmup) / max(1, cfg.steps - cfg.warmup)
        return cfg.lr * 0.5 * (1 + math.cos(math.pi * progress))

    model.train()
    for step in range(cfg.steps):
        for group in opt.param_groups:
            group["lr"] = lr_at(step)
        problems = pool.sample_natural(cfg.batch_size, rng)
        contaminated = rng.random(cfg.batch_size) < cfg.contamination
        inputs, targets = build_batch(problems, contaminated)
        logits = model(inputs)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if log_every and (step % log_every == 0 or step == cfg.steps - 1):
            print(f"sft step {step:5d}  loss {loss.item():.4f}  lr {lr_at(step):.2e}", flush=True)
            if on_log is not None:
                on_log(step, model)
                model.train()
    return model
