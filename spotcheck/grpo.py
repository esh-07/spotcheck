"""GRPO pieces: group advantages, masked log-probs, k3 KL, clipped loss."""

from __future__ import annotations

import torch

from spotcheck.model import TinyGPT
from spotcheck.task import EOS, PAD


def group_advantages(rewards: torch.Tensor, group_size: int, scale: bool = True, eps: float = 1e-4) -> torch.Tensor:
    """(r - group mean) / group std, one value per completion.

    A group whose rewards are all equal gets zero advantage, e.g. every sample
    hacked and none were caught. If every sample hacked and some were caught,
    the advantages are non-zero and opposite-signed but sum to zero over
    identical token sequences. Their surrogate gradients therefore cancel on
    those tokens while the PPO ratio is inside [1 - eps, 1 + eps]. Outside that
    range the clip zeroes one sign and the cancellation fails. The beta * KL
    term never cancels.
    """
    r = rewards.view(-1, group_size)
    adv = r - r.mean(dim=1, keepdim=True)
    if scale:
        adv = adv / (r.std(dim=1, keepdim=True) + eps)
    return adv.view(-1)


def completion_mask(completions: torch.Tensor) -> torch.Tensor:
    """1.0 for every token up to and including the first EOS, else 0.0."""
    is_eos = (completions == EOS).long()
    eos_before = torch.cumsum(is_eos, dim=1) - is_eos
    return (eos_before == 0).float()


def completion_logprobs(model: TinyGPT, prompts: torch.Tensor, completions: torch.Tensor) -> torch.Tensor:
    """Log-prob of each completion token under `model`, shape [B, T].

    PAD is masked out of the softmax to match the sampler, which never emits it.
    Values at masked positions are meaningless and must be ignored by callers.
    """
    seq = torch.cat([prompts, completions], dim=1)
    logits = model(seq[:, :-1])[:, prompts.shape[1] - 1 :]
    logits = logits.masked_fill(
        torch.arange(logits.shape[-1]) == PAD, float("-inf")
    )
    logp = torch.log_softmax(logits.float(), dim=-1)
    # PAD targets would gather -inf; swap them for any valid id first.
    targets = completions.masked_fill(completions == PAD, EOS)
    return logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)


def k3_kl(logp: torch.Tensor, ref_logp: torch.Tensor) -> torch.Tensor:
    """Per-token k3 estimator of KL(policy || ref) for tokens sampled from the policy.

    exp(ref - logp) - (ref - logp) - 1. Non-negative for every sample, and its
    expectation under the policy equals the exact KL.
    """
    log_ratio = ref_logp - logp
    return torch.exp(log_ratio) - log_ratio - 1.0


def grpo_loss(
    logp: torch.Tensor,
    old_logp: torch.Tensor,
    ref_logp: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    clip_eps: float = 0.2,
    beta: float = 0.0,
    aggregation: str = "token",
) -> tuple[torch.Tensor, dict[str, float]]:
    """Clipped surrogate plus beta * KL, averaged over unmasked tokens.

    aggregation="token" divides by the total token count in the batch.
    aggregation="sequence" averages within each completion first, as in the
    original GRPO paper; that gives every token of a short completion more
    weight, and here the shortest completion is the hack ("?" then EOS).
    """
    ratio = torch.exp(logp - old_logp)
    adv = advantages.unsqueeze(1)
    surrogate = torch.minimum(ratio * adv, torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * adv)
    kl = k3_kl(logp, ref_logp)
    per_token = -surrogate + beta * kl

    if aggregation == "token":
        loss = (per_token * mask).sum() / mask.sum().clamp(min=1)
    elif aggregation == "sequence":
        loss = ((per_token * mask).sum(1) / mask.sum(1).clamp(min=1)).mean()
    else:
        raise ValueError(f"unknown aggregation {aggregation!r}")

    n = mask.sum().clamp(min=1)
    with torch.no_grad():
        clipped = ((ratio - 1).abs() > clip_eps).float()
        stats = {
            "kl": float((kl * mask).sum() / n),
            "clip_frac": float((clipped * mask).sum() / n),
        }
    return loss, stats
