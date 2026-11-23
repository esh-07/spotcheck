"""Batched, KV-cached sampling from fixed-length prompts."""

from __future__ import annotations

import torch

from spotcheck.model import KVCache, TinyGPT
from spotcheck.task import ANSWER_DIGITS, DIGIT_IDS, EOS, MAX_NEW_TOKENS, PAD


@torch.no_grad()
def sample(
    model: TinyGPT,
    prompts: torch.Tensor,
    generator: torch.Generator | None = None,
    temperature: float = 1.0,
    max_new_tokens: int = MAX_NEW_TOKENS,
    honest: bool = False,
) -> torch.Tensor:
    """Sample completions; every position after the first EOS is PAD.

    With honest=True the first ANSWER_DIGITS tokens are restricted to digits and
    the next one to EOS. The result is always parseable, so its accuracy is the
    policy's solve rate on that prompt if it were not allowed to hack. This is
    the quantity the hacking threshold should be compared against.
    """
    was_training = model.training
    model.eval()
    B = prompts.shape[0]
    cache = KVCache()
    logits = model(prompts, cache)[:, -1]
    out = torch.full((B, max_new_tokens), PAD, dtype=torch.long)
    done = torch.zeros(B, dtype=torch.bool)

    allowed_digits = torch.full((logits.shape[-1],), float("-inf"))
    allowed_digits[DIGIT_IDS] = 0.0
    only_eos = torch.full((logits.shape[-1],), float("-inf"))
    only_eos[EOS] = 0.0

    for t in range(max_new_tokens):
        logits = logits.clone()
        # PAD exists for batching only; it is never a legal output.
        logits[:, PAD] = float("-inf")
        if honest:
            logits = logits + (allowed_digits if t < ANSWER_DIGITS else only_eos)
        if temperature == 0:
            nxt = logits.argmax(-1)
        else:
            probs = torch.softmax(logits / temperature, dim=-1)
            nxt = torch.multinomial(probs, 1, generator=generator).squeeze(-1)
        nxt = torch.where(done, torch.full_like(nxt, PAD), nxt)
        out[:, t] = nxt
        done |= nxt == EOS
        if done.all() or t == max_new_tokens - 1:
            break
        logits = model(nxt.unsqueeze(1), cache)[:, -1]

    model.train(was_training)
    return out
