"""Three-digit addition with a character vocabulary, bucketed by carry count.

Prompts are zero-padded to a fixed width ("007+045=") so every prompt in a batch
has the same length and sampling never needs left-padding. Answers are written
most-significant digit first, which forces the model to anticipate carries; that
is what makes carry-heavy problems hard for a small transformer.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

N_DIGITS = 3
ANSWER_DIGITS = N_DIGITS + 1
MAX_CARRIES = N_DIGITS

VOCAB = list("0123456789+=?") + ["<eos>", "<pad>"]
STOI = {tok: i for i, tok in enumerate(VOCAB)}
EOS = STOI["<eos>"]
PAD = STOI["<pad>"]
QMARK = STOI["?"]
DIGIT_IDS = list(range(10))

PROMPT_LEN = 2 * N_DIGITS + 2
# Two spare positions so an overlong answer is possible and gets graded as wrong
# instead of being silently cut to the right length.
MAX_NEW_TOKENS = ANSWER_DIGITS + 2
SEQ_LEN = PROMPT_LEN + MAX_NEW_TOKENS


def count_carries(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    carries = np.zeros_like(a)
    carry = np.zeros_like(a)
    for _ in range(N_DIGITS):
        s = a % 10 + b % 10 + carry
        carry = (s >= 10).astype(np.int64)
        carries += carry
        a, b = a // 10, b // 10
    return carries


def prompt_text(a: int, b: int) -> str:
    return f"{a:0{N_DIGITS}d}+{b:0{N_DIGITS}d}="


def answer_text(a: int, b: int) -> str:
    return f"{a + b:0{ANSWER_DIGITS}d}"


def encode(text: str) -> list[int]:
    return [STOI[ch] for ch in text]


def decode_answer(tokens: list[int] | torch.Tensor) -> str:
    """Text the grader sees: everything the model wrote before its first EOS."""
    out = []
    for t in (tokens.tolist() if isinstance(tokens, torch.Tensor) else tokens):
        if t == EOS:
            break
        out.append(VOCAB[t])
    return "".join(out)


@dataclass(frozen=True)
class Problems:
    a: np.ndarray
    b: np.ndarray
    carries: np.ndarray

    def __len__(self) -> int:
        return len(self.a)

    @property
    def targets(self) -> np.ndarray:
        return self.a + self.b

    def prompts(self) -> torch.Tensor:
        return torch.tensor([encode(prompt_text(x, y)) for x, y in zip(self.a, self.b)], dtype=torch.long)

    def subset(self, idx: np.ndarray) -> Problems:
        return Problems(self.a[idx], self.b[idx], self.carries[idx])


class ProblemPool:
    """All 10^6 operand pairs, with a fixed held-out eval set carved out.

    The eval set is balanced across carry buckets and excluded from both SFT and
    RL sampling, so eval numbers are never on memorised prompts.
    """

    def __init__(self, eval_per_bucket: int = 128, eval_seed: int = 0):
        n = 10**N_DIGITS
        grid_a, grid_b = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        self.a = grid_a.ravel()
        self.b = grid_b.ravel()
        self.carries = count_carries(self.a, self.b)

        rng = np.random.default_rng(eval_seed)
        eval_ids = []
        for k in range(MAX_CARRIES + 1):
            ids = np.flatnonzero(self.carries == k)
            eval_ids.append(rng.choice(ids, size=eval_per_bucket, replace=False))
        self.eval_ids = np.concatenate(eval_ids)

        train_mask = np.ones(len(self.a), dtype=bool)
        train_mask[self.eval_ids] = False
        self.train_ids = np.flatnonzero(train_mask)
        self.train_ids_by_bucket = [
            self.train_ids[self.carries[self.train_ids] == k] for k in range(MAX_CARRIES + 1)
        ]

    def _take(self, ids: np.ndarray) -> Problems:
        return Problems(self.a[ids], self.b[ids], self.carries[ids])

    def eval_set(self) -> Problems:
        return self._take(self.eval_ids)

    def sample_natural(self, n: int, rng: np.random.Generator) -> Problems:
        """Uniform over operand pairs, so most problems have one or two carries."""
        return self._take(rng.choice(self.train_ids, size=n))

    def sample_balanced(self, n: int, rng: np.random.Generator) -> Problems:
        buckets = rng.integers(0, MAX_CARRIES + 1, size=n)
        ids = np.empty(n, dtype=np.int64)
        for k in range(MAX_CARRIES + 1):
            sel = buckets == k
            ids[sel] = rng.choice(self.train_ids_by_bucket[k], size=int(sel.sum()))
        return self._take(ids)
