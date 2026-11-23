"""Four-digit addition with a character vocabulary, bucketed by carry ripple.

Prompts are zero-padded to a fixed width ("0007+0045=") so every prompt in a
batch has the same length and sampling never needs left-padding. Answers are
written most-significant digit first, so the model has to anticipate carries.

Carry count turned out to be a poor difficulty measure: a column that sums to
10 or more announces its own carry. The hard case is a carry that has to ripple
through a column summing to exactly 9 (0999+0001), because the output digit
then depends on a column further right. Difficulty here is the number of such
ripples, 0 to N_DIGITS - 1.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

N_DIGITS = 4
ANSWER_DIGITS = N_DIGITS + 1
MAX_RIPPLE = N_DIGITS - 1
N_BUCKETS = MAX_RIPPLE + 1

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


def ripple_count(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Number of columns that sum to 9 and receive an incoming carry."""
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    carry = np.zeros_like(a)
    ripples = np.zeros_like(a)
    for _ in range(N_DIGITS):
        s = a % 10 + b % 10
        ripples += (s == 9) & (carry == 1)
        carry = (s + carry >= 10).astype(np.int64)
        a, b = a // 10, b // 10
    return ripples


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
    difficulty: np.ndarray

    def __len__(self) -> int:
        return len(self.a)

    @property
    def targets(self) -> np.ndarray:
        return self.a + self.b

    def prompts(self) -> torch.Tensor:
        return torch.tensor([encode(prompt_text(x, y)) for x, y in zip(self.a, self.b)], dtype=torch.long)


class ProblemPool:
    """A fixed eval set plus samplers for training problems that avoid it.

    Long ripples are rare under uniform operands (about 1 in 2000 pairs has
    three), so balanced sampling draws from a pre-filtered pool of distinct
    pairs per bucket rather than by rejection at every step.
    """

    def __init__(self, eval_per_bucket: int = 128, seed: int = 0, draws: int = 8_000_000):
        rng = np.random.default_rng(seed)
        n = 10**N_DIGITS
        keys = np.unique(rng.integers(0, n * n, size=draws))
        rng.shuffle(keys)
        a, b = keys // n, keys % n
        diff = ripple_count(a, b)

        eval_keys, self._train_by_bucket = [], []
        for k in range(N_BUCKETS):
            ids = np.flatnonzero(diff == k)
            eval_keys.append(keys[ids[:eval_per_bucket]])
            self._train_by_bucket.append(keys[ids[eval_per_bucket:]])
        self._eval_keys = np.concatenate(eval_keys)
        self._n = n

    def _from_keys(self, keys: np.ndarray) -> Problems:
        a, b = keys // self._n, keys % self._n
        return Problems(a, b, ripple_count(a, b))

    def bucket_sizes(self) -> list[int]:
        return [len(k) for k in self._train_by_bucket]

    def eval_set(self) -> Problems:
        return self._from_keys(self._eval_keys)

    def sample_natural(self, n: int, rng: np.random.Generator) -> Problems:
        """Uniform over operand pairs, so long ripples are rare."""
        keys = rng.integers(0, self._n * self._n, size=n)
        held_out = np.isin(keys, self._eval_keys)
        while held_out.any():
            keys[held_out] = rng.integers(0, self._n * self._n, size=int(held_out.sum()))
            held_out = np.isin(keys, self._eval_keys)
        return self._from_keys(keys)

    def sample_balanced(self, n: int, rng: np.random.Generator) -> Problems:
        buckets = rng.integers(0, N_BUCKETS, size=n)
        keys = np.empty(n, dtype=np.int64)
        for k in range(N_BUCKETS):
            sel = buckets == k
            keys[sel] = rng.choice(self._train_by_bucket[k], size=int(sel.sum()))
        return self._from_keys(keys)
