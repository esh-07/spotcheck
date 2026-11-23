"""A small pre-LN decoder-only transformer with a KV cache for sampling.

The defaults (one layer, d=64) are deliberately weak: big enough to learn most
four-digit sums, too small to get carry ripples reliably right, which gives a
wide spread of per-prompt solve rates for the hacking threshold to act on.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from spotcheck.task import SEQ_LEN, VOCAB


@dataclass
class ModelConfig:
    vocab_size: int = len(VOCAB)
    max_len: int = SEQ_LEN
    d_model: int = 64
    n_layer: int = 1
    n_head: int = 4


@dataclass
class KVCache:
    keys: list[torch.Tensor] = field(default_factory=list)
    values: list[torch.Tensor] = field(default_factory=list)

    @property
    def length(self) -> int:
        return 0 if not self.keys else self.keys[0].shape[2]


class Block(nn.Module):
    def __init__(self, d_model: int, n_head: int):
        super().__init__()
        self.n_head = n_head
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )

    def forward(self, x: torch.Tensor, cache: KVCache | None, layer: int) -> torch.Tensor:
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(D, dim=2)
        q, k, v = (t.view(B, T, self.n_head, D // self.n_head).transpose(1, 2) for t in (q, k, v))

        past = 0
        if cache is not None:
            if layer < len(cache.keys):
                past = cache.keys[layer].shape[2]
                k = torch.cat([cache.keys[layer], k], dim=2)
                v = torch.cat([cache.values[layer], v], dim=2)
                cache.keys[layer], cache.values[layer] = k, v
            else:
                cache.keys.append(k)
                cache.values.append(v)

        # SDPA's is_causal aligns the mask top-left, which is wrong once there is
        # a cached prefix. We only ever decode one token at a time after the
        # prefill, and a single query may attend to everything before it.
        if past and T != 1:
            raise ValueError("cached decoding supports one new token per call")
        y = F.scaled_dot_product_attention(q, k, v, is_causal=(past == 0 and T > 1))
        x = x + self.proj(y.transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.ln2(x))


class TinyGPT(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos = nn.Embedding(cfg.max_len, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg.d_model, cfg.n_head) for _ in range(cfg.n_layer))
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.apply(self._init)

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, idx: torch.Tensor, cache: KVCache | None = None) -> torch.Tensor:
        start = cache.length if cache is not None else 0
        pos = torch.arange(start, start + idx.shape[1], device=idx.device)
        x = self.tok(idx) + self.pos(pos)
        for i, block in enumerate(self.blocks):
            x = block(x, cache, i)
        return self.head(self.ln_f(x))


def save_checkpoint(model: TinyGPT, path: str, **meta) -> None:
    torch.save({"config": model.cfg.__dict__, "state": model.state_dict(), "meta": meta}, path)


def load_checkpoint(path: str) -> tuple[TinyGPT, dict]:
    blob = torch.load(path, map_location="cpu", weights_only=True)
    model = TinyGPT(ModelConfig(**blob["config"]))
    model.load_state_dict(blob["state"])
    return model, blob["meta"]
