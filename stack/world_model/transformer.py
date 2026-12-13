"""A causal transformer with a per-layer attention band, run one step at a time over a cache of past keys and values.

Layer ``l`` attends to itself and the ``spans[l] - 1`` previous positions, so the output at ``t`` reads inputs
``t - R + 1 .. t`` with ``R = 1 + sum(S - 1)``. Positions enter through rotary embeddings on queries and keys.
"""
from __future__ import annotations

from typing import NamedTuple, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

KV = tuple[Tensor, Tensor]  # keys (rotated), values: each (B, H, <= span - 1, head_dim)


class StreamState(NamedTuple):
    pos: int               # steps consumed so far = position of the next step
    kv: list[KV | None]    # one per layer


class RotaryPositionEmbedding(nn.Module):
    """The cos / sin table of rotary position embeddings for positions ``0 .. max_seq_len - 1`` (not saved with the weights)."""

    def __init__(self, dim: int, max_seq_len: int, base: float = 10000.0):
        super().__init__()
        self.max_seq_len = max_seq_len
        inv_freq = base ** (-torch.arange(0, dim, 2, dtype=torch.float32) / dim)
        freqs = torch.outer(torch.arange(max_seq_len, dtype=torch.float32), inv_freq)
        self.register_buffer("cos", freqs.cos(), persistent=False)
        self.register_buffer("sin", freqs.sin(), persistent=False)


def rotate(x: Tensor, cos: Tensor, sin: Tensor):
    """x (B, H, T, C), cos / sin (..., T, C / 2): pair channel i with channel i + C / 2 and rotate each pair."""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class CausalSelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, max_seq_len: int, span: int, qk_norm: bool = True):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} not divisible by num_heads={num_heads}")
        if span < 1:
            raise ValueError("span must be >= 1")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.span = span
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.rope = RotaryPositionEmbedding(self.head_dim, max_seq_len)
        self.q_norm = nn.RMSNorm(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = nn.RMSNorm(self.head_dim) if qk_norm else nn.Identity()

    def _qkv(self, x: Tensor, pos: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        B, T, _ = x.shape
        q, k, v = self.qkv(x).reshape(B, T, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)  # (B, H, T, C)
        q, k = self.q_norm(q), self.k_norm(k)
        cos, sin = self.rope.cos[pos].to(x.dtype), self.rope.sin[pos].to(x.dtype)
        return rotate(q, cos, sin), rotate(k, cos, sin), v

    def step(self, x: Tensor, pos: int, cache: KV | None) -> tuple[Tensor, KV]:
        """x (B, 1, D), the position of this step, the cache of this layer -> (B, 1, D) and the new cache."""
        B, _, D = x.shape
        q, k, v = self._qkv(x, torch.tensor([pos], device=x.device))
        if cache is not None:
            k, v = torch.cat([cache[0], k], dim=2), torch.cat([cache[1], v], dim=2)
        y = F.scaled_dot_product_attention(q, k, v)                             # every cached key is in the band
        drop = max(k.shape[2] - (self.span - 1), 0)
        return self.proj(y.transpose(1, 2).reshape(B, 1, D)), (k[:, :, drop:], v[:, :, drop:])


class CausalTransformerBlock(nn.Module):
    """Transformer residual block with pre-ln: x + attn(ln(x)), then x + mlp(ln(x))."""

    def __init__(self, dim: int, num_heads: int, dim_ff: int, max_seq_len: int, span: int, qk_norm: bool = True):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = CausalSelfAttention(dim, num_heads, max_seq_len, span, qk_norm=qk_norm)
        self.ln2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim_ff), nn.GELU(), nn.Linear(dim_ff, dim))

    def step(self, x: Tensor, pos: int, cache: KV | None) -> tuple[Tensor, KV]:
        a, cache = self.attn.step(self.ln1(x), pos, cache)
        x = x + a
        return x + self.mlp(self.ln2(x)), cache


class CausalTransformer(nn.Module):
    """Stack of banded causal blocks + final LayerNorm; ``len(spans)`` layers."""

    def __init__(
        self, dim: int, num_heads: int, dim_ff: int, max_seq_len: int, spans: Sequence[int], qk_norm: bool = True,
    ):
        super().__init__()
        self.spans = tuple(spans)
        self.receptive_field = 1 + sum(s - 1 for s in self.spans)
        self.blocks = nn.ModuleList(
            CausalTransformerBlock(dim, num_heads, dim_ff, max_seq_len, s, qk_norm=qk_norm) for s in self.spans
        )
        self.ln_f = nn.LayerNorm(dim)

    def step(self, x: Tensor, state: StreamState | None = None) -> tuple[Tensor, StreamState]:
        """One new step ``(B, 1, D)``; ``state=None`` starts a sequence."""
        pos, caches = state if state is not None else (0, [None] * len(self.blocks))
        new = []
        for block, cache in zip(self.blocks, caches):
            x, cache = block.step(x, pos, cache)
            new.append(cache)
        return self.ln_f(x), StreamState(pos + 1, new)
