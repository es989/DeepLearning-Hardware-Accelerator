"""Small Transformer classifier for Fashion-MNIST with a swappable Softmax.

The attention Softmax is written out explicitly (not nn.MultiheadAttention) so
the same weights can run with the exact function or with the C approximation.
LayerNorm is still the exact nn.LayerNorm: there is no C approximation for it yet.
"""
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Python_Simulation"))
from c_bridge import softmax_approx  # noqa: E402


def exact_softmax(x):
    return torch.softmax(x, dim=-1)


def c_softmax(h, subtract_max=False):
    """Softmax along the last axis of any tensor, computed by the C library."""
    def fn(x):
        rows = x.detach().cpu().numpy().astype(np.float64).reshape(-1, x.shape[-1])
        out = softmax_approx(rows, h=h, subtract_max=subtract_max)
        return torch.from_numpy(out.reshape(x.shape)).to(x.dtype)
    return fn


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, softmax_fn):
        batch, tokens, dim = x.shape
        qkv = self.qkv(x).reshape(batch, tokens, 3, self.heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)                # each: (batch, heads, tokens, head_dim)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        out = softmax_fn(scores) @ v
        return self.proj(out.transpose(1, 2).reshape(batch, tokens, dim))


class Block(nn.Module):
    def __init__(self, dim, heads, mlp_dim):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, mlp_dim), nn.GELU(), nn.Linear(mlp_dim, dim))

    def forward(self, x, softmax_fn):
        x = x + self.attn(self.norm1(x), softmax_fn)
        return x + self.mlp(self.norm2(x))


class TinyTransformer(nn.Module):
    """28x28 image -> 49 patches of 4x4 + CLS token -> Transformer blocks -> 10 logits."""

    def __init__(self, patch=4, dim=64, depth=2, heads=4, mlp_dim=128, classes=10):
        super().__init__()
        tokens = (28 // patch) ** 2 + 1
        self.patch = patch
        self.embed = nn.Linear(patch * patch, dim)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.zeros(1, tokens, dim))
        nn.init.trunc_normal_(self.cls, std=0.02)
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList(Block(dim, heads, mlp_dim) for _ in range(depth))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, classes)

    def forward(self, images, softmax_fn=exact_softmax):
        """Returns logits; softmax_fn is used inside attention only."""
        p = self.patch
        x = images.unfold(2, p, p).unfold(3, p, p).flatten(1, 3).flatten(2)    # (batch, 49, 16)
        x = self.embed(x)
        x = torch.cat([self.cls.expand(x.shape[0], -1, -1), x], dim=1) + self.pos
        for block in self.blocks:
            x = block(x, softmax_fn)
        return self.head(self.norm(x[:, 0]))
