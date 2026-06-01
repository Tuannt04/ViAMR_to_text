"""Reusable building blocks: positional encoding, FFN, mask helpers.

Graph-specific attention lives in encoder.py. The decoder uses
nn.MultiheadAttention directly.
"""
from __future__ import annotations

import math

import torch
from torch import nn


class FeedForward(nn.Module):
    """Position-wise FFN (Vaswani et al. 2017)."""

    def __init__(self, dim: int, hidden: int | None = None, dropout: float = 0.2):
        super().__init__()
        hidden = hidden or dim * 4
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def sinusoidal_positional_encoding(length: int, dim: int) -> torch.Tensor:
    """Standard Vaswani-2017 positional encoding."""
    pe = torch.zeros(length, dim)
    position = torch.arange(length, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(
        torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim)
    )
    pe[:, 0::2] = torch.sin(position * div)
    pe[:, 1::2] = torch.cos(position * div)
    return pe  # (length, dim)


def length_mask(lengths: torch.Tensor, max_len: int) -> torch.Tensor:
    """(B, max_len) bool mask, True at valid positions."""
    arange = torch.arange(max_len, device=lengths.device).unsqueeze(0)
    return arange < lengths.unsqueeze(1)
