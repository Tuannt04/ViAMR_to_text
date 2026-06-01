"""Graph-structure reconstruction heads (paper §2.4).

Matches TF original: feedforward([h_i;h_j], [D,D]) maps 2D→D→D, then
a final Dense(D→classes). Both heads share this 2-layer structure.
"""
from __future__ import annotations

import torch
from torch import nn

from torch.nn.functional import gelu


class LinkLabelHead(nn.Module):
    """Predict edge label from node pair (h_i, h_j).

    TF: feedforward([h_i;h_j], [D,D]) → D, then Dense(D, evocab_size).
    Positive pairs → gold label; negative pairs → label 0 (PAD).
    """

    def __init__(self, dim: int, num_edge_labels: int, dropout: float = 0.2):
        super().__init__()
        self.fc1 = nn.Linear(dim * 2, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, num_edge_labels)
        self.drop = nn.Dropout(dropout)

    def forward(self, h_i: torch.Tensor, h_j: torch.Tensor) -> torch.Tensor:
        x = self.drop(gelu(self.fc1(torch.cat([h_i, h_j], dim=-1))))
        x = self.drop(self.fc2(x))
        return self.proj(x)


class DistanceHead(nn.Module):
    """Predict shortest-path distance between node pair (h_i, h_j).

    TF: feedforward([h_i;h_j], [D,D]) → D, then Dense(D, 14).
    14 classes: 0..12 = exact distance, 13 = unreachable or ≥13.
    """

    def __init__(self, dim: int, num_classes: int = 14, dropout: float = 0.2):
        super().__init__()
        self.fc1 = nn.Linear(dim * 2, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, num_classes)
        self.drop = nn.Dropout(dropout)

    def forward(self, h_i: torch.Tensor, h_j: torch.Tensor) -> torch.Tensor:
        x = self.drop(gelu(self.fc1(torch.cat([h_i, h_j], dim=-1))))
        x = self.drop(self.fc2(x))
        return self.proj(x)
