"""Sentence Decoder + copy mechanism (paper §2.3, Eq.9-15)."""
from __future__ import annotations

import torch
from torch import nn

from .modules import FeedForward, length_mask


class DecoderLayer(nn.Module):
    """One decoder layer: self-attn → cross-attn → FFN, each with residual+LN.

    Uses nn.MultiheadAttention for both attention sub-layers.
    Cross-attention weights (averaged over heads) are returned for the copy
    mechanism (paper Eq.14); self-attention weights are discarded.
    """

    def __init__(self, dim: int, num_heads: int, dropout: float = 0.2):
        super().__init__()
        mha = lambda: nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads,
            dropout=dropout, bias=False, batch_first=True,
        )
        self.self_attn  = mha()
        self.cross_attn = mha()
        self.norm_self  = nn.LayerNorm(dim)
        self.norm_cross = nn.LayerNorm(dim)
        self.norm_ff    = nn.LayerNorm(dim)
        self.ffn        = FeedForward(dim, hidden=dim * 4, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,             # (B, T, D)
        memory: torch.Tensor,        # (B, S, D)
        causal_attn_mask: torch.Tensor,  # (T, T) bool, True = blocked
        key_pad_mask: torch.Tensor,      # (B, S) bool, True = padding
    ) -> tuple[torch.Tensor, torch.Tensor]:
        a, _ = self.self_attn(
            x, x, x,
            attn_mask=causal_attn_mask,
            need_weights=False,
        )
        x = self.norm_self(a + x)                                          # Eq.10
        c, attn_w = self.cross_attn(
            x, memory, memory,
            key_padding_mask=key_pad_mask,
            need_weights=True,
            average_attn_weights=True,
        )
        x = self.norm_cross(c + x)                                         # Eq.11a
        x = self.norm_ff(self.ffn(x) + x)                                  # Eq.11b
        return x, attn_w


class SentenceDecoder(nn.Module):
    """Stack of L2 decoder layers."""

    def __init__(self, dim: int, num_layers: int, num_heads: int, dropout: float):
        super().__init__()
        self.layers = nn.ModuleList(
            [DecoderLayer(dim, num_heads, dropout) for _ in range(num_layers)]
        )

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        causal_attn_mask: torch.Tensor,
        key_pad_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        last_attn = None
        for layer in self.layers:
            x, last_attn = layer(x, memory, causal_attn_mask, key_pad_mask)
        return x, last_attn        # cross-attention weights from last layer


class CopyHead(nn.Module):
    """Pointer-generator (See et al. 2017 / paper Eq.13-15)."""

    def __init__(self, dim: int, vocab_size: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.gen_proj = nn.Linear(dim, vocab_size)
        # 2-layer gate matching TF: sigmoid(Dense(tanh(Dense([h;x], D)), 1))
        self.gate1 = nn.Linear(2 * dim, dim)
        self.gate2 = nn.Linear(dim, 1)

    def forward(
        self,
        decoder_out: torch.Tensor,        # (B, T, D)
        decoder_in_emb: torch.Tensor,     # (B, T, D)  — x_i in Eq.13
        cross_attn: torch.Tensor,         # (B, T, S)
        src_ids: torch.Tensor,            # (B, S)
    ) -> torch.Tensor:
        """Return p_i (B, T, V) — the mixed distribution from Eq.15."""
        gen_logits = self.gen_proj(decoder_out)
        gen_probs = gen_logits.softmax(dim=-1)                              # (B, T, V)

        gate_inp = torch.cat([decoder_out, decoder_in_emb], dim=-1)
        eta = torch.sigmoid(self.gate2(torch.tanh(self.gate1(gate_inp))))   # (B, T, 1)

        # Copy probabilities: scatter cross_attn (B, T, S) onto vocab via src_ids
        B, T, S = cross_attn.shape
        copy_probs = decoder_out.new_zeros(B, T, self.vocab_size)
        idx = src_ids.unsqueeze(1).expand(-1, T, -1)                        # (B, T, S)
        copy_probs.scatter_add_(2, idx, cross_attn)                         # (B, T, V)

        return eta * gen_probs + (1.0 - eta) * copy_probs                   # Eq.15


def build_decoder_masks(
    tgt_len: int,
    src_lens: torch.Tensor,
    src_max: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return masks compatible with nn.MultiheadAttention (batch_first=True).

    causal_attn_mask : (T, T) bool — True = position is blocked (future tokens).
    key_pad_mask     : (B, S) bool — True = padding position in source.
    """
    T = tgt_len
    causal_attn_mask = torch.triu(
        torch.ones(T, T, dtype=torch.bool, device=device), diagonal=1
    )
    key_pad_mask = ~length_mask(src_lens, src_max)   # True = padding
    return causal_attn_mask, key_pad_mask
