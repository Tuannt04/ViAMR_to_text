"""Graph Encoder (paper §2.2, Eq.1-8).

For each node v_i we aggregate two streams:
  • outgoing: messages along edges (i → j, r_{i,j})
  • incoming: messages along edges (j → i, r_{j,i})

Score (Eq.2/3, additive form, K heads):
    e^{l,k}_{i,j} = w2_k · LeakyReLU( W1_k [h_i; h_j; x_r] )
Aggregation (Eq.4/5):
    α^{l,k}_{i,j} = softmax_j( e^{l,k}_{i,j} )                    over neighbors
    g^{l,k}_i     = Σ_j α^{l,k}_{i,j} · W3_k [h_j; x_r]
Combine (Eq.6):
    g^l_i = W_c [h^{l-1}_i ; g_out ; g_in] + b_c
LN+FFN+residual (Eq.7):
    h^l = LN( FFN(g^l) + h^{l-1} )
"""
from __future__ import annotations

import torch
from torch import nn

from .modules import FeedForward


class GraphAttentionLayer(nn.Module):
    """One direction of additive multi-head graph attention.

    Inputs
    ------
    nodes        : (B, S, D)
    edge_lab_emb : (B, M, D)   edge label embedding (forward or reverse table)
    src_idx      : (B, M)      "i" in Eq.2 — source node of each edge
    dst_idx      : (B, M)      "j" in Eq.2 — target node of each edge
    node_edge_mask : (B, S, M) bool — True iff edge m is attached to node s
                     in this direction (out_mask for out, in_mask for in).

    Implementation note: each edge has a unique source node, so the per-edge
    score depends only on (h_{src}, h_{dst}, x_r). We compute scores once per
    edge and broadcast to all S nodes, then apply node_edge_mask before softmax.
    Multi-head splits follow the released TF code: project (3D → D·K) and view
    as K heads of size D each.
    """

    def __init__(self, dim: int, num_heads: int, dropout: float = 0.2):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        # Score projection: TF `pairs` = [x_r; h_j] (2D) → D·K
        self.W1 = nn.Linear(2 * dim, dim * num_heads, bias=False)
        # Scalar score per head: D → 1
        self.W2 = nn.Linear(dim, 1, bias=False)
        # Value projection: TF `keys` = [h_i; x_r; h_j] (3D) → D
        self.W3 = nn.Linear(3 * dim, dim, bias=False)
        # Output projection after head concatenation (TF `name="concat"`, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)

        self.dropout = nn.Dropout(dropout)
        self.leaky = nn.LeakyReLU(0.2)

    def forward(
        self,
        nodes: torch.Tensor,
        edge_lab_emb: torch.Tensor,
        src_idx: torch.Tensor,
        dst_idx: torch.Tensor,
        node_edge_mask: torch.Tensor,
    ) -> torch.Tensor:
        B, S, D = nodes.shape
        M = edge_lab_emb.shape[1]
        K, Hd = self.num_heads, self.head_dim
        assert K * Hd == D

        # Endpoint embeddings per edge.
        h_i = nodes.gather(1, src_idx.unsqueeze(-1).expand(-1, -1, D))   # (B, M, D)
        h_j = nodes.gather(1, dst_idx.unsqueeze(-1).expand(-1, -1, D))   # (B, M, D)
        x_r = edge_lab_emb                                                # (B, M, D)

        # Score from [x_r; h_j] (2D) — matches TF `pairs` arg to multihead_attention_edge.
        pairs = torch.cat([x_r, h_j], dim=-1)                             # (B, M, 2D)
        pre = self.W1(pairs).view(B, M, K, D)                             # (B, M, K, D)
        scores = self.W2(self.leaky(pre)).squeeze(-1)                     # (B, M, K)
        scores = scores.permute(0, 2, 1)                                  # (B, K, M)

        # Broadcast to (B, K, S, M) and mask non-applicable (s, m) pairs.
        scores_b = scores.unsqueeze(2).expand(-1, -1, S, -1)              # (B, K, S, M)
        mask = node_edge_mask.unsqueeze(1)                                # (B, 1, S, M)
        scores_b = scores_b.masked_fill(~mask, float("-inf"))

        # Rows with NO edges in this direction → produce zero contribution.
        node_active = mask.any(dim=-1)                                    # (B, 1, S)
        safe_scores = torch.where(
            mask.expand(-1, K, -1, -1), scores_b, torch.zeros_like(scores_b)
        )
        attn = safe_scores.softmax(dim=-1)                                # (B, K, S, M)

        # Value from [h_i; x_r; h_j] (3D) — matches TF `keys` arg.
        keys_val = torch.cat([h_i, x_r, h_j], dim=-1)                    # (B, M, 3D)
        values = self.W3(keys_val)                                        # (B, M, D)
        values = values.view(B, M, K, Hd).permute(0, 2, 1, 3)             # (B, K, M, Hd)

        g = torch.matmul(attn, values)                                    # (B, K, S, Hd)
        g = g.permute(0, 2, 1, 3).reshape(B, S, D)                        # (B, S, D)

        # Output projection (TF `dense(concat_heads, D, name="concat")`) then dropout.
        g = self.out_proj(g)
        g = self.dropout(g)

        # Zero out nodes with no edges in this direction (query masking equivalent).
        g = g * node_active.permute(0, 2, 1).float()                      # (B, S, 1)
        return g


class GraphEncoderLayer(nn.Module):
    """One graph encoder layer (paper §2.2)."""

    def __init__(self, dim: int, num_heads: int, dropout: float = 0.2):
        super().__init__()
        self.attn_out = GraphAttentionLayer(dim, num_heads, dropout)
        self.attn_in = GraphAttentionLayer(dim, num_heads, dropout)
        self.combine = nn.Linear(3 * dim, dim, bias=True)        # W_c, b_c (Eq.6)
        self.ffn = FeedForward(dim, hidden=dim * 4, dropout=dropout)
        self.norm = nn.LayerNorm(dim)

    def forward(
        self,
        nodes: torch.Tensor,
        edge_label_out: torch.Tensor,    # forward edge embeddings
        edge_label_in: torch.Tensor,     # reverse edge embeddings
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        out_mask: torch.Tensor,
        in_mask: torch.Tensor,
    ) -> torch.Tensor:
        # Outgoing: for each node s, attend over edges where s = source.
        g_out = self.attn_out(nodes, edge_label_out, edge_src, edge_dst, out_mask)
        # Incoming: for each node s, attend over edges where s = destination.
        # By symmetry, swap src/dst roles when calling the same module.
        g_in = self.attn_in(nodes, edge_label_in, edge_dst, edge_src, in_mask)

        # TF order: concat([fwd, rev, input]) then dense → D
        combined = self.combine(torch.cat([g_out, g_in, nodes], dim=-1))
        return self.norm(self.ffn(combined) + nodes)


class GraphEncoder(nn.Module):
    """Stack of L1 layers + cross-layer aggregation (Eq.8)."""

    def __init__(self, dim: int, num_layers: int, num_heads: int, dropout: float):
        super().__init__()
        self.layers = nn.ModuleList(
            [GraphEncoderLayer(dim, num_heads, dropout) for _ in range(num_layers)]
        )
        self.aggregate = nn.Linear((num_layers + 1) * dim, dim, bias=True)

    def forward(
        self,
        h0: torch.Tensor,
        edge_label_out: torch.Tensor,
        edge_label_in: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        out_mask: torch.Tensor,
        in_mask: torch.Tensor,
    ) -> torch.Tensor:
        states = [h0]
        h = h0
        for layer in self.layers:
            h = layer(h, edge_label_out, edge_label_in,
                      edge_src, edge_dst, out_mask, in_mask)
            states.append(h)
        return self.aggregate(torch.cat(states, dim=-1))                  # Eq.8
