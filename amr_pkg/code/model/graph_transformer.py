"""Top-level GraphTransformer model and training loss (paper §2 + Eq.19-23)."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from data import EOS_ID, GO_ID, PAD_ID

from .decoder import CopyHead, SentenceDecoder, build_decoder_masks
from .encoder import GraphEncoder
from .modules import length_mask, sinusoidal_positional_encoding
from .recon_heads import DistanceHead, LinkLabelHead


@dataclass
class GTConfig:
    word_vocab_size: int
    edge_vocab_size: int        # number of edge labels (without specials)
    word_emb_dim: int = 300     # GloVe size
    dim: int = 512              # d_model
    num_heads: int = 2
    enc_layers: int = 6
    dec_layers: int = 6
    dropout: float = 0.2
    max_src_len: int = 50
    max_tgt_len: int = 50
    label_smoothing: float = 0.1
    lambda_l: float = 0.4       # paper §3.2
    lambda_d: float = 0.1
    lambda_n: float = 0.1
    max_distance: int = 13      # D (paper §2.4)


class GraphTransformer(nn.Module):
    def __init__(self, cfg: GTConfig, init_embeddings: torch.Tensor | None = None):
        super().__init__()
        self.cfg = cfg

        # Word embedding (Eq.1 W_e). Shared between encoder and decoder
        # following paper §3.2 ("share the vocabulary").
        self.word_emb = nn.Embedding(cfg.word_vocab_size, cfg.word_emb_dim,
                                     padding_idx=PAD_ID)
        if init_embeddings is not None:
            assert init_embeddings.shape == (cfg.word_vocab_size, cfg.word_emb_dim)
            with torch.no_grad():
                self.word_emb.weight.copy_(init_embeddings)
        # Project demb → dmodel.
        self.word_proj = nn.Linear(cfg.word_emb_dim, cfg.dim, bias=False)

        # Edge label embeddings — separate forward and reverse tables (paper §2.2).
        # +1 reserved for "non-adjacent" used by LinkLabelHead negatives.
        self.edge_emb_out = nn.Embedding(cfg.edge_vocab_size, cfg.dim)
        self.edge_emb_in = nn.Embedding(cfg.edge_vocab_size, cfg.dim)

        self.encoder = GraphEncoder(cfg.dim, cfg.enc_layers, cfg.num_heads, cfg.dropout)
        self.decoder = SentenceDecoder(cfg.dim, cfg.dec_layers, cfg.num_heads, cfg.dropout)

        self.copy = CopyHead(cfg.dim, cfg.word_vocab_size)

        # Positional encoding (Vaswani sinusoidal); registered as buffer.
        pe = sinusoidal_positional_encoding(cfg.max_tgt_len, cfg.dim)
        self.register_buffer("pos_enc", pe, persistent=False)

        self.embed_dropout = nn.Dropout(cfg.dropout)

        # Reconstruction heads.
        self.link_head = LinkLabelHead(cfg.dim, cfg.edge_vocab_size, cfg.dropout)
        self.dist_head = DistanceHead(cfg.dim, cfg.max_distance + 1, cfg.dropout)

    # Forward — returns a dict of probabilities and intermediate states
    def encode(self, batch) -> torch.Tensor:
        cfg = self.cfg
        # h^0 = W_e · x + project (Eq.1).
        h0 = self.word_proj(self.word_emb(batch.src))
        h0 = self.embed_dropout(h0)

        e_out = self.edge_emb_out(batch.edge_label)
        e_in = self.edge_emb_in(batch.edge_label)

        return self.encoder(
            h0=h0,
            edge_label_out=e_out,
            edge_label_in=e_in,
            edge_src=batch.edge_src,
            edge_dst=batch.edge_dst,
            out_mask=batch.out_mask,
            in_mask=batch.in_mask,
        )

    def decode(self, batch, memory: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        T = batch.tgt_in.shape[1]
        device = memory.device

        dec_emb = self.word_proj(self.word_emb(batch.tgt_in))
        dec_emb = dec_emb + self.pos_enc[:T].unsqueeze(0)
        dec_emb = self.embed_dropout(dec_emb)

        self_m, cross_m = build_decoder_masks(
            T, batch.src_lens, batch.src.shape[1], device
        )
        dec_out, attn_w = self.decoder(dec_emb, memory, self_m, cross_m)
        probs = self.copy(dec_out, dec_emb, attn_w, batch.src)
        return probs, attn_w, dec_emb

    def forward(self, batch) -> dict:
        memory = self.encode(batch)
        probs, attn_w, dec_emb = self.decode(batch, memory)
        return {"memory": memory, "probs": probs, "attn": attn_w}

    # Loss (paper Eq.19 + Eq.20 form 1 + Eq.22 + Eq.23)
    def compute_loss(self, batch, out: dict) -> dict:
        cfg = self.cfg
        memory = out["memory"]                        # (B, S, D)
        probs = out["probs"]                          # (B, T, V)
        B = memory.shape[0]

        eps = cfg.label_smoothing
        log_probs = (probs.clamp_min(1e-12)).log()
        target = batch.tgt_out                        # (B, T)
        nll = -log_probs.gather(2, target.unsqueeze(-1)).squeeze(-1)   # (B, T)
        smooth = -log_probs.mean(dim=-1)              # (B, T)
        per_tok = (1.0 - eps) * nll + eps * smooth
        l_g = (per_tok * batch.tgt_mask).sum() / B

        D = memory.shape[-1]

        def gather(idx):
            return memory.gather(1, idx.unsqueeze(-1).expand(-1, -1, D))

        h_i = gather(batch.edge_src)
        h_j = gather(batch.edge_dst)
        h_neg_j = gather(batch.neg_dst)
        h_neg_i = gather(batch.neg_src)

        edge_pad = length_mask(batch.edge_lens, batch.edge_label.shape[1]).float()

        pos_logits = self.link_head(h_i, h_j)
        neg1_logits = self.link_head(h_i, h_neg_j)
        neg2_logits = self.link_head(h_neg_i, h_j)

        ce = nn.functional.cross_entropy
        pos_loss  = ce(pos_logits.transpose(1, 2),  batch.edge_label,              reduction="none")
        zero_lab  = torch.zeros_like(batch.edge_label)
        neg1_loss = ce(neg1_logits.transpose(1, 2), zero_lab, reduction="none")
        neg2_loss = ce(neg2_logits.transpose(1, 2), zero_lab, reduction="none")

        l_l = (
            (pos_loss  * edge_pad).sum() / B
            + cfg.lambda_n * (neg1_loss * edge_pad).sum() / B
            + cfg.lambda_n * (neg2_loss * edge_pad).sum() / B
        )

        h_pi = gather(batch.pair_i)
        h_pj = gather(batch.pair_j)
        dist_logits = self.dist_head(h_pi, h_pj)
        dist_loss = ce(dist_logits.transpose(1, 2), batch.pair_d, reduction="none")
        l_d = (dist_loss * batch.pair_mask).sum() / B

        total = l_g + cfg.lambda_l * l_l + cfg.lambda_d * l_d

        return {
            "loss": total,
            "l_g": l_g.detach(),
            "l_l": l_l.detach(),
            "l_d": l_d.detach(),
        }

    # Inference
    @torch.no_grad()
    def generate_greedy(self, batch, max_len: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        cfg = self.cfg
        max_len = max_len or cfg.max_tgt_len
        memory = self.encode(batch)
        B = memory.shape[0]
        device = memory.device

        ys = torch.full((B, max_len), PAD_ID, dtype=torch.long, device=device)
        ys[:, 0] = GO_ID
        attn_full = torch.zeros(B, max_len, memory.shape[1], device=device)
        finished = torch.zeros(B, dtype=torch.bool, device=device)
        # We re-run the full decoder each step (simple, slow). Beam search
        # in infer.py uses the same primitive.
        for t in range(max_len - 1):
            T = t + 1
            class _MiniBatch:
                pass
            mb = _MiniBatch()
            mb.tgt_in = ys[:, :T]
            mb.src = batch.src
            mb.src_lens = batch.src_lens
            probs, attn_w, _ = self.decode(mb, memory)
            next_tok = probs[:, -1, :].argmax(dim=-1)
            attn_full[:, t, :] = attn_w[:, -1, :]
            ys[:, t + 1] = torch.where(finished, torch.full_like(next_tok, PAD_ID), next_tok)
            finished |= ys[:, t + 1] == EOS_ID
            if finished.all():
                break
        return ys, attn_full
