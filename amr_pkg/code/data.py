from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch

PAD_ID, GO_ID, EOS_ID, UNK_ID = 0, 1, 2, 3
SPECIALS = ["_PAD", "_GO", "_EOS", "_UNK"]


def load_vocab(path: str | Path) -> tuple[dict[str, int], list[str]]:
    rev = [line.rstrip("\n") for line in open(path, encoding="utf-8")]
    vocab = {tok: i for i, tok in enumerate(rev)}
    for s in SPECIALS:
        assert s in vocab, f"missing special {s} in {path}"
    return vocab, rev


def encode_token(tok: str, vocab: dict[str, int]) -> int:
    return vocab.get(tok, UNK_ID)


@dataclass
class Example:
    src_ids: list[int]
    src_raw: list[str]
    tgt_ids: list[int]
    edges: list[tuple[int, int, int]]   # (label_id, src_node, dst_node)
    ref: str


def read_examples(
    src_path: str | Path,
    tgt_path: str | Path,
    edge_path: str | Path,
    wvocab: dict[str, int],
    evocab: dict[str, int],
    max_src_len: int,
    max_tgt_len: int,
) -> list[Example]:

    examples: list[Example] = []
    with open(src_path, encoding="utf-8") as fs, \
         open(tgt_path, encoding="utf-8") as ft, \
         open(edge_path, encoding="utf-8") as fe:
        for src_line, tgt_line, edge_line in zip(fs, ft, fe):
            src_tokens = src_line.lower().strip().split()
            tgt_tokens = tgt_line.lower().strip().split()
            edge_dict = json.loads(edge_line.strip())

            src_ids = [encode_token(w, wvocab) for w in src_tokens]
            src_raw = list(src_tokens)
            tgt_ids = [encode_token(w, wvocab) for w in tgt_tokens]

            edges: list[tuple[int, int, int]] = []

            dicc: dict[int, int] = {}
            for src_str, neigh_list in edge_dict.items():
                u = int(src_str)
                for label, v_raw in neigh_list:
                    v = int(v_raw)
                    if label in (":mode", ":polarity"):
                        if v not in dicc:
                            dicc[v] = 1
                        else:
                            if v < len(src_ids):
                                src_ids.append(src_ids[v])
                                src_raw.append(src_raw[v])
                            v = len(src_ids) - 1
                    label_id = encode_token(label, evocab)
                    edges.append((label_id, u, v))

            examples.append(Example(
                src_ids=src_ids,
                src_raw=src_raw,
                tgt_ids=tgt_ids,
                edges=edges,
                ref=tgt_line.rstrip("\n"),
            ))
    return examples


def floyd_warshall(
    num_nodes: int,
    edges: Iterable[tuple[int, int, int]],
    max_dist: int = 13,
    max_steps: int | None = None,
) -> list[list[int]]:
    
    INF = -1
    dist = [[INF] * num_nodes for _ in range(num_nodes)]
    for _, u, v in edges:
        if u < num_nodes and v < num_nodes:
            dist[u][v] = 1
            dist[v][u] = 1

    t = 0
    for k in range(num_nodes):
        dist[k][k] = 0  
        for i in range(num_nodes):
            if dist[i][k] == INF:
                continue
            dik = dist[i][k]
            for j in range(num_nodes):
                if dist[k][j] == INF:
                    continue
                if i == j:
                    continue
                nd = dik + dist[k][j]
                if dist[i][j] == INF or nd < dist[i][j]:
                    dist[i][j] = nd
                t += 1
                if max_steps is not None and t >= max_steps:
                    break
            if max_steps is not None and t >= max_steps:
                break
        if max_steps is not None and t >= max_steps:
            break

    out = [[max_dist] * num_nodes for _ in range(num_nodes)]
    for i in range(num_nodes):
        for j in range(num_nodes):
            d = dist[i][j]
            out[i][j] = max_dist if (d == INF or d >= max_dist) else d
    return out


@dataclass
class Batch:
    src: torch.Tensor
    src_lens: torch.Tensor
    edge_label: torch.Tensor
    edge_src: torch.Tensor
    edge_dst: torch.Tensor
    edge_lens: torch.Tensor
    out_mask: torch.Tensor
    in_mask: torch.Tensor
    pair_i: torch.Tensor
    pair_j: torch.Tensor
    pair_d: torch.Tensor
    pair_mask: torch.Tensor
    neg_dst: torch.Tensor
    neg_src: torch.Tensor
    tgt_in: torch.Tensor
    tgt_out: torch.Tensor
    tgt_mask: torch.Tensor
    refs: list[str]

    def to(self, device: torch.device) -> "Batch":
        return Batch(**{
            k: (v.to(device) if torch.is_tensor(v) else v)
            for k, v in self.__dict__.items()
        })


def collate(
    examples: list[Example],
    max_src_len: int,
    max_tgt_len: int,
    rng: random.Random | None = None,
) -> Batch:

    rng = rng or random
    B = len(examples)
    S = max_src_len
    T = max_tgt_len
    M = max_src_len

    src      = torch.zeros(B, S, dtype=torch.long)
    src_lens = torch.zeros(B,    dtype=torch.long)
    edge_lab = torch.zeros(B, M, dtype=torch.long)
    edge_src = torch.zeros(B, M, dtype=torch.long)
    edge_dst = torch.zeros(B, M, dtype=torch.long)
    edge_lens = torch.zeros(B,   dtype=torch.long)
    out_mask = torch.zeros(B, S, M, dtype=torch.bool)
    in_mask  = torch.zeros(B, S, M, dtype=torch.bool)
    neg_dst  = torch.zeros(B, M, dtype=torch.long)
    neg_src  = torch.zeros(B, M, dtype=torch.long)
    tgt_in   = torch.full((B, T), PAD_ID, dtype=torch.long)
    tgt_out  = torch.full((B, T), PAD_ID, dtype=torch.long)
    tgt_mask = torch.zeros(B, T, dtype=torch.float32)

    pair_i    = torch.zeros(B, S, dtype=torch.long)
    pair_j    = torch.zeros(B, S, dtype=torch.long)
    pair_d    = torch.zeros(B, S, dtype=torch.long)
    pair_mask = torch.zeros(B, S, dtype=torch.float32)

    refs: list[str] = []

    for b, ex in enumerate(examples):
        x = ex.src_ids[:S - 1]
        y = ex.tgt_ids[:T - 2]
        edges = [e for e in ex.edges
                 if e[1] < S - 1 and e[2] < S - 1][:M]

        lx = len(x)
        ly = len(y)
        le = len(edges)
        src_lens[b] = lx
        edge_lens[b] = le
        src[b, :lx] = torch.tensor(x, dtype=torch.long)

        tgt_in[b, 0] = GO_ID
        if ly > 0:
            tgt_in[b, 1:1 + ly] = torch.tensor(y, dtype=torch.long)
            tgt_out[b, :ly] = torch.tensor(y, dtype=torch.long)
        tgt_out[b, ly] = EOS_ID
        tgt_mask[b, :ly + 1] = 1.0

        for m, (lab, u, v) in enumerate(edges):
            edge_lab[b, m] = lab
            edge_src[b, m] = u
            edge_dst[b, m] = v
            out_mask[b, u, m] = True
            in_mask[b, v, m]  = True
            nd = rng.randrange(max(lx, 1))
            if nd == v: nd = (nd + 1) % max(lx, 1)
            ns = rng.randrange(max(lx, 1))
            if ns == u: ns = (ns + 1) % max(lx, 1)
            neg_dst[b, m] = nd
            neg_src[b, m] = ns

        if lx > 0:
            dmat = floyd_warshall(lx, edges, max_steps=S)
            for p in range(lx):
                i = rng.randrange(lx)
                j = rng.randrange(lx)
                pair_i[b, p] = i
                pair_j[b, p] = j
                pair_d[b, p] = dmat[i][j]
            pair_mask[b, :lx] = 1.0

        refs.append(ex.ref)

    return Batch(
        src=src, src_lens=src_lens,
        edge_label=edge_lab, edge_src=edge_src, edge_dst=edge_dst,
        edge_lens=edge_lens, out_mask=out_mask, in_mask=in_mask,
        pair_i=pair_i, pair_j=pair_j, pair_d=pair_d, pair_mask=pair_mask,
        neg_dst=neg_dst, neg_src=neg_src,
        tgt_in=tgt_in, tgt_out=tgt_out, tgt_mask=tgt_mask,
        refs=refs,
    )


def iterate_batches(
    examples: list[Example],
    batch_size: int,
    max_src_len: int,
    max_tgt_len: int,
    shuffle: bool = True,
    seed: int = 0,
) -> Iterable[Batch]:
    rng = random.Random(seed)
    order = list(range(len(examples)))
    if shuffle:
        rng.shuffle(order)
    for start in range(0, len(order), batch_size):
        chunk = [examples[i] for i in order[start:start + batch_size]]
        if len(chunk) < batch_size:
            continue
        yield collate(chunk, max_src_len, max_tgt_len, rng)
