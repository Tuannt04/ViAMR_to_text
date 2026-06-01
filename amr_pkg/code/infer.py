from __future__ import annotations

import argparse
import math
from pathlib import Path

import nltk
import sacrebleu
import torch

from data import EOS_ID, GO_ID, PAD_ID, UNK_ID, iterate_batches, load_vocab, read_examples
from model import GraphTransformer
from model.graph_transformer import GTConfig


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--data_dir", type=str, default="../data")
    p.add_argument("--word_vocab", type=str, default="../data/vocab_16500")
    p.add_argument("--edge_vocab", type=str, default="../data/evocab")
    p.add_argument("--split", type=str, default="test")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--beam", type=int, default=5)
    p.add_argument("--max_len", type=int, default=50)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=str, default="predictions.txt")
    p.add_argument("--ref_out", type=str, default="references.txt")
    p.add_argument("--no_repeat_ngram_size", type=int, default=4,
                   help="Block n-grams from repeating (0=disabled)")
    return p.parse_args()


def _banned_tokens(ys: torch.Tensor, t: int, n: int) -> list[list[int]]:
    """For each sequence, collect tokens that would extend a repeated n-gram."""
    BK = ys.shape[0]
    banned: list[list[int]] = [[] for _ in range(BK)]
    if t + 1 < n:
        return banned
    prefix_start = t - n + 2
    for bk in range(BK):
        prefix = ys[bk, prefix_start: t + 1].tolist()
        for pos in range(t - n + 1):
            if ys[bk, pos: pos + n - 1].tolist() == prefix:
                banned[bk].append(int(ys[bk, pos + n - 1].item()))
    return banned


@torch.no_grad()
def beam_search(model: GraphTransformer, batch, beam: int, max_len: int,
                no_repeat_ngram_size: int = 4):

    device = batch.src.device
    memory = model.encode(batch)
    B = memory.shape[0]
    S = memory.shape[1]
    V = model.cfg.word_vocab_size

    mem = memory.unsqueeze(1).expand(-1, beam, -1, -1).reshape(B * beam, S, -1)
    src = batch.src.unsqueeze(1).expand(-1, beam, -1).reshape(B * beam, S)
    src_lens = batch.src_lens.unsqueeze(1).expand(-1, beam).reshape(B * beam)

    ys = torch.full((B * beam, max_len), PAD_ID, dtype=torch.long, device=device)
    ys[:, 0] = GO_ID
    align = torch.zeros(B * beam, max_len, dtype=torch.long, device=device)
    log_probs = torch.zeros(B, beam, device=device)
    log_probs[:, 1:] = float("-inf")
    log_probs = log_probs.view(B * beam)

    finished = torch.zeros(B * beam, dtype=torch.bool, device=device)

    class _MB:
        pass

    for t in range(max_len - 1):
        T = t + 1
        mb = _MB()
        mb.tgt_in = ys[:, :T]
        mb.src = src
        mb.src_lens = src_lens
        probs, attn_w, _ = model.decode(mb, mem)
        last = probs[:, -1, :].clamp_min(1e-12).log()
        attn_last = attn_w[:, -1, :]
        if finished.any():
            pad_only = torch.full_like(last, float("-inf"))
            pad_only[:, PAD_ID] = 0.0
            last = torch.where(finished.unsqueeze(-1), pad_only, last)

        # Block repeated n-grams.
        if no_repeat_ngram_size > 0:
            for bk, ban_list in enumerate(_banned_tokens(ys, t, no_repeat_ngram_size)):
                for tok in ban_list:
                    last[bk, tok] = float("-inf")

        scores = log_probs.unsqueeze(-1) + last
        scores = scores.view(B, beam * V)
        topk_scores, topk_idx = scores.topk(beam, dim=-1)
        beam_id = topk_idx // V
        token_id = topk_idx % V

        # Re-gather sequences from chosen beam predecessors.
        flat_offset = (torch.arange(B, device=device) * beam).unsqueeze(-1)
        prev = (flat_offset + beam_id).view(-1)
        ys = ys[prev].clone()
        align = align[prev].clone()
        ys[:, t + 1] = token_id.view(-1)
        align[:, t] = attn_last[prev].argmax(dim=-1)
        log_probs = topk_scores.view(-1)

        finished = finished[prev] | (ys[:, t + 1] == EOS_ID)
        if finished.view(B, beam).all(dim=-1).all():
            break

    log_probs = log_probs.view(B, beam)
    best = log_probs.argmax(dim=-1)
    best_idx = torch.arange(B, device=device) * beam + best
    return ys[best_idx], align[best_idx]


def detok(ids, rev_vocab, align, src_tokens) -> str:
    out = []
    for t, w_id in enumerate(ids[1:].tolist()):
        if w_id == EOS_ID or w_id == PAD_ID:
            break
        if w_id == UNK_ID:
            ap = align[t].item() if t < len(align) else 0
            if ap < len(src_tokens):
                out.append(src_tokens[ap])
        else:
            out.append(rev_vocab[w_id])
    return " ".join(out)


def main():
    args = parse_args()

    wvocab, wrev = load_vocab(args.word_vocab)
    evocab, _ = load_vocab(args.edge_vocab)

    examples = read_examples(
        f"{args.data_dir}/{args.split}.src",
        f"{args.data_dir}/{args.split}.tgt",
        f"{args.data_dir}/{args.split}.edge",
        wvocab, evocab, args.max_len, args.max_len,
    )
    print(f"  {args.split}: {len(examples)} examples")

    state = torch.load(args.ckpt, map_location=args.device, weights_only=False)
    cfg = GTConfig(**state["cfg"])
    model = GraphTransformer(cfg).to(args.device)
    sd = state["model"]
    model.load_state_dict(sd)
    model.eval()

    refs_all, hyps_all = [], []
    src_token_lookup = [ex.src_raw for ex in examples]

    idx = 0
    for batch in iterate_batches(
        examples, args.batch_size, args.max_len, args.max_len,
        shuffle=False, seed=0,
    ):
        batch = batch.to(torch.device(args.device))
        ids, align = beam_search(model, batch, args.beam, args.max_len,
                                  no_repeat_ngram_size=args.no_repeat_ngram_size)
        for i in range(ids.shape[0]):
            src_tokens = src_token_lookup[idx]
            hyp = detok(ids[i], wrev, align[i], src_tokens)
            ref = examples[idx].ref
            hyps_all.append(hyp)
            refs_all.append(ref)
            idx += 1

    Path(args.out).write_text("\n".join(hyps_all) + "\n", encoding="utf-8")
    Path(args.ref_out).write_text("\n".join(refs_all) + "\n", encoding="utf-8")

    bleu  = sacrebleu.corpus_bleu(hyps_all, [refs_all])
    chrf  = sacrebleu.corpus_chrf(hyps_all, [refs_all], beta=2)

    meteor_scores = [
        nltk.translate.meteor_score.single_meteor_score(
            ref.split(), hyp.split()
        )
        for hyp, ref in zip(hyps_all, refs_all)
    ]
    meteor = sum(meteor_scores) / len(meteor_scores) * 100

    print(f"BLEU    = {bleu.score:.2f}")
    print(f"METEOR  = {meteor:.2f}")
    print(f"chrF++  = {chrf.score:.2f}")


if __name__ == "__main__":
    main()
