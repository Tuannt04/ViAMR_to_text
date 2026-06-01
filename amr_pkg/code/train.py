from __future__ import annotations

import argparse
import logging
import math
import os
import random
import time
from pathlib import Path

from tqdm import tqdm

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import Adam

from data import PAD_ID, iterate_batches, load_vocab, read_examples
from model import GraphTransformer
from model.graph_transformer import GTConfig


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=str, default="../data")
    p.add_argument("--ckpt_dir", type=str, default="ckpt")
    p.add_argument("--word_vocab", type=str, default="../data/vocab_16500")
    p.add_argument("--edge_vocab", type=str, default="../data/evocab")
    p.add_argument("--glove_path", type=str, default="../data/amr_vector.txt",
                   help="word2vec-format pretrained vectors; pass empty to skip")
    p.add_argument("--dim", type=int, default=512)
    p.add_argument("--word_emb_dim", type=int, default=300)
    p.add_argument("--enc_layers", type=int, default=6)
    p.add_argument("--dec_layers", type=int, default=6)
    p.add_argument("--num_heads", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--label_smoothing", type=float, default=0.1)
    p.add_argument("--max_src_len", type=int, default=50)
    p.add_argument("--max_tgt_len", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--peak_lr", type=float, default=2e-4)
    p.add_argument("--warmup", type=int, default=6000)
    p.add_argument("--max_steps", type=int, default=150_000)
    p.add_argument("--eval_every", type=int, default=2000)
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--smoke", action="store_true",
                   help="Tiny config, no GloVe, single eval pass — for the 10-sample data dir.")
    p.add_argument("--bf16", action="store_true",
                   help="Use bfloat16 mixed precision (recommended on Ampere/Ada GPUs).")
    p.add_argument("--resume", type=str, default="",
                   help="Resume from a checkpoint .pt — re-uses its model + step counter.")
    p.add_argument("--patience", type=int, default=0,
                   help="Early stop after N consecutive evals without val_loss improvement. "
                        "0 = disabled.")
    p.add_argument("--min_delta", type=float, default=0.0,
                   help="Minimum val_loss decrease to count as improvement (default 0).")
    return p.parse_args()


def noam_lr(step: int, dim: int, warmup: int, peak: float) -> float:
    """Vaswani-2017 Noam schedule, normalized so the peak equals `peak`.
    The vanilla form gives lr = d^-0.5 * min(s^-0.5, s * warmup^-1.5);
    we rescale so its maximum equals `peak` for easier hyperparam handling.
    """
    s = max(1, step)
    raw = (dim ** -0.5) * min(s ** -0.5, s * (warmup ** -1.5))
    raw_peak = (dim ** -0.5) * (warmup ** -0.5)
    return peak * raw / raw_peak


def load_glove_init(glove_path: str, word_vocab: list[str], dim: int) -> torch.Tensor | None:
    """Load word2vec/Glove text format. First line `<vocab_size> <dim>`."""
    if not glove_path or not Path(glove_path).exists():
        return None
    vectors: dict[str, np.ndarray] = {}
    with open(glove_path, encoding="utf-8") as f:
        first = f.readline().strip().split()
        if len(first) == 2:
            dim = int(first[1])
        else:
            f.seek(0)
        for line in f:
            parts = line.rstrip("\n").split(" ")
            if len(parts) != dim + 1:
                continue
            vectors[parts[0]] = np.asarray(parts[1:], dtype=np.float32)
    arr = np.zeros((len(word_vocab), dim), dtype=np.float32)
    hit = 0
    for i, w in enumerate(word_vocab):
        v = vectors.get(w)
        if v is None:
            v = vectors.get(w.lower())
        if v is None:
            arr[i] = (np.random.random(dim).astype(np.float32) * 0.1) - 0.05
        else:
            arr[i] = v
            hit += 1
    print(f"  GloVe init: {hit}/{len(word_vocab)} hits")
    return torch.from_numpy(arr)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    Path(args.ckpt_dir).mkdir(parents=True, exist_ok=True)

    log_path = Path(args.ckpt_dir) / "train.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.FileHandler(log_path),
            logging.StreamHandler(),
        ],
    )
    log = logging.getLogger()

    # Vocabs
    wvocab, wrev = load_vocab(args.word_vocab)
    evocab, _ = load_vocab(args.edge_vocab)

    log.info(f"  word vocab: {len(wvocab)}   edge vocab: {len(evocab)}")

    # Data
    log.info("Loading data...")
    train_ex = read_examples(
        f"{args.data_dir}/train.src", f"{args.data_dir}/train.tgt",
        f"{args.data_dir}/train.edge", wvocab, evocab,
        args.max_src_len, args.max_tgt_len,
    )
    val_ex = read_examples(
        f"{args.data_dir}/valid.src", f"{args.data_dir}/valid.tgt",
        f"{args.data_dir}/valid.edge", wvocab, evocab,
        args.max_src_len, args.max_tgt_len,
    )
    log.info(f"  train: {len(train_ex)}   val: {len(val_ex)}")

    if len(train_ex) < args.batch_size:
        log.info("  Train set smaller than batch_size — falling back to batch_size=len(train_ex)")
        args.batch_size = max(1, len(train_ex))

    # Model
    init_emb = None
    if not args.smoke:
        init_emb = load_glove_init(args.glove_path, wrev, args.word_emb_dim)
        if init_emb is not None:
            args.word_emb_dim = init_emb.shape[1]
    log.info(f"args: {vars(args)}")
    cfg = GTConfig(
        word_vocab_size=len(wvocab),
        edge_vocab_size=len(evocab),
        word_emb_dim=args.word_emb_dim,
        dim=args.dim,
        num_heads=args.num_heads,
        enc_layers=args.enc_layers,
        dec_layers=args.dec_layers,
        dropout=args.dropout,
        max_src_len=args.max_src_len,
        max_tgt_len=args.max_tgt_len,
        label_smoothing=args.label_smoothing,
    )
    model = GraphTransformer(cfg, init_embeddings=init_emb).to(args.device)

    n_params = sum(p.numel() for p in model.parameters())
    log.info(f"  model params: {n_params/1e6:.1f}M")

    optim = Adam(model.parameters(), lr=args.peak_lr, betas=(0.9, 0.98), eps=1e-9)

    step = 0
    best_val = float("inf")
    if args.resume:
        ck = torch.load(args.resume, map_location=args.device, weights_only=False)
        model.load_state_dict(ck["model"])
        if "optim" in ck:
            optim.load_state_dict(ck["optim"])
        step = int(ck.get("step", 0))

        best_val = float(ck.get("val_loss", best_val))
        log.info(f"  resumed from {args.resume} at step {step}, best_val={best_val:.3f}")

    log_buf = {"loss": 0.0, "l_g": 0.0, "l_l": 0.0, "l_d": 0.0}
    log_n = 0
    no_improve = 0
    should_stop = False

    pbar = tqdm(total=args.max_steps, initial=step, unit="step",
                dynamic_ncols=True, desc="train")

    while step < args.max_steps and not should_stop:
        for batch in iterate_batches(
            train_ex, args.batch_size, args.max_src_len, args.max_tgt_len,
            shuffle=True, seed=args.seed + step,
        ):
            step += 1
            batch = batch.to(torch.device(args.device))
            model.train()

            lr = noam_lr(step, args.dim, args.warmup, args.peak_lr)
            for g in optim.param_groups:
                g["lr"] = lr

            optim.zero_grad()
            if args.bf16 and args.device == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    out = model(batch)
                    losses = model.compute_loss(batch, out)
            else:
                out = model(batch)
                losses = model.compute_loss(batch, out)
            losses["loss"].backward()
            optim.step()

            for k in log_buf:
                log_buf[k] += float(losses[k].detach() if k == "loss" else losses[k])
            log_n += 1
            pbar.update(1)

            if step % args.log_every == 0:
                avg = {k: v / log_n for k, v in log_buf.items()}
                log_buf = {k: 0.0 for k in log_buf}
                log_n = 0
                pbar.set_postfix(
                    loss=f"{avg['loss']:.3f}",
                    l_g=f"{avg['l_g']:.3f}",
                    l_l=f"{avg['l_l']:.3f}",
                    l_d=f"{avg['l_d']:.3f}",
                    lr=f"{lr:.2e}",
                )
                log.info(
                    f"step {step:6d}  lr {lr:.2e}  loss {avg['loss']:.3f} "
                    f"(l_g {avg['l_g']:.3f}  l_l {avg['l_l']:.3f}  l_d {avg['l_d']:.3f})"
                )

            if step % args.eval_every == 0 or args.smoke:
                model.eval()
                val_loss = 0.0
                val_n = 0
                with torch.no_grad():
                    for vb in iterate_batches(
                        val_ex, args.batch_size, args.max_src_len, args.max_tgt_len,
                        shuffle=False, seed=0,
                    ):
                        vb = vb.to(torch.device(args.device))
                        vout = model(vb)
                        log_probs = vout["probs"].clamp_min(1e-12).log()
                        nll = F.nll_loss(
                            log_probs.transpose(1, 2),
                            vb.tgt_out,
                            ignore_index=PAD_ID,
                            reduction="sum",
                        )
                        val_loss += float(nll)
                        val_n += int(vb.tgt_mask.sum())
                if val_n > 0:
                    val_loss /= val_n
                    val_ppl = math.exp(min(val_loss, 30))
                    improved = val_loss < best_val - args.min_delta
                    msg = (
                        f"  ↳ step {step}  val loss {val_loss:.3f}  ppl {val_ppl:.2f}"
                        f"  best {best_val:.3f}  no_improve {no_improve}"
                        f"{'  ↑' if improved else ''}"
                    )
                    pbar.write(msg)
                    log.info(msg)
                    if improved:
                        best_val = val_loss
                        no_improve = 0
                        torch.save(
                            {"model": model.state_dict(),
                             "optim": optim.state_dict(),
                             "cfg": cfg.__dict__,
                             "step": step,
                             "val_loss": val_loss},
                            f"{args.ckpt_dir}/best.pt",
                        )
                        pbar.write("     saved best.pt")
                        log.info("     saved best.pt")
                    else:
                        no_improve += 1
                        if args.patience > 0 and no_improve >= args.patience:
                            msg = (f"  early stop: {no_improve} evals without improvement "
                                   f">= patience={args.patience}")
                            pbar.write(msg)
                            log.info(msg)
                            should_stop = True
                if args.smoke:
                    pbar.write("smoke test complete")
                    log.info("smoke test complete")
                    pbar.close()
                    return
            if step >= args.max_steps or should_stop:
                break

    pbar.close()
    torch.save({"model": model.state_dict(), "optim": optim.state_dict(),
                "cfg": cfg.__dict__, "step": step},
               f"{args.ckpt_dir}/last.pt")


if __name__ == "__main__":
    main()
