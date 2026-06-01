#!/usr/bin/env python3

import argparse
import sys
import numpy as np
import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModel

MODEL_NAME = "vinai/phobert-base"
SPECIALS = {"_PAD", "_GO", "_EOS", "_UNK"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--vocab", default="/workspace/amr_pkg/data/viamr/vocab")
    p.add_argument("--out", default="/workspace/amr_pkg/data/viamr/phobert_emb.txt")
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    words = Path(args.vocab).read_text(encoding="utf-8").strip().split("\n")
    print(f"Vocab size: {len(words)}")

    print(f"Loading {MODEL_NAME} ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).to(args.device)
    model.eval()

    DIM = model.config.hidden_size  # 768 for phobert-base
    print(f"PhoBERT hidden dim: {DIM}")

    emb_layer = model.embeddings.word_embeddings  # (vocab, 768)

    rng = np.random.default_rng(42)
    embeddings = np.zeros((len(words), DIM), dtype=np.float32)

    n_hit, n_miss = 0, 0
    with torch.no_grad():
        for i, word in enumerate(words):
            if word in SPECIALS:
                # keep zeros
                continue

            ids = tokenizer.encode(word, add_special_tokens=False)
            if not ids:
                embeddings[i] = rng.standard_normal(DIM).astype(np.float32) * 0.02
                n_miss += 1
                continue

            vecs = emb_layer(torch.tensor(ids).to(args.device))   # (T, 768)
            embeddings[i] = vecs.mean(0).cpu().numpy()
            n_hit += 1

    print(f"  PhoBERT coverage : {n_hit}/{len(words)} tokens ({100*n_hit/len(words):.1f}%)")
    print(f"  Random fallback  : {n_miss}")

    print(f"Writing {args.out} ...")
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(f"{len(words)} {DIM}\n")
        for word, vec in zip(words, embeddings):
            f.write(word + " " + " ".join(f"{v:.6f}" for v in vec) + "\n")

    print("Done.")


if __name__ == "__main__":
    main()
