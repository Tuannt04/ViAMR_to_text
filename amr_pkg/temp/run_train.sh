#!/bin/bash

set -e
cd "$(dirname "$0")"

DATASET="${1:-viamr_vlsp}"
shift 2>/dev/null || true

DATA="data/${DATASET}"
CKPT="code/ckpt_${DATASET}"

python3 code/train.py \
  --data_dir="${DATA}" \
  --word_vocab="${DATA}/vocab" \
  --edge_vocab="${DATA}/evocab" \
  --glove_path="${DATA}/phobert_emb.txt" \
  --ckpt_dir="${CKPT}" \
  --dim=512 \
  --word_emb_dim=768 \
  --enc_layers=6 \
  --dec_layers=6 \
  --num_heads=8 \
  --dropout=0.3 \
  --label_smoothing=0.1 \
  --batch_size=64 \
  --warmup=4000 \
  --max_steps=80000 \
  --patience=20 \
  --device=cuda \
  "$@"
