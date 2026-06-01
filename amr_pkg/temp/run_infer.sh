#!/bin/bash

set -e
cd "$(dirname "$0")"

DATASET="${1:-viamr_vlsp}"
shift 2>/dev/null || true

DATA="data/${DATASET}"
CKPT="code/ckpt_${DATASET}"

python3 code/infer.py \
  --ckpt="${CKPT}/best.pt" \
  --data_dir="${DATA}" \
  --word_vocab="${DATA}/vocab" \
  --edge_vocab="${DATA}/evocab" \
  --split=test \
  --batch_size=32 \
  --beam=5 \
  --no_repeat_ngram_size=0 \
  --device=cuda \
  --out="${CKPT}/test_hyp.txt" \
  --ref_out="${CKPT}/test_ref.txt" \
  "$@"
