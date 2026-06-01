#!/bin/bash

set -e
cd "$(dirname "$0")"

# Mặc định nguồn dữ liệu xử lý từ kho ngữ liệu mở HuggingFace
SOURCE="${1:-huggingface}"

if [ "$SOURCE" = "huggingface" ]; then
    echo "=== Khởi chạy tiền xử lý kho dữ liệu từ HuggingFace ==="
    python3 preprocess_viamr.py \
      --output_dir data/viamr_vlsp \
      --min_valid 500 --seed 42

    echo "=== Trích xuất ma trận nhúng từ ngữ cảnh PhoBERT ==="
    python3 extract_phobert_emb.py \
      --vocab data/viamr_vlsp/vocab \
      --out data/viamr_vlsp/phobert_emb.txt \
      --device cuda
else
    echo "Định dạng không hợp lệ. Lệnh chuẩn: $0 [huggingface]"
    exit 1
fi