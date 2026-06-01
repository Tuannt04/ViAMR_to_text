# Dữ liệu:

- Tổng cộng **9,437 mẫu câu hoàn chỉnh** (bao gồm 7,550 mẫu huấn luyện, 944 mẫu phát triển và 943 mẫu kiểm thử).

- Đa dạng các chủ đề từ tin tức chính trị, văn hóa - xã hội, đời sống hằng ngày đến các văn bản thảo luận trực tuyến.

- Tích hợp **102 nhãn quan hệ đặc ngữ thuần Việt** nhằm đảm bảo tính chính xác cho các cấu trúc logic đích.

- Các từ phức, từ ghép tiếng Việt được đóng gói bằng dấu gạch dưới `_` thành một nút khái niệm thống nhất. Do đó, số từ trung bình bề mặt rất cao (25.30 từ/câu) nhưng số nút đồ thị được nén lại đáng kể (11.90 nút/câu).

---
## Kết quả

| Metric | Score |
|--------|-------|
| BLEU   | 28.94 |
| METEOR | 49.75 |
| chrF++ | 45.71 |

- Test set: 149 câu official VLSP (`ground_truth_public_test.txt`)
- Best checkpoint: step 5,500 · val PPL = 13.5 · dừng tại step 16,000

---

## Cấu trúc

```
amr_pkg/
├── code/
│   ├── train.py 
│   ├── infer.py
│   ├── data.py
│   ├── preprocess.py
│   ├── ckpt_viamr_vlsp/
│   └── model/
│       ├── graph_transformer.py
│       ├── encoder.py
│       ├── decoder.py
│       ├── recon_heads.py 
│       └── modules.py
├── data/
│   ├ viamr_vlsp/
│      ├── {train,valid,test}.{src,tgt,edge}
│      ├── vocab             # 14,008 tokens
│      ├── evocab            # 148 edge labels
│      └── phobert_emb.txt   # PhoBERT-base embedding init (768d)
│
├── temp/
│   ├── preprocess_viamr.py
│   ├── extract_phobert_emb.py
│   ├── run_train.sh
│   ├── run_infer.sh
│   └── run_preprocess.sh
├── README.md
└── requirements.txt
```

---

## Format dữ liệu

Mỗi example gồm 3 file song song:

| File    | Nội dung |
|---------|----------|
| `.src`  | Các node concept của AMR graph  |
| `.tgt`  | Câu tiếng Việt |
| `.edge` | cấu trúc cạnh đồ thị |

---

## Chạy nhanh

### Cài dependencies
```bash
pip install -r requirements.txt
```

### Inference
```bash
bash temp/run_infer.sh viamr_vlsp
```

### Train từ đầu
```bash
bash temp/run_train.sh viamr_vlsp 
```
---

## Hyperparameters

| Tham số | Giá trị | Ghi chú |
|---------|---------|---------|
| d_model | 512 | |
| word_emb_dim | 768 | PhoBERT-base init |
| enc_layers / dec_layers | 6 / 6 | |
| num_heads | 8 | |
| dropout | 0.3 | |
| label_smoothing | 0.1 | training only |
| warmup | 4,000 steps | Noam LR schedule |
| peak_lr | 2e-4 | |
| batch_size | 64 | |
| max_steps | 80,000 | early stop patience=20 |
| beam_size | 5 | |
| max_src/tgt_len | 50 | |

---

## Thay đổi
**Embedding init**: PhoBERT-base (vinai/phobert-base) 768d thay GloVe 300d

