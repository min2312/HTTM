# Đồ án Cuối kỳ — Tái lập Thực nghiệm CLIP (`arXiv:2103.00020`)

## Thông tin Học phần & Nhóm thực hiện

- **Tên học phần:** Hệ Thống Thông Minh
- **Nhóm lớp học phần:** HTTM 22.15
- **Tên đề tài (bài báo):** *Learning Transferable Visual Models From Natural Language Supervision* — CLIP (Radford et al., 2021, [`arXiv:2103.00020`](https://arxiv.org/abs/2103.00020)), tiếp nối bài cơ sở ConVIRT (`arXiv:2010.00747`)
- **Báo cáo đồ án:** [docs/Bao_cao_CLIP_NguyenQuangMinh_DuongCongRin.docx](docs/Bao_cao_CLIP_NguyenQuangMinh_DuongCongRin.docx)

### Danh sách thành viên nhóm

| STT | Họ và tên | MSSV | GitHub ID |
|---|---|---|---|
| 1 | Nguyễn Quang Minh | `102220329` | [@min2312](https://github.com/min2312) |
| 2 | Dương Công Rin | `102220337` | [@DUONGCONGRIN](https://github.com/DUONGCONGRIN) |

---

## Tổng quan thiết kế (1 source, 3 cấu hình thực nghiệm)

Mã nguồn giữ nguyên thuật toán cốt lõi của bài báo CLIP (hàm mất mát tương phản đối xứng, nhiệt độ $\tau$ học được, kiến trúc Modified ResNet-50 / ViT và Causal Text Transformer) ở độ phân giải chuẩn `224×224` cho Google Colab T4:

1. **Kịch bản 1 (`--preset standard` — Web-scale 200k from-scratch):** Huấn luyện từ đầu trên 200.000 cặp ảnh–chú thích (`CC3M 80k + CC12M 80k + MS COCO 2017 train2017 40k`), 32 epochs; đối chiếu Zero-Shot Classification (Bảng 11), Linear Probe (Bảng 10), Image–Text Retrieval trên MSCOCO 5k (Bảng 13), đối chứng Bag-of-Words (Hình 2), và đánh giá Imagenette đã lọc trùng lặp bằng dHash 64-bit.
2. **Kịch bản 2 (`--preset coco10` — COCO 10 lớp đối chứng):** Huấn luyện từ đầu trên ~28.386 ảnh đơn nhãn sạch 10 lớp COCO (`~141.930` cặp) để kiểm chứng đầy đủ các hiện tượng cốt lõi của CLIP: BoW vs. Contrastive (TN1), Modified ResNet-50 vs. ViT (TN2), Prompt Engineering 3 mức (TN3), Few-Shot Linear Probe (TN4), Natural Distribution Shift sang STL-10 & CIFAR-10 (TN5), và ma trận tương đồng / truy xuất (TN6).
3. **Mở rộng LiT (`--preset lit` — Locked-image Tuning trên cùng 200k):** Khóa bộ mã hóa ảnh ResNet-50 pretrained ImageNet (`IMAGENET1K_V2`, 2048-d) và huấn luyện Text Transformer + lớp chiếu tuyến tính trong 15 epochs (batch 512).

---

## Kết quả thực nghiệm chính

### Bảng A — Zero-Shot & Linear Probe trên 7 bộ chuẩn (đối chiếu Bảng 10 & Bảng 11)

| Dataset | Scratch 200k ZS Top-1 | Scratch 200k LP | LiT 200k ZS Top-1 | LiT 200k ZS Top-5 | Paper RN50 ZS (400M) | Paper RN50 LP (400M) |
|---|---:|---:|---:|---:|---:|---:|
| **STL-10** | 57.03% | 78.74% | **88.69%** | 99.89% | 94.3% | 96.6% |
| **CIFAR-10** | 24.14% | 61.36% | **68.33%** | 97.15% | 75.6% | 88.7% |
| **CIFAR-100** | 2.64% | 38.05% | **29.92%** | 54.84% | 41.6% | 70.3% |
| **Food-101** | 3.71% | 39.32% | **9.82%** | 26.01% | 81.1% | 86.4% |
| **Oxford Pets** | 3.90% | 40.67% | **14.01%** | 31.86% | 85.4% | 88.2% |
| **Flowers102** | 1.69% | 54.33% | **2.29%** | 10.44% | 65.9% | 96.1% |
| **Imagenette (lọc dHash)** | 32.75% | 87.84% | **60.05%** | 88.97% | — | — |

- Đối chứng **Bag-of-Words ResNet-50** trên cùng 200k dữ liệu (CIFAR-10 Zero-Shot): `14.87%` (thấp hơn CLIP `24.14%`, đúng xu hướng Mục 2.3 & Hình 2).
- Kịch bản đối chứng **COCO 10 lớp** (train từ đầu): CLIP Modified RN50 đạt **76.2%** Zero-Shot trên tập kiểm thử `val2017` chưa từng thấy.

### Bảng B — Image–Text Retrieval trên MSCOCO 5k (`val2017`, đối chiếu Bảng 13)

| Hướng truy xuất | Scratch 200k (R@1 / R@5 / R@10) | LiT 200k (R@1 / R@5 / R@10) | Paper Best CLIP (R@1 / R@5 / R@10) |
|---|---|---|---|
| **Text Retrieval (I→T)** | 4.14% / 14.60% / 23.20% | **17.14% / 39.48% / 52.48%** | 58.4% / 81.5% / 88.1% |
| **Image Retrieval (T→I)** | 3.51% / 12.02% / 19.37% | **10.72% / 28.80% / 40.90%** | 37.8% / 62.4% / 72.2% |

---

## Cấu trúc mã nguồn

| File / Thư mục | Vai trò |
|---|---|
| `config.py` | Cấu hình preset (`standard`, `coco10`, `lit`, `large`), tỷ lệ mô hình (`compact`, `full_paper`), đường dẫn |
| `utils.py` | Seed, đọc/ghi JSON, lưu checkpoint nguyên tử, gắn Google Drive |
| `data_pool.py` | Tải shard CC3M/CC12M, tiền xử lý ảnh, nạp pool |
| `text_tokenizer.py` | Byte-level BPE chữ thường, mã hoá chú thích |
| `prompts.py` | Bộ 80 mẫu câu OpenAI, 3 mức prompt §3.1.4, prompt chuyên biệt từng tập, bảng tham chiếu paper |
| `splits.py` | Chia tập train/val, tập rộng/hẹp theo chủ đề (`people`/`animals`), lấy mẫu few-shot |
| `eval_data.py` | Nạp bộ đánh giá Zero-Shot, MSCOCO 5k / Flickr30k Retrieval, COCO 10 lớp & Distribution Shift |
| `models.py` | Kiến trúc chuẩn CLIP: Modified ResNet-50, ViT, Text Transformer, CLIP, Bag-of-Words, Transformer LM |
| `train.py` | Vòng huấn luyện có checkpoint nguyên tử/resume, tiền xử lý GPU (`roi_align`), AdamW + Cosine schedule |
| `evaluate.py` | Đánh giá Zero-Shot, Prompt Engineering, Linear Probe, Few-Shot, Retrieval, Distribution Shift và Imagenette (lọc trùng dHash) |
| `coco10_pipeline.py` | Pipeline huấn luyện và đánh giá đầy đủ TN1–TN6 cho Kịch bản 2 (COCO 10 lớp đối chứng) |
| `lit_train.py` | Huấn luyện & đánh giá mở rộng LiT (Locked-image Tuning, khóa ResNet-50 ImageNet + train Text Encoder) |
| `report.py` | In bảng đối chiếu paper CLIP (Bảng 10, 11, 13) và vẽ biểu đồ thực nghiệm |
| `export_onnx.py` | Xuất CLIP / LiT sang ONNX opset 14 (không ArgMax), kiểm chứng ONNX Runtime và đóng gói ZIP cho web demo |
| `demo.html` | Giao diện Web Demo chạy hoàn toàn trên trình duyệt (ONNX Runtime Web + JSZip) với 2 chế độ: Ảnh → Label & Text → Xếp hạng ảnh |
| `docs/` | Báo cáo đồ án cuối kỳ (`Bao_cao_CLIP_NguyenQuangMinh_DuongCongRin.docx`) |
| `main.py` | Điểm vào, chạy từng stage (`data`, `splits`, `eval_data`, `train`, `evaluate`, `report`) cho cả 3 cấu hình |

## Cài đặt & Chạy

```bash
pip install -r requirements.txt

# Kịch bản 1: Web-scale 200k (CC3M + CC12M + COCO)
python main.py --preset standard --stage all

# Kịch bản 2: COCO 10 lớp đối chứng
python main.py --preset coco10 --stage all

# Mở rộng LiT (Locked-image Tuning trên cùng 200k)
python main.py --preset lit --stage all

# Xuất gói ONNX ZIP cho Web Demo (demo.html)
python export_onnx.py --preset lit --mode lit --ckpt path/to/lit_best.pt --tokenizer path/to/bpe_tokenizer.json --out clip_lit_demo.zip
```

### Chạy Web Demo offline (`demo.html`)

1. Mở trực tiếp file [demo.html](demo.html) bằng trình duyệt (Chrome/Edge).
2. Tải lên file `.zip` đã xuất từ `export_onnx.py` (chứa `image_encoder.onnx`, `text_encoder.onnx`, `meta.json` và 20 ảnh kiểm chứng `samples/`).
3. Trải nghiệm trực tiếp 2 chế độ: **Phân loại Zero-Shot (Ảnh → Nhãn)** và **Truy xuất chéo (Văn bản → Xếp hạng ảnh)**.

## Tiến độ

- [x] Stage `data`: tải dữ liệu, tokenizer
- [x] Bộ đánh giá, chia tập rộng/hẹp/val/few-shot, bộ prompt 80 mẫu OpenAI & prompt theo miền
- [x] Mô hình CLIP (Modified ResNet-50, ViT), Bag-of-Words, Transformer LM
- [x] Kịch bản 1 (Web-scale 200k): huấn luyện có checkpoint, tiền xử lý GPU, đánh giá & báo cáo
- [x] Kịch bản 2 (COCO 10 lớp đối chứng): huấn luyện RN50/ViT/BoW và đánh giá TN1–TN6
- [x] Mở rộng LiT (Locked-image Tuning trên cùng 200k)
- [x] Xuất ONNX (`export_onnx.py`), Web Demo (`demo.html`), báo cáo (`docs/`) và cập nhật kết quả hoàn thiện trong `README.md`
