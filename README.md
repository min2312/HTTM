# Đồ án Cuối kỳ — Tái lập Thực nghiệm CLIP (`arXiv:2103.00020`)

## Thông tin Học phần & Nhóm thực hiện

- **Tên học phần:** Hệ Thống Thông Minh
- **Nhóm lớp học phần:** HTTM 22.15
- **Tên đề tài (bài báo):** *Learning Transferable Visual Models From Natural Language Supervision* — CLIP (Radford et al., 2021, [`arXiv:2103.00020`](https://arxiv.org/abs/2103.00020)), tiếp nối bài cơ sở ConVIRT (`arXiv:2010.00747`)

### Danh sách thành viên nhóm

| STT | Họ và tên | MSSV | GitHub ID |
|---|---|---|---|
| 1 | Nguyễn Quang Minh | `102220329` | [@min2312](https://github.com/min2312) |
| 2 | Dương Công Rin | `102220337` | [@DUONGCONGRIN](https://github.com/DUONGCONGRIN) |

---

## Tổng quan thiết kế (1 source, 2 kịch bản thực nghiệm)

Mã nguồn giữ nguyên thuật toán cốt lõi của bài báo CLIP (hàm mất mát tương phản đối xứng, nhiệt độ $\tau$ học được, kiến trúc Modified ResNet-50 / ViT và Causal Text Transformer) ở độ phân giải chuẩn `224×224` cho Google Colab T4, hỗ trợ thống nhất 2 kịch bản:

1. **Kịch bản 1 (`--preset standard` — Web-scale 200k from-scratch):** Huấn luyện từ đầu trên 200.000 cặp ảnh–chú thích (`CC3M 80k + CC12M 80k + MS COCO 2017 train2017 40k`), 32 epochs; đối chiếu Zero-Shot Classification (Bảng 11), Linear Probe (Bảng 10), Image–Text Retrieval trên MSCOCO 5k / Flickr30k (Bảng 13), dịch chuyển phân phối `CIFAR-10 → STL-10`, đối chứng Bag-of-Words (Hình 2), và đánh giá Imagenette đã lọc trùng lặp bằng dHash 64-bit.
2. **Kịch bản 2 (`--preset coco10` — COCO 10 lớp đối chứng):** Huấn luyện từ đầu trên ~28.386 ảnh đơn nhãn sạch 10 lớp COCO (`~141.930` cặp) để kiểm chứng đầy đủ các hiện tượng cốt lõi của CLIP: BoW vs. Contrastive (TN1), Modified ResNet-50 vs. ViT (TN2), Prompt Engineering 3 mức (TN3), Few-Shot Linear Probe (TN4), Natural Distribution Shift sang STL-10 & CIFAR-10 (TN5), và ma trận tương đồng / truy xuất (TN6).
3. **Mở rộng LiT (`--preset lit` — Locked-image Tuning trên cùng 200k):** Khóa bộ mã hóa ảnh ResNet-50 pretrained ImageNet (`IMAGENET1K_V2`, 2048-d) và huấn luyện Text Transformer + lớp chiếu tuyến tính trong 15 epochs (batch 512), nâng Zero-Shot STL-10 từ `57.03% → 88.69%`, CIFAR-10 từ `24.14% → 68.33%`, Imagenette từ `32.75% → 60.05%` và MSCOCO 5k Text R@1 từ `4.14% → 17.14%`.

## Cấu trúc mã nguồn

| File | Vai trò |
|---|---|
| `config.py` | Cấu hình preset (`standard`, `coco10`, `large`), tỷ lệ mô hình (`compact`, `full_paper`), đường dẫn |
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
| `main.py` | Điểm vào, chạy từng stage (`data`, `splits`, `eval_data`, `train`, `evaluate`, `report`) cho cả 2 kịch bản |

## Cài đặt

```bash
pip install -r requirements.txt
```

## Chạy

```bash
# Kịch bản 1: Web-scale 200k (CC3M + CC12M + COCO)
python main.py --preset standard --stage all

# Kịch bản 2: COCO 10 lớp đối chứng
python main.py --preset coco10 --stage all

# Mở rộng LiT (Locked-image Tuning trên cùng 200k)
python main.py --preset lit --stage all
```

Có thể chạy riêng từng stage bằng `--stage data|splits|eval_data|train|evaluate|report` và đổi thư mục lưu bằng biến môi trường `CLIP_ROOT`.

## Tiến độ

- [x] Stage `data`: tải dữ liệu, tokenizer
- [x] Bộ đánh giá, chia tập rộng/hẹp/val/few-shot, bộ prompt 80 mẫu OpenAI & prompt theo miền
- [x] Mô hình CLIP (Modified ResNet-50, ViT), Bag-of-Words, Transformer LM
- [x] Kịch bản 1 (Web-scale 200k): huấn luyện có checkpoint, tiền xử lý GPU, đánh giá & báo cáo
- [x] Kịch bản 2 (COCO 10 lớp đối chứng): huấn luyện RN50/ViT/BoW và đánh giá TN1–TN6
- [ ] Xuất ONNX, Demo HTML và tài liệu hoàn thiện (`demo.html`, `docs/`, `export_onnx.py`)
