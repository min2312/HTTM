# Tái lập CLIP (arXiv:2103.00020)

Đồ án nghiên cứu bài báo *Learning Transferable Visual Models From Natural Language Supervision* (CLIP), tiếp nối bài cơ sở ConVIRT (arXiv:2010.00747).

Mã nguồn được tổ chức thống nhất (**1 source, 2 kịch bản thực nghiệm**) ở độ phân giải chuẩn `224×224` cho Google Colab T4:

1. **Kịch bản 1 (`--preset standard` — Web-scale 200k):** Huấn luyện từ đầu trên 200.000 cặp ảnh–chú thích (`CC3M 80k + CC12M 80k + MS COCO 2017 train2017 40k`), 32 epochs; đối chiếu trực tiếp Zero-Shot Classification (Bảng 11), Linear Probe (Bảng 10) và Image–Text Retrieval trên MSCOCO 5k / Flickr30k (Bảng 13).
2. **Kịch bản 2 (`--preset coco10` — COCO 10 lớp đối chứng):** Huấn luyện từ đầu trên ~28.386 ảnh đơn nhãn sạch 10 lớp COCO (`~141.930` cặp) để kiểm chứng đầy đủ các hiện tượng cốt lõi của CLIP (BoW vs. Contrastive, RN50 vs. ViT, Prompt Engineering 3 mức, Few-Shot Linear Probe, Natural Distribution Shift sang STL-10 & CIFAR-10).

## Cấu trúc mã nguồn

| File | Vai trò |
|---|---|
| `config.py` | Cấu hình preset (`standard`, `coco10`, `large`), tỷ lệ mô hình (`compact`, `full_paper`), đường dẫn |
| `utils.py` | Seed, đọc/ghi JSON, lưu checkpoint nguyên tử, gắn Google Drive |
| `data_pool.py` | Tải shard CC3M/CC12M, tiền xử lý ảnh, nạp pool |
| `text_tokenizer.py` | Byte-level BPE chữ thường, mã hoá chú thích |
| `prompts.py` | Bộ 80 mẫu câu OpenAI, 3 mức prompt §3.1.4, prompt chuyên biệt từng tập, bảng tham chiếu paper |
| `splits.py` | Chia tập train/val, tập rộng/hẹp theo chủ đề (`people`/`animals`), lấy mẫu few-shot |
| `eval_data.py` | Nạp bộ đánh giá Zero-Shot (CIFAR-10/100, STL-10, Food-101, Pets, Flowers102, ...), MSCOCO 5k / Flickr30k Retrieval, COCO 10 lớp & Distribution Shift |
| `models.py` | Kiến trúc chuẩn CLIP: Modified ResNet-50, ViT, Text Transformer, CLIP, Bag-of-Words, Transformer LM |
| `main.py` | Điểm vào, chạy từng stage cho cả 2 kịch bản |

Các module còn lại (mô hình, huấn luyện, đánh giá, báo cáo, xuất ONNX, demo) sẽ được bổ sung qua các commit tiếp theo.

## Cài đặt

```bash
pip install -r requirements.txt
```

## Chạy

```bash
# Kịch bản 1: Web-scale 200k (CC3M + CC12M + COCO)
python main.py --preset standard --stage data

# Kịch bản 2: COCO 10 lớp đối chứng
python main.py --preset coco10 --stage eval_data
```

Có thể đặt thư mục lưu dữ liệu/checkpoint khác bằng biến môi trường `CLIP_ROOT`.

## Tiến độ

- [x] Stage `data`: tải dữ liệu, tokenizer
- [x] Bộ đánh giá, chia tập rộng/hẹp/val/few-shot, bộ prompt 80 mẫu OpenAI & prompt theo miền
- [x] Mô hình CLIP (Modified ResNet-50, ViT), Bag-of-Words, Transformer LM
- [ ] Huấn luyện có checkpoint
- [ ] Đánh giá, báo cáo, xuất ONNX, demo
