# Tái lập CLIP quy mô nhỏ (arXiv:2103.00020)

Đồ án nghiên cứu bài báo *Learning Transferable Visual Models From Natural Language Supervision* (CLIP), tiếp nối bài cơ sở ConVIRT (arXiv:2010.00747).

Giữ nguyên thuật toán CLIP (loss tương phản đối xứng, nhiệt độ τ học được, Modified ResNet-50 / ViT, text Transformer nhân quả), thay đổi dữ liệu và đánh giá cho phù hợp tài nguyên Colab T4:

- Dữ liệu huấn luyện: Conceptual Captions 3M + 12M (ảnh-chú thích thu từ web)
- Đánh giá: zero-shot trên 9 tập (CIFAR-10, CIFAR-100, STL-10, MNIST, EuroSAT, GTSRB, Oxford Pets, DTD, TinyImageNet)

## Cấu trúc mã nguồn

| File | Vai trò |
|---|---|
| `config.py` | Cấu hình preset, đường dẫn, siêu tham số |
| `utils.py` | Seed, đọc/ghi JSON, lưu checkpoint nguyên tử, gắn Google Drive |
| `data_pool.py` | Tải shard CC3M/CC12M, thu nhỏ ảnh về 72x72, nạp pool |
| `text_tokenizer.py` | Byte-level BPE chữ thường, mã hoá chú thích |
| `main.py` | Điểm vào, chạy từng stage |

Các module còn lại (đánh giá dữ liệu, mô hình, huấn luyện, đánh giá, demo) sẽ được bổ sung qua các commit tiếp theo.

## Cài đặt

```bash
pip install -r requirements.txt
```

## Chạy

```bash
python main.py --preset standard --stage data
```

Trên Colab, dữ liệu và checkpoint được lưu tại `MyDrive/CLIP_Replication_v3/` để tắt máy rồi chạy lại vẫn tiếp tục được. Có thể đặt thư mục khác bằng biến môi trường `CLIP_ROOT`.

## Tiến độ

- [x] Stage `data`: tải dữ liệu, tokenizer
- [ ] Bộ đánh giá 9 tập, chia tập rộng/hẹp
- [ ] Mô hình CLIP, Bag-of-Words, Transformer LM
- [ ] Huấn luyện có checkpoint
- [ ] Đánh giá, báo cáo, demo
