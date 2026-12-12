"""Nạp các tập đánh giá Zero-Shot, Retrieval (MSCOCO 5k, Flickr30k) và COCO 10 lớp + Distribution Shift."""

import io
import json
import random
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torchvision
from PIL import Image, ImageOps
from torch.utils.data import ConcatDataset, Dataset
from torchvision import transforms as T

from prompts import (
    CIFAR10_TO_COCO10_MAP,
    COCO10_CLASSES,
    FLOWERS102_CLASSES,
    RETRIEVAL_TEXT_PREFIX,
    STL10_TO_COCO10_MAP,
    get_templates,
)


def build_train_transform(image_size, clip_mean, clip_std, crop_scale=(0.5, 1.0)):
    """Tăng cường ảnh chuẩn CLIP §2.5: chỉ random square crop (ratio=1.0), không lật ngang, không biến màu."""
    return T.Compose([
        T.RandomResizedCrop(
            image_size,
            scale=crop_scale,
            ratio=(1.0, 1.0),
            interpolation=T.InterpolationMode.BICUBIC,
        ),
        T.ToTensor(),
        T.Normalize(clip_mean, clip_std),
    ])


def build_eval_transform(image_size, clip_mean, clip_std):
    """Tiền xử lý ảnh đánh giá chuẩn CLIP: resize + center crop + normalize."""
    return T.Compose([
        T.Resize(image_size, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(image_size),
        T.ToTensor(),
        T.Normalize(clip_mean, clip_std),
    ])


class ImagePathDataset(Dataset):
    """Dataset đọc ảnh từ danh sách đường dẫn cục bộ."""

    def __init__(self, paths, transform):
        self.paths = list(paths)
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        im = Image.open(self.paths[idx]).convert("RGB")
        return self.transform(im)


class PILListDataset(Dataset):
    """Dataset bọc danh sách ảnh PIL kèm nhãn (dùng cho STL-10 / CIFAR-10 distribution shift)."""

    def __init__(self, images, labels, transform):
        self.images = images
        self.labels = np.asarray(labels, dtype=np.int64)
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        return self.transform(self.images[idx].convert("RGB")), int(self.labels[idx])


class COCOCLIPDataset(Dataset):
    """Dataset huấn luyện cặp ảnh-chú thích cho kịch bản COCO 10 lớp (5 caption/ảnh, chọn ngẫu nhiên 1)."""

    def __init__(self, records, cap_ids, transform):
        self.records = records
        self.cap_ids = cap_ids
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        im = Image.open(self.records[idx]["path"]).convert("RGB")
        cap_choice = random.randint(0, self.cap_ids.shape[1] - 1)
        return self.transform(im), self.cap_ids[idx, cap_choice]


def get_dataset_labels(ds):
    """Trích mảng nhãn int64 chuẩn từ mọi torchvision dataset."""
    if hasattr(ds, "targets") and ds.targets is not None:
        return np.asarray(ds.targets, dtype=np.int64)
    if hasattr(ds, "labels") and ds.labels is not None:
        return np.asarray(ds.labels, dtype=np.int64)
    if hasattr(ds, "_labels") and ds._labels is not None:
        return np.asarray(ds._labels, dtype=np.int64)
    return np.asarray([int(y) for _, y in ds], dtype=np.int64)


def load_eval_dataset(name, raw_dir, transform, include_train=False):
    """Nạp 1 tập đánh giá torchvision chuẩn theo tên. Trả về dict(name, test, train, classes, templates)."""
    key = name.lower().replace("-", "").replace(" ", "")
    root = str(raw_dir)
    train_ds = None

    if key == "cifar10":
        test_ds = torchvision.datasets.CIFAR10(root=root, train=False, download=True, transform=transform)
        if include_train:
            train_ds = torchvision.datasets.CIFAR10(root=root, train=True, download=True, transform=transform)
        classes = list(test_ds.classes)
    elif key == "cifar100":
        test_ds = torchvision.datasets.CIFAR100(root=root, train=False, download=True, transform=transform)
        if include_train:
            train_ds = torchvision.datasets.CIFAR100(root=root, train=True, download=True, transform=transform)
        classes = list(test_ds.classes)
    elif key == "stl10":
        test_ds = torchvision.datasets.STL10(root=root, split="test", download=True, transform=transform)
        if include_train:
            train_ds = torchvision.datasets.STL10(root=root, split="train", download=True, transform=transform)
        classes = list(test_ds.classes)
    elif key == "food101":
        test_ds = torchvision.datasets.Food101(root=root, split="test", download=True, transform=transform)
        if include_train:
            train_ds = torchvision.datasets.Food101(root=root, split="train", download=True, transform=transform)
        classes = list(test_ds.classes)
    elif key == "pets":
        test_ds = torchvision.datasets.OxfordIIITPet(root=root, split="test", download=True, transform=transform)
        if include_train:
            train_ds = torchvision.datasets.OxfordIIITPet(root=root, split="trainval", download=True, transform=transform)
        classes = list(test_ds.classes)
    elif key == "flowers102":
        test_ds = torchvision.datasets.Flowers102(root=root, split="test", download=True, transform=transform)
        if include_train:
            tr = torchvision.datasets.Flowers102(root=root, split="train", download=True, transform=transform)
            va = torchvision.datasets.Flowers102(root=root, split="val", download=True, transform=transform)
            train_ds = ConcatDataset([tr, va])
        classes = list(FLOWERS102_CLASSES)
    elif key == "mnist":
        tf_rgb = T.Compose([T.Grayscale(num_output_channels=3), transform])
        test_ds = torchvision.datasets.MNIST(root=root, train=False, download=True, transform=tf_rgb)
        if include_train:
            train_ds = torchvision.datasets.MNIST(root=root, train=True, download=True, transform=tf_rgb)
        classes = [str(i) for i in range(10)]
    elif key == "eurosat":
        full_ds = torchvision.datasets.EuroSAT(root=root, download=True, transform=transform)
        test_ds = full_ds
        classes = list(full_ds.classes)
    elif key == "gtsrb":
        test_ds = torchvision.datasets.GTSRB(root=root, split="test", download=True, transform=transform)
        if include_train:
            train_ds = torchvision.datasets.GTSRB(root=root, split="train", download=True, transform=transform)
        classes = [f"traffic sign {i}" for i in range(43)]
    elif key == "dtd":
        test_ds = torchvision.datasets.DTD(root=root, split="test", download=True, transform=transform)
        if include_train:
            train_ds = torchvision.datasets.DTD(root=root, split="train", download=True, transform=transform)
        classes = list(test_ds.classes)
    else:
        raise ValueError(f"Chưa hỗ trợ tập đánh giá: {name}")

    return {
        "name": key,
        "test": test_ds,
        "train": train_ds,
        "classes": classes,
        "templates": get_templates(key),
    }


def load_eval_suite(cfg, include_train=False):
    """Nạp toàn bộ danh sách tập đánh giá được cấu hình trong cfg.eval_names."""
    tf = build_eval_transform(cfg.train_res, cfg.clip_mean, cfg.clip_std)
    suite = {}
    for name in cfg.eval_names:
        try:
            suite[name] = load_eval_dataset(name, cfg.raw_dir, tf, include_train=include_train)
            print(f"  [eval] {name:12s}: {len(suite[name]['test']):6,} ảnh test | {len(suite[name]['classes']):3d} lớp")
        except Exception as e:
            print(f"  [eval] bỏ qua {name}: {type(e).__name__}: {e}")
    return suite


# ===== SOURCE 1 (v5): RETRIEVAL BENCHMARKS (MSCOCO 5K & FLICKR30K — BẢNG 13) =====

def load_mscoco_5k_val(cfg, max_images=5000):
    """Chuẩn bị MSCOCO val2017 (5.000 ảnh × 5 caption) cho đánh giá Image-Text Retrieval (Bảng 13)."""
    coco_val_dir = cfg.raw_dir / "coco_val2017"
    coco_val_dir.mkdir(parents=True, exist_ok=True)
    val_cap_json = coco_val_dir / "annotations" / "captions_val2017.json"

    if not val_cap_json.exists():
        z_path = cfg.data_root / "coco2017" / "annotations_trainval2017.zip"
        if not z_path.exists():
            z_path = coco_val_dir / "annotations_trainval2017.zip"
            urllib.request.urlretrieve(
                "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
                z_path,
            )
        with zipfile.ZipFile(z_path) as zf:
            zf.extract("annotations/captions_val2017.json", coco_val_dir)

    img_dir = coco_val_dir / "val2017"
    if not img_dir.exists():
        z_val = coco_val_dir / "val2017.zip"
        if not z_val.exists():
            print("Đang tải MSCOCO val2017.zip (5.000 ảnh)...")
            urllib.request.urlretrieve("http://images.cocodataset.org/zips/val2017.zip", z_val)
        with zipfile.ZipFile(z_val) as zf:
            zf.extractall(coco_val_dir)
        z_val.unlink()

    coco_val_data = json.loads(val_cap_json.read_text(encoding="utf-8"))
    val_by_img = {}
    for ann in coco_val_data["annotations"]:
        val_by_img.setdefault(ann["image_id"], []).append(ann["caption"].strip())

    img_ids = sorted(val_by_img.keys())[:max_images]
    paths, captions_all, img_to_txt, txt_to_img = [], [], [], []
    for idx_i, iid in enumerate(img_ids):
        paths.append(str(img_dir / f"{iid:012d}.jpg"))
        caps5 = val_by_img[iid][:5]
        start = len(captions_all)
        for c in caps5:
            captions_all.append(f"{RETRIEVAL_TEXT_PREFIX}{c}")
            txt_to_img.append(idx_i)
        img_to_txt.append(list(range(start, len(captions_all))))

    return {
        "name": "MSCOCO_5k",
        "paths": paths,
        "captions": captions_all,
        "img_to_txt": img_to_txt,
        "txt_to_img": txt_to_img,
    }


def load_flickr30k_test():
    """Nạp Flickr30k test split từ HuggingFace Datasets (1.000 ảnh × 5 caption)."""
    from datasets import load_dataset

    ds = None
    for repo in ["nlphuji/flickr30k", "lmms-lab/flickr30k"]:
        try:
            ds = load_dataset(repo, split="test")
            break
        except Exception:
            continue
    if ds is None:
        return None

    images, captions_all, img_to_txt, txt_to_img = [], [], [], []
    for idx_i, row in enumerate(ds):
        images.append(row["image"].convert("RGB"))
        raw_caps = row.get("caption") or row.get("sentences") or []
        if isinstance(raw_caps, str):
            raw_caps = [raw_caps]
        start = len(captions_all)
        for c in raw_caps[:5]:
            captions_all.append(f"{RETRIEVAL_TEXT_PREFIX}{c.strip()}")
            txt_to_img.append(idx_i)
        img_to_txt.append(list(range(start, len(captions_all))))

    return {
        "name": "Flickr30k_1k",
        "images": images,
        "captions": captions_all,
        "img_to_txt": img_to_txt,
        "txt_to_img": txt_to_img,
    }


# ===== SOURCE 2 (COCO 10 LỚP): DỮ LIỆU ĐƠN NHÃN SẠCH & NATURAL DISTRIBUTION SHIFT =====

def ensure_coco_annotations(work_dir):
    """Tải và giải nén file chú thích captions + instances của COCO 2017 nếu chưa có."""
    work_dir = Path(work_dir)
    cap_train = work_dir / "annotations" / "captions_train2017.json"
    inst_train = work_dir / "annotations" / "instances_train2017.json"
    if cap_train.exists() and inst_train.exists():
        return work_dir / "annotations"

    work_dir.mkdir(parents=True, exist_ok=True)
    ann_zip = work_dir / "annotations_trainval2017.zip"
    if not ann_zip.exists():
        urllib.request.urlretrieve(
            "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
            ann_zip,
        )
    with zipfile.ZipFile(ann_zip) as zf:
        for member in zf.namelist():
            if member.startswith("annotations/captions_") or member.startswith("annotations/instances_"):
                zf.extract(member, work_dir)
    return work_dir / "annotations"


def _download_coco_image(args):
    split, img_id, out_path, size = args
    out_path = Path(out_path)
    if out_path.exists():
        return True
    url = f"http://images.cocodataset.org/{split}/{img_id:012d}.jpg"
    for _ in range(3):
        try:
            raw = urllib.request.urlopen(url, timeout=20).read()
            im = Image.open(io.BytesIO(raw)).convert("RGB")
            im = ImageOps.fit(im, (size, size), method=Image.BICUBIC)
            im.save(out_path, format="JPEG", quality=95)
            return True
        except Exception:
            pass
    return False


def prepare_coco10_split(cfg, split="train2017", max_per_class=4000, classes=COCO10_CLASSES):
    """Lọc & tải ảnh đơn nhãn sạch 10 lớp COCO 2017 (Source 2) về kích thước cfg.store_res."""
    ann_dir = ensure_coco_annotations(cfg.coco10_dir)
    split_dir = cfg.coco10_dir / split
    split_dir.mkdir(parents=True, exist_ok=True)

    with open(ann_dir / f"instances_{split}.json", encoding="utf-8") as f:
        inst = json.load(f)
    cname = {c["id"]: c["name"] for c in inst["categories"]}
    cats = {}
    for a in inst["annotations"]:
        cats.setdefault(a["image_id"], set()).add(cname[a["category_id"]])
    del inst

    with open(ann_dir / f"captions_{split}.json", encoding="utf-8") as f:
        cap_json = json.load(f)
    caps = {}
    for a in cap_json["annotations"]:
        caps.setdefault(a["image_id"], []).append(a["caption"].strip())
    del cap_json

    rs = np.random.RandomState(cfg.seed)
    selected = []
    for k, c in enumerate(classes):
        others = set(classes) - {c}
        ids = sorted(i for i, s in cats.items() if c in s and not (s & others) and len(caps.get(i, [])) >= 5)
        rs.shuffle(ids)
        take = ids[:max_per_class]
        selected.extend([(i, k) for i in take])
        print(f"  [coco10] {split:9s} | {c:9s}: chọn {len(take):4d} / {len(ids):4d} ảnh")

    tasks = [(split, img_id, split_dir / f"{img_id:012d}.jpg", cfg.store_res) for img_id, _ in selected]
    t0 = time.time()
    with ThreadPoolExecutor(32) as ex:
        ok_flags = list(ex.map(_download_coco_image, tasks))

    records = []
    for (img_id, label), ok in zip(selected, ok_flags):
        if ok:
            records.append({
                "id": int(img_id),
                "path": str(split_dir / f"{img_id:012d}.jpg"),
                "label": int(label),
                "captions": caps[img_id][:5],
            })
    print(f"-> Hoàn tất COCO-10 {split}: {len(records):,} ảnh ({time.time() - t0:.1f}s)")
    return records


def load_coco10_shift_sets(cfg):
    """Tải 2 tập Natural Distribution Shift (STL-10 & CIFAR-10) lọc đúng 3 lớp trùng COCO-10 (airplane, cat, dog)."""
    eval_tf = build_eval_transform(cfg.train_res, cfg.clip_mean, cfg.clip_std)

    stl_raw = torchvision.datasets.STL10(root=str(cfg.raw_dir / "stl10"), split="test", download=True)
    stl_imgs, stl_y = [], []
    for im, y in stl_raw:
        if int(y) in STL10_TO_COCO10_MAP:
            stl_imgs.append(im)
            stl_y.append(STL10_TO_COCO10_MAP[int(y)])

    cifar_raw = torchvision.datasets.CIFAR10(root=str(cfg.raw_dir / "cifar10"), train=False, download=True)
    cifar_imgs, cifar_y = [], []
    for im, y in cifar_raw:
        if int(y) in CIFAR10_TO_COCO10_MAP:
            cifar_imgs.append(im)
            cifar_y.append(CIFAR10_TO_COCO10_MAP[int(y)])

    print(
        f"Natural Distribution Shift sets -> STL-10: {len(stl_imgs):,} ảnh | "
        f"CIFAR-10: {len(cifar_imgs):,} ảnh (3 lớp: airplane, cat, dog)"
    )
    return {
        "stl10_shift": PILListDataset(stl_imgs, stl_y, eval_tf),
        "cifar10_shift": PILListDataset(cifar_imgs, cifar_y, eval_tf),
    }
