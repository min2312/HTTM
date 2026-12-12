"""Chia tập train/val, tập rộng/hẹp theo chủ đề, và chia few-shot cho Linear Probe."""

import re
from pathlib import Path

import numpy as np

TOPIC_KEYWORDS = {
    "people": [
        r"\bperson\b", r"\bpeople\b", r"\bman\b", r"\bwoman\b", r"\bmen\b", r"\bwomen\b",
        r"\bboy\b", r"\bgirl\b", r"\bchild\b", r"\bchildren\b", r"\bbaby\b", r"\bportrait\b",
        r"\bsmiling\b", r"\bface\b", r"\bbride\b", r"\bgroom\b", r"\bfamily\b", r"\bplayer\b",
    ],
    "animals": [
        r"\bdog\b", r"\bcat\b", r"\bbird\b", r"\bhorse\b", r"\bcow\b", r"\bsheep\b",
        r"\belephant\b", r"\bgiraffe\b", r"\bzebra\b", r"\bbear\b", r"\banimal\b",
        r"\bwildlife\b", r"\bpuppy\b", r"\bkitten\b", r"\bfish\b", r"\blion\b", r"\btiger\b",
    ],
}


def make_train_val_split(n_total, n_val, seed=42, save_path=None):
    """Chia train/val cố định theo seed; tự nạp lại nếu đã có file split_indices.npz."""
    if save_path is not None:
        save_path = Path(save_path)
        if save_path.exists():
            z = np.load(save_path)
            if int(z["n_total"]) == int(n_total):
                return z["train_idx"], z["val_idx"]
    perm = np.random.RandomState(seed).permutation(n_total)
    n_val = min(int(n_val), max(1, n_total // 10))
    val_idx = perm[:n_val]
    train_idx = perm[n_val:]
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(save_path, train_idx=train_idx, val_idx=val_idx, n_total=np.array(n_total))
    return train_idx, val_idx


def make_broad_narrow_splits(captions, train_idx, narrow_topic="people", seed=42):
    """Tạo chỉ số cho tập rộng (broad), tập hẹp theo chủ đề (narrow) và tập rộng cùng kích thước (broad_small)."""
    patterns = TOPIC_KEYWORDS.get(narrow_topic, TOPIC_KEYWORDS["people"])
    regex = re.compile("|".join(patterns), flags=re.IGNORECASE)

    train_idx = np.asarray(train_idx, dtype=np.int64)
    narrow_mask = np.array([bool(regex.search(captions[i])) for i in train_idx], dtype=bool)
    narrow_idx = train_idx[narrow_mask]

    rng = np.random.RandomState(seed + 101)
    n_small = max(1, len(narrow_idx))
    broad_small_idx = rng.choice(train_idx, size=min(n_small, len(train_idx)), replace=False)

    return {
        "broad": train_idx,
        "narrow": narrow_idx,
        "broad_small": broad_small_idx,
    }


def make_few_shot_indices(labels, k_shot, seed=0):
    """Lấy đúng k ảnh/lớp (hoặc tối đa hiện có) cho thực nghiệm Few-Shot Linear Probe (CLIP §3.1.5)."""
    labels = np.asarray(labels, dtype=np.int64)
    rng = np.random.RandomState(seed + int(k_shot))
    picked = []
    for cls_id in np.unique(labels):
        cls_idx = np.where(labels == cls_id)[0]
        rng.shuffle(cls_idx)
        picked.append(cls_idx[:k_shot])
    return np.concatenate(picked, axis=0)


def summarize_splits(train_idx, val_idx, topic_splits=None):
    """Tạo dict tóm tắt kích thước các tập con để log/lưu báo cáo."""
    summary = {
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
    }
    if topic_splits:
        for name, idx in topic_splits.items():
            summary[f"n_{name}"] = int(len(idx))
    return summary
