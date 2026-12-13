"""Đánh giá Zero-Shot, Prompt Engineering, Linear Probe, Few-Shot, Retrieval, Distribution Shift và Imagenette."""

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image
from sklearn.linear_model import LogisticRegression
from torch.utils.data import DataLoader, Subset

import eval_data
import splits
from prompts import (
    OPENAI_80_TEMPLATES,
    PAPER_RN50_BENCHMARKS,
    PAPER_TABLE13_RETRIEVAL,
    PROMPT_SETS,
    format_class_prompts,
)

IMAGENETTE_CLASSES = [
    "tench",
    "English springer",
    "cassette player",
    "chain saw",
    "church",
    "French horn",
    "garbage truck",
    "gas pump",
    "golf ball",
    "parachute",
]

# 9 lớp chung giữa CIFAR-10 và STL-10 (bỏ frog ở CIFAR-10 và monkey ở STL-10) cho bài đo shift CIFAR-10 -> STL-10
CIFAR10_TO_SHARED9 = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 7: 6, 8: 7, 9: 8}
STL10_TO_SHARED9 = {0: 0, 1: 2, 2: 1, 3: 3, 4: 4, 5: 5, 6: 6, 8: 7, 9: 8}
SHARED9_CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "horse", "ship", "truck"]


@torch.no_grad()
def encode_texts(model, tokenizer, texts, ctx_len, device, bs=256):
    """Mã hóa danh sách văn bản sang vector chuẩn hóa L2 (CPU float32)."""
    model.eval()
    use_amp = str(device).startswith("cuda")
    outs = []
    for st in range(0, len(texts), bs):
        ids = tokenizer.encode_batch(texts[st : st + bs], ctx_len).long().to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            outs.append(model.encode_text(ids).float().cpu())
    return torch.cat(outs, dim=0)


@torch.no_grad()
def encode_paths(model, paths, transform, device, bs=128):
    """Trích đặc trưng trước chiếu I_f và vector nhúng chuẩn hóa I_e cho danh sách đường dẫn ảnh."""
    model.eval()
    use_amp = str(device).startswith("cuda")
    loader = DataLoader(eval_data.ImagePathDataset(paths, transform), batch_size=bs, shuffle=False, num_workers=2)
    fs, es = [], []
    for xb in loader:
        xb = xb.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            feat, emb = model.encode_image(xb, return_feat=True)
        fs.append(feat.float().cpu())
        es.append(emb.float().cpu())
    return torch.cat(fs, dim=0), torch.cat(es, dim=0)


@torch.no_grad()
def encode_dataset(model, ds, device, mode="zs_embed", bs=128):
    """Trích đặc trưng ảnh (zs_embed hoặc lp_feat trước chiếu) và nhãn từ một Dataset."""
    model.eval()
    use_amp = str(device).startswith("cuda")
    loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=2)
    feats, ys = [], []
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            if mode == "zs_embed":
                f = model.encode_image(xb).float()
            else:
                f = model.visual(xb).float()
        feats.append(f.cpu().numpy())
        ys.append(yb.numpy() if torch.is_tensor(yb) else np.asarray(yb))
    return np.concatenate(feats, axis=0), np.concatenate(ys, axis=0)


def build_zero_shot_weights(model, tokenizer, classes, templates, ctx_len, device):
    """Tạo ma trận trọng số phân loại Zero-Shot [C, D] bằng trung bình ensemble các prompt."""
    weights = []
    for cname in classes:
        prompts = format_class_prompts(cname, templates)
        emb = encode_texts(model, tokenizer, prompts, ctx_len, device).mean(dim=0)
        weights.append(F.normalize(emb, dim=-1))
    return torch.stack(weights, dim=0)


def eval_zero_shot_dataset(model, tokenizer, ds, classes, templates, ctx_len, device, name=None):
    """Đánh giá Zero-Shot Top-1, Top-5 và Mean per-class (đối chiếu Bảng 11 bài báo CLIP)."""
    img_emb, y_true = encode_dataset(model, ds, device, mode="zs_embed")
    img_t = torch.from_numpy(img_emb)

    w_def = build_zero_shot_weights(model, tokenizer, classes, ["a photo of a {}."], ctx_len, device)
    w_dom = build_zero_shot_weights(model, tokenizer, classes, templates, ctx_len, device)

    logits_def = (img_t @ w_def.T).numpy()
    logits_dom = (img_t @ w_dom.T).numpy()

    preds_def = logits_def.argmax(axis=1)
    preds_dom = logits_dom.argmax(axis=1)
    top5_dom = np.argsort(-logits_dom, axis=1)[:, : min(5, len(classes))]

    top1_def = round(float((preds_def == y_true).mean() * 100.0), 2)
    top1_dom = round(float((preds_dom == y_true).mean() * 100.0), 2)
    top5_acc = round(float((top5_dom == y_true[:, None]).any(axis=1).mean() * 100.0), 2)

    per_cls = []
    for cid in range(len(classes)):
        mask = y_true == cid
        if mask.any():
            per_cls.append(float((preds_dom[mask] == cid).mean() * 100.0))
    mean_per_class = round(float(np.mean(per_cls)), 2) if per_cls else 0.0

    res = {
        "top1_default_prompt": top1_def,
        "top1_domain_prompt_ensemble": top1_dom,
        "top5_domain_prompt_ensemble": top5_acc,
        "mean_per_class_acc": mean_per_class,
    }
    if name and name.lower() in PAPER_RN50_BENCHMARKS:
        ref = PAPER_RN50_BENCHMARKS[name.lower()]
        res["paper_clip_rn50_zero_shot"] = ref["zs"]
        res["paper_clip_rn50_linear_probe"] = ref["lp"]
        res["paper_metric_type"] = ref["metric"]
    return res


def eval_prompt_engineering(model, tokenizer, img_embeds, y_true, classes, ctx_len, device):
    """Đánh giá 3 mức Prompt Engineering chuẩn §3.1.4 (TN3 trên COCO 10 lớp)."""
    scale = model.logit_scale.exp().item()
    acc, preds = {}, {}
    for pname, tpls in PROMPT_SETS.items():
        w_cls = build_zero_shot_weights(model, tokenizer, classes, tpls, ctx_len, device)
        pred = (scale * (img_embeds @ w_cls.T)).argmax(dim=-1).numpy()
        preds[pname] = pred
        acc[pname] = round(float((pred == y_true).mean() * 100.0), 2)
    return acc, preds


@torch.no_grad()
def eval_bow_zero_shot(bow_model, tokenizer, ds, classes, device, bs=128):
    """Đánh giá Zero-Shot của mô hình baseline Bag-of-Words bằng log-xác suất trung bình các token tên lớp."""
    bow_model.eval()
    use_amp = str(device).startswith("cuda")
    cls_tok_ids = [tokenizer.encode(c.replace("_", " ")) for c in classes]
    scores, ys = [], []
    for xb, yb in DataLoader(ds, batch_size=bs, shuffle=False, num_workers=2):
        xb = xb.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            lp = F.log_softmax(bow_model(xb).float(), dim=-1).cpu()
        cls_scores = torch.stack([lp[:, tids].mean(dim=1) for tids in cls_tok_ids], dim=1)
        scores.append(cls_scores)
        ys.append(yb.numpy() if torch.is_tensor(yb) else np.asarray(yb))
    preds = torch.cat(scores, dim=0).argmax(dim=1).numpy()
    y_all = np.concatenate(ys, axis=0)
    return round(float((preds == y_all).mean() * 100.0), 2)


def eval_linear_probe(x_tr, y_tr, x_te, y_te, c_val=1.0, max_iter=500):
    """Đánh giá Linear Probe (L-BFGS LogisticRegression trên đặc trưng thị giác I_f, Bảng 10 CLIP)."""
    clf = LogisticRegression(solver="lbfgs", C=c_val, max_iter=max_iter)
    clf.fit(x_tr, y_tr)
    acc = round(float(clf.score(x_te, y_te) * 100.0), 2)
    return acc, clf


def eval_few_shot_linear_probe(x_tr, y_tr, x_te, y_te, shots=(1, 2, 4, 8, 16), seed=0):
    """Đánh giá Few-Shot Linear Probe cho k in {1, 2, 4, 8, 16} ảnh/lớp (CLIP §3.1.5, Hình 5 & 6)."""
    results = {}
    for k in shots:
        idx = splits.make_few_shot_indices(y_tr, k_shot=k, seed=seed)
        acc, _ = eval_linear_probe(x_tr[idx], y_tr[idx], x_te, y_te, c_val=1.0, max_iter=500)
        results[str(k)] = acc
    return results


@torch.no_grad()
def compute_multi_caption_retrieval(img_embeds, txt_embeds, img_to_txt, txt_to_img):
    """Tính Image->Text và Text->Image Recall@1, R@5, R@10 (Bảng 13 bài báo CLIP)."""
    sim = img_embeds @ txt_embeds.T
    n_img, n_txt = sim.shape

    t_r1 = t_r5 = t_r10 = 0
    topk_t = sim.topk(min(10, n_txt), dim=1).indices.cpu().numpy()
    for i in range(n_img):
        valid = set(img_to_txt[i])
        if any(x in valid for x in topk_t[i, :1]):
            t_r1 += 1
        if any(x in valid for x in topk_t[i, :5]):
            t_r5 += 1
        if any(x in valid for x in topk_t[i, :10]):
            t_r10 += 1

    i_r1 = i_r5 = i_r10 = 0
    topk_i = sim.T.topk(min(10, n_img), dim=1).indices.cpu().numpy()
    for j in range(n_txt):
        gt = txt_to_img[j]
        if gt in topk_i[j, :1]:
            i_r1 += 1
        if gt in topk_i[j, :5]:
            i_r5 += 1
        if gt in topk_i[j, :10]:
            i_r10 += 1

    return {
        "n_images": int(n_img),
        "n_captions": int(n_txt),
        "text_retrieval": {
            "R@1": round(t_r1 / n_img * 100.0, 2),
            "R@5": round(t_r5 / n_img * 100.0, 2),
            "R@10": round(t_r10 / n_img * 100.0, 2),
        },
        "image_retrieval": {
            "R@1": round(i_r1 / n_txt * 100.0, 2),
            "R@5": round(i_r5 / n_txt * 100.0, 2),
            "R@10": round(i_r10 / n_txt * 100.0, 2),
        },
    }


def eval_retrieval_benchmark(model, tokenizer, ret_spec, eval_tf, ctx_len, device):
    """Đánh giá Image-Text Retrieval trên MSCOCO 5k hoặc Flickr30k."""
    if "paths" in ret_spec:
        _, zi = encode_paths(model, ret_spec["paths"], eval_tf, device)
    else:
        ds = eval_data.PILListDataset(ret_spec["images"], np.zeros(len(ret_spec["images"]), dtype=np.int64), eval_tf)
        zi_np, _ = encode_dataset(model, ds, device, mode="zs_embed")
        zi = torch.from_numpy(zi_np)

    zt = encode_texts(model, tokenizer, ret_spec["captions"], ctx_len, device)
    res = compute_multi_caption_retrieval(zi, zt, ret_spec["img_to_txt"], ret_spec["txt_to_img"])
    name = ret_spec["name"]
    if name in PAPER_TABLE13_RETRIEVAL:
        res["paper_table13_clip_best"] = PAPER_TABLE13_RETRIEVAL[name]
    return res


def eval_distribution_shift_cifar_to_stl(model, tokenizer, cfg, device):
    """Đánh giá dịch chuyển phân phối CIFAR-10 -> STL-10 (9 lớp chung): Zero-Shot CLIP vs Linear Probe."""
    tf = eval_data.build_eval_transform(cfg.train_res, cfg.clip_mean, cfg.clip_std)
    c10_tr = torchvision.datasets.CIFAR10(root=str(cfg.raw_dir), train=True, download=True, transform=tf)
    c10_te = torchvision.datasets.CIFAR10(root=str(cfg.raw_dir), train=False, download=True, transform=tf)
    stl_te = torchvision.datasets.STL10(root=str(cfg.raw_dir), split="test", download=True, transform=tf)

    def _filter(ds, mapping):
        x_lp, y = encode_dataset(model, ds, device, mode="lp_feat")
        x_zs, _ = encode_dataset(model, ds, device, mode="zs_embed")
        keep = [i for i, lbl in enumerate(y) if int(lbl) in mapping]
        y_mapped = np.array([mapping[int(y[i])] for i in keep], dtype=np.int64)
        return x_lp[keep], x_zs[keep], y_mapped

    xtr_lp, _, ytr = _filter(c10_tr, CIFAR10_TO_SHARED9)
    xte_lp, xte_zs, yte = _filter(c10_te, CIFAR10_TO_SHARED9)
    xstl_lp, xstl_zs, ystl = _filter(stl_te, STL10_TO_SHARED9)

    lp_cifar, clf = eval_linear_probe(xtr_lp, ytr, xte_lp, yte)
    lp_stl = round(float(clf.score(xstl_lp, ystl) * 100.0), 2)

    w_cls = build_zero_shot_weights(model, tokenizer, SHARED9_CLASSES, OPENAI_80_TEMPLATES, cfg.ctx_len, device).numpy()
    zs_cifar = round(float(((xte_zs @ w_cls.T).argmax(axis=1) == yte).mean() * 100.0), 2)
    zs_stl = round(float(((xstl_zs @ w_cls.T).argmax(axis=1) == ystl).mean() * 100.0), 2)

    return {
        "cifar10_in_dist": {"zero_shot": zs_cifar, "linear_probe": lp_cifar},
        "stl10_shifted": {"zero_shot": zs_stl, "linear_probe": lp_stl},
    }


# ===== IMAGENETTE DEDUPLICATION (64-bit dHash) & EVALUATION =====

def compute_dhash_pil(pil_img):
    im = pil_img.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    arr = np.asarray(im, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    return int.from_bytes(np.packbits(diff.reshape(-1)).tobytes(), "big")


def compute_dhash_batch_uint8(arr_uint8):
    t = torch.from_numpy(arr_uint8).permute(0, 3, 1, 2).float()
    gray = 0.299 * t[:, 0] + 0.587 * t[:, 1] + 0.114 * t[:, 2]
    small = F.interpolate(gray.unsqueeze(1), size=(8, 9), mode="bilinear", align_corners=False).squeeze(1)
    diff = (small[:, :, 1:] > small[:, :, :-1]).reshape(len(arr_uint8), -1).numpy()
    packed = np.packbits(diff, axis=1)
    return [int.from_bytes(row.tobytes(), "big") for row in packed]


def eval_imagenette_dedup(model, tokenizer, cfg, train_images_np, device):
    """Lọc trùng lặp bằng dHash 64-bit với tập train 200k và đánh giá Zero-Shot + Linear Probe trên Imagenette."""
    eval_tf = eval_data.build_eval_transform(cfg.train_res, cfg.clip_mean, cfg.clip_std)
    tr_raw = torchvision.datasets.Imagenette(root=str(cfg.raw_dir), split="train", size="320px", download=True)
    val_raw = torchvision.datasets.Imagenette(root=str(cfg.raw_dir), split="val", size="320px", download=True)

    train_hashes = set()
    if train_images_np is not None:
        for st in range(0, len(train_images_np), 5000):
            train_hashes.update(compute_dhash_batch_uint8(train_images_np[st : st + 5000]))

    def _clean(ds_raw):
        return [i for i in range(len(ds_raw)) if compute_dhash_pil(ds_raw[i][0]) not in train_hashes]

    clean_tr_idx = _clean(tr_raw)
    clean_val_idx = _clean(val_raw)

    tr_clean = Subset(
        torchvision.datasets.Imagenette(root=str(cfg.raw_dir), split="train", size="320px", download=False, transform=eval_tf),
        clean_tr_idx,
    )
    val_clean = Subset(
        torchvision.datasets.Imagenette(root=str(cfg.raw_dir), split="val", size="320px", download=False, transform=eval_tf),
        clean_val_idx,
    )

    zs = eval_zero_shot_dataset(model, tokenizer, val_clean, IMAGENETTE_CLASSES, OPENAI_80_TEMPLATES, cfg.ctx_len, device)
    x_tr, y_tr = encode_dataset(model, tr_clean, device, mode="lp_feat")
    x_te, y_te = encode_dataset(model, val_clean, device, mode="lp_feat")
    lp_acc, _ = eval_linear_probe(x_tr, y_tr, x_te, y_te)

    return {
        "n_train_clean": len(clean_tr_idx),
        "n_val_clean": len(clean_val_idx),
        "dup_removed_train": len(tr_raw) - len(clean_tr_idx),
        "dup_removed_val": len(val_raw) - len(clean_val_idx),
        "zero_shot_top1": zs["top1_domain_prompt_ensemble"],
        "zero_shot_top5": zs["top5_domain_prompt_ensemble"],
        "linear_probe_top1": lp_acc,
    }

