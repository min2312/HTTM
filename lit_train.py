"""Huấn luyện và đánh giá bổ sung LiT (Locked-image Tuning, Zhai et al., CVPR 2022) trên cùng tập 200k."""

import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision import transforms as T
from torchvision.models import ResNet50_Weights, resnet50

import eval_data
import evaluate
from models import ResidualAttentionBlock, symmetric_clip_loss
from prompts import OPENAI_80_TEMPLATES, PAPER_RN50_BENCHMARKS, PAPER_TABLE13_RETRIEVAL
from utils import atomic_torch_save, jdump

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class LiTTextTransformer(nn.Module):
    """Causal Text Transformer huấn luyện từ đầu trong cấu hình LiT (không dùng ArgMax khi xuất ONNX)."""

    def __init__(self, vocab_size, ctx_len=48, width=512, layers=6, heads=8, eos_id=2):
        super().__init__()
        self.eos_id = int(eos_id)
        self.token_embedding = nn.Embedding(vocab_size, width)
        self.positional_embedding = nn.Parameter(torch.randn(ctx_len, width) * 0.02)
        self.blocks = nn.ModuleList(
            [ResidualAttentionBlock(width, heads, causal=True, max_len=ctx_len) for _ in range(layers)]
        )
        self.ln_final = nn.LayerNorm(width)
        self.feat_dim = width

    def forward(self, input_ids):
        b, seq_len = input_ids.shape
        x = self.token_embedding(input_ids) + self.positional_embedding[:seq_len].unsqueeze(0)
        for blk in self.blocks:
            x = blk(x)
        x = self.ln_final(x)
        is_eos = (input_ids == self.eos_id).to(torch.int64)
        pos_idx = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(b, seq_len)
        eos_pos = torch.where(is_eos > 0, pos_idx, torch.full_like(pos_idx, -1)).max(dim=1).values.clamp(0, seq_len - 1)
        gather_idx = eos_pos.view(b, 1, 1).expand(b, 1, x.shape[-1])
        return x.gather(1, gather_idx).squeeze(1)


class LiTModel(nn.Module):
    """Mô hình LiT: khóa bộ mã hóa ảnh ResNet-50 ImageNet (2048-d), huấn luyện image_projection + Text Encoder."""

    def __init__(self, vocab_size, ctx_len=48, img_dim=2048, embed_dim=512, text_width=512, text_layers=6, text_heads=8, eos_id=2):
        super().__init__()
        self.image_projection = nn.Sequential(
            nn.LayerNorm(img_dim),
            nn.Linear(img_dim, embed_dim, bias=False),
        )
        self.text = LiTTextTransformer(
            vocab_size=vocab_size,
            ctx_len=ctx_len,
            width=text_width,
            layers=text_layers,
            heads=text_heads,
            eos_id=eos_id,
        )
        self.text_projection = nn.Linear(text_width, embed_dim, bias=False)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))

    def encode_img_feat(self, feat):
        return F.normalize(self.image_projection(feat), dim=-1)

    def encode_text(self, input_ids):
        return F.normalize(self.text_projection(self.text(input_ids)), dim=-1)

    def forward(self, img_feat, input_ids):
        zi = self.encode_img_feat(img_feat)
        zt = self.encode_text(input_ids)
        scale = self.logit_scale.exp().clamp(max=100.0)
        logits = scale * (zi @ zt.T)
        return logits, logits.T


def build_frozen_resnet50(device):
    """Khởi tạo ResNet-50 pretrained ImageNet1K_V2 và khóa toàn bộ trọng số (2048-d)."""
    backbone = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    backbone.fc = nn.Identity()
    backbone = backbone.to(device).eval()
    for p in backbone.parameters():
        p.requires_grad_(False)
    return backbone


@torch.no_grad()
def extract_frozen_features(backbone, images_np, cache_path, device, batch_size=256):
    """Trích xuất và lưu cache đặc trưng fp16 (N, 2048) cho toàn bộ 200k ảnh để train LiT nhanh."""
    cache_path = Path(cache_path)
    if cache_path.exists():
        feats = np.load(cache_path)
        if feats.shape[0] == len(images_np):
            print(f"[LiT] Nạp sẵn cache đặc trưng ảnh: {cache_path} {feats.shape}")
            return torch.from_numpy(feats)

    mean_t = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1) * 255.0
    std_t = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1) * 255.0
    use_amp = str(device).startswith("cuda")

    n = len(images_np)
    feats = np.empty((n, 2048), dtype=np.float16)
    t0 = time.time()
    for st in range(0, n, batch_size):
        xb = torch.from_numpy(np.asarray(images_np[st : st + batch_size])).to(device, non_blocking=True)
        xb = (xb.permute(0, 3, 1, 2).float() - mean_t) / std_t
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            fb = backbone(xb)
        feats[st : st + len(xb)] = fb.half().cpu().numpy()
        if st % (batch_size * 100) == 0:
            print(f"  [LiT] Trích xuất ảnh: {st + len(xb):,}/{n:,} ({time.time() - t0:.1f}s)")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, feats)
    print(f"[LiT] Hoàn tất trích xuất {n:,} ảnh trong {time.time() - t0:.1f}s -> {cache_path}")
    return torch.from_numpy(feats)


def train_lit(cfg, images_np, tokens, train_idx, val_idx, tokenizer, device):
    """Huấn luyện LiT (15 epochs, batch 512) trên 200k cặp ảnh-chú thích với ResNet-50 bị khóa."""
    run_dir = cfg.runs_dir / "lit_rn50_pretrained"
    run_dir.mkdir(parents=True, exist_ok=True)
    best_path = run_dir / "lit_best.pt"
    hist_path = run_dir / "lit_history.json"
    feat_cache = run_dir / "img_feats_rn50v2_fp16.npy"

    backbone = build_frozen_resnet50(device)
    img_feats = extract_frozen_features(backbone, images_np, feat_cache, device)

    lit_model = LiTModel(
        vocab_size=tokenizer.vocab_size,
        ctx_len=cfg.ctx_len,
        img_dim=2048,
        embed_dim=cfg.embed_dim,
        text_width=cfg.text_width,
        text_layers=cfg.text_layers,
        text_heads=cfg.text_heads,
        eos_id=tokenizer.eos_id,
    ).to(device)

    if best_path.exists():
        ck = torch.load(best_path, map_location="cpu", weights_only=False)
        lit_model.load_state_dict(ck["model"])
        print(f"[LiT] Đã có lit_best.pt (val R@1={ck.get('val_r1', 0.0):.2f}%) — nạp trọng số.")
        return lit_model, backbone, ck.get("history", {})

    decay = [p for p in lit_model.parameters() if p.requires_grad and p.ndim >= 2]
    no_decay = [p for p in lit_model.parameters() if p.requires_grad and p.ndim < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": cfg.wd}, {"params": no_decay, "weight_decay": 0.0}],
        lr=cfg.lr,
        betas=(0.9, 0.98),
        eps=1e-6,
    )
    use_amp = str(device).startswith("cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    steps_per_epoch = max(1, len(train_idx) // cfg.batch)
    total_steps = steps_per_epoch * cfg.epochs
    warmup_steps = max(1, int(cfg.warmup_fraction * total_steps))
    best_val_r1 = -1.0
    history = {"loss": [], "val_r1": [], "val_r5": []}

    @torch.no_grad()
    def _eval_val():
        lit_model.eval()
        zi_l, zt_l = [], []
        for st in range(0, len(val_idx), 512):
            idx = val_idx[st : st + 512]
            fb = img_feats[idx].to(device, dtype=torch.float32)
            tb = tokens[idx].to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                zi_l.append(lit_model.encode_img_feat(fb).float())
                zt_l.append(lit_model.encode_text(tb).float())
        zi = torch.cat(zi_l, dim=0)
        zt = torch.cat(zt_l, dim=0)
        sim = zi @ zt.T
        gt = torch.arange(len(val_idx), device=device)
        r1 = float((sim.argmax(dim=1) == gt).float().mean().item() * 100.0)
        r5 = float((sim.topk(5, dim=1).indices == gt[:, None]).any(dim=1).float().mean().item() * 100.0)
        return r1, r5

    print(f"[LiT] Huấn luyện {cfg.epochs} epochs x {steps_per_epoch} steps (batch={cfg.batch})...")
    global_step = 0
    for ep in range(1, cfg.epochs + 1):
        lit_model.train()
        perm = np.random.RandomState(cfg.seed + ep).permutation(train_idx)
        ep_loss = 0.0
        t_ep = time.time()

        for b in range(steps_per_epoch):
            global_step += 1
            if global_step <= warmup_steps:
                lr_now = cfg.lr * global_step / warmup_steps
            else:
                p = (global_step - warmup_steps) / max(1, total_steps - warmup_steps)
                lr_now = cfg.lr * 0.5 * (1.0 + math.cos(math.pi * p))
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            idx = perm[b * cfg.batch : (b + 1) * cfg.batch]
            fb = img_feats[idx].to(device, dtype=torch.float32, non_blocking=True)
            tb = tokens[idx].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                li, lt = lit_model(fb, tb)
                loss = symmetric_clip_loss(li.float(), lt.float())
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(lit_model.parameters(), cfg.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            with torch.no_grad():
                lit_model.logit_scale.clamp_(0.0, math.log(100.0))
            ep_loss += float(loss.detach().item())

        avg_loss = ep_loss / steps_per_epoch
        val_r1, val_r5 = _eval_val()
        history["loss"].append(avg_loss)
        history["val_r1"].append(val_r1)
        history["val_r5"].append(val_r5)

        tag = ""
        if val_r1 > best_val_r1:
            best_val_r1 = val_r1
            atomic_torch_save({"model": lit_model.state_dict(), "epoch": ep, "val_r1": val_r1, "history": history}, best_path)
            tag = " ★ BEST"
        print(f"[LiT] Epoch {ep:02d}/{cfg.epochs} | loss={avg_loss:.4f} | val R@1={val_r1:.2f}% | R@5={val_r5:.2f}% | {time.time() - t_ep:.1f}s{tag}")

    jdump(history, hist_path)
    lit_model.load_state_dict(torch.load(best_path, map_location=device, weights_only=False)["model"])
    lit_model.eval()
    return lit_model, backbone, history


@torch.no_grad()
def eval_lit_benchmark(lit_model, backbone, tokenizer, cfg, device):
    """Đánh giá đầy đủ Zero-Shot (7 tập — Bảng 11) và MSCOCO 5k Retrieval (Bảng 13) cho mô hình LiT."""
    lit_model.eval()
    backbone.eval()
    use_amp = str(device).startswith("cuda")
    eval_tf = T.Compose([
        T.Resize(cfg.train_res, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(cfg.train_res),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    def _eval_zs(ds, class_names, name):
        w_list = []
        for cname in class_names:
            clean = str(cname).replace("_", " ")
            ids = tokenizer.encode_batch([t.format(clean) for t in OPENAI_80_TEMPLATES], cfg.ctx_len).long().to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                e = lit_model.encode_text(ids).float().mean(dim=0)
            w_list.append(F.normalize(e, dim=-1))
        w_mat = torch.stack(w_list, dim=0)

        loader = torch.utils.data.DataLoader(ds, batch_size=256, shuffle=False, num_workers=2)
        ok1 = ok5 = tot = 0
        for xb, yb in loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                ze = lit_model.encode_img_feat(backbone(xb)).float()
            logits = ze @ w_mat.T
            ok1 += int((logits.argmax(dim=1) == yb).sum().item())
            k = min(5, logits.shape[1])
            ok5 += int((logits.topk(k, dim=1).indices == yb[:, None]).any(dim=1).sum().item())
            tot += len(yb)
        t1, t5 = round(100.0 * ok1 / tot, 2), round(100.0 * ok5 / tot, 2)
        print(f"  [LiT Zero-Shot] {name:14s} -> Top-1: {t1:6.2f}% | Top-5: {t5:6.2f}% ({tot:,} ảnh)")
        res = {"top1_domain_prompt_ensemble": t1, "top5_domain_prompt_ensemble": t5, "n": tot}
        ref = PAPER_RN50_BENCHMARKS.get(name.lower().replace("-", "").replace(" ", ""))
        if ref:
            res["paper_clip_rn50_zero_shot"] = ref["zs"]
            res["paper_clip_rn50_linear_probe"] = ref["lp"]
        return res

    zs_results = {}
    for dname in ["stl10", "cifar10", "cifar100", "food101", "pets", "flowers102"]:
        try:
            spec = eval_data.load_eval_dataset(dname, cfg.raw_dir, eval_tf, include_train=False)
            zs_results[dname] = _eval_zs(spec["test"], spec["classes"], dname)
        except Exception as e:
            print(f"  [LiT] bỏ qua {dname}: {e}")

    try:
        imgnette = torchvision.datasets.Imagenette(root=str(cfg.raw_dir), split="val", size="320px", download=True, transform=eval_tf)
        zs_results["imagenette"] = _eval_zs(imgnette, evaluate.IMAGENETTE_CLASSES, "Imagenette")
    except Exception as e:
        print(f"  [LiT] bỏ qua Imagenette: {e}")

    retrieval_results = {}
    try:
        coco5k = eval_data.load_mscoco_5k_val(cfg)
        loader = torch.utils.data.DataLoader(
            eval_data.ImagePathDataset(coco5k["paths"], eval_tf), batch_size=256, shuffle=False, num_workers=2
        )
        zi_l = []
        for xb in loader:
            xb = xb.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                zi_l.append(lit_model.encode_img_feat(backbone(xb)).float().cpu())
        zi = torch.cat(zi_l, dim=0)

        zt_l = []
        caps = coco5k["captions"]
        for st in range(0, len(caps), 512):
            ids = tokenizer.encode_batch(caps[st : st + 512], cfg.ctx_len).long().to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                zt_l.append(lit_model.encode_text(ids).float().cpu())
        zt = torch.cat(zt_l, dim=0)

        ret = evaluate.compute_multi_caption_retrieval(zi, zt, coco5k["img_to_txt"], coco5k["txt_to_img"])
        ret["paper_table13_clip_best"] = PAPER_TABLE13_RETRIEVAL["MSCOCO_5k"]
        retrieval_results["MSCOCO_5k"] = ret
    except Exception as e:
        print(f"  [LiT] bỏ qua MSCOCO 5k Retrieval: {e}")

    return {"zero_shot": zs_results, "retrieval": retrieval_results}
