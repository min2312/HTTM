"""Vòng huấn luyện có checkpoint nguyên tử và tiền xử lý GPU (roi_align) cho kịch bản Web-scale 200k."""

import math
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.ops import roi_align

import models
from utils import atomic_torch_save, jdump


def get_rng_state():
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


def make_gpu_norm_tensors(cfg, device):
    mean = torch.tensor(cfg.clip_mean, device=device, dtype=torch.float32).view(1, 3, 1, 1) * 255.0
    std = torch.tensor(cfg.clip_std, device=device, dtype=torch.float32).view(1, 3, 1, 1) * 255.0
    return mean, std


def preprocess_train_gpu(x_uint8, image_size, mean_t, std_t, crop_scale=(0.55, 1.0), hflip=False):
    """Tiền xử lý và random square crop trực tiếp trên GPU bằng roi_align."""
    device = mean_t.device
    x = x_uint8.to(device, non_blocking=True).permute(0, 3, 1, 2).float()
    b, _, h, w = x.shape
    area = torch.empty(b, device=device).uniform_(crop_scale[0], crop_scale[1])
    side = (area.sqrt() * min(h, w)).clamp(min=16, max=min(h, w))
    x0 = torch.rand(b, device=device) * (w - side)
    y0 = torch.rand(b, device=device) * (h - side)
    boxes = torch.stack([torch.arange(b, device=device, dtype=torch.float32), x0, y0, x0 + side, y0 + side], dim=1)
    x = roi_align(x, boxes, (image_size, image_size), sampling_ratio=2, aligned=True)
    if hflip:
        flip = torch.rand(b, device=device) < 0.5
        x[flip] = x[flip].flip(-1)
    return (x - mean_t) / std_t


def preprocess_eval_gpu(x_uint8, image_size, mean_t, std_t):
    """Tiền xử lý ảnh đánh giá trên GPU (resize bilinear + antialias + normalize)."""
    x = x_uint8.to(mean_t.device, non_blocking=True).permute(0, 3, 1, 2).float()
    if x.shape[-2] != image_size or x.shape[-1] != image_size:
        x = F.interpolate(x, size=(image_size, image_size), mode="bilinear", align_corners=False, antialias=True)
    return (x - mean_t) / std_t


def build_optimizer(model, lr, weight_decay):
    """AdamW đúng chuẩn CLIP §2.5: chỉ áp weight_decay cho tham số bậc >= 2."""
    decay = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr,
        betas=(0.9, 0.98),
        eps=1e-6,
    )


def cosine_lr(step, total_steps, warmup_steps, base_lr):
    """Lịch học linear warmup + cosine decay (CLIP §2.5)."""
    if step < warmup_steps:
        return base_lr * (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def get_batch_indices(step, train_idx, batch_size, steps_per_epoch, seed):
    epoch = step // steps_per_epoch
    within = step % steps_per_epoch
    perm = np.random.RandomState(seed + epoch).permutation(train_idx)
    return perm[within * batch_size : (within + 1) * batch_size]


@torch.no_grad()
def validate_web_clip(model, images, tokens, val_idx, cfg, device, batch_size=128):
    """Tính val_loss và Image<->Text R@1 trên tập validation tách rời."""
    was_training = model.training
    model.eval()
    mean_t, std_t = make_gpu_norm_tensors(cfg, device)
    use_amp = str(device).startswith("cuda")

    zi_list, zt_list = [], []
    total_loss, n_seen = 0.0, 0
    for st in range(0, len(val_idx), batch_size):
        ids = val_idx[st : st + batch_size]
        xb = preprocess_eval_gpu(images[ids], cfg.train_res, mean_t, std_t)
        tb = tokens[ids].to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            zi = model.encode_image(xb)
            zt = model.encode_text(tb)
            scale = model.logit_scale.exp().clamp(max=100.0)
            logits = scale * (zi @ zt.T)
        zi_list.append(zi.float())
        zt_list.append(zt.float())
        total_loss += float(models.symmetric_clip_loss(logits.float()).item()) * len(ids)
        n_seen += len(ids)

    zi_all = torch.cat(zi_list, dim=0)
    zt_all = torch.cat(zt_list, dim=0)
    sim = zi_all @ zt_all.T
    labels = torch.arange(len(val_idx), device=device)
    r1_i = float((sim.argmax(dim=1) == labels).float().mean().item() * 100.0)
    r1_t = float((sim.T.argmax(dim=1) == labels).float().mean().item() * 100.0)

    model.train(was_training)
    return {
        "val_loss": total_loss / max(1, n_seen),
        "image_to_text_R1": r1_i,
        "text_to_image_R1": r1_t,
    }


def train_web_run(run_name, arch, cfg, images, tokens, train_idx, val_idx, tokenizer, device):
    """Huấn luyện 1 run trên pool web-scale (CLIP RN50/ViT, BoW hoặc Transformer LM) có resume checkpoint."""
    run_dir = cfg.runs_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    last_path = run_dir / "last.pt"
    best_path = run_dir / "best.pt"
    final_path = run_dir / "final.pt"
    hist_path = run_dir / "history.json"

    model = models.build_model(arch, cfg, vocab_size=tokenizer.vocab_size, eos_id=tokenizer.eos_id).to(device)
    if final_path.exists():
        ckpt = torch.load(final_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        print(f"[{run_name}] Đã có final.pt — nạp trọng số đã huấn luyện.")
        return model, ckpt.get("history", {})

    optimizer = build_optimizer(model, cfg.lr, cfg.wd)
    use_amp = str(device).startswith("cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    steps_per_epoch = max(1, len(train_idx) // cfg.batch)
    n_epochs = cfg.epochs_bow if arch == "bow_rn50" else cfg.epochs
    total_steps = steps_per_epoch * n_epochs
    warmup_steps = max(1, int(total_steps * cfg.warmup_fraction))
    mean_t, std_t = make_gpu_norm_tensors(cfg, device)

    history = {"train_loss": [], "validation": []}
    start_step = 0
    best_r1 = -1.0

    if last_path.exists():
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        if ck.get("total_steps") == total_steps:
            model.load_state_dict(ck["model"])
            optimizer.load_state_dict(ck["optimizer"])
            scaler.load_state_dict(ck["scaler"])
            start_step = int(ck["step"])
            history = ck.get("history", history)
            best_r1 = float(ck.get("best_r1", -1.0))
            if "rng" in ck:
                restore_rng_state(ck["rng"])
            print(f"[{run_name}] Resume từ step {start_step}/{total_steps}")

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[{run_name}] arch={arch} | params={n_params:.2f}M | steps={total_steps:,} | BS={cfg.batch}")

    model.train()
    running_loss, running_n = 0.0, 0
    t0 = time.time()

    for step in range(start_step, total_steps):
        idx = get_batch_indices(step, train_idx, cfg.batch, steps_per_epoch, cfg.seed)
        xb = preprocess_train_gpu(images[idx], cfg.train_res, mean_t, std_t, crop_scale=cfg.crop_scale)
        ids = tokens[idx].to(device, non_blocking=True)

        cur_lr = cosine_lr(step, total_steps, warmup_steps, cfg.lr)
        for group in optimizer.param_groups:
            group["lr"] = cur_lr

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            if arch in ("clip_rn50", "clip_vit"):
                li, lt = model(xb, ids)
                loss = models.symmetric_clip_loss(li.float(), lt.float())
            elif arch == "bow_rn50":
                loss = models.bow_loss(
                    model(xb), ids, pad_id=tokenizer.pad_id, sos_id=tokenizer.sos_id, eos_id=tokenizer.eos_id
                )
            elif arch == "lm_rn50":
                loss = models.lm_loss(model(xb, ids).float(), ids, pad_id=tokenizer.pad_id)
            else:
                raise ValueError(arch)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
        scaler.step(optimizer)
        scaler.update()

        if hasattr(model, "logit_scale"):
            with torch.no_grad():
                model.logit_scale.clamp_(0.0, math.log(100.0))

        running_loss += float(loss.detach().item())
        running_n += 1
        done = step + 1

        if done % 50 == 0 or done == total_steps:
            avg = running_loss / max(1, running_n)
            entry = {"step": done, "loss": avg, "lr": cur_lr}
            if hasattr(model, "logit_scale"):
                entry["temperature"] = float(1.0 / model.logit_scale.exp().item())
            history["train_loss"].append(entry)
            tau_str = f" | tau {entry['temperature']:.4f}" if "temperature" in entry else ""
            print(f"[{run_name}] step {done:>6}/{total_steps} | loss {avg:.4f}{tau_str} | {(time.time() - t0) / 60:.1f}m")
            running_loss, running_n = 0.0, 0

        if arch in ("clip_rn50", "clip_vit") and (done % cfg.probe_every == 0 or done == total_steps):
            metrics = validate_web_clip(model, images, tokens, val_idx, cfg, device)
            metrics["step"] = done
            history["validation"].append(metrics)
            print(f"[{run_name}] VAL: {metrics}")
            if metrics["image_to_text_R1"] > best_r1:
                best_r1 = metrics["image_to_text_R1"]
                atomic_torch_save({"step": done, "model": model.state_dict(), "metrics": metrics}, best_path)

        if done % cfg.ckpt_every == 0 or done == total_steps:
            atomic_torch_save(
                {
                    "step": done,
                    "total_steps": total_steps,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict(),
                    "history": history,
                    "best_r1": best_r1,
                    "rng": get_rng_state(),
                },
                last_path,
            )
            jdump(history, hist_path)

    atomic_torch_save(
        {"model": model.state_dict(), "history": history, "best_r1": best_r1, "completed_steps": total_steps},
        final_path,
    )
    return model, history

