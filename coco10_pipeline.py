"""Pipeline huấn luyện và đánh giá Kịch bản 2: COCO 10 lớp đối chứng (TN1–TN6 theo arXiv:2103.00020)."""

import math
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

import eval_data
import evaluate
import models
import text_tokenizer
import train
from prompts import COCO10_CLASSES, OPENAI_80_TEMPLATES
from utils import atomic_torch_save, jdump


def prepare_coco10_data(cfg):
    """Tải và lọc toàn bộ ảnh đơn nhãn sạch 10 lớp COCO 2017 (train2017 & val2017) + huấn luyện BPE tokenizer."""
    train_recs = eval_data.prepare_coco10_split(cfg, "train2017", cfg.max_train_per_class, classes=COCO10_CLASSES)
    test_recs = eval_data.prepare_coco10_split(cfg, "val2017", cfg.max_test_per_class, classes=COCO10_CLASSES)
    all_caps = [c for r in train_recs for c in r["captions"]]
    tokenizer = text_tokenizer.build_tokenizer(cfg, all_caps)
    train_cap_ids = torch.stack([tokenizer.encode_batch(r["captions"], cfg.ctx_len) for r in train_recs])
    print(
        f"COCO-10: {len(train_recs):,} ảnh train ({len(all_caps):,} cặp) | "
        f"{len(test_recs):,} ảnh test | vocab={tokenizer.vocab_size}"
    )
    return {
        "train_records": train_recs,
        "test_records": test_recs,
        "train_cap_ids": train_cap_ids,
        "caps": all_caps,
        "tokenizer": tokenizer,
    }


def train_coco10_run(run_name, arch, cfg, train_records, train_cap_ids, test_records, tokenizer, device):
    """Huấn luyện từ đầu 1 mô hình trên COCO 10 lớp (CLIP Modified RN50, CLIP ViT hoặc BoW Predictive)."""
    run_dir = cfg.runs_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    final_path = run_dir / "final.pt"
    hist_path = run_dir / "history.json"

    model = models.build_model(arch, cfg, vocab_size=tokenizer.vocab_size, eos_id=tokenizer.eos_id).to(device)
    if final_path.exists():
        ckpt = torch.load(final_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        print(f"[{run_name}] Đã có final.pt — nạp trọng số đã huấn luyện.")
        return model, ckpt.get("history", {})

    train_tf = eval_data.build_train_transform(cfg.train_res, cfg.clip_mean, cfg.clip_std, crop_scale=cfg.crop_scale)
    eval_tf = eval_data.build_eval_transform(cfg.train_res, cfg.clip_mean, cfg.clip_std)
    ds = eval_data.COCOCLIPDataset(train_records, train_cap_ids, train_tf)
    loader = DataLoader(ds, batch_size=cfg.batch, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)

    if arch == "bow_rn50":
        epochs = getattr(cfg, "epochs_bow", 30)
    elif arch == "clip_vit":
        epochs = getattr(cfg, "epochs_vit", 50)
    else:
        epochs = getattr(cfg, "epochs_rn50", cfg.epochs)

    optimizer = train.build_optimizer(model, cfg.lr, cfg.wd)
    use_amp = str(device).startswith("cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    total_steps = max(1, epochs * len(loader))
    warmup_steps = max(1, int(cfg.warmup_fraction * total_steps))
    test_paths = [r["path"] for r in test_records]
    test_y = np.array([r["label"] for r in test_records], dtype=np.int64)

    hist = {"loss": [], "tau": [], "val_zs": [], "eval_epochs": []}
    global_step = 0
    t0 = time.time()

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[{run_name}] COCO-10 arch={arch} | params={n_params:.2f}M | epochs={epochs} | BS={cfg.batch}")

    for ep in range(epochs):
        model.train()
        run_loss = 0.0
        for imgs, cap_ids in loader:
            imgs = imgs.to(device, non_blocking=True)
            cap_ids = cap_ids.to(device, non_blocking=True)
            cur_lr = train.cosine_lr(global_step, total_steps, warmup_steps, cfg.lr)
            for group in optimizer.param_groups:
                group["lr"] = cur_lr

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                if arch in ("clip_rn50", "clip_vit"):
                    li, lt = model(imgs, cap_ids)
                    loss = models.symmetric_clip_loss(li.float(), lt.float())
                else:
                    loss = models.bow_loss(
                        model(imgs), cap_ids, pad_id=tokenizer.pad_id, sos_id=tokenizer.sos_id, eos_id=tokenizer.eos_id
                    )

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if hasattr(model, "logit_scale"):
                with torch.no_grad():
                    model.logit_scale.clamp_(0.0, math.log(100.0))
            run_loss += float(loss.detach().item())
            global_step += 1

        avg_loss = run_loss / max(1, len(loader))
        hist["loss"].append(avg_loss)
        if hasattr(model, "logit_scale"):
            hist["tau"].append(1.0 / model.logit_scale.exp().item())

        if (ep + 1) % 5 == 0 or ep == 0 or ep == epochs - 1:
            if arch in ("clip_rn50", "clip_vit"):
                _, e_te = evaluate.encode_paths(model, test_paths, eval_tf, device)
                w_cls = evaluate.build_zero_shot_weights(
                    model, tokenizer, COCO10_CLASSES, ["A photo of a {}."], cfg.ctx_len, device
                )
                zs1 = float(((e_te @ w_cls.T).argmax(dim=-1).numpy() == test_y).mean() * 100.0)
            else:
                te_ds = eval_data.PILListDataset(
                    [eval_data.Image.open(p).convert("RGB") for p in test_paths], test_y, eval_tf
                )
                zs1 = evaluate.eval_bow_zero_shot(model, tokenizer, te_ds, COCO10_CLASSES, device)
            hist["val_zs"].append(zs1)
            hist["eval_epochs"].append(ep + 1)
            tau_now = hist["tau"][-1] if hist["tau"] else 0.0
            print(
                f"  ep {ep + 1:2d}/{epochs} | loss {avg_loss:.3f} | τ={tau_now:.4f} | "
                f"val ZS={zs1:5.1f}% | {(time.time() - t0) / 60:.1f}m"
            )

    atomic_torch_save({"model": model.state_dict(), "history": hist, "classes": COCO10_CLASSES}, final_path)
    jdump(hist, hist_path)
    return model, hist


def eval_coco10_distribution_shift(model, tokenizer, coco_clf, shift_sets, ctx_len, device):
    """Đánh giá TN5 (Natural Distribution Shift): COCO-10 -> STL-10 & CIFAR-10 (3 lớp airplane, cat, dog)."""
    w_cls = evaluate.build_zero_shot_weights(model, tokenizer, COCO10_CLASSES, OPENAI_80_TEMPLATES, ctx_len, device).numpy()
    out = {}
    for sname, ds in shift_sets.items():
        x_zs, y = evaluate.encode_dataset(model, ds, device, mode="zs_embed")
        x_lp, _ = evaluate.encode_dataset(model, ds, device, mode="lp_feat")
        zs_acc = round(float(((x_zs @ w_cls.T).argmax(axis=1) == y).mean() * 100.0), 2)
        lp_acc = round(float(coco_clf.score(x_lp, y) * 100.0), 2)
        out[sname] = {"zero_shot": zs_acc, "linear_probe": lp_acc, "n_samples": int(len(y))}
    return out


def eval_coco10_all(cfg, trained, state, device):
    """Chạy toàn bộ chuỗi đánh giá TN1–TN6 cho kịch bản đối chứng COCO 10 lớp."""
    tokenizer = state["tokenizer"]
    eval_tf = eval_data.build_eval_transform(cfg.train_res, cfg.clip_mean, cfg.clip_std)
    tr_paths = [r["path"] for r in state["train_records"]]
    te_paths = [r["path"] for r in state["test_records"]]
    tr_y = np.array([r["label"] for r in state["train_records"]], dtype=np.int64)
    te_y = np.array([r["label"] for r in state["test_records"]], dtype=np.int64)

    m_rn50 = trained["clip_modified_rn50"]
    f_tr, _ = evaluate.encode_paths(m_rn50, tr_paths, eval_tf, device)
    f_te, e_te = evaluate.encode_paths(m_rn50, te_paths, eval_tf, device)

    # TN3: Prompt Engineering 3 mức (§3.1.4)
    prompt_acc, _ = evaluate.eval_prompt_engineering(
        m_rn50, tokenizer, e_te, te_y, COCO10_CLASSES, cfg.ctx_len, device
    )

    # TN4: Linear Probe & Few-Shot Linear Probe (§3.1.5)
    lp_acc, coco_clf = evaluate.eval_linear_probe(f_tr.numpy(), tr_y, f_te.numpy(), te_y)
    few_shot = evaluate.eval_few_shot_linear_probe(f_tr.numpy(), tr_y, f_te.numpy(), te_y, seed=cfg.seed)

    # TN5: Natural Distribution Shift (STL-10 & CIFAR-10)
    shift = eval_coco10_distribution_shift(m_rn50, tokenizer, coco_clf, state["shift_sets"], cfg.ctx_len, device)

    # TN2: Đánh giá thêm CLIP ViT nếu có
    vit_prompt_acc = None
    if "clip_vit" in trained:
        _, e_te_vit = evaluate.encode_paths(trained["clip_vit"], te_paths, eval_tf, device)
        vit_prompt_acc, _ = evaluate.eval_prompt_engineering(
            trained["clip_vit"], tokenizer, e_te_vit, te_y, COCO10_CLASSES, cfg.ctx_len, device
        )

    return {
        "preset": cfg.preset,
        "track": cfg.track,
        "histories": state.get("histories", {}),
        "prompt_engineering_rn50": prompt_acc,
        "prompt_engineering_vit": vit_prompt_acc,
        "linear_probe": {"coco10": lp_acc},
        "few_shot": few_shot,
        "few_shot_zs_ref": prompt_acc["Ensemble 80 templates (OpenAI)"],
        "distribution_shift": shift,
    }
