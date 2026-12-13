"""Xuất mô hình CLIP (from-scratch hoặc LiT) sang ONNX (opset 14, không ArgMax) và đóng gói ZIP cho demo.html."""

import argparse
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from PIL import Image
from tokenizers import Tokenizer

import lit_train
import models
from config import MODEL_SCALES, PRESETS, build_config
from prompts import OPENAI_80_TEMPLATES


class ONNXCLIPImageEncoder(nn.Module):
    """Wrapper xuất Image Encoder của CLIP sang ONNX sạch."""

    def __init__(self, clip_model):
        super().__init__()
        self.visual = clip_model.visual
        self.W_i = clip_model.W_i

    def forward(self, pixel_values):
        out = self.visual(pixel_values) @ self.W_i
        return out / torch.sqrt(torch.sum(out * out, dim=-1, keepdim=True) + 1e-8)


class ONNXCLIPTextEncoder(nn.Module):
    """Wrapper xuất Text Encoder của CLIP sang ONNX không dùng ArgMax (tương thích ONNX Runtime Web)."""

    def __init__(self, clip_model, eos_id):
        super().__init__()
        self.text = clip_model.text
        self.W_t = clip_model.W_t
        self.eos_id = int(eos_id)

    def forward(self, input_ids):
        t = self.text
        b, seq_len = input_ids.shape
        x = t.token_embedding(input_ids) + t.positional_embedding[:seq_len].unsqueeze(0)
        for blk in t.blocks:
            x = blk(x)
        x = t.ln_final(x)

        is_eos = (input_ids == self.eos_id).to(torch.int64)
        positions = torch.arange(seq_len, dtype=torch.int64, device=input_ids.device).unsqueeze(0).expand(b, seq_len)
        eos_masked = torch.where(is_eos > 0, positions, torch.full_like(positions, -1))
        eos_pos = torch.clamp(torch.max(eos_masked, dim=1).values, min=0, max=seq_len - 1)
        gather_idx = eos_pos.view(b, 1, 1).expand(b, 1, x.shape[-1])
        feat = torch.gather(x, dim=1, index=gather_idx).squeeze(1)

        out = feat @ self.W_t
        return out / torch.sqrt(torch.sum(out * out, dim=-1, keepdim=True) + 1e-8)


class ONNXLiTImageEncoder(nn.Module):
    """Wrapper xuất Image Encoder của LiT (ResNet-50 frozen + projection) sang ONNX."""

    def __init__(self, backbone, image_projection):
        super().__init__()
        self.backbone = backbone
        self.image_projection = image_projection

    def forward(self, pixel_values):
        out = self.image_projection(self.backbone(pixel_values))
        return out / torch.sqrt(torch.sum(out * out, dim=-1, keepdim=True) + 1e-8)


class ONNXLiTTextEncoder(nn.Module):
    """Wrapper xuất Text Encoder của LiT sang ONNX không dùng ArgMax."""

    def __init__(self, lit_model):
        super().__init__()
        self.text = lit_model.text
        self.proj = lit_model.text_projection

    def forward(self, input_ids):
        out = self.proj(self.text(input_ids))
        return out / torch.sqrt(torch.sum(out * out, dim=-1, keepdim=True) + 1e-8)


def _export_and_verify(img_enc, txt_enc, export_dir, image_size, ctx_len, pad_id, sos_id, eos_id, embed_dim):
    img_onnx = export_dir / "image_encoder.onnx"
    txt_onnx = export_dir / "text_encoder.onnx"

    dummy_img = torch.randn(1, 3, image_size, image_size, dtype=torch.float32)
    dummy_txt = torch.full((1, ctx_len), pad_id, dtype=torch.int64)
    dummy_txt[0, 0] = sos_id
    dummy_txt[0, 1] = eos_id

    kw = dict(opset_version=14, do_constant_folding=True)
    for mod, dummy, out_p, in_name, out_name in [
        (img_enc, dummy_img, img_onnx, "pixel_values", "image_embed"),
        (txt_enc, dummy_txt, txt_onnx, "input_ids", "text_embed"),
    ]:
        try:
            torch.onnx.export(
                mod.eval().cpu(),
                dummy,
                str(out_p),
                input_names=[in_name],
                output_names=[out_name],
                dynamic_axes={in_name: {0: "batch"}, out_name: {0: "batch"}},
                dynamo=False,
                **kw,
            )
        except TypeError:
            torch.onnx.export(
                mod.eval().cpu(),
                dummy,
                str(out_p),
                input_names=[in_name],
                output_names=[out_name],
                dynamic_axes={in_name: {0: "batch"}, out_name: {0: "batch"}},
                **kw,
            )

    assert not any(n.op_type == "ArgMax" for n in onnx.load(str(txt_onnx)).graph.node), "Phát hiện node ArgMax trong ONNX!"

    ort_img = ort.InferenceSession(str(img_onnx), providers=["CPUExecutionProvider"])
    ort_txt = ort.InferenceSession(str(txt_onnx), providers=["CPUExecutionProvider"])
    out_i = ort_img.run(None, {"pixel_values": dummy_img.numpy()})[0]
    out_t = ort_txt.run(None, {"input_ids": dummy_txt.numpy()})[0]
    assert out_i.shape == (1, embed_dim), f"Sai shape image_embed: {out_i.shape}"
    assert out_t.shape == (1, embed_dim), f"Sai shape text_embed: {out_t.shape}"
    print(f"Đã xuất & kiểm chứng ONNX thành công: image={out_i.shape}, text={out_t.shape}")
    return img_onnx, txt_onnx


def _collect_coco_val_samples(cfg, export_dir, classes=("car", "dog", "cat", "bird"), per_class=5):
    """Chọn ảnh đơn nhãn sạch từ MS COCO val2017 làm bộ kiểm chứng trực quan trong demo.html."""
    samples_dir = export_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    coco_dir = cfg.data_root / "coco2017"
    coco_dir.mkdir(parents=True, exist_ok=True)
    inst_json = coco_dir / "annotations" / "instances_val2017.json"
    if not inst_json.exists():
        ann_zip = coco_dir / "annotations_trainval2017.zip"
        if not ann_zip.exists():
            urllib.request.urlretrieve(
                "http://images.cocodataset.org/annotations/annotations_trainval2017.zip", ann_zip
            )
        with zipfile.ZipFile(ann_zip, "r") as zf:
            zf.extract("annotations/instances_val2017.json", coco_dir)

    val_dir = cfg.raw_dir / "coco_val2017" / "val2017"
    if not val_dir.exists():
        val_zip = coco_dir / "val2017.zip"
        if not val_zip.exists():
            urllib.request.urlretrieve("http://images.cocodataset.org/zips/val2017.zip", val_zip)
        (cfg.raw_dir / "coco_val2017").mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(val_zip, "r") as zf:
            zf.extractall(cfg.raw_dir / "coco_val2017")

    inst = json.loads(inst_json.read_text(encoding="utf-8"))
    cat_map = {c["id"]: c["name"] for c in inst["categories"]}
    img_info = {im["id"]: im for im in inst["images"]}
    anns_by_img = {}
    for a in inst["annotations"]:
        if a.get("iscrowd", 0) == 0:
            anns_by_img.setdefault(a["image_id"], []).append(a)

    candidates = {c: [] for c in classes}
    for img_id, anns in anns_by_img.items():
        im = img_info[img_id]
        cats = {cat_map[a["category_id"]] for a in anns}
        if len(cats) == 1:
            cname = next(iter(cats))
            if cname in candidates:
                ratio = max(float(a["area"]) / float(im["width"] * im["height"]) for a in anns)
                if ratio >= 0.12:
                    candidates[cname].append((ratio, im["file_name"]))

    samples = []
    for cname in classes:
        for idx_c, (_, fname) in enumerate(sorted(candidates[cname], reverse=True)[:per_class], 1):
            rel = f"samples/{cname}_{idx_c}.jpg"
            im_pil = Image.open(val_dir / fname).convert("RGB")
            w, h = im_pil.size
            side = min(w, h)
            im_pil = im_pil.crop(((w - side) // 2, (h - side) // 2, (w + side) // 2, (h + side) // 2)).resize(
                (cfg.train_res, cfg.train_res), Image.Resampling.BICUBIC
            )
            im_pil.save(export_dir / rel, format="JPEG", quality=92)
            samples.append({"id": f"{cname}_{idx_c}", "file": rel, "gt_class": cname})
    return samples


def export_web_zip(cfg, ckpt_path, tok_path, out_zip, mode="clip", arch="clip_rn50", include_samples=True):
    """Xuất trọn gói model ONNX + tokenizer BPE + meta.json + ảnh mẫu thành 1 file .zip cho demo.html."""
    tok_path = Path(tok_path)
    tok = Tokenizer.from_file(str(tok_path))
    tok_raw = json.loads(tok_path.read_text(encoding="utf-8"))
    pad_id = tok.token_to_id("<pad>")
    sos_id = tok.token_to_id("<sos>")
    eos_id = tok.token_to_id("<eos>")
    vocab_size = tok.get_vocab_size()

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt

    if mode == "lit":
        lit_m = lit_train.LiTModel(
            vocab_size=vocab_size,
            ctx_len=cfg.ctx_len,
            img_dim=2048,
            embed_dim=cfg.embed_dim,
            text_width=cfg.text_width,
            text_layers=cfg.text_layers,
            text_heads=cfg.text_heads,
            eos_id=eos_id,
        )
        lit_m.load_state_dict(state_dict)
        backbone = lit_train.build_frozen_resnet50("cpu")
        img_enc = ONNXLiTImageEncoder(backbone, lit_m.image_projection)
        txt_enc = ONNXLiTTextEncoder(lit_m)
        logit_scale_exp = float(lit_m.logit_scale.exp().clamp(max=100.0).item())
        mean_v, std_v = list(lit_train.IMAGENET_MEAN), list(lit_train.IMAGENET_STD)
        model_label = "CLIP LiT RN50-Pretrained (200k)"
    else:
        clip_m = models.build_model(arch, cfg, vocab_size=vocab_size, eos_id=eos_id)
        clip_m.load_state_dict(state_dict)
        img_enc = ONNXCLIPImageEncoder(clip_m)
        txt_enc = ONNXCLIPTextEncoder(clip_m, eos_id)
        logit_scale_exp = float(clip_m.logit_scale.exp().clamp(max=100.0).item())
        mean_v, std_v = list(cfg.clip_mean), list(cfg.clip_std)
        model_label = f"CLIP {arch} ({cfg.preset})"

    export_dir = cfg.res_dir / f"onnx_export_{mode}"
    if export_dir.exists():
        shutil.rmtree(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)

    _export_and_verify(img_enc, txt_enc, export_dir, cfg.train_res, cfg.ctx_len, pad_id, sos_id, eos_id, cfg.embed_dim)

    demo_classes = ["car", "dog", "cat", "bird"]
    samples = _collect_coco_val_samples(cfg, export_dir, classes=demo_classes, per_class=5) if include_samples else []

    meta = {
        "model_name": model_label,
        "img_size": cfg.train_res,
        "ctx_len": cfg.ctx_len,
        "embed_dim": cfg.embed_dim,
        "logit_scale_exp": logit_scale_exp,
        "mean": mean_v,
        "std": std_v,
        "classes": demo_classes,
        "templates": OPENAI_80_TEMPLATES,
        "bpe": {
            "vocab": tok_raw["model"]["vocab"],
            "merges": [" ".join(m) if isinstance(m, list) else m for m in tok_raw["model"]["merges"]],
            "pad_id": pad_id,
            "sos_id": sos_id,
            "eos_id": eos_id,
        },
        "samples": samples,
    }
    (export_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    out_zip = Path(out_zip)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in export_dir.rglob("*"):
            if f.is_file():
                zf.write(f, arcname=str(f.relative_to(export_dir)))
    print(f"Đã đóng gói Web Demo ZIP tại: {out_zip} ({out_zip.stat().st_size / 1e6:.1f} MB)")
    return out_zip


def parse_args():
    parser = argparse.ArgumentParser(description="Xuất mô hình CLIP / LiT sang ONNX ZIP cho demo.html")
    parser.add_argument("--preset", default="standard", choices=list(PRESETS))
    parser.add_argument("--model-scale", default="compact", choices=list(MODEL_SCALES))
    parser.add_argument("--mode", default="clip", choices=["clip", "lit"])
    parser.add_argument("--arch", default="clip_rn50", choices=["clip_rn50", "clip_vit"])
    parser.add_argument("--ckpt", required=True, help="Đường dẫn tới checkpoint (.pt)")
    parser.add_argument("--tokenizer", required=True, help="Đường dẫn tới bpe_tokenizer.json")
    parser.add_argument("--out", default="clip_web_demo.zip", help="Đường dẫn file .zip đầu ra")
    parser.add_argument("--no-samples", action="store_true", help="Không đính kèm 20 ảnh mẫu COCO val2017")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = build_config(args.preset, model_scale=args.model_scale)
    export_web_zip(cfg, args.ckpt, args.tokenizer, args.out, mode=args.mode, arch=args.arch, include_samples=not args.no_samples)
