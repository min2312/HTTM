import os
from pathlib import Path
from types import SimpleNamespace

PRESETS = {
    # Source 1 (v5): CC3M 80k + CC12M 80k + MS COCO 2017 40k = 200k cặp ở 224x224, 32 epochs
    "standard": dict(
        track="web_200k",
        n_pool=200_000,
        n_val=2_000,
        cc3m_target=80_000,
        cc12m_target=80_000,
        coco_target=40_000,
        store_res=224,
        train_res=224,
        batch=128,
        epochs=32,
        epochs_bow=32,
        steps=49_472,
        ctx_len=48,
        vocab_target=16_000,
        lr=3e-4,
        wd=0.2,
        warmup_fraction=0.05,
        eval_cap=5_000,
        lp_cap=8_000,
        probe_every=1_000,
        ckpt_every=500,
        seed=42,
    ),
    # Source 2 (Colab COCO 10 lớp): đối chứng kiểm soát ~28.386 ảnh đơn nhãn sạch (~141.930 cặp) ở 224x224
    "coco10": dict(
        track="coco10",
        n_pool=141_930,
        n_val=1_217,
        max_train_per_class=4_000,
        max_test_per_class=200,
        store_res=224,
        train_res=224,
        batch=256,
        epochs=60,
        epochs_rn50=60,
        epochs_bow=30,
        epochs_vit=50,
        steps=6_600,
        ctx_len=48,
        vocab_target=8_000,
        lr=5e-4,
        wd=0.2,
        warmup_fraction=0.05,
        eval_cap=3_000,
        lp_cap=5_000,
        probe_every=500,
        ckpt_every=500,
        seed=0,
    ),
    "large": dict(
        track="web_600k",
        n_pool=600_000,
        n_val=5_000,
        cc3m_target=250_000,
        cc12m_target=250_000,
        coco_target=100_000,
        store_res=224,
        train_res=224,
        batch=512,
        epochs=32,
        epochs_bow=32,
        steps=37_000,
        ctx_len=76,
        vocab_target=16_384,
        lr=5e-4,
        wd=0.2,
        warmup_fraction=0.05,
        eval_cap=10_000,
        lp_cap=10_000,
        probe_every=1_000,
        ckpt_every=1_000,
        seed=42,
    ),
    # Kịch bản bổ sung LiT (Locked-image Tuning): khóa ResNet-50 ImageNet + train Text Encoder trên cùng 200k
    "lit": dict(
        track="lit_200k",
        n_pool=200_000,
        n_val=2_000,
        cc3m_target=80_000,
        cc12m_target=80_000,
        coco_target=40_000,
        store_res=224,
        train_res=224,
        batch=512,
        epochs=15,
        epochs_bow=0,
        steps=5_790,
        ctx_len=48,
        vocab_target=16_000,
        lr=5e-4,
        wd=0.2,
        warmup_fraction=0.05,
        eval_cap=5_000,
        lp_cap=8_000,
        probe_every=500,
        ckpt_every=500,
        seed=42,
    ),
}

MODEL_SCALES = {
    "compact": dict(
        rn_width=32,
        rn_heads=16,
        vit_patch=16,
        vit_width=384,
        vit_layers=6,
        vit_heads=6,
        text_width=384,
        text_layers=6,
        text_heads=6,
        embed_dim=256,
    ),
    "full_paper": dict(
        rn_width=64,
        rn_heads=32,
        vit_patch=32,
        vit_width=768,
        vit_layers=12,
        vit_heads=12,
        text_width=512,
        text_layers=12,
        text_heads=8,
        embed_dim=512,
    ),
}

SOURCES = ["pixparse/cc3m-wds", "pixparse/cc12m-wds"]

# Bộ đánh giá Zero-Shot (Bảng 11 bài báo CLIP + mở rộng 9 tập chuẩn)
EVAL_NAMES = [
    "cifar10",
    "cifar100",
    "stl10",
    "food101",
    "pets",
    "flowers102",
    "mnist",
    "eurosat",
    "gtsrb",
    "dtd",
]
PROBE_NAMES = ["cifar10", "cifar100", "stl10", "food101", "pets", "flowers102"]

ENABLED_RUNS = [
    "clip_rn50_broad",
    "bow_rn50_broad",
    "lm_rn50_broad",
    "clip_vit_broad",
    "clip_rn50_narrow",
    "clip_rn50_broad_small",
]


def resolve_root(preset="standard"):
    env = os.environ.get("CLIP_ROOT")
    if env:
        return Path(env)
    drive = Path("/content/drive/MyDrive")
    if drive.exists():
        if preset == "coco10":
            return drive / "CLIP_Paper_Replication"
        return drive / "CLIP_Replication_v5_3datasets_224px_60ep"
    return Path("workspace")


def build_config(preset="standard", narrow_topic="people", model_scale="compact"):
    cfg = SimpleNamespace(**PRESETS[preset], **MODEL_SCALES[model_scale])
    if preset == "lit":
        cfg.text_width = 512
        cfg.text_layers = 6
        cfg.text_heads = 8
        cfg.embed_dim = 512
    cfg.preset = preset
    cfg.model_scale = model_scale
    cfg.narrow_topic = narrow_topic
    cfg.sources = list(SOURCES)
    cfg.eval_names = list(EVAL_NAMES)
    cfg.probe_names = list(PROBE_NAMES)
    cfg.enabled_runs = list(ENABLED_RUNS)
    cfg.crop_scale = (0.5, 1.0)
    cfg.max_grad_norm = 1.0
    cfg.clip_mean = (0.48145466, 0.4578275, 0.40821073)
    cfg.clip_std = (0.26862954, 0.26130258, 0.27577711)

    cfg.root = resolve_root(preset)
    cfg.data_root = cfg.root / "data"
    cfg.parts_dir = cfg.data_root / "parts"
    cfg.eval_dir = cfg.data_root / "eval_cache"
    cfg.coco10_dir = cfg.data_root / "coco10_224"
    cfg.tok_dir = cfg.data_root / "tokenizer"
    cfg.runs_dir = cfg.root / "runs" / preset
    cfg.res_dir = cfg.root / "results" / preset
    scratch = Path(os.environ.get("CLIP_SCRATCH", "/content" if Path("/content").exists() else "scratch"))
    cfg.raw_dir = scratch / "raw_datasets"
    cfg.hf_tmp = scratch / "hf_tmp"
    for p in [
        cfg.parts_dir,
        cfg.eval_dir,
        cfg.coco10_dir,
        cfg.tok_dir,
        cfg.runs_dir,
        cfg.res_dir,
        cfg.raw_dir,
        cfg.hf_tmp,
    ]:
        p.mkdir(parents=True, exist_ok=True)
    return cfg
