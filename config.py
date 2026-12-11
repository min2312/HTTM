import os
from pathlib import Path
from types import SimpleNamespace

PRESETS = {
    "standard": dict(n_pool=200_000, steps=6000, batch=256, eval_cap=5000, lp_cap=8000, probe_every=500, ckpt_every=500),
    "large": dict(n_pool=600_000, steps=20000, batch=512, eval_cap=10000, lp_cap=10000, probe_every=1000, ckpt_every=1000),
}

SOURCES = ["pixparse/cc3m-wds", "pixparse/cc12m-wds"]
EVAL_NAMES = ["cifar10", "cifar100", "stl10", "mnist", "eurosat", "gtsrb", "pets", "dtd", "tinyimagenet"]
PROBE_NAMES = ["cifar10", "cifar100", "stl10", "tinyimagenet"]
ENABLED_RUNS = [
    "clip_rn50_broad",
    "bow_rn50_broad",
    "lm_rn50_broad",
    "clip_vit_broad",
    "clip_rn50_narrow",
    "clip_rn50_broad_small",
]


def resolve_root():
    env = os.environ.get("CLIP_ROOT")
    if env:
        return Path(env)
    drive = Path("/content/drive/MyDrive")
    if drive.exists():
        return drive / "CLIP_Replication_v3"
    return Path("workspace")


def build_config(preset="standard", narrow_topic="people"):
    cfg = SimpleNamespace(**PRESETS[preset])
    cfg.preset = preset
    cfg.narrow_topic = narrow_topic
    cfg.sources = SOURCES
    cfg.eval_names = list(EVAL_NAMES)
    cfg.probe_names = list(PROBE_NAMES)
    cfg.enabled_runs = list(ENABLED_RUNS)
    cfg.n_val = 1000
    cfg.store_res = 72
    cfg.train_res = 64
    cfg.ctx_len = 32
    cfg.vocab_target = 16384
    cfg.crop_scale = (0.6, 1.0)
    cfg.lr = 5e-4
    cfg.wd = 0.2
    cfg.warmup = 300
    cfg.seed = 0
    cfg.clip_mean = (0.48145466, 0.4578275, 0.40821073)
    cfg.clip_std = (0.26862954, 0.26130258, 0.27577711)

    cfg.root = resolve_root()
    old_data = cfg.root.parent / "CLIP_Replication_v2" / "data"
    cfg.data_root = old_data if (old_data / "parts").exists() else cfg.root / "data"
    cfg.parts_dir = cfg.data_root / "parts"
    cfg.eval_dir = cfg.data_root / "eval_cache"
    cfg.tok_dir = cfg.root / "data"
    cfg.runs_dir = cfg.root / "runs" / preset
    cfg.res_dir = cfg.root / "results" / preset
    scratch = Path(os.environ.get("CLIP_SCRATCH", "/content" if Path("/content").exists() else "scratch"))
    cfg.raw_dir = scratch / "raw_datasets"
    cfg.hf_tmp = scratch / "hf_tmp"
    for p in [cfg.parts_dir, cfg.eval_dir, cfg.tok_dir, cfg.runs_dir, cfg.res_dir, cfg.raw_dir, cfg.hf_tmp]:
        p.mkdir(parents=True, exist_ok=True)
    return cfg
