import argparse
import random

import data_pool
import eval_data
import prompts
import splits
import text_tokenizer
from config import MODEL_SCALES, PRESETS, build_config
from utils import get_device, mount_drive, seed_everything


def stage_data(cfg, state):
    if cfg.track == "coco10":
        train_recs = eval_data.prepare_coco10_split(cfg, "train2017", cfg.max_train_per_class)
        test_recs = eval_data.prepare_coco10_split(cfg, "val2017", cfg.max_test_per_class)
        all_caps = [c for r in train_recs for c in r["captions"]]
        tokenizer = text_tokenizer.build_tokenizer(cfg, all_caps)
        print(
            f"COCO-10: {len(train_recs):,} ảnh train ({len(all_caps):,} cặp) | "
            f"{len(test_recs):,} ảnh test | vocab={tokenizer.vocab_size}"
        )
        state.update(train_records=train_recs, test_records=test_recs, caps=all_caps, tokenizer=tokenizer)
        return

    shards = data_pool.download_pool(cfg)
    imgs, caps = data_pool.load_pool(cfg, shards, cfg.n_pool)
    n = len(caps)
    print(f"Pool: {n:,} cặp ảnh-chú thích | {imgs.nbytes / 1e9:.2f} GB")
    for i in random.Random(1).sample(range(n), min(6, n)):
        print("  -", caps[i])
    tokenizer = text_tokenizer.build_tokenizer(cfg, caps)
    ids = text_tokenizer.encode_all(tokenizer, caps, cfg.ctx_len)
    lens = (ids != tokenizer.pad_id).sum(1).float()
    print(
        f"Tokenizer: vocab={tokenizer.vocab_size} | độ dài token trung bình {lens.mean():.1f} "
        f"(cắt ở {cfg.ctx_len}) | {(lens >= cfg.ctx_len).float().mean() * 100:.1f}% bị cắt"
    )
    state.update(shards=shards, imgs=imgs, caps=caps, tokenizer=tokenizer, ids=ids)


def stage_splits(cfg, state):
    if cfg.track == "coco10":
        n_tr = len(state.get("train_records", []))
        n_te = len(state.get("test_records", []))
        print(f"COCO-10 split cố định theo COCO 2017: train={n_tr:,} | val/test={n_te:,}")
        return

    caps = state.get("caps")
    if not caps:
        print("Chưa có pool dữ liệu trong bộ nhớ; chạy --stage data trước hoặc chạy --stage all.")
        return
    train_idx, val_idx = splits.make_train_val_split(
        len(caps),
        cfg.n_val,
        seed=cfg.seed,
        save_path=cfg.data_root / "split_indices.npz",
    )
    topic_splits = splits.make_broad_narrow_splits(caps, train_idx, cfg.narrow_topic, seed=cfg.seed)
    summary = splits.summarize_splits(train_idx, val_idx, topic_splits)
    print("Splits:", summary)
    state.update(train_idx=train_idx, val_idx=val_idx, topic_splits=topic_splits)


def stage_eval_data(cfg, state):
    print(f"Prompt templates: OpenAI 80 mẫu ({len(prompts.OPENAI_80_TEMPLATES)}) + prompt chuyên biệt theo miền")
    if cfg.track == "coco10":
        shift_sets = eval_data.load_coco10_shift_sets(cfg)
        state.update(shift_sets=shift_sets)
    else:
        suite = eval_data.load_eval_suite(cfg, include_train=False)
        state.update(eval_suite=suite)


STAGES = {
    "data": stage_data,
    "splits": stage_splits,
    "eval_data": stage_eval_data,
}


def parse_args():
    parser = argparse.ArgumentParser(description="Tái lập CLIP (arXiv:2103.00020) — 1 source, 2 kịch bản")
    parser.add_argument("--preset", default="standard", choices=list(PRESETS))
    parser.add_argument("--model-scale", default="compact", choices=list(MODEL_SCALES))
    parser.add_argument("--stage", default="all", choices=["all"] + list(STAGES))
    parser.add_argument("--narrow-topic", default="people", choices=["people", "animals"])
    return parser.parse_args()


def main():
    args = parse_args()
    mount_drive()
    cfg = build_config(args.preset, args.narrow_topic, args.model_scale)
    seed_everything(cfg.seed)
    print(
        f"Device: {get_device()} | preset={cfg.preset} ({cfg.track}) | scale={cfg.model_scale} | "
        f"res={cfg.train_res} | batch={cfg.batch} | epochs={cfg.epochs}"
    )
    print("ROOT =", cfg.root, "| DATA_ROOT =", cfg.data_root)
    state = {}
    names = list(STAGES) if args.stage == "all" else [args.stage]
    for name in names:
        print(f"\n===== STAGE: {name} =====")
        STAGES[name](cfg, state)


if __name__ == "__main__":
    main()
