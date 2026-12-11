import argparse
import random

import data_pool
import text_tokenizer
from config import PRESETS, build_config
from utils import get_device, mount_drive, seed_everything


def stage_data(cfg, state):
    shards = data_pool.download_pool(cfg)
    imgs, caps = data_pool.load_pool(cfg, shards, cfg.n_pool)
    n = len(caps)
    print(f"Pool: {n:,} cặp ảnh-chú thích | {imgs.nbytes / 1e9:.2f} GB")
    for i in random.Random(1).sample(range(n), 6):
        print("  -", caps[i])
    tokenizer = text_tokenizer.build_tokenizer(cfg, caps)
    ids = text_tokenizer.encode_all(tokenizer, caps, cfg.ctx_len)
    lens = (ids != tokenizer.pad_id).sum(1).float()
    print(
        f"Tokenizer: vocab={tokenizer.vocab_size} | độ dài token trung bình {lens.mean():.1f} "
        f"(cắt ở {cfg.ctx_len}) | {(lens >= cfg.ctx_len).float().mean() * 100:.1f}% bị cắt"
    )
    state.update(shards=shards, imgs=imgs, caps=caps, tokenizer=tokenizer, ids=ids)


STAGES = {"data": stage_data}


def parse_args():
    parser = argparse.ArgumentParser(description="Tái lập CLIP (arXiv:2103.00020) quy mô nhỏ")
    parser.add_argument("--preset", default="standard", choices=list(PRESETS))
    parser.add_argument("--stage", default="all", choices=["all"] + list(STAGES))
    parser.add_argument("--narrow-topic", default="people", choices=["people", "animals"])
    return parser.parse_args()


def main():
    args = parse_args()
    mount_drive()
    cfg = build_config(args.preset, args.narrow_topic)
    seed_everything(cfg.seed)
    print(f"Device: {get_device()} | preset={cfg.preset} | n_pool={cfg.n_pool:,} | steps={cfg.steps:,} | batch={cfg.batch}")
    print("ROOT =", cfg.root, "| DATA_ROOT =", cfg.data_root)
    state = {}
    names = list(STAGES) if args.stage == "all" else [args.stage]
    for name in names:
        print(f"\n===== STAGE: {name} =====")
        STAGES[name](cfg, state)


if __name__ == "__main__":
    main()
