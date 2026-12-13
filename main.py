import argparse
import random

import torch

import coco10_pipeline
import data_pool
import eval_data
import evaluate
import lit_train
import prompts
import report
import splits
import text_tokenizer
import train
from config import MODEL_SCALES, PRESETS, build_config
from utils import get_device, mount_drive, seed_everything


def stage_data(cfg, state):
    if cfg.track == "coco10":
        state.update(coco10_pipeline.prepare_coco10_data(cfg))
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
        state.update(shift_sets=eval_data.load_coco10_shift_sets(cfg))
    else:
        suite = eval_data.load_eval_suite(cfg, include_train=True)
        state.update(eval_suite=suite)


def stage_train(cfg, state):
    device = get_device()
    tokenizer = state["tokenizer"]
    trained, histories = {}, {}

    if cfg.track == "coco10":
        tr_recs, te_recs, cap_ids = state["train_records"], state["test_records"], state["train_cap_ids"]
        for run_name, arch in [("clip_modified_rn50", "clip_rn50"), ("bow_rn50", "bow_rn50"), ("clip_vit", "clip_vit")]:
            m, h = coco10_pipeline.train_coco10_run(run_name, arch, cfg, tr_recs, cap_ids, te_recs, tokenizer, device)
            trained[run_name] = m
            histories[run_name] = h
    elif cfg.track == "lit_200k":
        lit_m, lit_bb, lit_h = lit_train.train_lit(
            cfg, state["imgs"], state["ids"], state["train_idx"], state["val_idx"], tokenizer, device
        )
        trained["lit_rn50"] = lit_m
        state["lit_backbone"] = lit_bb
        histories["lit_rn50"] = lit_h
    else:
        imgs_t = torch.from_numpy(state["imgs"])
        tokens = state["ids"]
        val_idx = state["val_idx"]
        topic_splits = state["topic_splits"]

        run_specs = [
            ("clip_rn50_broad", "clip_rn50", topic_splits["broad"]),
            ("bow_rn50_broad", "bow_rn50", topic_splits["broad"]),
            ("lm_rn50_broad", "lm_rn50", topic_splits["broad"]),
            ("clip_vit_broad", "clip_vit", topic_splits["broad"]),
            ("clip_rn50_narrow", "clip_rn50", topic_splits["narrow"]),
            ("clip_rn50_broad_small", "clip_rn50", topic_splits["broad_small"]),
        ]
        for run_name, arch, tr_idx in run_specs:
            if run_name not in cfg.enabled_runs:
                continue
            m, h = train.train_web_run(run_name, arch, cfg, imgs_t, tokens, tr_idx, val_idx, tokenizer, device)
            trained[run_name] = m
            histories[run_name] = h

    state.update(models=trained, histories=histories)


def stage_evaluate(cfg, state):
    device = get_device()
    trained = state.get("models", {})

    if cfg.track == "coco10":
        state["eval_results"] = coco10_pipeline.eval_coco10_all(cfg, trained, state, device)
        return
    if cfg.track == "lit_200k":
        lit_res = lit_train.eval_lit_benchmark(
            trained["lit_rn50"], state["lit_backbone"], state["tokenizer"], cfg, device
        )
        lit_res.update(preset=cfg.preset, track=cfg.track, histories=state.get("histories", {}))
        state["eval_results"] = lit_res
        return

    tokenizer = state["tokenizer"]
    m_clip = trained["clip_rn50_broad"]
    eval_tf = eval_data.build_eval_transform(cfg.train_res, cfg.clip_mean, cfg.clip_std)

    zs_res, lp_res = {}, {}
    for dname, spec in state.get("eval_suite", {}).items():
        zs_res[dname] = evaluate.eval_zero_shot_dataset(
            m_clip, tokenizer, spec["test"], spec["classes"], spec["templates"], cfg.ctx_len, device, name=dname
        )
        if spec.get("train") is not None and dname in cfg.probe_names:
            x_tr, y_tr = evaluate.encode_dataset(m_clip, spec["train"], device, mode="lp_feat")
            x_te, y_te = evaluate.encode_dataset(m_clip, spec["test"], device, mode="lp_feat")
            lp_acc, _ = evaluate.eval_linear_probe(x_tr, y_tr, x_te, y_te)
            lp_res[dname] = lp_acc

    ret_res = {}
    try:
        coco5k = eval_data.load_mscoco_5k_val(cfg)
        ret_res["MSCOCO_5k"] = evaluate.eval_retrieval_benchmark(
            m_clip, tokenizer, coco5k, eval_tf, cfg.ctx_len, device
        )
    except Exception as e:
        print(f"Bỏ qua MSCOCO 5k Retrieval: {type(e).__name__}: {e}")

    shift = evaluate.eval_distribution_shift_cifar_to_stl(m_clip, tokenizer, cfg, device)

    imgnette = None
    try:
        imgnette = evaluate.eval_imagenette_dedup(m_clip, tokenizer, cfg, state.get("imgs"), device)
    except Exception as e:
        print(f"Bỏ qua Imagenette: {type(e).__name__}: {e}")

    bow_c10 = None
    if "bow_rn50_broad" in trained and "cifar10" in state.get("eval_suite", {}):
        c10 = state["eval_suite"]["cifar10"]
        bow_c10 = evaluate.eval_bow_zero_shot(trained["bow_rn50_broad"], tokenizer, c10["test"], c10["classes"], device)

    state["eval_results"] = {
        "preset": cfg.preset,
        "track": cfg.track,
        "histories": state.get("histories", {}),
        "zero_shot": zs_res,
        "linear_probe": lp_res,
        "retrieval": ret_res,
        "distribution_shift": shift,
        "imagenette_dedup": imgnette,
        "bow_cifar10_zs": bow_c10,
    }


def stage_report(cfg, state):
    results = state.get("eval_results")
    if not results:
        print("Chưa có kết quả đánh giá; chạy --stage evaluate trước.")
        return
    report.generate_full_report(cfg, results)


STAGES = {
    "data": stage_data,
    "splits": stage_splits,
    "eval_data": stage_eval_data,
    "train": stage_train,
    "evaluate": stage_evaluate,
    "report": stage_report,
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
