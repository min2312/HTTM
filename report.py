"""In bảng đối chiếu bài báo CLIP (Bảng 10, 11, 13) và vẽ các biểu đồ thực nghiệm."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from utils import jdump

NAVY, ORANGE, TEAL, GREY, RED = "#1B2A41", "#E8913A", "#2A9D8F", "#9AA5B1", "#C0392B"


def _setup_style():
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
        }
    )


def print_zero_shot_table(zs_results, lp_results=None, bow_c10_zs=None):
    """In Bảng A đối chiếu Zero-Shot & Linear Probe với CLIP-RN50 (Paper 400M)."""
    lp_results = lp_results or {}
    print("\n" + "=" * 98)
    print("BẢNG A: ZERO-SHOT & LINEAR PROBE — ĐỐI CHIẾU BẢNG 10 & BẢNG 11 (CLIP-RN50 PAPER)")
    print("=" * 98)
    print(f"{'Dataset':<16} | {'ZS Top-1':>9} | {'ZS Top-5':>9} | {'Linear Probe':>12} | {'Paper ZS':>9} | {'Paper LP':>9}")
    print("-" * 98)
    for dname, res in zs_results.items():
        t1 = res.get("top1_domain_prompt_ensemble", 0.0)
        t5 = res.get("top5_domain_prompt_ensemble", 0.0)
        lp = lp_results.get(dname, res.get("linear_probe_top1"))
        p_zs = res.get("paper_clip_rn50_zero_shot")
        p_lp = res.get("paper_clip_rn50_linear_probe")
        lp_s = f"{lp:11.2f}%" if lp is not None else f"{'-':>12}"
        pzs_s = f"{p_zs:8.1f}%" if p_zs is not None else f"{'-':>9}"
        plp_s = f"{p_lp:8.1f}%" if p_lp is not None else f"{'-':>9}"
        print(f"{dname:<16} | {t1:8.2f}% | {t5:8.2f}% | {lp_s} | {pzs_s} | {plp_s}")
    if bow_c10_zs is not None:
        print("-" * 98)
        print(f"CIFAR-10 (BoW-RN50 baseline cùng dữ liệu — Hình 2): {bow_c10_zs:.2f}%")
    print("=" * 98)


def print_retrieval_table(retrieval_results):
    """In Bảng B đối chiếu Image-Text Retrieval (R@1 / R@5 / R@10 — Bảng 13)."""
    if not retrieval_results:
        return
    print("\n" + "=" * 98)
    print("BẢNG B: IMAGE-TEXT RETRIEVAL — ĐỐI CHIẾU BẢNG 13 (R@1 / R@5 / R@10)")
    print("=" * 98)
    for rname, rres in retrieval_results.items():
        tr = rres["text_retrieval"]
        ir = rres["image_retrieval"]
        ref = rres.get("paper_table13_clip_best", {})
        ptr = ref.get("text_retrieval")
        pir = ref.get("image_retrieval")
        p_tr_s = f" | Paper: {ptr['R@1']}% / {ptr['R@5']}% / {ptr['R@10']}%" if ptr else ""
        p_ir_s = f" | Paper: {pir['R@1']}% / {pir['R@5']}% / {pir['R@10']}%" if pir else ""
        print(f"[{rname}] Text  Retrieval: {tr['R@1']}% / {tr['R@5']}% / {tr['R@10']}%{p_tr_s}")
        print(f"[{rname}] Image Retrieval: {ir['R@1']}% / {ir['R@5']}% / {ir['R@10']}%{p_ir_s}")
    print("=" * 98)


def plot_training_curves(histories, out_path):
    """Vẽ đường cong loss và độ chính xác validation của các mô hình đã huấn luyện."""
    _setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    palette = [NAVY, ORANGE, TEAL, RED, GREY]

    for idx, (name, hist) in enumerate(histories.items()):
        color = palette[idx % len(palette)]
        if "train_loss" in hist and hist["train_loss"]:
            steps = [x["step"] for x in hist["train_loss"]]
            losses = [x["loss"] for x in hist["train_loss"]]
            axes[0].plot(steps, losses, label=name, color=color, linewidth=2)
            if hist.get("validation"):
                v_steps = [x["step"] for x in hist["validation"]]
                v_r1 = [x["image_to_text_R1"] for x in hist["validation"]]
                axes[1].plot(v_steps, v_r1, marker="o", label=name, color=color, linewidth=2)
                axes[1].set_ylabel("Validation I2T R@1 (%)")
                axes[1].set_xlabel("Step")
        elif "loss" in hist and hist["loss"]:
            eps = list(range(1, len(hist["loss"]) + 1))
            axes[0].plot(eps, hist["loss"], label=name, color=color, linewidth=2)
            axes[0].set_xlabel("Epoch")
            if hist.get("val_zs"):
                axes[1].plot(hist["eval_epochs"], hist["val_zs"], marker="o", label=name, color=color, linewidth=2)
                axes[1].set_ylabel("Validation Zero-Shot Acc (%)")
                axes[1].set_xlabel("Epoch")

    axes[0].set_title("Training Loss")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[1].set_title("Validation Progress")
    axes[1].legend()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_zero_shot_vs_linear_probe(zs_results, lp_results, out_path):
    """Biểu đồ cột so sánh Zero-Shot Top-1, Linear Probe và tham chiếu Paper RN50."""
    _setup_style()
    names = list(zs_results.keys())
    if not names:
        return
    x = np.arange(len(names))
    w = 0.26
    zs_vals = [zs_results[k].get("top1_domain_prompt_ensemble", 0.0) for k in names]
    lp_vals = [lp_results.get(k, zs_results[k].get("linear_probe_top1", 0.0)) for k in names]
    paper_zs = [zs_results[k].get("paper_clip_rn50_zero_shot", 0.0) for k in names]

    fig, ax = plt.subplots(figsize=(max(8, len(names) * 1.4), 4.5))
    ax.bar(x - w, zs_vals, width=w, label="Zero-Shot (Ours)", color=NAVY)
    ax.bar(x, lp_vals, width=w, label="Linear Probe (Ours)", color=TEAL)
    if any(paper_zs):
        ax.bar(x + w, paper_zs, width=w, label="Zero-Shot (Paper 400M)", color=ORANGE)

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Zero-Shot vs Linear Probe across Evaluation Benchmarks")
    ax.legend()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_few_shot_curve(few_shot_acc, zs_acc, out_path, title="Zero-Shot CLIP vs Few-Shot Linear Probe"):
    """Vẽ đường cong Few-Shot Linear Probe (CLIP Hình 5 & 6) đối chiếu đường ngang Zero-Shot."""
    _setup_style()
    shots = [int(k) for k in few_shot_acc.keys()]
    vals = [few_shot_acc[str(k)] for k in shots]

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(shots, vals, marker="o", linewidth=2.2, color=NAVY, label="Few-Shot Linear Probe")
    ax.axhline(zs_acc, linestyle="--", linewidth=2.0, color=ORANGE, label=f"Zero-Shot CLIP ({zs_acc:.1f}%)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(shots)
    ax.set_xticklabels([str(s) for s in shots])
    ax.set_xlabel("Labeled training examples per class (k-shot)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(title)
    ax.legend()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_distribution_shift(shift_results, out_path, title="Natural Distribution Shift Robustness"):
    """Vẽ so sánh độ bền trước dịch chuyển phân phối (Zero-Shot CLIP vs Linear Probe)."""
    _setup_style()
    names = list(shift_results.keys())
    if not names:
        return
    x = np.arange(len(names))
    w = 0.34
    zs_vals = [shift_results[k]["zero_shot"] for k in names]
    lp_vals = [shift_results[k]["linear_probe"] for k in names]

    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    ax.bar(x - w / 2, zs_vals, width=w, label="Zero-Shot CLIP", color=TEAL)
    ax.bar(x + w / 2, lp_vals, width=w, label="Linear Probe", color=NAVY)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 105)
    ax.set_title(title)
    ax.legend()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_similarity_matrix(sim_matrix, labels, out_path):
    """Vẽ ma trận tương đồng cosine N×N (CLIP Hình 1)."""
    _setup_style()
    fig, ax = plt.subplots(figsize=(6.5, 5.8))
    im = ax.imshow(sim_matrix, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_title("Image-Text Cosine Similarity Matrix")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def generate_full_report(cfg, results):
    """Tổng hợp báo cáo JSON, in bảng và xuất toàn bộ biểu đồ vào cfg.res_dir."""
    fig_dir = cfg.res_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    out_json = cfg.res_dir / f"report_{cfg.preset}.json"
    jdump(results, out_json)

    zs = results.get("zero_shot", {})
    lp = results.get("linear_probe", {})
    if zs:
        print_zero_shot_table(zs, lp_results=lp, bow_c10_zs=results.get("bow_cifar10_zs"))
        plot_zero_shot_vs_linear_probe(zs, lp, fig_dir / "zero_shot_vs_linear_probe.png")

    ret = results.get("retrieval", {})
    if ret:
        print_retrieval_table(ret)

    if results.get("histories"):
        plot_training_curves(results["histories"], fig_dir / "training_curves.png")

    if results.get("few_shot") and results.get("few_shot_zs_ref") is not None:
        plot_few_shot_curve(results["few_shot"], results["few_shot_zs_ref"], fig_dir / "few_shot_curve.png")

    if results.get("distribution_shift"):
        plot_distribution_shift(results["distribution_shift"], fig_dir / "distribution_shift.png")

    print(f"Đã xuất báo cáo JSON tại: {out_json} và biểu đồ tại: {fig_dir}")

