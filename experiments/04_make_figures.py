"""实验 04：把已保存的测量结果和模型激活画成可复现的实验图。

生成三张图到 docs/figures/：
1. fig1_induction_score_heatmap.png — 12×12 个头的平均归纳得分热力图
2. fig2_ablation_summary.png         — 零消融后的复制任务准确率 / 交叉熵柱状图
3. fig3_attention_patterns.png       — 典型头的真实 24×24 注意力表

图表数据来源：
- outputs/02_induction_scores.pt（由实验 02 生成）
- outputs/03_ablation_results.json（由实验 03 生成）
- GPT-2 Small 对固定随机重复序列的第 0 次前向缓存（重新运行模型取得）
"""

import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = PROJECT_ROOT / ".cache"
LOCAL_HF_HOME = CACHE_DIR / "huggingface"
os.environ.setdefault("HF_HOME", str(LOCAL_HF_HOME))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("MPLCONFIGDIR", str(CACHE_DIR / "matplotlib"))
if (LOCAL_HF_HOME / "hub" / "models--gpt2").exists():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
(CACHE_DIR / "matplotlib").mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Patch, Rectangle
from transformer_lens import TransformerBridge

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

OUT_DIR = PROJECT_ROOT / "docs" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR = PROJECT_ROOT / "outputs"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.titleweight": "bold",
    "axes.titlesize": 12,
    "axes.labelsize": 10.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 9,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})


def plot_induction_heatmap():
    data = torch.load(OUTPUT_DIR / "02_induction_scores.pt", map_location="cpu", weights_only=True)
    scores = data["mean_induction"].numpy()
    std = data["std_induction"].numpy()
    top_k = 5
    top_idx = np.argsort(scores.ravel())[::-1][:top_k]
    top_pairs = {divmod(int(i), 12) for i in top_idx}

    fig, ax = plt.subplots(figsize=(10.2, 6.6), dpi=180)
    image = ax.imshow(scores, cmap="viridis", vmin=0, vmax=1.0, aspect="auto")
    ax.set_xticks(range(12), [f"H{h}" for h in range(12)])
    ax.set_yticks(range(12), [f"L{l}" for l in range(12)])
    ax.set_xlabel("Attention head")
    ax.set_ylabel("Transformer layer")
    ax.set_title("GPT-2 Small induction scores across 12 layers × 12 heads")

    for layer in range(12):
        for head in range(12):
            value = scores[layer, head]
            ax.text(
                head, layer, f"{value:.2f}", ha="center", va="center",
                color="#101010" if value > 0.55 else "#F4F4F4",
                fontsize=7.4, fontweight="bold" if (layer, head) in top_pairs else "normal",
            )
    for layer, head in top_pairs:
        ax.add_patch(Rectangle((head - 0.5, layer - 0.5), 1, 1, fill=False, edgecolor="#FF5A5F", linewidth=1.9))
        # Small marker in the upper-right corner of each selected cell.
        ax.text(head + 0.34, layer - 0.27, "★", ha="center", va="center", fontsize=7.2, color="#FF5A5F")

    cbar = fig.colorbar(image, ax=ax, fraction=0.035, pad=0.025)
    cbar.set_label("Mean induction score\n(attention from second-copy wᵢ to first-copy wᵢ₊₁)", fontsize=9)
    cbar.ax.tick_params(labelsize=8)
    ax.legend(
        handles=[Patch(facecolor="none", edgecolor="#FF5A5F", linewidth=1.8, label="Top-5 induction-score candidates")],
        loc="lower left", bbox_to_anchor=(0.0, -0.235), frameon=False, fontsize=9,
    )
    fig.text(0.012, 0.012, "Average over 8 random sequences, each 12 unique single-token words repeated twice (24 tokens).", fontsize=8.2, color="#555555")
    fig.tight_layout(rect=[0, 0.035, 1, 1])
    out = OUT_DIR / "fig1_induction_score_heatmap.png"
    fig.savefig(out, dpi=180, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print("saved", out.relative_to(PROJECT_ROOT), out.stat().st_size, "bytes")
    top = sorted(
        ((scores[l, h], l, h, std[l, h]) for l in range(12) for h in range(12)),
        reverse=True,
    )[:5]
    for rank, (value, layer, head, sd) in enumerate(top, 1):
        print(f"  #{rank} L{layer}.H{head}: {value:.4f} ± {sd:.4f}")


def plot_ablation_summary():
    data = json.loads((OUTPUT_DIR / "03_ablation_results.json").read_text(encoding="utf-8"))
    by_name = {r["condition"]: r for r in data["results"]}
    selections = [
        ("baseline (no ablation)", "Baseline\n(no ablation)", "#264653"),
        ("single L5.H5", "L5.H5 only", "#5FA8D3"),
        ("top2: L5.H5 + L6.H9", "Top-2", "#48CAE4"),
        ("top3: + L5.H1", "Top-3", "#F4A261"),
        ("top4: + L7.H10", "Top-4", "#E76F51"),
        ("top5: all five", "Top-5\n(all candidates)", "#9D0208"),
        ("control trio: L5.H7 + L6.H11 + L7.H4", "Control trio\n(low induction)", "#2A9D8F"),
    ]
    records = [(by_name[key], label, color) for key, label, color in selections]
    labels = [r[1] for r in records]
    accuracy = [r[0]["second_accuracy_rest"] * 100 for r in records]
    loss = [r[0]["second_loss_rest"] for r in records]
    colors = [r[2] for r in records]
    x = np.arange(len(records))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.6), dpi=180)
    fig.suptitle("Zero ablation of induction-head candidates selectively breaks copying", fontsize=14.5, fontweight="bold", y=0.985)

    bars1 = ax1.bar(x, accuracy, width=0.68, color=colors, edgecolor="white", linewidth=0.8, zorder=3)
    ax1.set_title("A. Rest-position top-1 accuracy (higher is better)", fontsize=11.5, pad=10)
    ax1.set_ylabel("Top-1 accuracy (%)")
    ax1.set_ylim(0, 110)
    ax1.set_xticks(x, labels, rotation=0)
    ax1.yaxis.grid(True, color="#D9D9D9", linewidth=0.8, zorder=0)
    ax1.set_axisbelow(True)
    for bar, value in zip(bars1, accuracy):
        ax1.text(bar.get_x() + bar.get_width() / 2, value + 2.2, f"{value:.1f}%", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color="#202020")
    ax1.annotate("−62.5 pts", xy=(5, 31.8), xytext=(3.55, 38), fontsize=8.8, color="#9D0208", fontweight="bold", ha="center")
    ax1.annotate("", xy=(5, 35.8), xytext=(4.15, 35.8), arrowprops=dict(arrowstyle="->", color="#9D0208", lw=1.2))

    bars2 = ax2.bar(x, loss, width=0.68, color=colors, edgecolor="white", linewidth=0.8, zorder=3)
    ax2.set_title("B. Rest-position cross-entropy (lower is better)", fontsize=11.5, pad=10)
    ax2.set_ylabel("Cross-entropy loss (nats)")
    ax2.set_ylim(0, max(loss) * 1.17)
    ax2.set_xticks(x, labels, rotation=0)
    ax2.yaxis.grid(True, color="#D9D9D9", linewidth=0.8, zorder=0)
    ax2.set_axisbelow(True)
    for bar, value in zip(bars2, loss):
        ax2.text(bar.get_x() + bar.get_width() / 2, value + 0.055, f"{value:.3f}", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color="#202020")

    for ax in (ax1, ax2):
        ax.tick_params(axis="x", labelsize=8.6)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        ax.spines["left"].set_color("#777777")
        ax.spines["bottom"].set_color("#777777")

    fig.text(
        0.012, -0.005,
        "GPT-2 Small, n = 8 random repeated sequences. Metrics cover w1..w11 of the second copy (the w0 wraparound position has no earlier repetition cue).\n"
        "Top-k cumulative order: L5.H5, L6.H9, L5.H1, L7.H10, L7.H2.  Control trio (low induction scores): L5.H7 + L6.H11 + L7.H4.",
        fontsize=8.1, color="#4A4A4A", linespacing=1.35,
    )
    fig.tight_layout(rect=[0, 0.065, 1, 0.94])
    out = OUT_DIR / "fig2_ablation_summary.png"
    fig.savefig(out, dpi=180, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print("saved", out.relative_to(PROJECT_ROOT), out.stat().st_size, "bytes")
    for (rec, label, _), acc, ce in zip(records, accuracy, loss):
        print(f"  {label.replace(chr(10),' ')}: rest_acc={acc:.1f}% rest_loss={ce:.4f}")


def plot_attention_patterns():
    word_pool = [
        " apple", " river", " cloud", " stone", " happy", " green", " chair", " music",
        " table", " light", " dream", " train", " bread", " queen", " silver", " garden",
        " orange", " window", " planet", " bottle", " market", " forest", " summer", " winter",
        " coffee", " bridge", " doctor", " golden", " yellow", " mountain", " morning", " evening",
    ]
    model = TransformerBridge.boot_transformers("gpt2", device="cuda" if torch.cuda.is_available() else "cpu", dtype=torch.float32)
    model.eval()
    pool = []
    for word in word_pool:
        ids = model.tokenizer.encode(word, add_special_tokens=False)
        if len(ids) == 1:
            pool.append((word.strip(), ids[0]))
    generator = torch.Generator().manual_seed(1234)
    chosen = torch.randperm(len(pool), generator=generator)[:12].tolist()
    words = [pool[i][0] for i in chosen]
    ids = [pool[i][1] for i in chosen]
    tokens = torch.tensor([ids + ids], device=next(model.parameters()).device)
    with torch.no_grad():
        _, cache = model.run_with_cache(tokens)

    heads = [(4, 11, "L4.H11 — previous-token head", 0.000), (5, 5, "L5.H5 — strongest induction candidate", 0.898), (6, 9, "L6.H9 — induction candidate", 0.844)]
    labels = [f"{w}" for w in words] * 2
    fig, axes = plt.subplots(1, 3, figsize=(18.0, 6.15), dpi=170, constrained_layout=True)
    for ax, (layer, head, title, score) in zip(axes, heads):
        pattern = cache[f"blocks.{layer}.attn.hook_pattern"][0, head].detach().float().cpu().numpy()
        im = ax.imshow(pattern, cmap="magma", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(f"{title}\nmean induction score = {score:.3f}", fontsize=10.4, pad=8)
        ax.set_xticks(range(24), labels, rotation=90, fontsize=6.4)
        ax.set_yticks(range(24), labels, fontsize=6.4)
        ax.set_xlabel("Key position (token attended to)", fontsize=9)
        ax.set_ylabel("Query position (token doing the attending)", fontsize=9)
        # Boundary between first and second copies.
        ax.axhline(11.5, color="#00E5FF", linewidth=1.25, linestyle="--")
        ax.axvline(11.5, color="#00E5FF", linewidth=1.25, linestyle="--")
        if head == 5 or head == 9:
            # Induction region: second-copy queries w_i (rows 12..22) attending to first-copy successors w_(i+1) (cols 1..11).
            ax.add_patch(Rectangle((0.5, 11.5), 11, 11, fill=False, edgecolor="#66FF99", linewidth=1.8))
        # Colorbar per panel for readability.
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.025)
        cb.set_label("Attention weight", fontsize=8.5)
        cb.ax.tick_params(labelsize=7.5)
    fig.suptitle("Where GPT-2 Small looks: previous-token pattern versus induction pattern on a repeated random sequence", fontsize=14.2, fontweight="bold")
    fig.text(0.5, 0.005, "Dashed cyan lines separate the two copies (w0…w11 | w0…w11). Green box marks the induction-copying region: second-copy w_i → first-copy w_(i+1).", ha="center", fontsize=8.8, color="#444444")
    out = OUT_DIR / "fig3_attention_patterns.png"
    fig.savefig(out, dpi=170, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print("saved", out.relative_to(PROJECT_ROOT), out.stat().st_size, "bytes")
    print("  example words:", words)


if __name__ == "__main__":
    plot_induction_heatmap()
    plot_ablation_summary()
    plot_attention_patterns()
    print("Experiment 04 finished: figures written to docs/figures/.")
