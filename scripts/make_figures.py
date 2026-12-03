"""Generate publication-grade Twitter hero graphic and Leaf Labs blog charts from saved JSON measurements.

Outputs (all 240 DPI, Leaf Labs dark palette `#060A10` / `#3FAE74`, zero missing font glyphs):
  - img/twitter_hero.png          : 16:9 widescreen 3-panel hero card for X/Twitter
  - img/search-curve-48.png       : 48-try vs 960-try search curve + 32-run local replication
  - img/layer-architecture.png    : Side-by-side computation graph of Standard vs LLM #1/#2/#3
  - img/scale-100k-to-100m.png    : 100K-to-10M (LR=3e-4 fix) + honest 100M 2L vs 8L depth lesson
  - img/modern-rope-expansion.png : Modern 6L RoPE+SwiGLU Pure BPE LM + Multi-Task Recall expansion
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "img"
OUT.mkdir(parents=True, exist_ok=True)

# Leaf Labs dark palette
BG = "#060A10"
PANEL = "#0B131C"
PANEL2 = "#0E1924"
GRID = "#162230"
BORDER = "#1F2F3E"
INK = "#E6ECE7"
INK2 = "#9AA7A0"
INK3 = "#687770"
GREEN = "#3FAE74"
GREEN_BG = "#0F261C"
GREEN_DK = "#276F4A"
AMBER = "#E5B85B"
CORAL = "#E07A6A"
SLATE = "#5E6E7D"
BLUE = "#5BB2E6"
VIOLET = "#8C87F0"

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": BG,
    "text.color": INK,
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
    "axes.edgecolor": GRID,
})


def load_all():
    traces = json.loads((ROOT / "data" / "astra_arch_traces.json").read_text())
    hist = json.loads((ROOT / "results" / "historical_nvidia_evidence.json").read_text())
    proxy = json.loads((ROOT / "results" / "proxy_replication.json").read_text())
    mt = json.loads((ROOT / "results" / "expansion_modern_multitask.json").read_text())
    bpe = json.loads((ROOT / "results" / "expansion_modern_bpe_lm.json").read_text())
    return traces, hist, proxy, mt, bpe


def best_so_far(rows):
    xs, ys = [], []
    best = 1e9
    for i, r in enumerate(rows, 1):
        if r.get("status") == "ok" and r["score"] < best:
            best = r["score"]
        xs.append(i)
        ys.append(best)
    return np.array(xs), np.array(ys)


def style_ax(ax, grid_axis="y", face=BG):
    ax.set_facecolor(face)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.grid(False)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.8, alpha=0.85)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK2, labelsize=9.3)


def draw_box(ax, cx, cy, w, h, text, fc=PANEL2, ec=BORDER, tc=INK, fs=9.0, fw="medium", lw=1.2, mono=False, rad=0.018):
    box = FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle=f"round,pad=0.008,rounding_size={rad}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
    )
    ax.add_patch(box)
    ax.text(
        cx, cy, text, ha="center", va="center",
        fontsize=fs, fontweight=fw, color=tc,
        family="monospace" if mono else "sans-serif", linespacing=1.28, zorder=4,
    )


def draw_arrow(ax, x0, y0, x1, y1, color=SLATE, lw=1.4):
    arr = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>,head_length=5,head_width=3",
        color=color, linewidth=lw, zorder=2,
    )
    ax.add_patch(arr)


# =============================================================================
# 1. TWITTER HERO GRAPHIC (16:9 widescreen, 3408 x 1872 px)
# =============================================================================
def make_twitter_hero(traces, hist, proxy, mt, bpe):
    fig = plt.figure(figsize=(14.2, 7.8), dpi=240, facecolor=BG)

    # Header band — strictly clear of the right-hand stat pills (x < 0.65)
    fig.text(0.032, 0.940, "LEAF LABS  ·  OPEN-SOURCE ARCHITECTURE DISCOVERY",
             fontsize=9.8, fontweight="bold", color=GREEN)
    fig.text(0.032, 0.880, "An LLM Invented a Better Attention Layer in 48 Tries",
             fontsize=23.0, fontweight="bold", color=INK)
    fig.text(0.032, 0.824,
             "Synthesized from 15 elementary ops (20× fewer tries than RL & random search) —\nreplicated and expanded to modern RoPE + SwiGLU + FlashAttention Transformers",
             fontsize=10.6, color=INK2, linespacing=1.32)

    # Top-right stat pills
    stats = [
        ("20×", "fewer tries\n(48 vs 960)", GREEN),
        ("2.2×", "lower loss\nat 10M (6L)", BLUE),
        ("1.43×", "faster BPE LM\n(-14.2% PPL)", AMBER),
    ]
    for idx, (big, sub, col) in enumerate(stats):
        bx = 0.675 + idx * 0.101
        rect = FancyBboxPatch(
            (bx, 0.818), 0.092, 0.138,
            boxstyle="round,pad=0.004,rounding_size=0.012",
            facecolor=PANEL, edgecolor=BORDER, linewidth=1.0,
            transform=fig.transFigure, zorder=2,
        )
        fig.patches.append(rect)
        fig.text(bx + 0.046, 0.908, big, ha="center", va="center", fontsize=17.5, fontweight="bold", color=col)
        fig.text(bx + 0.046, 0.848, sub, ha="center", va="center", fontsize=8.0, color=INK2, linespacing=1.2)

    fig.add_artist(plt.Line2D([0.032, 0.968], [0.794, 0.794], color=GRID, linewidth=1.0, transform=fig.transFigure))

    # --- PANEL A: 48 tries vs 960 tries search curve ---
    ax1 = fig.add_axes([0.055, 0.145, 0.280, 0.565])
    style_ax(ax1, "y")
    ax1.set_title("1. Search Efficiency (15 Primitives)", loc="left", fontsize=11.8, fontweight="bold", color=INK, pad=12)

    x_llm, y_llm = best_so_far(traces["astra_recursive"])
    x_z, y_z = best_so_far(traces["astra_zero"])
    x_rl, y_rl = best_so_far(traces["rl_960"])
    x_rn, y_rn = best_so_far(traces["random_960"])
    attn_val = min(r["score"] for r in traces["hand"] if r["name"] == "softmax_4h")

    ax1.axhline(attn_val, color=CORAL, linestyle="--", linewidth=1.4, alpha=0.9, zorder=2)
    ax1.text(955, attn_val - 0.014, f"Standard Attention ({attn_val:.2f})", ha="right", va="top",
             fontsize=8.7, color=CORAL, fontweight="bold")

    ax1.step(x_rn, y_rn, where="post", color=SLATE, linewidth=1.9, alpha=0.9)
    ax1.step(x_rl, y_rl, where="post", color=VIOLET, linewidth=1.9, alpha=0.88)
    ax1.step(x_z, y_z, where="post", color=BLUE, linewidth=2.2, alpha=0.92)
    ax1.step(x_llm, y_llm, where="post", color=GREEN, linewidth=3.2, zorder=5)
    ax1.hlines(y_llm[-1], 48, 960, colors=GREEN, linestyles=":", linewidth=1.3, alpha=0.65)
    ax1.scatter([48], [y_llm[-1]], color=GREEN, s=75, zorder=6, edgecolors=BG, linewidths=1.2)

    ax1.annotate(
        f"LLM done: 48 tries\n({y_llm[-1]:.3f} loss)",
        xy=(48, y_llm[-1]), xytext=(190, 0.326),
        fontsize=9.2, fontweight="bold", color=GREEN,
        arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=1.3),
    )
    ax1.text(955, y_rn[-1] + 0.017, f"Random 960: {y_rn[-1]:.3f}", ha="right", va="bottom", fontsize=8.4, color=INK2)
    ax1.text(955, y_rl[-1] + 0.048, f"RL 960: {y_rl[-1]:.3f}", ha="right", va="bottom", fontsize=8.4, color=VIOLET)
    ax1.text(72, y_z[-1] + 0.012, f"Zero-shot 48: {y_z[-1]:.3f}", ha="left", va="bottom", fontsize=8.3, color=BLUE)

    ax1.set_xlim(0, 985)
    ax1.set_ylim(0.26, 0.72)
    ax1.set_xticks([0, 48, 240, 480, 720, 960])
    ax1.set_xticklabels(["0", "48", "240", "480", "720", "960"])
    ax1.set_xlabel("Designs trained & scored (linear scale)", fontsize=9.4, color=INK2, labelpad=7)
    ax1.set_ylabel("Best composite loss (lower is better)", fontsize=9.4, color=INK2, labelpad=6)

    # --- PANEL B: Minimal Diff — Standard Attention vs Contextual Key Attention ---
    ax2 = fig.add_axes([0.360, 0.140, 0.292, 0.575])
    ax2.set_facecolor(PANEL)
    for sp in ax2.spines.values():
        sp.set_color(BORDER)
        sp.set_linewidth(1.0)
    ax2.set_xticks([])
    ax2.set_yticks([])
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.set_title("2. What the LLM Built (Drop-in SDPA)", loc="left", fontsize=11.8, fontweight="bold", color=INK, pad=12)

    # Left mini-column: Standard Attention
    ax2.text(0.23, 0.935, "Standard Attention", ha="center", va="center", fontsize=9.6, fontweight="bold", color=CORAL)
    draw_box(ax2, 0.23, 0.815, 0.30, 0.082, "token x[t]", fc=BG, ec=SLATE, tc=INK2, fs=8.8, mono=True, rad=0.02)
    draw_box(ax2, 0.11, 0.635, 0.10, 0.075, "Wq", fc=BG, ec=SLATE, tc=INK2, fs=8.4, mono=True, rad=0.02)
    draw_box(ax2, 0.23, 0.635, 0.10, 0.075, "Wk", fc=BG, ec=CORAL, tc=CORAL, fs=8.4, fw="bold", mono=True, rad=0.02)
    draw_box(ax2, 0.35, 0.635, 0.10, 0.075, "Wv", fc=BG, ec=SLATE, tc=INK2, fs=8.4, mono=True, rad=0.02)
    draw_arrow(ax2, 0.17, 0.768, 0.11, 0.680, SLATE)
    draw_arrow(ax2, 0.23, 0.768, 0.23, 0.680, CORAL)
    draw_arrow(ax2, 0.29, 0.768, 0.35, 0.680, SLATE)
    draw_box(ax2, 0.23, 0.435, 0.35, 0.115, "K[t] = Wk x[t]", fc=BG, ec=BORDER, tc=INK2, fs=8.0, mono=True, rad=0.02)
    draw_arrow(ax2, 0.23, 0.590, 0.23, 0.502, CORAL)
    draw_box(ax2, 0.23, 0.235, 0.37, 0.095, "FlashAttn(Q, K, V)", fc=BG, ec=SLATE, tc=INK2, fs=8.1, mono=True, rad=0.02)
    draw_arrow(ax2, 0.11, 0.590, 0.14, 0.290, SLATE, 1.1)
    draw_arrow(ax2, 0.23, 0.370, 0.23, 0.290, CORAL, 1.2)
    draw_arrow(ax2, 0.35, 0.590, 0.32, 0.290, SLATE, 1.1)
    ax2.text(0.23, 0.090, "Single-token keys only;\nneeds 2 layers for induction", ha="center", va="center",
             fontsize=7.7, color=INK3, linespacing=1.28)

    # Vertical separator
    ax2.plot([0.46, 0.46], [0.05, 0.95], color=GRID, linewidth=1.0, linestyle="--")

    # Right mini-column: LLM Contextual Key Attention
    ax2.text(0.73, 0.935, "LLM Contextual Keys", ha="center", va="center", fontsize=9.6, fontweight="bold", color=GREEN)
    draw_box(ax2, 0.62, 0.815, 0.18, 0.082, "x[t]", fc=BG, ec=SLATE, tc=INK, fs=8.8, mono=True, rad=0.02)
    draw_box(ax2, 0.84, 0.815, 0.20, 0.082, "shift\nx[t-1]", fc=GREEN_BG, ec=GREEN, tc=GREEN, fs=7.7, fw="bold", mono=True, lw=1.4, rad=0.02)
    draw_arrow(ax2, 0.718, 0.815, 0.732, 0.815, GREEN, 1.3)

    draw_box(ax2, 0.535, 0.635, 0.095, 0.075, "Wq", fc=BG, ec=SLATE, tc=INK2, fs=8.0, mono=True, rad=0.02)
    draw_box(ax2, 0.660, 0.635, 0.105, 0.075, "Wk0", fc=GREEN_BG, ec=GREEN, tc=GREEN, fs=8.0, fw="bold", mono=True, rad=0.02)
    draw_box(ax2, 0.790, 0.635, 0.105, 0.075, "Wk1", fc=GREEN_BG, ec=GREEN, tc=GREEN, fs=8.0, fw="bold", mono=True, rad=0.02)
    draw_box(ax2, 0.915, 0.635, 0.095, 0.075, "Wv", fc=BG, ec=SLATE, tc=INK2, fs=8.0, mono=True, rad=0.02)
    draw_arrow(ax2, 0.59, 0.768, 0.535, 0.680, SLATE, 1.1)
    draw_arrow(ax2, 0.64, 0.768, 0.660, 0.680, GREEN, 1.3)
    draw_arrow(ax2, 0.84, 0.768, 0.790, 0.680, GREEN, 1.4)
    draw_arrow(ax2, 0.68, 0.768, 0.915, 0.680, SLATE, 1.1)

    draw_box(ax2, 0.73, 0.435, 0.43, 0.125, "K[t] = [ReLU](\nWk0·x[t] + Wk1·x[t-1])", fc=GREEN_BG, ec=GREEN, tc=INK, fs=7.5, fw="bold", mono=True, lw=1.4, rad=0.02)
    draw_arrow(ax2, 0.660, 0.590, 0.685, 0.506, GREEN, 1.4)
    draw_arrow(ax2, 0.790, 0.590, 0.775, 0.506, GREEN, 1.4)

    draw_box(ax2, 0.73, 0.235, 0.44, 0.095, "RoPE + FlashAttn(Q, K, V)", fc=BG, ec=GREEN, tc=GREEN, fs=8.0, fw="bold", mono=True, lw=1.35, rad=0.02)
    draw_arrow(ax2, 0.535, 0.590, 0.585, 0.290, SLATE, 1.1)
    draw_arrow(ax2, 0.73, 0.365, 0.73, 0.290, GREEN, 1.5)
    draw_arrow(ax2, 0.915, 0.590, 0.875, 0.290, SLATE, 1.1)

    ax2.text(0.73, 0.090, "Native 2-tap transition keys in 1 layer\nParam-matched (<= standard params)", ha="center", va="center",
             fontsize=7.7, color=GREEN, linespacing=1.28)

    # --- PANEL C: Real GPT-2 BPE LM Transfer Curve ---
    ax3 = fig.add_axes([0.695, 0.145, 0.273, 0.565])
    style_ax(ax3, "y")
    ax3.set_title("3. Modern 6L RoPE+SwiGLU GPT (Real BPE)", loc="left", fontsize=11.8, fontweight="bold", color=INK, pad=12)

    by_v = {r["variant"]: r for r in bpe}
    series = [
        ("standard", "Standard RoPE Attn", CORAL, 2.3, "--"),
        ("cka_dw", "Depthwise shift (ablation)", SLATE, 1.6, ":"),
        ("ncka_exact", "LLM #1: NCKA (ReLU)", BLUE, 2.3, "-"),
        ("shift_diagmem", "LLM #3: Shift + DiagMem", AMBER, 2.3, "-"),
        ("cka_linear", "LLM #2: CKA-Linear", GREEN, 3.1, "-"),
    ]
    for var, lbl, col, lw, ls in series:
        r = by_v[var]
        toks = [c["tokens"] / 1e6 for c in r["curve"]]
        vals = [c["val_avg"] for c in r["curve"]]
        ax3.plot(toks, vals, color=col, linewidth=lw, linestyle=ls, marker="o", markersize=3.5 if lw > 2 else 2.5,
                 label=lbl, zorder=5 if var == "cka_linear" else 3)

    std_end = by_v["standard"]["curve"][-1]["val_avg"]
    cka_end = by_v["cka_linear"]["curve"][-1]["val_avg"]
    ax3.hlines(std_end, 2.01, 2.87, colors=GREEN, linestyles="--", linewidth=1.2, alpha=0.8)
    ax3.scatter([2.01, 2.87], [std_end, std_end], color=[GREEN, CORAL], s=42, zorder=6)
    ax3.annotate(
        "1.43× fewer tokens\nto match Standard",
        xy=(2.01, std_end), xytext=(0.95, 4.30),
        fontsize=8.6, fontweight="bold", color=GREEN,
        arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=1.2),
    )
    ax3.text(2.91, cka_end - 0.03, "69.0 PPL\n(-14.2%)", ha="left", va="center", fontsize=8.3, fontweight="bold", color=GREEN)
    ax3.text(2.91, std_end + 0.05, "80.4 PPL", ha="left", va="center", fontsize=8.2, color=CORAL)

    ax3.set_xlim(0.35, 3.55)
    ax3.set_ylim(4.12, 6.05)
    ax3.set_xticks([0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    ax3.set_xlabel("Fresh GPT-2 BPE training tokens (millions)", fontsize=9.4, color=INK2, labelpad=7)
    ax3.set_ylabel("Held-out Code + Math val loss (nats, lower better)", fontsize=9.2, color=INK2, labelpad=6)
    ax3.legend(loc="upper right", frameon=True, facecolor=PANEL, edgecolor=BORDER, fontsize=7.8, labelcolor=INK)

    fig.text(
        0.032, 0.032,
        "Left: 4-task byte+algorithmic search on NVIDIA L40S (32-run local replication matches).  Right: 6L 12.3M RoPE+SwiGLU+SDPA on CodeParrot Python + MetaMathQA BPE (param-matched).  github.com/Steve8323/llm-layer-discovery",
        fontsize=8.1, color=INK3,
    )
    fig.savefig(OUT / "twitter_hero.png", dpi=240, facecolor=BG)
    plt.close(fig)


# =============================================================================
# 2. BLOG FIG 1: Search Curve (48 vs 960) + 32-Run Independent Local Replication
# =============================================================================
def make_search_and_replication(traces, proxy):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.4), dpi=240, facecolor=BG, gridspec_kw={"width_ratios": [1.12, 1.05]})
    fig.subplots_adjust(left=0.07, right=0.97, top=0.76, bottom=0.16, wspace=0.32)

    fig.text(0.04, 0.92, "48 Tries vs. 960 Tries — and Independent 3-Seed Replication", fontsize=16.5, fontweight="bold", color=INK)
    fig.text(0.04, 0.86, "Left: best validation composite loss vs. candidates evaluated on L40S. Right: fresh-seed test scores (orig. L40S vs. local M4 CPU).", fontsize=10.1, color=INK2)

    style_ax(ax1, "y")
    x_llm, y_llm = best_so_far(traces["astra_recursive"])
    x_z, y_z = best_so_far(traces["astra_zero"])
    x_rl, y_rl = best_so_far(traces["rl_960"])
    x_rn, y_rn = best_so_far(traces["random_960"])
    attn_val = min(r["score"] for r in traces["hand"] if r["name"] == "softmax_4h")

    ax1.axhline(attn_val, color=CORAL, linestyle="--", linewidth=1.35, alpha=0.9)
    ax1.text(955, attn_val - 0.012, f"Hand 4-head softmax ({attn_val:.4f})", ha="right", va="top", fontsize=8.8, color=CORAL, fontweight="bold")
    ax1.step(x_rn, y_rn, where="post", color=SLATE, linewidth=2.0, label=f"Random search (960 -> {y_rn[-1]:.4f})")
    ax1.step(x_rl, y_rl, where="post", color=VIOLET, linewidth=2.0, label=f"GRU REINFORCE RL (960 -> {y_rl[-1]:.4f})")
    ax1.step(x_z, y_z, where="post", color=BLUE, linewidth=2.2, label=f"LLM zero-shot (48 -> {y_z[-1]:.4f})")
    ax1.step(x_llm, y_llm, where="post", color=GREEN, linewidth=3.2, label=f"LLM recursive (48 -> {y_llm[-1]:.4f})")
    ax1.hlines(y_llm[-1], 48, 960, colors=GREEN, linestyles=":", linewidth=1.2, alpha=0.6)
    ax1.scatter([48], [y_llm[-1]], color=GREEN, s=70, zorder=6, edgecolors=BG, linewidths=1.2)
    ax1.set_xlim(0, 980)
    ax1.set_ylim(0.26, 0.72)
    ax1.set_xticks([0, 48, 240, 480, 720, 960])
    ax1.set_xlabel("Candidate architectures trained & evaluated", fontsize=9.6, color=INK2, labelpad=7)
    ax1.set_ylabel("Best composite loss (lower is better)", fontsize=9.6, color=INK2)
    ax1.legend(loc="upper right", frameon=True, facecolor=PANEL, edgecolor=BORDER, fontsize=8.1, labelcolor=INK)

    # Right: grouped bars with legend cleanly ABOVE axes and labels past right error whiskers
    style_ax(ax2, "x")
    orig_l40s = {
        "shift_diagmem": (0.3452, 0.0071),
        "cka_linear": (0.3954, 0.0813),
        "ncka": (0.4308, 0.0714),
        "prev_key_curr_val": (0.4323, 0.0262),
        "standard_softmax_4h": (0.5650, 0.0104),
        "random_960_top1": (0.6168, 0.0144),
        "rl_960_top1": (0.6457, 0.0245),
    }
    labels_map = {
        "shift_diagmem": "LLM #3: Shift+DiagMem",
        "prev_key_curr_val": "LLM Zero #1: PrevKey",
        "cka_linear": "LLM #2: CKA-Linear",
        "ncka": "LLM #1: NCKA (ReLU)",
        "standard_softmax_4h": "Standard QKVO 4h",
        "random_960_top1": "Random 960 #1",
        "rl_960_top1": "RL 960 #1",
    }
    by_k = {}
    for r in proxy:
        if r["stage"] == "proxy_fresh":
            by_k.setdefault(r["key"], []).append(r["score"])
    order = ["shift_diagmem", "prev_key_curr_val", "cka_linear", "ncka", "standard_softmax_4h", "random_960_top1", "rl_960_top1"][::-1]
    y = np.arange(len(order))
    h = 0.34
    rep_means = [np.mean(by_k[k]) for k in order]
    rep_sds = [np.std(by_k[k], ddof=1) for k in order]
    ori_means = [orig_l40s[k][0] for k in order]
    ori_sds = [orig_l40s[k][1] for k in order]

    ax2.barh(y + h / 2, ori_means, height=h, xerr=ori_sds, color=SLATE, alpha=0.82, ecolor=INK3, capsize=2.5, label="Original NVIDIA L40S (3 seeds)")
    bar_cols = [GREEN if k in ("shift_diagmem", "prev_key_curr_val", "cka_linear", "ncka") else (CORAL if "standard" in k else "#4A5A6A") for k in order]
    ax2.barh(y - h / 2, rep_means, height=h, xerr=rep_sds, color=bar_cols, alpha=0.95, ecolor=INK2, capsize=2.5, label="Fresh Local M4 CPU (3 seeds)")
    for yi, rm, rsd in zip(y, rep_means, rep_sds):
        ax2.text(rm + rsd + 0.014, yi - h / 2, f"{rm:.3f}", va="center", ha="left", fontsize=8.3, color=INK, fontweight="bold")
    ax2.set_yticks(y)
    ax2.set_yticklabels([labels_map[k] for k in order], fontsize=9.1, color=INK)
    ax2.set_xlim(0, 0.76)
    ax2.set_xlabel("Fresh-seed test composite (mean ± SD, lower is better)", fontsize=9.4, color=INK2, labelpad=7)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=2, frameon=True, facecolor=PANEL, edgecolor=BORDER, fontsize=7.9, labelcolor=INK)

    fig.text(0.04, 0.03, "All runs: 100K param cap, 2 layers, 1,200 AdamW steps (LR 3e-3), seeds 101/202/303 on held-out test splits.", fontsize=8.3, color=INK3)
    fig.savefig(OUT / "search-curve-48.png", dpi=240, facecolor=BG)
    plt.close(fig)


# =============================================================================
# 3. BLOG FIG 2: Architecture Diagram (Standard vs LLM #1, #2, #3)
# =============================================================================
def make_architecture_diagram():
    fig, ax = plt.subplots(figsize=(12.6, 5.0), dpi=240, facecolor=BG)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.81, bottom=0.05)
    ax.set_facecolor(BG)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    fig.text(0.03, 0.92, "Inside the Discovered Layers: Standard Attention vs. Top-3 LLM Mechanisms", fontsize=16.5, fontweight="bold", color=INK)
    fig.text(0.03, 0.86, "Every discovered mechanism composes elementary ops (shift, lin, add, relu, mul, cummean) and drops cleanly into FlashAttention/SDPA.", fontsize=10.1, color=INK2)

    cols = [
        (0.125, "Standard Attention", CORAL, "K[t] = Wk · x[t]", "Q, K, V from x[t] only\nNeeds 2 layers for\nkey->value induction"),
        (0.375, "LLM #1: NCKA (ReLU)", GREEN, "K[t] = ReLU(\nWk0·x[t] + Wk1·x[t-1])", "Nonlinear 2-tap transition key\nBest overall on 4-task + 10M\n96.8% recall in 6L RoPE GPT"),
        (0.625, "LLM #2: CKA-Linear", BLUE, "K[t] = Wk0·x[t]\n     + Wk1·x[t-1]", "Linear cross-channel 2-tap key\n#1 on Pure GPT-2 BPE LM\n1.43× faster, -14.2% PPL"),
        (0.875, "LLM #3: Shift + DiagMem", AMBER, "K[t] = shift(Wk·x)\ny = Attn + g·Norm(cummean(K*V)*Q)", "Shifted key + O(Td) fast weights\nBest proxy 3-seed (0.345)\n1.38× faster on Pure BPE LM"),
    ]
    for cx, title, col, eq, note in cols:
        card = FancyBboxPatch(
            (cx - 0.108, 0.05), 0.216, 0.89,
            boxstyle="round,pad=0.006,rounding_size=0.014",
            facecolor=PANEL, edgecolor=col if col != CORAL else BORDER, linewidth=1.3 if col != CORAL else 1.0, zorder=1,
        )
        ax.add_patch(card)
        ax.text(cx, 0.885, title, ha="center", va="center", fontsize=10.4, fontweight="bold", color=col)
        draw_box(ax, cx, 0.745, 0.175, 0.085, "Input x[t] (RMSNorm)", fc=BG, ec=SLATE, tc=INK2, fs=8.2, mono=True, rad=0.012)
        draw_arrow(ax, cx, 0.695, cx, 0.628, col, 1.4)
        draw_box(ax, cx, 0.535, 0.194, 0.165, eq, fc=GREEN_BG if col == GREEN else BG, ec=col, tc=INK, fs=7.1 if len(eq) > 38 else 7.9, fw="bold", mono=True, lw=1.4, rad=0.012)
        draw_arrow(ax, cx, 0.445, cx, 0.378, col, 1.4)
        draw_box(ax, cx, 0.315, 0.185, 0.095, "RoPE + FlashAttn(Q,K,V)", fc=BG, ec=SLATE, tc=INK, fs=7.9, mono=True, rad=0.012)
        ax.text(cx, 0.150, note, ha="center", va="center", fontsize=8.2, color=INK2, linespacing=1.35)

    fig.savefig(OUT / "layer-architecture.png", dpi=240, facecolor=BG)
    plt.close(fig)


# =============================================================================
# 4. BLOG FIG 3: Scaling Story — 100K-to-10M (LR fix) + Honest 100M Depth Lesson
# =============================================================================
def make_scaling_story(hist):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.4), dpi=240, facecolor=BG)
    fig.subplots_adjust(left=0.075, right=0.96, top=0.77, bottom=0.16, wspace=0.28)

    fig.text(0.04, 0.92, "Scaling Behavior: 100K to 10M (With LR Fix) and the 100M Depth Lesson", fontsize=16.0, fontweight="bold", color=INK)
    fig.text(0.04, 0.86, "Left: astra_arch 100K to 10M on L40S (3-seed LR=3e-4 at 10M). Right: FineWeb-Edu 100M blind follow-up shows shallow-vs-deep convergence.", fontsize=9.8, color=INK2)

    style_ax(ax1, "y")
    d10 = hist["astra_arch_10m_lr3e4_l40s"]
    xs = [1e5, 1e6, 1e7]
    curves = [
        ("LLM #1: NCKA", [0.4308, 0.1944, d10["Nonlinear contextual keys"]["score_mean"]], [0.0714, 0.0, d10["Nonlinear contextual keys"]["score_sd"]], GREEN, 3.0),
        ("Standard QKVO 4h", [0.5650, 0.5121, d10["standard_softmax_4h"]["score_mean"]], [0.0104, 0.0, d10["standard_softmax_4h"]["score_sd"]], CORAL, 2.3),
        ("RL 960 #1", [0.6457, 0.4758, d10["rl_0002"]["score_mean"]], [0.0245, 0.0, d10["rl_0002"]["score_sd"]], VIOLET, 2.0),
        ("Random 960 #1", [0.6168, 0.5633, d10["random_0617"]["score_mean"]], [0.0144, 0.0, d10["random_0617"]["score_sd"]], SLATE, 2.0),
    ]
    for lbl, ys, sds, col, lw in curves:
        ax1.errorbar(xs, ys, yerr=sds, color=col, linewidth=lw, marker="o", markersize=6, capsize=3.5, label=lbl, zorder=5 if col == GREEN else 3)
    ax1.scatter([1e7, 1e7], [0.7752, 0.3936], facecolors="none", edgecolors=[CORAL, GREEN], s=55, linewidths=1.3, linestyle="--", alpha=0.65)
    ax1.annotate("Mistuned LR=1e-3\n(before 1/width fix)", xy=(1e7, 0.7752), xytext=(1.5e6, 0.73),
                 fontsize=8.0, color=INK3, arrowprops=dict(arrowstyle="->", color=INK3, lw=1.0))
    ax1.annotate("2.18× lower loss\nat 10M (6L, 3 seeds)", xy=(1e7, d10["Nonlinear contextual keys"]["score_mean"]),
                 xytext=(1.15e6, 0.115), fontsize=9.0, fontweight="bold", color=GREEN,
                 arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=1.3))
    ax1.set_xscale("log")
    ax1.set_xticks(xs)
    ax1.set_xticklabels(["100K\n(2L)", "1M\n(4L)", "10M\n(6L, LR 3e-4)"])
    ax1.set_xlim(6e4, 2e7)
    ax1.set_ylim(0.05, 0.85)
    ax1.set_ylabel("Held-out 4-task composite loss (lower is better)", fontsize=9.4, color=INK2)
    ax1.set_title("A. Scaffolded 48-Try Winners (NVIDIA L40S)", loc="left", fontsize=11.0, fontweight="bold", color=INK, pad=10)
    ax1.legend(loc="lower left", frameon=True, facecolor=PANEL, edgecolor=BORDER, fontsize=8.0, labelcolor=INK)

    # Right: Honest 100M FineWeb-Edu scaling + 8-layer depth test — ZERO overlap!
    style_ax(ax2, "y")
    s100 = hist["astra_scale100m_nvidia"]["scaling_1m_10m_100m"]
    d8 = hist["astra_scale100m_nvidia"]["depth10m_l8"]

    cats = ["1M (2L)", "10M (2L)", "10M (8L)", "100M (8L)"]
    x = np.arange(len(cats))
    tf_vals = [s100["tf"]["lm_loss"][0][1], s100["tf"]["lm_loss"][1][1], d8["transformer_10M_L8_404"]["lm_loss"], s100["tf"]["lm_loss"][2][1]]
    n31_vals = [s100["zero"]["lm_loss"][0][1], s100["zero"]["lm_loss"][1][1], d8["n31_10M_L8_404"]["lm_loss"], s100["zero"]["lm_loss"][2][1]]
    s05_vals = [s100["rec"]["lm_loss"][0][1], s100["rec"]["lm_loss"][1][1], d8["s05_10M_L8_404"]["lm_loss"], s100["rec"]["lm_loss"][2][1]]

    w = 0.25
    ax2.bar(x - w, tf_vals, width=w, color=CORAL, label="Transformer ref (primitives)")
    ax2.bar(x, n31_vals, width=w, color=GREEN, label="Blind Zero #1: n31 (no MLP)")
    ax2.bar(x + w, s05_vals, width=w, color=AMBER, label="Blind Rec #1: s05 (no MLP)")
    for xi, tv, nv in zip(x, tf_vals, n31_vals):
        ax2.text(xi - w, tv + 0.04, f"{tv:.2f}", ha="center", va="bottom", fontsize=7.8, color=CORAL)
        ax2.text(xi, nv + 0.04, f"{nv:.2f}", ha="center", va="bottom", fontsize=7.8, color=GREEN, fontweight="bold")
    ax2.annotate(
        "Gap narrows at fair 8L depth;\nn31 still edges out TF at 100M\n(1.087 vs 1.100, 13% faster/step)",
        xy=(3.0, 1.24), xytext=(1.58, 1.98),
        fontsize=8.1, color=INK,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=PANEL, edgecolor=BORDER),
        arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=1.2),
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=9.2, color=INK)
    ax2.set_ylim(0, 3.10)
    ax2.set_ylabel("FineWeb-Edu held-out byte LM loss (nats, lower better)", fontsize=9.2, color=INK2)
    ax2.set_title("B. Scaffold-Free Blind Follow-Up (NVIDIA L40S/H100)", loc="left", fontsize=11.0, fontweight="bold", color=INK, pad=10)
    ax2.legend(loc="upper right", frameon=True, facecolor=PANEL, edgecolor=BORDER, fontsize=7.8, labelcolor=INK)

    fig.text(0.04, 0.03, "Left: 10M runs use 3 seeds (404/505/606) at LR=3e-4. Right: 100M runs train 2B positions (500M FineWeb-Edu bytes) on H100.", fontsize=8.3, color=INK3)
    fig.savefig(OUT / "scale-100k-to-100m.png", dpi=240, facecolor=BG)
    plt.close(fig)


# =============================================================================
# 5. BLOG FIG 4: Modern 6L RoPE+SwiGLU Expansion (Pure BPE LM + Multi-Task Recall)
# =============================================================================
def make_modern_expansion(mt, bpe):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.4), dpi=240, facecolor=BG)
    fig.subplots_adjust(left=0.075, right=0.96, top=0.77, bottom=0.16, wspace=0.28)

    fig.text(0.04, 0.92, "Modern 6-Layer RoPE + SwiGLU + FlashAttention Expansion", fontsize=16.5, fontweight="bold", color=INK)
    fig.text(0.04, 0.86, "Strictly parameter-matched drop-in layers on pure GPT-2 BPE language modeling (left) and multi-task associative recall (right).", fontsize=10.1, color=INK2)

    style_ax(ax1, "y")
    by_v = {r["variant"]: r for r in bpe}
    series = [
        ("standard", "Standard RoPE Attn (80.4 PPL)", CORAL, 2.4, "--"),
        ("cka_dw", "CKA-DW depthwise only (80.6 PPL)", SLATE, 1.7, ":"),
        ("ncka_exact", "LLM #1: NCKA-ReLU (71.8 PPL · 1.33×)", BLUE, 2.4, "-"),
        ("shift_diagmem", "LLM #3: Shift+DiagMem (70.9 PPL · 1.38×)", AMBER, 2.4, "-"),
        ("cka_linear", "LLM #2: CKA-Linear (69.0 PPL · 1.43×)", GREEN, 3.2, "-"),
    ]
    for var, lbl, col, lw, ls in series:
        r = by_v[var]
        toks = [c["tokens"] / 1e6 for c in r["curve"]]
        vals = [c["val_avg"] for c in r["curve"]]
        ax1.plot(toks, vals, color=col, linewidth=lw, linestyle=ls, marker="o", markersize=4, label=lbl, zorder=5 if var == "cka_linear" else 3)

    std_end = by_v["standard"]["curve"][-1]["val_avg"]
    ax1.hlines(std_end, 2.01, 2.87, colors=GREEN, linestyles="--", linewidth=1.2, alpha=0.85)
    ax1.scatter([2.01, 2.87], [std_end, std_end], color=[GREEN, CORAL], s=48, zorder=6)
    ax1.annotate("1.43× token efficiency\n(step 491 vs 700)", xy=(2.01, std_end), xytext=(0.95, 4.30),
                 fontsize=8.8, fontweight="bold", color=GREEN, arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=1.2))
    ax1.set_xlim(0.35, 3.0)
    ax1.set_ylim(4.15, 6.05)
    ax1.set_xlabel("Fresh GPT-2 BPE training tokens (millions)", fontsize=9.5, color=INK2, labelpad=7)
    ax1.set_ylabel("Held-out Code + Math val loss (nats, lower better)", fontsize=9.2, color=INK2)
    ax1.set_title("A. Pure GPT-2 BPE LM (12.31M params, 6L)", loc="left", fontsize=11.0, fontweight="bold", color=INK, pad=10)
    ax1.legend(loc="upper right", frameon=True, facecolor=PANEL, edgecolor=BORDER, fontsize=7.9, labelcolor=INK)

    # Right: legend cleanly in upper-left open area — ZERO curve collision!
    style_ax(ax2, "y")
    s404 = {r["variant"]: r for r in mt if r["seed"] == 404}
    recall_series = [
        ("ncka_exact", "LLM #1: NCKA (ReLU) -> 96.8% rec, 42.0% hard-48", GREEN, 3.1, "-"),
        ("shift_diagmem", "LLM #3: Shift+DiagMem -> 96.9% rec, 26.5% hard-48", AMBER, 2.5, "-"),
        ("cka_dw", "CKA-DW (depthwise) -> 9.9% rec", BLUE, 1.8, "-."),
        ("standard", "Standard RoPE Attn -> 7.9% rec (chance)", CORAL, 2.3, "--"),
        ("cka_linear", "LLM #2: CKA-Linear (no ReLU) -> 7.5% rec", SLATE, 1.8, ":"),
    ]
    for var, lbl, col, lw, ls in recall_series:
        r = s404[var]
        st = [c["step"] for c in r["curve"]]
        ra = [c["recall_acc"] * 100 for c in r["curve"]]
        ax2.plot(st, ra, color=col, linewidth=lw, linestyle=ls, marker="o", markersize=4.2, label=lbl, zorder=5 if var == "ncka_exact" else 3)

    ax2.axhline(6.25, color=INK3, linestyle=":", linewidth=1.0, alpha=0.7)
    ax2.text(220, 10.5, "chance (6.25%)", fontsize=8.0, color=INK3)
    ax2.set_xlim(180, 1240)
    ax2.set_ylim(0, 110)
    ax2.set_xlabel("Training steps (batch 32 × seq 128, 6L RoPE+SwiGLU)", fontsize=9.5, color=INK2, labelpad=7)
    ax2.set_ylabel("Associative recall accuracy (%, higher better)", fontsize=9.2, color=INK2)
    ax2.set_title("B. In-Context Recall Phase Transition (2.70M, 6L)", loc="left", fontsize=11.0, fontweight="bold", color=INK, pad=10)
    ax2.legend(loc="upper left", frameon=True, facecolor=PANEL, edgecolor=BORDER, fontsize=7.6, labelcolor=INK)

    fig.text(0.04, 0.03, "All variants share identical RMSNorm + RoPE + SwiGLU + PyTorch SDPA scaffold; NCKA & CKA-Linear use strictly fewer parameters than Standard Attention.", fontsize=8.3, color=INK3)
    fig.savefig(OUT / "modern-rope-expansion.png", dpi=240, facecolor=BG)
    plt.close(fig)


def main():
    traces, hist, proxy, mt, bpe = load_all()
    make_twitter_hero(traces, hist, proxy, mt, bpe)
    make_search_and_replication(traces, proxy)
    make_architecture_diagram()
    make_scaling_story(hist)
    make_modern_expansion(mt, bpe)
    for fn in sorted(OUT.glob("*.png")):
        print("Wrote", fn, f"({fn.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
