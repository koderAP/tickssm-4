"""Generate all 6 publication-grade vector figures for the TickSSM 4 arXiv paper directly from canonical JSONs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Computer Modern Roman"],
    "font.size": 9.5,
    "axes.titlesize": 10.2,
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.06,
})

C_NAVY = "#1B365D"
C_TEAL = "#0E7C7B"
C_CORAL = "#D1495B"
C_AMBER = "#E09F3E"
C_SLATE = "#5C6B73"
C_DARKRED = "#8E1B2A"


def make_fig1_transformer_style() -> None:
    """Clean, minimalist, Vaswani-Transformer-style vertical bottom-to-top TickSSM 4 diagram."""
    fig, ax = plt.subplots(figsize=(6.2, 6.8))
    ax.set_xlim(0, 6.2)
    ax.set_ylim(0, 6.8)
    ax.axis("off")

    def rbox(x, y, w, h, text, fc, ec="#333333", lw=1.1, fs=8.8, bold=False):
        p = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.10",
                                   facecolor=fc, edgecolor=ec, linewidth=lw)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fs, fontweight="bold" if bold else "normal", color="#1A1A1A")

    def arr(x1, y1, x2, y2, color="#333333"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.16,head_length=0.22", color=color, lw=1.15))

    def plus_node(cx, cy):
        c = patches.Circle((cx, cy), 0.13, facecolor="#FFFFFF", edgecolor="#333333", linewidth=1.1, zorder=5)
        ax.add_patch(c)
        ax.text(cx, cy, "+", ha="center", va="center", fontsize=10, fontweight="bold", zorder=6)

    # Outer L x container (classic Transformer gray rounded box)
    outer = patches.FancyBboxPatch((1.00, 2.00), 3.55, 2.35, boxstyle="round,pad=0.06,rounding_size=0.16",
                                   facecolor="#F5F6F8", edgecolor="#888888", linewidth=1.1, linestyle="-")
    ax.add_patch(outer)
    ax.text(0.72, 3.18, r"$L\times$", ha="center", va="center", fontsize=12, fontweight="bold", color="#333333")

    # 1. Bottom Inputs
    rbox(0.55, 0.18, 1.85, 0.48, r"L2 Book + $\Delta B_t$", "#DCEBF7", C_NAVY, bold=True)
    rbox(0.55, 0.88, 1.85, 0.46, "Spatial LOB Conv", "#C6E0F5", C_NAVY)
    arr(1.475, 0.70, 1.475, 0.85)

    rbox(3.15, 0.18, 2.05, 0.48, "Event + Causal (34d)", "#DDF3F0", C_TEAL, bold=True)

    # Concat & Linear
    rbox(1.55, 1.50, 2.50, 0.36, "Concat & Linear", "#EAECEF", "#555555")
    arr(1.475, 1.38, 2.25, 1.48)
    arr(4.175, 0.70, 3.35, 1.48)

    # 2. Core L x OscillatoryZOHBlock
    arr(2.80, 1.90, 2.80, 2.12)
    rbox(1.65, 2.14, 2.30, 0.34, "RMSNorm & In-Proj", "#FFF5CC", "#B58900")
    arr(2.80, 2.52, 2.80, 2.66)
    rbox(1.65, 2.68, 2.30, 0.34, "Causal Conv1D + SiLU", "#FFE5CC", "#C46D1B")

    # Split to Real ZOH & Complex Rotary ZOH
    arr(2.40, 3.06, 2.05, 3.24)
    arr(3.20, 3.06, 3.55, 3.24)
    rbox(1.30, 3.26, 1.40, 0.46, "Real ZOH\n(Bounded tanh)", "#FDE2B8", "#B57614", fs=8.0)
    rbox(2.90, 3.26, 1.40, 0.46, "Complex ZOH\n(2×2 Rotary)", "#FDE2B8", "#B57614", fs=8.0)

    # Merge + Residual
    arr(2.00, 3.76, 2.65, 3.98)
    arr(3.60, 3.76, 2.95, 3.98)
    rbox(1.65, 3.92, 2.30, 0.34, "Add & Out-Proj", "#FFF5CC", "#B58900")
    # Residual bypass around L x block (cleanly outside Real ZOH box!)
    ax.plot([2.80, 1.14, 1.14, 1.60], [1.98, 1.98, 4.09, 4.09], color="#555555", lw=1.0)
    arr(1.52, 4.09, 1.62, 4.09, "#555555")

    # 3. Residual Hybrid GRU
    arr(2.80, 4.30, 2.80, 4.54)
    rbox(1.65, 4.56, 2.30, 0.40, "Residual Hybrid GRU", "#E8DFF5", "#5E3C99", bold=True)
    # GRU residual bypass
    ax.plot([2.80, 1.14, 1.14, 1.60], [4.44, 4.44, 4.76, 4.76], color="#555555", lw=1.0)
    arr(1.52, 4.76, 1.62, 4.76, "#555555")

    # 4. Log-HAR & Causal Skip -> Gated Fusion -> Multi-Horizon Head
    arr(2.80, 5.00, 2.80, 5.20)
    rbox(1.65, 5.22, 2.30, 0.38, "Gated Fusion + Log-HAR", "#DDF3F0", C_TEAL, bold=True)

    # Long right-side Log-HAR skip from Event + Causal
    ax.plot([5.24, 5.55, 5.55, 4.02], [0.42, 0.42, 5.41, 5.41], color=C_TEAL, lw=1.25, linestyle="--")
    arr(4.12, 5.41, 4.00, 5.41, C_TEAL)
    ax.text(5.72, 2.95, "Log-HAR & Causal Skip", rotation=90, ha="center", va="center",
            fontsize=8.2, style="italic", color=C_TEAL)

    arr(2.80, 5.64, 2.80, 5.82)
    rbox(1.45, 5.84, 2.70, 0.42, "DecisionHeadV4 (6 Horizons)", "#FADBD8", C_CORAL, bold=True)

    # 4 clean top output arrows
    outs = [("Vol\n(QLIKE)", 1.75), ("Mid\nReturn", 2.45), ("Net Edge\n(Spread)", 3.15), ("Jump\nProb", 3.85)]
    for lbl, ox in outs:
        arr(ox, 6.30, ox, 6.50, C_CORAL)
        ax.text(ox, 6.54, lbl, ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#222222")

    fig.savefig(FIG_DIR / "fig1_architecture.pdf")
    plt.close(fig)


def make_fig2_horizon_curves() -> None:
    """Multi-horizon performance curves (5s -> 15s -> 60s) matching TickSSM 3 Fig 2."""
    tab = json.loads((RES / "v41_l2_12day" / "tabular_baselines_eval.json").read_text())
    v4 = RES / "v43_bounded"
    gru = json.loads((v4 / "deeplob_gru_eval.json").read_text())["oot_metrics"]
    nano = json.loads((v4 / "nano_v4_eval.json").read_text())["oot_metrics"]
    base = json.loads((v4 / "base_v4_eval.json").read_text())["oot_metrics"]

    hs = ["5s", "15s", "60s"]
    x = np.arange(len(hs))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.5))

    # Panel (a): Return IC across horizons (5s -> 15s -> 60s)
    for lbl, src, col, mk, ls in [
        ("LightGBM-L2 (74f)", tab["lgbm_l2"], C_SLATE, "s", "--"),
        ("DeepLOB-GRU (359K)", gru, C_AMBER, "D", "-."),
        ("TickSSM 4 Nano (179K)", nano, C_NAVY, "o", "-"),
        ("TickSSM 4 Base (1.43M)", base, C_CORAL, "^", "-"),
    ]:
        ys = [src[h]["ret_ic"] for h in hs]
        ax1.plot(x, ys, marker=mk, lw=2.0, linestyle=ls, color=col, label=lbl)
        if "Nano" in lbl or "LightGBM" in lbl:
            ax1.annotate(f"{ys[-1]:+.3f}", (2, ys[-1]), textcoords="offset points", xytext=(6, 0),
                         fontsize=7.6, fontweight="bold", color=col, va="center")
    ax1.set_xticks(x); ax1.set_xticklabels(["5s", "15s", "60s"])
    ax1.set_xlim(-0.2, 2.38)
    ax1.set_ylabel("Mid-Return Spearman RankIC ↑")
    ax1.set_title("(a) Directional Return IC Across Horizons (Jun 2025 OOT)")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92)

    # Panel (b): Volatility RankIC across horizons (5s -> 15s -> 60s)
    for lbl, src, col, mk, ls in [
        ("HAR-L2", tab["har_l2"], "#888888", "x", ":"),
        ("LightGBM-L2 (74f)", tab["lgbm_l2"], C_SLATE, "s", "--"),
        ("DeepLOB-GRU (359K)", gru, C_AMBER, "D", "-."),
        ("TickSSM 4 Nano (179K)", nano, C_NAVY, "o", "-"),
        ("TickSSM 4 Base (1.43M)", base, C_CORAL, "^", "-"),
    ]:
        ys = [src[h]["vol_ic"] for h in hs]
        ax2.plot(x, ys, marker=mk, lw=2.0, linestyle=ls, color=col, label=lbl)
    ax2.set_xticks(x); ax2.set_xticklabels(["5s", "15s", "60s"])
    ax2.set_ylabel("Volatility Spearman RankIC ↑")
    ax2.set_title("(b) Multi-Horizon Volatility RankIC (Nano #1 at All 3)")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(FIG_DIR / "fig2_horizon_curves.pdf")
    plt.close(fig)


def make_fig3_triton_and_ablation() -> None:
    """(a) Fused Triton Scan 58.7x speedup + A40 throughput; (b) Architectural ablation waterfall."""
    a40 = json.loads((RES / "bench_a40_gpu.json").read_text())
    v3_l1 = json.loads((RES / "v4_l2_benchmark_run1" / "v3_l1_ablation_eval.json").read_text())["oot_metrics"]["60s"]
    v42_unb = json.loads((RES / "v42_tickssm4" / "micro_v4_eval.json").read_text())["oot_metrics"]["60s"]
    v43_mic = json.loads((RES / "v43_bounded" / "micro_v4_eval.json").read_text())["oot_metrics"]["60s"]
    v43_nan = json.loads((RES / "v43_bounded" / "nano_v4_qat_eval.json").read_text())["oot_metrics"]["60s"]
    v43_bas = json.loads((RES / "v43_bounded" / "base_v4_eval.json").read_text())["oot_metrics"]["60s"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.5))

    # Panel (a): Fused Triton scan latency bar + A40 sequence throughput
    scan = a40["triton_vs_pytorch_scan"]
    pt_ms, tr_ms = scan["pytorch_fwd_bwd_ms"], scan["triton_fwd_bwd_ms"]
    bars = ax1.bar([0, 1], [pt_ms, tr_ms], width=0.45, color=[C_SLATE, C_TEAL], edgecolor="black", linewidth=0.5)
    ax1.set_yscale("log")
    ax1.set_xticks([0, 1])
    ax1.set_xticklabels(["PyTorch O(log T)\nAssociative Scan", "Fused Triton\nReal+Complex ZOH"])
    ax1.set_ylabel("Fwd+Bwd Scan Latency (ms, log scale)")
    ax1.set_ylim(1, 1200)
    ax1.text(0, pt_ms * 1.15, f"{pt_ms:.1f} ms", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.text(1, tr_ms * 1.20, f"{tr_ms:.2f} ms\n({scan['speedup_x']:.1f}× faster!)", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=C_TEAL)
    ax1.set_title("(a) NVIDIA A40 Real+Complex ZOH Scan (B=32, T=512)")

    # Panel (b): Step-by-step Architectural Ablation on 60s Net-of-Spread PnL (Jun 2025 OOT)
    stages = [
        "TickSSM-3 Style\n(L1-Only)",
        "Unbounded Hybrid\n(DOGE drift 4.4×)",
        "+Bounded Drive\nMicro (389K)",
        "+Bounded Drive\nNano INT8 (179K)",
        "+Scale to Base\n(1.43M)",
    ]
    pnls = [v3_l1["exec_net_bps"], v42_unb["exec_net_bps"], v43_mic["exec_net_bps"], v43_nan["exec_net_bps"], v43_bas["exec_net_bps"]]
    cols = ["#888888", C_AMBER, C_TEAL, C_NAVY, C_CORAL]
    x2 = np.arange(len(stages))
    b2 = ax2.bar(x2, pnls, width=0.55, color=cols, edgecolor="black", linewidth=0.5)
    for rect, v in zip(b2, pnls):
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 22, f"+{v:.0f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(stages, fontsize=7.4)
    ax2.set_ylabel("60s Net-of-Spread Taker PnL (bps)")
    ax2.set_ylim(0, 1200)
    ax2.set_title("(b) Architectural Ablation: Bounding State Drive (+709 bps)")

    fig.tight_layout(w_pad=2.0)
    fig.savefig(FIG_DIR / "fig3_triton_and_ablation.pdf")
    plt.close(fig)


def make_fig4_per_asset_and_far_oot() -> None:
    """(a) Per-asset Jun 2025 60s Net PnL (seen BTC/ETH/SOL vs unseen DOGE/XRP); (b) 4-6 Month Far-OOT (8.37M events)."""
    pa = json.loads((RES / "v43_bounded" / "per_asset_and_thresholds.json").read_text())["per_asset_60s"]
    mm = json.loads((RES / "v43_bounded" / "multimonth_oot_eval.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.6))

    # Panel (a): Per-asset 60s Net-of-Spread PnL (Jun 2025)
    assets = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT", "XRPUSDT"]
    albls = ["BTC", "ETH", "SOL", "DOGE*", "XRP*"]
    x = np.arange(len(assets))
    w = 0.25
    for i, (k, lbl, col) in enumerate([
        ("deeplob_gru", "DeepLOB-GRU (359K)", C_AMBER),
        ("nano_v4_qat", "TickSSM 4 Nano INT8", C_NAVY),
        ("base_v4", "TickSSM 4 Base (1.43M)", C_CORAL),
    ]):
        vals = [pa[k][a]["exec_net_bps"] for a in assets]
        ax1.bar(x + (i - 1) * w, vals, width=w, label=lbl, color=col, edgecolor="black", linewidth=0.4)
    ax1.axhline(0, color="black", lw=0.8)
    ax1.set_xticks(x); ax1.set_xticklabels(albls)
    ax1.set_ylabel("60s Net-of-Spread PnL (bps)")
    ax1.set_title("(a) Per-Asset Jun 2025 Transfer (* = Unseen Symbol)")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.4)

    # Panel (b): 4-6 Month Far-OOT (Aug & Oct 2025, 8.37M events, unseen SUI & AVAX)
    keys = ["deeplob_gru", "micro_v4", "nano_v4", "base_v4", "base_v4_qat"]
    lbls = ["DeepLOB-GRU\n(359K)", "TickSSM 4\nMicro (389K)", "TickSSM 4\nNano (179K)", "TickSSM 4\nBase (1.43M)", "TickSSM 4\nBase INT8"]
    pnls = [mm[k]["oot_metrics"]["60s"]["exec_net_bps"] for k in keys]
    qls = [mm[k]["oot_metrics"]["60s"]["qlike"] for k in keys]
    cols = [C_AMBER, C_TEAL, C_NAVY, C_CORAL, C_DARKRED]
    x2 = np.arange(len(keys))
    b2 = ax2.bar(x2, pnls, color=cols, width=0.54, edgecolor="black", linewidth=0.5)
    ax2.axhline(0, color="black", lw=0.9)
    for rect, p, q in zip(b2, pnls, qls):
        va = "bottom" if p >= 0 else "top"
        dy = 22 if p >= 0 else -22
        ax2.text(rect.get_x() + rect.get_width() / 2, p + dy, f"{p:+.0f}\n(QL {q:.3f})", ha="center", va=va, fontsize=7.4, fontweight="bold")
    ax2.set_xticks(x2); ax2.set_xticklabels(lbls, fontsize=7.5)
    ax2.set_ylabel("60s Net-of-Spread PnL (bps)")
    ax2.set_ylim(-680, 490)
    ax2.set_title("(b) 4–6 Month Far-OOT (Aug+Oct 2025, 8.37M Events, SUI*/AVAX*)")

    fig.tight_layout(w_pad=2.0)
    fig.savefig(FIG_DIR / "fig4_per_asset_transfer.pdf")
    plt.close(fig)


def make_fig5_execution_pnl() -> None:
    """(a) 60s Gross vs Net-of-Spread Taker PnL; (b) Edge-Threshold Selectivity Curve (bps/trade)."""
    tab = json.loads((RES / "v41_l2_12day" / "tabular_baselines_eval.json").read_text())
    v4 = RES / "v43_bounded"
    gru = json.loads((v4 / "deeplob_gru_eval.json").read_text())["oot_metrics"]["60s"]
    nano = json.loads((v4 / "nano_v4_qat_eval.json").read_text())["oot_metrics"]["60s"]
    base = json.loads((v4 / "base_v4_eval.json").read_text())["oot_metrics"]["60s"]
    tc = json.loads((v4 / "per_asset_and_thresholds.json").read_text())["edge_thresh_60s"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.5))

    # Panel (a): Gross vs Net-of-Spread at 60s
    names = ["LightGBM-L2\n(74f)", "DeepLOB-GRU\n(359K)", "TickSSM 4\nNano INT8", "TickSSM 4\nBase (1.43M)"]
    gross = [tab["lgbm_l2"]["60s"]["gross_ls_bps"], gru["gross_ls_bps"], nano["gross_ls_bps"], base["gross_ls_bps"]]
    net = [tab["lgbm_l2"]["60s"]["exec_net_bps"], gru["exec_net_bps"], nano["exec_net_bps"], base["exec_net_bps"]]
    x = np.arange(len(names))
    w = 0.34
    b1 = ax1.bar(x - w / 2, gross, width=w, label="Gross Directional L/S", color="#B8C4D4", edgecolor="black", linewidth=0.5)
    b2 = ax1.bar(x + w / 2, net, width=w, label="Executable Net-of-Spread", color=C_CORAL, edgecolor="black", linewidth=0.5)
    for rect, v in zip(b2, net):
        ax1.text(rect.get_x() + rect.get_width() / 2, v + 28, f"+{v:.0f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_DARKRED)
    ax1.set_xticks(x); ax1.set_xticklabels(names, fontsize=7.8)
    ax1.set_ylabel("Cumulative 60s PnL (bps)")
    ax1.set_ylim(0, 1850)
    ax1.set_title("(a) 60s Gross vs. Executable Net-of-Spread PnL (Jun 2025)")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92)

    # Panel (b): Edge-Threshold Selectivity Curve (bps/trade vs threshold)
    ths = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]
    for k, lbl, col, mk in [
        ("deeplob_gru", "DeepLOB-GRU (359K)", C_AMBER, "D"),
        ("nano_v4_qat", "TickSSM 4 Nano INT8", C_NAVY, "o"),
        ("base_v4", "TickSSM 4 Base (1.43M)", C_CORAL, "^"),
    ]:
        bpt = [tc[k][str(t)]["exec_bps_per_trade"] for t in ths]
        ax2.plot(ths, bpt, marker=mk, lw=2.0, color=col, label=lbl)
    ax2.set_xlabel("Predicted Net-Edge Threshold (bps)")
    ax2.set_ylabel("Realized Net-of-Spread Edge (bps / trade)")
    ax2.set_title("(b) Execution Selectivity Curve (Higher Edge per Trade)")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(FIG_DIR / "fig5_execution_pnl.pdf")
    plt.close(fig)


def make_fig6_60day_and_gpu() -> None:
    """(a) Classic 60-Day SUIUSDT (21 Months OOT); (b) A40 Batched Streaming & Triton Sequence Throughput."""
    s60 = json.loads((RES / "classic_60day_sui" / "classic_60day_sui_summary.json").read_text())
    a40 = json.loads((RES / "bench_a40_gpu.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.5))

    # Panel (a): Classic 60-Day SUIUSDT QLIKE & Vol IC
    m_names = ["LightGBM\n(20f)", "EWMA", "HAR", "TickSSM 3\n(3.54M)", "TickSSM 4\nNano (173K)", "TickSSM 4\nBase (1.41M)"]
    m_ql = [6.379, 1.892, 1.591, 1.182, s60["nano"]["mean_daily_qlike"], s60["base"]["mean_daily_qlike"]]
    m_ic = [0.794, 0.762, 0.791, 0.809, s60["nano"]["pooled_vol_ic"], s60["base"]["pooled_vol_ic"]]
    m_cols = [C_SLATE, "#999999", "#777777", C_AMBER, C_NAVY, C_CORAL]
    x = np.arange(len(m_names))
    b = ax1.bar(x, m_ql, color=m_cols, width=0.54, edgecolor="black", linewidth=0.5)
    for rect, q, ic in zip(b, m_ql, m_ic):
        ax1.text(rect.get_x() + rect.get_width() / 2, q + 0.14, f"{q:.2f}\n(IC {ic:.3f})", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax1.set_xticks(x); ax1.set_xticklabels(m_names, fontsize=7.4)
    ax1.set_ylabel("Mean Daily QLIKE Loss ↓")
    ax1.set_ylim(0, 7.6)
    ax1.set_title("(a) Classic 60-Day SUIUSDT (21 Months OOT, 3.42× Lower QLIKE)")

    # Panel (b): A40 GPU Streaming Throughput (B=1..256)
    bs = [1, 16, 64, 256]
    for key, lbl, col, mk in [
        ("nano_v4", "TickSSM 4 Nano (179K)", C_NAVY, "o"),
        ("micro_v4", "TickSSM 4 Micro (389K)", C_TEAL, "s"),
        ("base_v4", "TickSSM 4 Base (1.43M)", C_CORAL, "^"),
        ("deeplob_gru", "DeepLOB-GRU (359K)", C_AMBER, "D"),
    ]:
        tputs = [a40["step_b1"][key]["ticks_per_sec"]] + [a40["step_batched_gpu"][key][str(b)]["ticks_per_sec"] for b in (16, 64, 256)]
        ax2.plot(bs, [t / 1e3 for t in tputs], marker=mk, lw=1.8, color=col, label=lbl)
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(bs); ax2.set_xticklabels([str(b) for b in bs])
    ax2.set_xlabel("Concurrent Streams (Batch Size B)")
    ax2.set_ylabel("A40 Streaming Throughput (k ticks/s)")
    ax2.set_title("(b) NVIDIA A40 Batched Streaming Throughput (PyTorch)")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.5)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(FIG_DIR / "fig6_60day_and_gpu.pdf")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_transformer_style()
    make_fig2_horizon_curves()
    make_fig3_triton_and_ablation()
    make_fig4_per_asset_and_far_oot()
    make_fig5_execution_pnl()
    make_fig6_60day_and_gpu()
    print("[plots] generated all 6 vector PDFs in", FIG_DIR)
