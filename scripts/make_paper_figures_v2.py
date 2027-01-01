"""Generate all 6 NeurIPS-grade vector PDF figures (Figs 2-7) for TickSSM 4 arXiv paper.
All figures are rendered at exact print width (5.6 in) with 8-9pt typography and zero shrinkage.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/Users/anubhaviitd/Documents/QauntIdea/tickssm4")
RES = ROOT / "results"
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Exact NeurIPS 5.5in print-width rcParams (zero shrinkage!)
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.2,
    "axes.titlesize": 8.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.4,
    "legend.fontsize": 7.0,
    "axes.linewidth": 0.7,
    "grid.linewidth": 0.45,
    "grid.alpha": 0.35,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Colorblind-safe Okabe-Ito / NeurIPS palette
C_NANO = "#0072B2"    # deep blue
C_MICRO = "#009E73"   # teal green
C_BASE = "#D55E00"    # vermilion
C_BASEQ = "#CC79A7"   # reddish purple
C_GRU = "#E69F00"     # amber
C_LGBM = "#7F7F7F"    # slate grey
C_HAR = "#333333"     # charcoal
C_RED = "#C0392B"     # alert red


def load_json(p: Path) -> dict:
    return json.loads(p.read_text())


def make_fig2_stability_and_ablation(diag: dict) -> None:
    """Fig 2: (a) DOGEUSDT Layer-0 state-norm drift; (b) Controlled 1-factor Nano ablations."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.6, 2.35), gridspec_kw={"width_ratios": [1.05, 1.0]})

    # (a) DOGEUSDT streaming state norm
    drift = diag["doge_state_drift"]
    ub = drift["unbounded_micro"]
    bd = drift["bounded_micro"]
    x_ub = np.array(ub["ticks"]) / 1e3
    x_bd = np.array(bd["ticks"]) / 1e3
    ax1.plot(x_ub, ub["max_abs_h0"], color=C_RED, lw=1.35, label=f"Unbounded (peak {max(ub['max_abs_h0']):.2f})")
    ax1.plot(x_bd, bd["max_abs_h0"], color=C_NANO, lw=1.45, label=f"Bounded tanh (peak {max(bd['max_abs_h0']):.2f})")
    ax1.axhline(1.0, color=C_HAR, ls="--", lw=0.8, alpha=0.8, label="BIBO ceiling ($|s_t^{(r)}| \\leq 1$)")
    ax1.set_xlabel("Unseen DOGEUSDT Stream (thousands of ticks)")
    ax1.set_ylabel("Layer-0 $\\max |s_t^{(r)}|$")
    ax1.set_title("(a) Unseen-Asset State-Norm Stability")
    ax1.set_ylim(0, 10.6)
    ax1.grid(True, linestyle=":")
    ax1.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CCCCCC", loc="upper right")

    # (b) Controlled 1-factor Nano ablations
    abl_dir = RES / "v4_sota_sprint"
    ref_eval = load_json(RES / "v43_bounded" / "nano_v4_eval.json")["oot_metrics"]
    ref_net = ref_eval["60s"]["exec_net_bps"]
    specs = [
        ("No Log-HAR Anchor", abl_dir / "nano_abl_no_har_eval.json"),
        ("No Book Delta $\\Delta B_t$", abl_dir / "nano_abl_no_delta_eval.json"),
        ("No Hybrid GRU", abl_dir / "nano_abl_no_gru_eval.json"),
        ("Unbounded (2L Nano*)", abl_dir / "nano_abl_unbounded_eval.json"),
        ("No Complex Modes", abl_dir / "nano_abl_no_complex_eval.json"),
    ]
    avail = [(lbl, load_json(p)["oot_metrics"]) for lbl, p in specs if p.exists()]
    if len(avail) == len(specs):
        labels = [a[0] for a in avail]
        deltas = [a[1]["60s"]["exec_net_bps"] - ref_net for a in avail]
        ys = np.arange(len(labels))
        colors = [C_RED if d < 0 else C_MICRO for d in deltas]
        ax2.axvline(0.0, color=C_HAR, lw=0.85)
        ax2.hlines(ys, 0.0, deltas, color=colors, lw=1.8)
        ax2.scatter(deltas, ys, color=colors, s=26, zorder=4)
        for y, d in zip(ys, deltas):
            ha = "right" if d < 0 else "left"
            off = -18 if d < 0 else 18
            ax2.text(d + off, y, f"{d:+.0f}", va="center", ha=ha, fontsize=6.8, fontweight="bold", color="#222222")
        ax2.set_yticks(ys)
        ax2.set_yticklabels(labels)
        ax2.set_xlabel("$\\Delta$ 60s Net-of-Spread PnL vs. Full Nano (bps)")
        ax2.set_title("(b) Controlled 1-Factor Nano Ablations")
        lo = min(min(deltas) - 180, -150)
        hi = max(max(deltas) + 180, 120)
        ax2.set_xlim(lo, hi)
        ax2.grid(True, axis="x", linestyle=":")
    else:
        ax2.text(0.5, 0.5, "Awaiting 1-factor ablations...", ha="center", va="center", transform=ax2.transAxes)
        ax2.set_title("(b) Controlled 1-Factor Nano Ablations")

    fig.tight_layout(pad=0.6, w_pad=0.9)
    fig.savefig(OUT / "fig2_stability_and_ablation.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig2_stability_and_ablation.pdf")


def make_fig3_horizon_sweeps(sw: dict, diag: dict) -> None:
    """Fig 3: 3-panel 6-horizon log-time sweep (1s..300s) + Vol-60s IC vs QLIKE Pareto."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(5.6, 2.25))
    hs = [1, 5, 15, 30, 60, 300]
    hkeys = [f"{h}s" for h in hs]

    series = [
        ("nano_v4_qat", "TickSSM 4 Nano (I8)", C_NANO, "o", "-"),
        ("micro_v4", "TickSSM 4 Micro", C_MICRO, "s", "-"),
        ("base_v4", "TickSSM 4 Base", C_BASE, "^", "-"),
        ("deeplob_gru", "DeepLOB-GRU", C_GRU, "D", "--"),
    ]

    for key, lbl, col, mk, ls in series:
        d = sw["jun2025"][key]["horizon_sweep_6h"]
        rets = [d[hk]["ret_ic"] for hk in hkeys]
        vols = [d[hk]["vol_ic"] for hk in hkeys]
        ax1.plot(hs, rets, color=col, marker=mk, ms=3.5, lw=1.25, ls=ls, label=lbl)
        ax2.plot(hs, vols, color=col, marker=mk, ms=3.5, lw=1.25, ls=ls, label=lbl)

    # LightGBM reference points at 5, 15, 60s
    tab_j = load_json(RES / "v41_l2_12day" / "tabular_baselines_eval.json")
    lgbm_j = tab_j["lgbm_l2"]
    ax1.scatter([5, 15, 60], [lgbm_j[h]["ret_ic"] for h in ("5s", "15s", "60s")],
                color=C_LGBM, marker="x", s=28, linewidths=1.3, zorder=5, label="LightGBM-L2 (74f)")
    ax2.scatter([5, 15, 60], [lgbm_j[h]["vol_ic"] for h in ("5s", "15s", "60s")],
                color=C_LGBM, marker="x", s=28, linewidths=1.3, zorder=5, label="LightGBM-L2 (74f)")

    for ax, ttl, ylbl in [
        (ax1, "(a) Mid-Return IC Sweep", "Spearman RankIC ($\\uparrow$)"),
        (ax2, "(b) Volatility IC Sweep", "Spearman RankIC ($\\uparrow$)"),
    ]:
        ax.set_xscale("log")
        ax.set_xticks(hs)
        ax.set_xticklabels(["1", "5", "15", "30", "60", "300"])
        ax.set_xlabel("Horizon $h$ (seconds)")
        ax.set_ylabel(ylbl)
        ax.set_title(ttl)
        ax.grid(True, linestyle=":")

    ax1.set_ylim(0.0, 0.43)
    ax2.set_ylim(0.32, 0.92)

    # (c) Vol-60s RankIC vs QLIKE Pareto (Jun 2025, matching Table 1 exactly!)
    har_j = tab_j["har_l2"]
    gru_fair = load_json(RES / "v4_sota_sprint" / "deeplob_gru_fair_eval.json")["oot_metrics"]
    pts = [
        ("HAR-L2", har_j["60s"]["qlike"], har_j["60s"]["vol_ic"], C_HAR, "P", (-10, -11)),
        ("LGBM-L2", lgbm_j["60s"]["qlike"], lgbm_j["60s"]["vol_ic"], C_LGBM, "x", (-14, -12)),
        ("DeepLOB-GRU\n(Fair)", gru_fair["60s"]["qlike"], gru_fair["60s"]["vol_ic"], C_GRU, "D", (5, -2)),
        ("Nano (I8)", sw["jun2025"]["nano_v4_qat"]["horizon_sweep_6h"]["60s"]["qlike"],
         sw["jun2025"]["nano_v4_qat"]["horizon_sweep_6h"]["60s"]["vol_ic"], C_NANO, "o", (-24, 6)),
        ("Base (F32)", sw["jun2025"]["base_v4"]["horizon_sweep_6h"]["60s"]["qlike"],
         sw["jun2025"]["base_v4"]["horizon_sweep_6h"]["60s"]["vol_ic"], C_BASE, "^", (-34, -11)),
    ]
    for lbl, ql, vic, col, mk, off in pts:
        ax3.scatter([ql], [vic], color=col, marker=mk, s=30, zorder=5)
        ax3.annotate(lbl, (ql, vic), xytext=off, textcoords="offset points", fontsize=6.1, color=col, fontweight="bold")
    ax3.set_xlabel("60s QLIKE ($\\downarrow$ better)")
    ax3.set_ylabel("60s Vol RankIC ($\\uparrow$)")
    ax3.set_title("(c) 60s Vol Pareto (Jun 2025)")
    ax3.set_xlim(0.335, 0.448)
    ax3.set_ylim(0.806, 0.8245)
    ax3.invert_xaxis()
    ax3.grid(True, linestyle=":")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.05), columnspacing=0.9, handletextpad=0.4)
    fig.tight_layout(rect=[0, 0.06, 1, 1], pad=0.5, w_pad=0.7)
    fig.savefig(OUT / "fig3_horizon_sweeps.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig3_horizon_sweeps.pdf")


def make_fig4_cumulative_pnl(sw: dict, diag: dict) -> None:
    """Fig 4: Cumulative 60s Net-of-Spread PnL equity curves across all model families
    with a single shared legend below both panels (zero curve occlusion!).
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.6, 2.55))
    ext = load_json(RES / "v4_sota_sprint" / "extra_pnl_baselines.json")
    t3 = load_json(RES / "v4_sota_sprint" / "tickssm3_l2_eval.json")

    # (a) Jun 2025 (5 shards: BTC, ETH, SOL | unseen DOGE*, XRP*)
    jun = sw["jun2025"]
    ej = ext["jun2025"]
    n_j = jun["nano_v4_qat"]["n_buckets_60s"]
    ax1.axvspan(n_j * 0.60, n_j, color="#FFF3E0", alpha=0.55, zorder=0)
    ax1.text(n_j * 0.80, 265, "Unseen\nDOGE* / XRP*", ha="center", va="center", fontsize=6.2, color="#8E5B10", style="italic")
    l_har = ax1.axhline(0.0, color=C_HAR, lw=0.75, ls="--", alpha=0.7, label="HAR-L2 (vol-only, 0)")

    l_bi = ax1.plot(jun["base_v4_qat"]["x_idx"], jun["base_v4_qat"]["cum_net_bps"], color=C_BASEQ, ls="-", lw=1.35, label="TickSSM 4 Base (I8)")[0]
    l_bf = ax1.plot(jun["base_v4"]["x_idx"], jun["base_v4"]["cum_net_bps"], color=C_BASE, ls="-", lw=1.4, label="TickSSM 4 Base (F32)")[0]
    l_ni = ax1.plot(jun["nano_v4_qat"]["x_idx"], jun["nano_v4_qat"]["cum_net_bps"], color=C_NANO, ls="-", lw=1.35, label="TickSSM 4 Nano (I8)")[0]
    l_gr = ax1.plot(ej["deeplob_gru_fair"]["x_idx"], ej["deeplob_gru_fair"]["cum_net_bps"], color=C_GRU, ls="--", lw=1.25, label="DeepLOB-GRU Fair")[0]
    l_lg = ax1.plot(ej["lgbm_l2"]["x_idx"], ej["lgbm_l2"]["cum_net_bps"], color=C_LGBM, ls=":", lw=1.3, label="LightGBM-L2 (74f)")[0]
    l_rg = ax1.plot(ej["ridge_l2"]["x_idx"], ej["ridge_l2"]["cum_net_bps"], color="#8C564B", ls="-.", lw=1.15, label="Ridge-L2 Linear")[0]
    l_t3 = ax1.plot(t3["jun2025_curve"]["x_idx"], t3["jun2025_curve"]["cum_net_bps"], color=C_RED, ls="-", lw=1.25, alpha=0.85, label="TickSSM 3 (3.54M L1)")[0]

    # Clean direct end-of-curve annotations on right margin (exact same 8 curves in both panels!)
    for yv, txt, col in [
        (1060, "+1,015", C_BASE), (955, "+992", C_NANO), (835, "+810", C_BASEQ), (740, "+782", C_GRU),
        (630, "+671", C_LGBM), (143, "+143", "#8C564B"), (-555, "-555", C_RED),
    ]:
        ax1.text(n_j * 1.015, yv, txt, va="center", ha="left", fontsize=5.6, fontweight="bold", color=col)

    ax1.set_xlabel("Chronological 60s Decision Buckets (Jun 2025)")
    ax1.set_ylabel("Cum. Net-of-Spread PnL (bps)")
    ax1.set_title("(a) Near-OOT Equity Curve (3.53M events)")
    ax1.set_xlim(-30, n_j * 1.21)
    ax1.set_ylim(-680, 1140)
    ax1.grid(True, linestyle=":")

    # (b) Far-OOT Aug+Oct 2025 (10 shards, 8.37M events, unseen SUI*/AVAX*)
    far = sw["far_oot"]
    ef = ext["far_oot"]
    lgbm_c = diag["far_oot_tabular"]["lgbm_cum_net_60s"]
    n_f = far["base_v4_qat"]["n_buckets_60s"]
    ax2.axhline(0.0, color=C_HAR, lw=0.75, ls="--", alpha=0.7)
    ax2.plot(far["base_v4_qat"]["x_idx"], far["base_v4_qat"]["cum_net_bps"], color=C_BASEQ, ls="-", lw=1.4)
    ax2.plot(far["base_v4"]["x_idx"], far["base_v4"]["cum_net_bps"], color=C_BASE, ls="-", lw=1.25)
    ax2.plot(far["nano_v4_qat"]["x_idx"], far["nano_v4_qat"]["cum_net_bps"], color=C_NANO, ls="-", lw=1.25)
    ax2.plot(ef["ridge_l2"]["x_idx"], ef["ridge_l2"]["cum_net_bps"], color="#8C564B", ls="-.", lw=1.15)
    ax2.plot(ef["deeplob_gru_fair"]["x_idx"], ef["deeplob_gru_fair"]["cum_net_bps"], color=C_GRU, ls="--", lw=1.2)
    ax2.plot(t3["far_oot_curve"]["x_idx"], t3["far_oot_curve"]["cum_net_bps"], color=C_RED, ls="-", lw=1.2, alpha=0.85)
    ax2.plot(lgbm_c["x_idx"], lgbm_c["cum_net_bps"], color=C_LGBM, ls=":", lw=1.25)

    for yv, txt, col in [
        (355, "+344", C_BASEQ), (130, "+129", C_BASE), (-63, "-63", C_NANO),
        (-310, "-398", "#8C564B"), (-435, "-404", C_GRU), (-560, "-423", C_RED), (-813, "-813", C_LGBM),
    ]:
        ax2.text(n_f * 1.015, yv, txt, va="center", ha="left", fontsize=5.7, fontweight="bold", color=col)

    ax2.set_xlabel("Chronological 60s Buckets (Aug + Oct 2025)")
    ax2.set_ylabel("Cum. Net-of-Spread PnL (bps)")
    ax2.set_title("(b) 4-6 Month Far-OOT (8.37M events)")
    ax2.set_xlim(-50, n_f * 1.20)
    ax2.set_ylim(-1020, 740)
    ax2.grid(True, linestyle=":")

    handles = [l_bi, l_bf, l_ni, l_gr, l_lg, l_rg, l_t3, l_har]
    labels = [h.get_label() for h in handles]
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.09), fontsize=6.4, columnspacing=0.9, handletextpad=0.4)
    fig.tight_layout(rect=[0, 0.08, 1, 1], pad=0.5, w_pad=0.75)
    fig.savefig(OUT / "fig4_cumulative_pnl.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig4_cumulative_pnl.pdf")


def make_fig5_execution_utility(diag: dict) -> None:
    """Fig 5: (a) Extra Fee/Slippage Buffer Sweep; (b) Edge-Threshold Selectivity Sweep + Trade Count."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.6, 2.3))

    # (a) Fee/slippage buffer sweep (c in 0..2.0 bps extra fee on top of spread)
    boot = diag["fee_and_bootstrap"]
    fees = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
    ax1.axhline(0.0, color=C_HAR, lw=0.75, ls="--", alpha=0.8)
    for key, lbl, col, mk, ls in [
        ("base_v4", "TickSSM 4 Base", C_BASE, "^", "-"),
        ("nano_v4_qat", "TickSSM 4 Nano (I8)", C_NANO, "o", "-"),
        ("deeplob_gru", "DeepLOB-GRU", C_GRU, "D", "--"),
    ]:
        ys = [boot[key]["fee_buffer_bps"][str(f)] for f in fees]
        ax1.plot(fees, ys, color=col, marker=mk, ms=3.5, lw=1.35, ls=ls, label=lbl)
    ax1.annotate("Base > 0\nat 1.0 bps", xy=(1.0, 48.0), xytext=(0.12, -580),
                 arrowprops=dict(arrowstyle="->", color=C_BASE, lw=0.85), fontsize=6.5, color=C_BASE, fontweight="bold")
    ax1.set_xlabel("Extra Round-Trip Fee/Slippage $c$ (bps)")
    ax1.set_ylabel("Cum. Net PnL after Spread + $c$ (bps)")
    ax1.set_title("(a) Fee & Slippage Stress Test")
    ax1.grid(True, linestyle=":")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CCCCCC", fontsize=6.5)

    # (b) Edge-threshold selectivity sweep (tau in 0..2.0 bps) with background trade-count bars
    taus = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]
    eth = load_json(RES / "v43_bounded" / "per_asset_and_thresholds.json")["edge_thresh_60s"]
    nano_eval = eth["nano_v4_qat"]
    base_eval = eth["base_v4"]
    gru_eval = eth["deeplob_gru"]

    n_trades = [nano_eval[str(t)]["exec_trades"] for t in taus]
    x_pos = np.arange(len(taus))
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["right"].set_visible(True)
    ax2_r.spines["right"].set_color("#AAAAAA")
    ax2_r.bar(x_pos, n_trades, width=0.48, color="#C5DBEE", edgecolor="#7FA2C4", linewidth=0.5, alpha=0.72, zorder=1, label="Trades $N$ (Nano I8)")
    ax2_r.set_ylabel("Trades Executed ($N$)", color="#4A647E", fontsize=7.2)
    ax2_r.tick_params(axis="y", colors="#4A647E", labelsize=6.8)
    ax2_r.set_ylim(0, max(n_trades) * 1.55)

    ax2.set_zorder(ax2_r.get_zorder() + 1)
    ax2.patch.set_visible(False)
    for sw_d, lbl, col, mk, ls in [
        (nano_eval, "Nano (I8)", C_NANO, "o", "-"),
        (base_eval, "Base (F32)", C_BASE, "^", "-"),
        (gru_eval, "DeepLOB-GRU (4k)", C_GRU, "D", "--"),
    ]:
        bpt = [sw_d[str(t)]["exec_bps_per_trade"] for t in taus]
        ax2.plot(x_pos, bpt, color=col, marker=mk, ms=3.8, lw=1.35, ls=ls, label=lbl, zorder=4)

    ax2.annotate("N=6", xy=(5, nano_eval["2.0"]["exec_bps_per_trade"]), xytext=(3.8, 5.2),
                 arrowprops=dict(arrowstyle="->", color=C_NANO, lw=0.75), fontsize=6.4, color=C_NANO, fontweight="bold")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([f"{t:g}" for t in taus])
    ax2.set_xlabel("Predicted Net-Edge Threshold $\\tau$ (bps, categorical)")
    ax2.set_ylabel("Realized Net Edge (bps / trade)")
    ax2.set_title("(b) Selectivity Sweep (60s, Jun 2025)")
    ax2.grid(True, linestyle=":")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CCCCCC", fontsize=5.9)

    fig.tight_layout(pad=0.55, w_pad=0.85)
    fig.savefig(OUT / "fig5_execution_utility.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig5_execution_utility.pdf")


def make_fig6_60day_sui(diag: dict) -> None:
    """Fig 6: 60-day continuous SUIUSDT daily QLIKE (log-y) & Vol-60s RankIC trajectories (shared legend below)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.6, 2.38))
    d = diag["sui_60d_daily"]
    days = np.arange(1, len(d["base"]["dates"]) + 1)

    # (a) Daily QLIKE (log-y)
    l_n = ax1.plot(days, d["nano"]["daily_qlike"], color=C_NANO, lw=1.15, alpha=0.85, label="TickSSM 4 Nano (QL 0.405, IC 0.802)")[0]
    l_b = ax1.plot(days, d["base"]["daily_qlike"], color=C_BASE, lw=1.35, label="TickSSM 4 Base (QL 0.346, IC 0.816)")[0]
    l_t3 = ax1.axhline(1.182, color=C_RED, ls="--", lw=0.95, label="TickSSM 3 (QL 1.182, IC 0.684)")
    l_h = ax1.axhline(0.427, color=C_HAR, ls=":", lw=0.95, label="HAR mean QL (0.427)")
    ax1.set_yscale("log")
    ax1.set_xlabel("Day Index (Oct 14 to Dec 12, 2026)")
    ax1.set_ylabel("Daily 60s QLIKE (log scale, $\\downarrow$)")
    ax1.set_title("(a) 60-Day SUIUSDT Daily QLIKE")
    ax1.set_xlim(1, 60)
    ax1.grid(True, linestyle=":")

    # (b) Daily Vol-60s RankIC
    ax2.plot(days, d["nano"]["daily_vol_ic"], color=C_NANO, lw=1.1, alpha=0.8)
    ax2.plot(days, d["base"]["daily_vol_ic"], color=C_BASE, lw=1.3)
    ax2.axhline(0.684, color=C_RED, ls="--", lw=0.95)
    ax2.set_xlabel("Day Index (Oct 14 to Dec 12, 2026)")
    ax2.set_ylabel("Daily 60s Vol RankIC ($\\uparrow$)")
    ax2.set_title("(b) 60-Day SUIUSDT Daily Vol IC")
    ax2.set_xlim(1, 60)
    ax2.set_ylim(0.42, 0.92)
    ax2.grid(True, linestyle=":")

    handles = [l_b, l_n, l_t3, l_h]
    labels = [h.get_label() for h in handles]
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.09), fontsize=6.4, columnspacing=1.0)
    fig.tight_layout(rect=[0, 0.08, 1, 1], pad=0.5, w_pad=0.8)
    fig.savefig(OUT / "fig6_60day_sui_trajectory.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig6_60day_sui_trajectory.pdf")


def make_fig7_triton_and_gpu(diag: dict) -> None:
    """Fig 7: (a) Fused Triton vs PyTorch T-scaling (128..2048); (b) A40 throughput scaling + DeepLOB-GRU."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.6, 2.25))

    # (a) Triton vs PyTorch sequence-length scaling
    ts = diag["triton_seq_sweep"]
    Ts = [128, 256, 512, 1024, 2048]
    pt_ms = [ts[str(t)]["pytorch_ms"] for t in Ts]
    tr_ms = [ts[str(t)]["triton_ms"] for t in Ts]
    ax1.plot(Ts, pt_ms, color=C_RED, marker="s", ms=4.0, lw=1.35, ls="--", label="PyTorch Loop (fwd+bwd)")
    ax1.plot(Ts, tr_ms, color=C_NANO, marker="o", ms=4.2, lw=1.5, label="Fused Triton Scan (fwd+bwd)")
    for t, p, r in zip(Ts, pt_ms, tr_ms):
        ax1.annotate(f"{p/r:.0f}x", xy=(t, r), xytext=(0, 6), textcoords="offset points",
                     ha="center", fontsize=6.4, fontweight="bold", color=C_NANO)
    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_xticks(Ts)
    ax1.set_xticklabels([str(t) for t in Ts])
    ax1.set_xlabel("Sequence Length $T$ ($B=16, D=192$)")
    ax1.set_ylabel("Fwd + Bwd Latency (ms, log)")
    ax1.set_title("(a) Fused Triton Scan Scaling (A40)")
    ax1.set_ylim(1.2, 2200)
    ax1.grid(True, linestyle=":")
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CCCCCC", fontsize=6.5)

    # (b) A40 streaming throughput vs batch size B + 32x512 sequence peak
    gpu = load_json(RES / "bench_a40_gpu.json")
    bs = [1, 16, 64, 256]
    for key, lbl, col, mk in [
        ("nano_v4", "TickSSM 4 Nano", C_NANO, "o"),
        ("micro_v4", "TickSSM 4 Micro", C_MICRO, "s"),
        ("base_v4", "TickSSM 4 Base", C_BASE, "^"),
    ]:
        tput = [gpu["step_b1"][key]["ticks_per_sec"] / 1e3] + [
            gpu["step_batched_gpu"][key][str(b)]["ticks_per_sec"] / 1e3 for b in (16, 64, 256)
        ]
        ax2.plot(bs, tput, color=col, marker=mk, ms=3.8, lw=1.35, label=lbl)

    # Mark 32x512 sequence throughput on right edge (x=512 pseudo-position)
    ax2.scatter([512], [gpu["triton_seq_gpu"]["nano_v4"]["ticks_per_sec"] / 1e3], color=C_NANO, marker="*", s=55, zorder=6)
    ax2.scatter([512], [gpu["triton_seq_gpu"]["micro_v4"]["ticks_per_sec"] / 1e3], color=C_MICRO, marker="*", s=55, zorder=6)
    ax2.scatter([512], [gpu["triton_seq_gpu"]["base_v4"]["ticks_per_sec"] / 1e3], color=C_BASE, marker="*", s=55, zorder=6)
    gru_seq = ts["deeplob_gru_seq_32x512"]["ticks_per_sec"] / 1e3
    ax2.scatter([512], [gru_seq], color=C_GRU, marker="D", s=34, zorder=6, label="DeepLOB-GRU ($32{\\times}512$)")
    ax2.axvline(360, color="#BBBBBB", ls=":", lw=0.8)
    ax2.text(335, gru_seq * 1.08, "GRU 839k/s", ha="right", va="center", fontsize=5.9, color=C_GRU, fontweight="bold")
    ax2.text(335, 448, "Nano 448k/s", ha="right", va="center", fontsize=5.9, color=C_NANO, fontweight="bold")
    ax2.text(335, 220, "Micro 386k/s", ha="right", va="center", fontsize=5.8, color=C_MICRO, fontweight="bold")

    ax2.set_xscale("log", base=2)
    ax2.set_yscale("log")
    ax2.set_xticks([1, 16, 64, 256, 512])
    ax2.set_xticklabels(["1", "16", "64", "256", "Seq\n32x512"])
    ax2.set_xlabel("Streaming Batch $B$  |  Sequence Mode")
    ax2.set_ylabel("Throughput (k ticks/s, log)")
    ax2.set_title("(b) NVIDIA A40 Throughput Scaling")
    ax2.set_ylim(0.18, 2800)
    ax2.grid(True, linestyle=":")
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CCCCCC", fontsize=6.1)

    fig.tight_layout(pad=0.55, w_pad=0.8)
    fig.savefig(OUT / "fig7_triton_and_gpu.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig7_triton_and_gpu.pdf")


def make_fig8_latency_and_equities() -> None:
    """Fig 8 (v2): (a) Real execution latency delay sweep (0..1000ms) + 50-shuffle sanity band;
    (b) FI-2010 10-level Nasdaq Nordic Equity LOB Macro-F1 (%) vs. DeepLOB-GRU & published SOTA.
    """
    lat = load_json(RES / "v42_upgrade" / "latency_shuffle_jump.json")
    lat_lt = load_json(RES / "v42_upgrade" / "lob_transformer_latency_shuffle.json")
    fi = load_json(RES / "v42_upgrade" / "fi2010_benchmark.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.8, 2.55))

    # (a) Latency delay sweep (0..1000ms)
    ms = [0, 50, 100, 250, 500, 1000]
    ax1.axhline(0.0, color=C_HAR, lw=0.75, ls="--", alpha=0.7)
    # Shaded 50-shuffle sanity band (Jun 2025 Nano -378 +/- 184)
    ax1.axhspan(-562, -193, color="#FADBD8", alpha=0.45, zorder=0, label="50-Shuffle Null")

    for split, ls, mk_sz in (("jun2025", "-", 3.3), ("far_oot", "--", 2.9)):
        for key, lbl, col, mk in [
            ("nano_v4_qat", "Nano I8", C_NANO, "o"),
            ("base_v4_qat", "Base I8", C_BASEQ, "s"),
            ("deeplob_gru_fair", "GRU Fair", C_GRU, "D"),
        ]:
            if split == "jun2025" and key == "base_v4_qat":
                continue
            if split == "far_oot" and key == "nano_v4_qat":
                continue
            ys = [lat[split][key]["latency_net_bps"][str(m)] for m in ms]
            tag = f"{lbl} ({'Jun' if split == 'jun2025' else 'Far'})"
            ax1.plot(ms, ys, color=col, ls=ls, marker=mk, ms=mk_sz, lw=1.35, label=tag)
        ys_lt = [lat_lt[split]["latency_net_bps"][str(m)] for m in ms]
        ax1.plot(
            ms, ys_lt, color="#6C3483", ls=ls, marker="^", ms=mk_sz, lw=1.25,
            label=f"Transf. ({'Jun' if split == 'jun2025' else 'Far'})",
        )

    ax1.set_xlabel("Execution Entry Latency $\\delta_{\\mathrm{lat}}$ (ms)")
    ax1.set_ylabel("60s Net-of-Spread PnL (bps)")
    ax1.set_title("(a) Execution Latency & Shuffle Sanity")
    ax1.set_xlim(-35, 1045)
    ax1.set_ylim(-1020, 1120)
    ax1.grid(True, linestyle=":")
    ax1.legend(
        loc="upper center", bbox_to_anchor=(0.48, -0.25),
        frameon=False, fontsize=5.2, ncol=2, columnspacing=0.8, handlelength=1.8,
    )

    # (b) FI-2010 10-Level Equity LOB Macro-F1 (%)
    ks = ["k=10", "k=50", "k=100"]
    x = np.arange(len(ks))
    w = 0.32
    t4_f1 = [fi["tickssm4_fi2010"]["test"][f"k{k}"]["macro_f1"] for k in (10, 50, 100)]
    gr_f1 = [fi["deeplob_gru_fi2010"]["test"][f"k{k}"]["macro_f1"] for k in (10, 50, 100)]

    b1 = ax2.bar(x - w / 2, t4_f1, width=w, color=C_NANO, label="TickSSM 4 (343K)")
    b2 = ax2.bar(x + w / 2, gr_f1, width=w, color=C_GRU, label="DeepLOB-GRU (210K)")
    ax2.axhline(81.5, color=C_HAR, ls=":", lw=1.0, zorder=2, label="TransLOB k=100 (81.5%)")
    ax2.axhline(80.6, color=C_LGBM, ls="--", lw=0.9, zorder=2, label="DeepLOB k=100 (80.6%)")

    for bars, col in ((b1, C_NANO), (b2, "#9A6700")):
        for bar in bars:
            h = bar.get_height()
            if abs(h - 79.93) < 0.5:
                ax2.text(
                    bar.get_x() + bar.get_width() / 2, h - 2.0, f"{h:.1f}",
                    ha="center", va="bottom", fontsize=6.0, fontweight="bold", color="white", zorder=5,
                )
            else:
                ax2.text(
                    bar.get_x() + bar.get_width() / 2, h + 0.55, f"{h:.1f}",
                    ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=col, zorder=5,
                )

    ax2.set_xticks(x)
    ax2.set_xticklabels(ks)
    ax2.set_xlabel("FI-2010 Prediction Horizon (events)")
    ax2.set_ylabel("Test Macro-F1 (%, $\\uparrow$)")
    ax2.set_title("(b) FI-2010 10-Level Equity LOB")
    ax2.set_ylim(65, 93.5)
    ax2.grid(True, axis="y", linestyle=":")
    ax2.legend(
        loc="upper center", bbox_to_anchor=(0.48, -0.25),
        frameon=False, fontsize=5.2, ncol=2, columnspacing=0.8, handlelength=1.8,
    )

    fig.tight_layout(pad=0.55, w_pad=0.85)
    fig.savefig(OUT / "fig8_latency_and_equities.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig8_latency_and_equities.pdf")


def main() -> None:
    diag = load_json(RES / "v4_sota_sprint" / "sota_diagnostics.json")
    sw = load_json(RES / "v43_bounded" / "sweeps_and_pnl_curves.json")
    make_fig2_stability_and_ablation(diag)
    make_fig3_horizon_sweeps(sw, diag)
    make_fig4_cumulative_pnl(sw, diag)
    make_fig5_execution_utility(diag)
    make_fig6_60day_sui(diag)
    make_fig7_triton_and_gpu(diag)
    make_fig8_latency_and_equities()


if __name__ == "__main__":
    main()
