"""Print a clean Markdown comparison table from TickSSM 4 OOT benchmark JSONs."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> None:
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results/v4_l2_benchmark_run1")
    rows: list[tuple[str, str, dict]] = []

    tab_path = out_dir / "tabular_baselines_eval.json"
    if tab_path.exists():
        tab = json.loads(tab_path.read_text())
        rows.append(("HAR-L2", "6", tab["har_l2"]))
        rows.append(("LightGBM-L2 (74f)", "trees", tab["lgbm_l2"]))

    for name, label in [
        ("v3_l1_ablation", "TickSSM-3 Style (L1-only)"),
        ("deeplob_gru", "DeepLOB-GRU (L2)"),
        ("nano_v4", "TickSSM 4 Nano (FP32)"),
        ("nano_v4_qat", "TickSSM 4 Nano (INT8 QAT)"),
        ("micro_v4", "TickSSM 4 Micro (FP32)"),
        ("micro_v4_qat", "TickSSM 4 Micro (INT8 QAT)"),
        ("base_v4", "TickSSM 4 Base (FP32)"),
        ("base_v4_qat", "TickSSM 4 Base (INT8 QAT)"),
    ]:
        p = out_dir / f"{name}_eval.json"
        if p.exists():
            d = json.loads(p.read_text())
            rows.append((label, f"{d['params']/1e3:.1f}K", d["oot_metrics"]))

    for h in ("5s", "15s", "60s"):
        print(f"\n### Horizon = {h} (Strictly OOT Jun 2025: BTC, ETH, SOL, unseen DOGE, unseen XRP)")
        print("| Model | Params | Vol IC ↑ | QLIKE ↓ | Ret IC ↑ | Jump AUROC ↑ | Gross L/S (bps) | Net-of-Spread PnL (bps) | Trades |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for label, params, m_all in rows:
            m = m_all.get(h, {})
            if not m:
                continue
            print(
                f"| {label} | {params} | {m.get('vol_ic', 0):+.4f} | {m.get('qlike', 0):.3f} | "
                f"{m.get('ret_ic', 0):+.4f} | {m.get('jump_auroc', float('nan')):.3f} | "
                f"{m.get('gross_ls_bps', 0):+.1f} | {m.get('exec_net_bps', 0):+.1f} | {m.get('exec_trades', 0)} |"
            )


if __name__ == "__main__":
    main()
