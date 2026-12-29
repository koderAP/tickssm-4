"""Extended Multi-Month Zero-Shot OOT Evaluator for TickSSM 4 Family (Nano, Micro, Base).

Evaluates frozen TickSSM 4 checkpoints (trained strictly on Jan-Apr 2025 BTC/ETH/SOL)
across strictly future months (Jun, Aug, Oct 2025) and unseen symbols (DOGE, XRP, SUI, AVAX)
against HAR-L2, LightGBM-L2 (74f), and DeepLOB-GRU.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from tickssm4.baselines import DeepLOBGRU
from tickssm4.data import L2BinaryShard
from tickssm4.eval import evaluate_predictions_on_shards, predict_neural_on_shard
from tickssm4.model import TickSSM4, TickSSM4Config
from tickssm4.quant import set_qat_mode


def load_model(ckpt_path: Path, device: torch.device, is_gru: bool = False, enable_qat: bool = False) -> torch.nn.Module:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    if is_gru:
        m = DeepLOBGRU(d_lob=32, d_model=144, n_layers=2, dropout=0.05).to(device).eval()
    else:
        cfg = TickSSM4Config.from_dict(ck["config"])
        m = TickSSM4(cfg).to(device).eval()
    m.load_state_dict(ck["state_dict"])
    if enable_qat and isinstance(m, TickSSM4):
        set_qat_mode(m, True)
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", nargs="+", type=Path, required=True)
    ap.add_argument("--v4-dir", type=Path, default=Path("results/v43_bounded"))
    ap.add_argument("--gru-ckpt", type=Path, default=Path("results/v41_l2_12day/deeplob_gru_best.pt"))
    ap.add_argument("--out-json", type=Path, default=Path("results/v43_bounded/multimonth_oot_eval.json"))
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    shard_objs = [L2BinaryShard(p) for p in args.shards]
    print(f"[oot] loaded {len(shard_objs)} OOT L2 shards ({sum(len(s) for s in shard_objs):,} events)", flush=True)

    candidates = [
        ("deeplob_gru", args.gru_ckpt, True, False),
        ("nano_v4", args.v4_dir / "nano_v4_best.pt", False, False),
        ("nano_v4_qat", args.v4_dir / "nano_v4_qat_best.pt", False, True),
        ("micro_v4", args.v4_dir / "micro_v4_best.pt", False, False),
        ("micro_v4_qat", args.v4_dir / "micro_v4_qat_best.pt", False, True),
        ("base_v4", args.v4_dir / "base_v4_best.pt", False, False),
        ("base_v4_qat", args.v4_dir / "base_v4_qat_best.pt", False, True),
    ]

    all_res: dict[str, dict] = {}
    for name, ckpt, is_gru, qat in candidates:
        if not ckpt.exists():
            print(f"[oot] skipping missing {ckpt}", flush=True)
            continue
        m = load_model(ckpt, device, is_gru=is_gru, enable_qat=qat)
        preds = [predict_neural_on_shard(m, sh, device) for sh in shard_objs]
        metrics = evaluate_predictions_on_shards(shard_objs, preds, horizons=(1, 2, 4))
        all_res[name] = {"params": m.count_parameters(), "qat": qat, "oot_metrics": metrics}
        m60 = metrics.get("60s", {})
        print(
            f"  [{name:14s}] 60s VolIC={m60.get('vol_ic',0):+.4f} QL={m60.get('qlike',0):.3f} "
            f"RetIC={m60.get('ret_ic',0):+.4f} Jmp={m60.get('jump_auroc',0):.3f} Net={m60.get('exec_net_bps',0):+.1f}",
            flush=True,
        )

    args.out_json.write_text(json.dumps(all_res, indent=2))
    print(f"[oot] saved {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
