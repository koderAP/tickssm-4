"""Evaluate trained LOB-Transformer on Far-OOT (Aug+Oct 2025) + Latency/50-Shuffle/Jump Calibration."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_v42_latency_impact_shuffle import eval_latency_and_shuffle
from tickssm4.data import L2BinaryShard
from tickssm4.eval import evaluate_predictions_on_shards, predict_neural_on_shard
from tickssm4.train import build_model


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_p = Path("results/v42_upgrade/lob_transformer_best.pt")
    ck = torch.load(ckpt_p, map_location=device, weights_only=False)
    m = build_model("lob_transformer").to(device).eval()
    m.load_state_dict(ck["state_dict"])
    print(f"[lob_transformer] loaded {ckpt_p}, params={m.count_parameters():,}", flush=True)

    jun_shards = [
        L2BinaryShard(f"data/shards_l2/binance-futures_{a}_2025-06-01")
        for a in ("BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT", "XRPUSDT")
    ]
    far_shards = [
        L2BinaryShard(f"data/shards_l2/binance-futures_{a}_{dt}")
        for dt in ("2025-08-01", "2025-10-01")
        for a in ("BTCUSDT", "ETHUSDT", "SOLUSDT", "SUIUSDT", "AVAXUSDT")
    ]

    jun_preds = [predict_neural_on_shard(m, sh, device) for sh in jun_shards]
    far_preds = [predict_neural_on_shard(m, sh, device) for sh in far_shards]

    far_metrics = evaluate_predictions_on_shards(far_shards, far_preds)
    Path("results/v42_upgrade/lob_transformer_far_oot.json").write_text(
        json.dumps({"arch": "lob_transformer", "params": m.count_parameters(), "far_oot_metrics": far_metrics}, indent=2)
    )
    print(f"[Far-OOT] 5s={far_metrics['5s']['exec_net_bps']:+.1f} 15s={far_metrics['15s']['exec_net_bps']:+.1f} "
          f"60s={far_metrics['60s']['exec_net_bps']:+.1f} VolIC={far_metrics['60s']['vol_ic']:.4f} "
          f"QL={far_metrics['60s']['qlike']:.4f} RetIC={far_metrics['60s']['ret_ic']:.4f} "
          f"Jmp={far_metrics['60s']['jump_auroc']:.4f}", flush=True)

    lat_out = {
        "jun2025": eval_latency_and_shuffle(jun_shards, jun_preds),
        "far_oot": eval_latency_and_shuffle(far_shards, far_preds),
    }
    Path("results/v42_upgrade/lob_transformer_latency_shuffle.json").write_text(json.dumps(lat_out, indent=2))
    for sp in ("jun2025", "far_oot"):
        r = lat_out[sp]
        print(f"[{sp:7s}] 0ms={r['latency_net_bps']['0']:+.1f} 100ms={r['latency_net_bps']['100']:+.1f} "
              f"500ms={r['latency_net_bps']['500']:+.1f} 1000ms={r['latency_net_bps']['1000']:+.1f} | "
              f"shuf50={r['shuffle50_mean_bps']:+.1f}+/-{r['shuffle50_std_bps']:.0f} | "
              f"60s Brier={r['jump_calibration']['60s']['brier']:.4f}", flush=True)


if __name__ == "__main__":
    main()
