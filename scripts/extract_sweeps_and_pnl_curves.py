"""Extract real cumulative PnL equity curves (Jun 2025 & Aug+Oct 2025), full 6-horizon sweeps (1s..300s),
and 60-day daily SUIUSDT trajectories for TickSSM 4 paper figures.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from tickssm4.baselines import DeepLOBGRU
from tickssm4.data import L2BinaryShard
from tickssm4.eval import (
    compute_metrics_at_horizon,
    compute_qlike,
    non_overlapping_bucket_indices,
    predict_neural_on_shard,
)
from tickssm4.model import TickSSM4, TickSSM4Config
from tickssm4.quant import set_qat_mode
from tickssm4.schema import N_HORIZONS, V4_HORIZONS_SEC


def load_m(path: Path, device: torch.device, is_gru: bool = False, qat: bool = False):
    ck = torch.load(path, map_location=device, weights_only=False)
    if is_gru:
        m = DeepLOBGRU(d_lob=32, d_model=144, n_layers=2, dropout=0.05).to(device).eval()
    else:
        m = TickSSM4(TickSSM4Config.from_dict(ck["config"])).to(device).eval()
    m.load_state_dict(ck["state_dict"])
    if qat and isinstance(m, TickSSM4):
        set_qat_mode(m, True)
    return m


def collect_curves_and_6h(model, shards: list[L2BinaryShard], device: torch.device, full_6h: bool = True):
    preds_list = [predict_neural_on_shard(model, sh, device) for sh in shards]

    # 1. Cumulative 60s Net-of-Spread PnL curve (concatenated chronologically across shards)
    net_steps = []
    gross_steps = []
    for sh, pr in zip(shards, preds_list):
        idx = non_overlapping_bucket_indices(np.asarray(sh.events["timestamp_us"]), bucket_sec=60.0, warmup_sec=60.0)
        tg = sh.targets[idx]
        vb = np.asarray(tg["valid_mask"], dtype=np.uint32)
        m = ((vb >> 4) & 1) > 0
        nl_p = pr["net_long_bps"][idx][m, 4]
        ns_p = pr["net_short_bps"][idx][m, 4]
        ret_p = pr["ret_bps"][idx][m, 4]
        nl_t = np.asarray(tg["net_long_bps"], dtype=np.float32)[m, 4]
        ns_t = np.asarray(tg["net_short_bps"], dtype=np.float32)[m, 4]
        ret_t = np.asarray(tg["ret_bps"], dtype=np.float32)[m, 4]

        go_l = (nl_p > 0.0) & (nl_p >= ns_p)
        go_s = (ns_p > 0.0) & (ns_p > nl_p)
        net_steps.append(np.where(go_l, nl_t, np.where(go_s, ns_t, 0.0)))
        gross_steps.append(np.sign(ret_p) * ret_t)

    cum_net = np.cumsum(np.concatenate(net_steps))
    cum_gross = np.cumsum(np.concatenate(gross_steps))
    # Subsample to ~200 evenly spaced points for crisp vector PDF plotting
    n_pts = len(cum_net)
    step = max(n_pts // 200, 1)
    xs = list(range(0, n_pts, step))
    if xs[-1] != n_pts - 1:
        xs.append(n_pts - 1)

    out = {
        "n_buckets_60s": int(n_pts),
        "x_idx": xs,
        "cum_net_bps": [float(cum_net[i]) for i in xs],
        "cum_gross_bps": [float(cum_gross[i]) for i in xs],
    }

    # 2. Full 6-horizon sweep (1s, 5s, 15s, 30s, 60s, 300s)
    if full_6h:
        h_sweep = {}
        for h_i, h_sec in enumerate(V4_HORIZONS_SEC):
            all_p = {k: [] for k in ("rv_bps", "ret_bps", "net_long_bps", "net_short_bps", "jump_prob")}
            all_rv, all_ret, all_nl, all_ns, all_jmp, all_vm = [], [], [], [], [], []
            for sh, pr in zip(shards, preds_list):
                idx = non_overlapping_bucket_indices(np.asarray(sh.events["timestamp_us"]), bucket_sec=max(h_sec, 5.0), warmup_sec=60.0)
                for k in all_p:
                    all_p[k].append(pr[k][idx])
                tg = sh.targets[idx]
                all_rv.append(np.asarray(tg["rv_bps"], dtype=np.float32))
                all_ret.append(np.asarray(tg["ret_bps"], dtype=np.float32))
                all_nl.append(np.asarray(tg["net_long_bps"], dtype=np.float32))
                all_ns.append(np.asarray(tg["net_short_bps"], dtype=np.float32))
                all_jmp.append(np.asarray(tg["jump"], dtype=np.float32))
                vb = np.asarray(tg["valid_mask"], dtype=np.uint32)
                all_vm.append(np.stack([(vb >> h) & 1 for h in range(N_HORIZONS)], axis=-1).astype(np.float32))
            cat_p = {k: np.concatenate(v, axis=0) for k, v in all_p.items()}
            h_sweep[f"{int(h_sec)}s"] = compute_metrics_at_horizon(
                cat_p,
                np.concatenate(all_rv, axis=0),
                np.concatenate(all_ret, axis=0),
                np.concatenate(all_nl, axis=0),
                np.concatenate(all_ns, axis=0),
                np.concatenate(all_jmp, axis=0),
                np.concatenate(all_vm, axis=0),
                h_idx=h_i,
            )
        out["horizon_sweep_6h"] = h_sweep
    return out


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    jun_shards = [
        L2BinaryShard(f"data/shards_l2/binance-futures_{a}_2025-06-01")
        for a in ("BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT", "XRPUSDT")
    ]
    far_shards = [
        L2BinaryShard(f"data/shards_l2/binance-futures_{a}_{dt}")
        for dt in ("2025-08-01", "2025-10-01")
        for a in ("BTCUSDT", "ETHUSDT", "SOLUSDT", "SUIUSDT", "AVAXUSDT")
    ]

    models = [
        ("deeplob_gru", Path("results/v41_l2_12day/deeplob_gru_best.pt"), True, False),
        ("nano_v4_qat", Path("results/v43_bounded/nano_v4_qat_best.pt"), False, True),
        ("micro_v4", Path("results/v43_bounded/micro_v4_best.pt"), False, False),
        ("base_v4", Path("results/v43_bounded/base_v4_best.pt"), False, False),
        ("base_v4_qat", Path("results/v43_bounded/base_v4_qat_best.pt"), False, True),
    ]

    res = {"jun2025": {}, "far_oot": {}}
    for name, ckpt, is_gru, qat in models:
        m = load_m(ckpt, device, is_gru=is_gru, qat=qat)
        res["jun2025"][name] = collect_curves_and_6h(m, jun_shards, device, full_6h=True)
        print(f"[jun2025] {name}: final_net={res['jun2025'][name]['cum_net_bps'][-1]:+.1f} bps", flush=True)
        if name in ("deeplob_gru", "nano_v4_qat", "base_v4", "base_v4_qat"):
            res["far_oot"][name] = collect_curves_and_6h(m, far_shards, device, full_6h=False)
            print(f"[far_oot] {name}: final_net={res['far_oot'][name]['cum_net_bps'][-1]:+.1f} bps", flush=True)

    out_p = Path("results/v43_bounded/sweeps_and_pnl_curves.json")
    out_p.write_text(json.dumps(res, indent=2))
    print(f"Saved {out_p}")


if __name__ == "__main__":
    main()
