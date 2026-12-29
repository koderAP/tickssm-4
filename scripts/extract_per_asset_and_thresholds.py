"""Extract per-asset Jun 2025 metrics and edge-threshold selectivity curves for TickSSM 4 paper figures."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from tickssm4.baselines import DeepLOBGRU
from tickssm4.data import L2BinaryShard
from tickssm4.eval import compute_metrics_at_horizon, non_overlapping_bucket_indices, predict_neural_on_shard
from tickssm4.model import TickSSM4, TickSSM4Config
from tickssm4.quant import set_qat_mode
from tickssm4.schema import N_HORIZONS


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


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assets = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT", "XRPUSDT"]
    shards = [L2BinaryShard(f"data/shards_l2/binance-futures_{a}_2025-06-01") for a in assets]

    models = [
        ("deeplob_gru", Path("results/v41_l2_12day/deeplob_gru_best.pt"), True, False),
        ("nano_v4_qat", Path("results/v43_bounded/nano_v4_qat_best.pt"), False, True),
        ("base_v4", Path("results/v43_bounded/base_v4_best.pt"), False, False),
    ]

    per_asset: dict[str, dict] = {}
    thresh_curves: dict[str, dict] = {}
    thresholds = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]

    for name, ckpt, is_gru, qat in models:
        m = load_m(ckpt, device, is_gru=is_gru, qat=qat)
        per_asset[name] = {}
        all_p = {k: [] for k in ("rv_bps", "ret_bps", "net_long_bps", "net_short_bps", "jump_prob")}
        all_rv, all_ret, all_nl, all_ns, all_jmp, all_vm = [], [], [], [], [], []

        for asset, sh in zip(assets, shards):
            pr = predict_neural_on_shard(m, sh, device)
            idx = non_overlapping_bucket_indices(np.asarray(sh.events["timestamp_us"]), bucket_sec=60.0, warmup_sec=60.0)
            p_sub = {k: pr[k][idx] for k in all_p}
            tg = sh.targets[idx]
            rv_t = np.asarray(tg["rv_bps"], dtype=np.float32)
            ret_t = np.asarray(tg["ret_bps"], dtype=np.float32)
            nl_t = np.asarray(tg["net_long_bps"], dtype=np.float32)
            ns_t = np.asarray(tg["net_short_bps"], dtype=np.float32)
            jmp_t = np.asarray(tg["jump"], dtype=np.float32)
            vb = np.asarray(tg["valid_mask"], dtype=np.uint32)
            vm_t = np.stack([(vb >> h) & 1 for h in range(N_HORIZONS)], axis=-1).astype(np.float32)

            per_asset[name][asset] = compute_metrics_at_horizon(p_sub, rv_t, ret_t, nl_t, ns_t, jmp_t, vm_t, h_idx=4)
            for k in all_p:
                all_p[k].append(p_sub[k])
            all_rv.append(rv_t); all_ret.append(ret_t); all_nl.append(nl_t)
            all_ns.append(ns_t); all_jmp.append(jmp_t); all_vm.append(vm_t)

        cat_p = {k: np.concatenate(v, axis=0) for k, v in all_p.items()}
        cat_rv = np.concatenate(all_rv, axis=0)
        cat_ret = np.concatenate(all_ret, axis=0)
        cat_nl = np.concatenate(all_nl, axis=0)
        cat_ns = np.concatenate(all_ns, axis=0)
        cat_jmp = np.concatenate(all_jmp, axis=0)
        cat_vm = np.concatenate(all_vm, axis=0)
        thresh_curves[name] = {
            str(th): compute_metrics_at_horizon(cat_p, cat_rv, cat_ret, cat_nl, cat_ns, cat_jmp, cat_vm, h_idx=4, edge_thresh_bps=th)
            for th in thresholds
        }
        print(f"[{name}] done per-asset & threshold curves", flush=True)

    out = {"per_asset_60s": per_asset, "edge_thresh_60s": thresh_curves}
    out_p = Path("results/v43_bounded/per_asset_and_thresholds.json")
    out_p.write_text(json.dumps(out, indent=2))
    print(f"Saved {out_p}")


if __name__ == "__main__":
    main()
