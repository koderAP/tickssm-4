"""Strictly read-only evaluation of the frozen TickSSM 3 (3.54M, arXiv:2612.26164) checkpoint
on the exact TickSSM 4 Jun 2025 (3.53M) and Far-OOT Aug+Oct 2025 (8.37M) shards.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/mnt/bigdisk/netgen/flowssm/src")
from tickssm.model import FlowSSM, FlowSSMConfig

from tickssm4.data import L2BinaryShard
from tickssm4.eval import (
    evaluate_predictions_on_shards,
    non_overlapping_bucket_indices,
)
from tickssm4.schema import N_HORIZONS


def build_t3_features(sh: L2BinaryShard, start: int, end: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ev = sh.events[start:end]
    cf = sh.causal_matrix(start, end)
    log_dt = np.asarray(ev["log_dt"], dtype=np.float32)
    side = np.asarray(ev["side"], dtype=np.float32)
    log_size = np.asarray(ev["log_size"], dtype=np.float32)
    z_log_size = np.asarray(ev["z_log_size"], dtype=np.float32)
    ret_bps = np.asarray(ev["dmid_bps"], dtype=np.float32)
    dprice_ticks = np.clip(ret_bps * 2.0, -50.0, 50.0)
    vol_30s = np.maximum(cf[:, 2], 0.0)
    vol_300s = np.maximum(cf[:, 3], 0.0)
    norm_ret = np.arcsinh(ret_bps / (vol_300s + 1.0))

    X = np.stack([
        log_dt,
        side,
        log_size,
        z_log_size,
        np.arcsinh(dprice_ticks),
        np.arcsinh(ret_bps),
        norm_ret,
        np.log1p(vol_30s),
        np.log1p(vol_300s),
    ], axis=-1).astype(np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    rate = np.maximum(cf[:, 5], 0.1)
    return X, log_dt, vol_300s, rate


@torch.no_grad()
def predict_t3_on_shard(model: FlowSSM, sh: L2BinaryShard, device: torch.device, chunk: int = 32768) -> dict[str, np.ndarray]:
    n = len(sh)
    rv_out = np.zeros((n, N_HORIZONS), dtype=np.float32)
    ret_out = np.zeros((n, N_HORIZONS), dtype=np.float32)
    nl_out = np.full((n, N_HORIZONS), -1.0, dtype=np.float32)
    ns_out = np.full((n, N_HORIZONS), -1.0, dtype=np.float32)
    jmp_out = np.zeros((n, N_HORIZONS), dtype=np.float32)

    # TickSSM 3 horizons: [5, 15, 30, 60, 300, 900] -> TickSSM 4 horizons: [1, 5, 15, 30, 60, 300]
    # Mapping t3_idx -> t4_idx: 0->1 (5s), 1->2 (15s), 2->3 (30s), 3->4 (60s), 4->5 (300s)
    states = model.init_states(1, device)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        X, log_dt, vol300, rate = build_t3_features(sh, s, e)
        x_t = torch.from_numpy(X.copy()).unsqueeze(0).to(device)
        ldt_t = torch.from_numpy(log_dt.copy()).unsqueeze(0).unsqueeze(-1).to(device)
        v300_t = torch.from_numpy(vol300.copy()).unsqueeze(0).to(device)
        rate_t = torch.from_numpy(rate.copy()).unsqueeze(0).to(device)
        h, states = model.encode_stateful(x_t, ldt_t, states=states)
        dec = model.decision_head(h, vol_bps=v300_t, rate_per_sec=rate_t)
        v_pred = dec["rv_bps"].squeeze(0).cpu().numpy()   # (L, 6)
        r_pred = dec["ret_bps"].squeeze(0).cpu().numpy()   # (L, 6)
        j_pred = dec["jump_prob"].squeeze(0).cpu().numpy()
        for t3_i, t4_i in ((0, 1), (1, 2), (2, 3), (3, 4), (4, 5)):
            rv_out[s:e, t4_i] = v_pred[:, t3_i]
            ret_out[s:e, t4_i] = r_pred[:, t3_i]
            jmp_out[s:e, t4_i] = j_pred[:, t3_i]
            # TickSSM 3 has no executable spread-crossing head: trades sign(ret_pred) across the spread
            nl_out[s:e, t4_i] = np.where(r_pred[:, t3_i] >= 0.0, 1.0, -1.0)
            ns_out[s:e, t4_i] = np.where(r_pred[:, t3_i] < 0.0, 1.0, -1.0)
    return {
        "rv_bps": rv_out,
        "ret_bps": ret_out,
        "net_long_bps": nl_out,
        "net_short_bps": ns_out,
        "jump_prob": jmp_out,
    }


def _cum_curve(shards: list[L2BinaryShard], preds_list: list[dict]) -> dict:
    steps = []
    for sh, pr in zip(shards, preds_list):
        idx = non_overlapping_bucket_indices(np.asarray(sh.events["timestamp_us"]), bucket_sec=60.0, warmup_sec=60.0)
        tg = sh.targets[idx]
        m = ((np.asarray(tg["valid_mask"], dtype=np.uint32) >> 4) & 1) > 0
        nl_t = np.asarray(tg["net_long_bps"], dtype=np.float32)[m, 4]
        ns_t = np.asarray(tg["net_short_bps"], dtype=np.float32)[m, 4]
        rp = pr["ret_bps"][idx][m, 4]
        steps.append(np.where(rp >= 0.0, nl_t, ns_t))
    cum = np.cumsum(np.concatenate(steps))
    n_pts = len(cum)
    step = max(n_pts // 200, 1)
    xs = list(range(0, n_pts, step))
    if xs[-1] != n_pts - 1:
        xs.append(n_pts - 1)
    return {"n_buckets_60s": int(n_pts), "x_idx": xs, "cum_net_bps": [float(cum[i]) for i in xs]}


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_p = Path("/mnt/bigdisk/netgen/flowssm/checkpoints_tickssm_v3/flowssm_best.pt")
    ck = torch.load(ckpt_p, map_location=device, weights_only=False)
    cfg = FlowSSMConfig(**{k: v for k, v in ck["config"].items() if k in FlowSSMConfig.__dataclass_fields__})
    model = FlowSSM(cfg).to(device).eval()
    model.load_state_dict(ck["model_state_dict"], strict=False)
    print(f"[tickssm3] loaded 3.54M model on {device}", flush=True)

    jun_shards = [
        L2BinaryShard(f"data/shards_l2/binance-futures_{a}_2025-06-01")
        for a in ("BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT", "XRPUSDT")
    ]
    far_shards = [
        L2BinaryShard(f"data/shards_l2/binance-futures_{a}_{dt}")
        for dt in ("2025-08-01", "2025-10-01")
        for a in ("BTCUSDT", "ETHUSDT", "SOLUSDT", "SUIUSDT", "AVAXUSDT")
    ]

    jun_p = [predict_t3_on_shard(model, sh, device) for sh in jun_shards]
    far_p = [predict_t3_on_shard(model, sh, device) for sh in far_shards]

    out = {
        "jun2025_metrics": evaluate_predictions_on_shards(jun_shards, jun_p, horizons=(1, 2, 4)),
        "far_oot_metrics": evaluate_predictions_on_shards(far_shards, far_p, horizons=(1, 2, 4)),
        "jun2025_curve": _cum_curve(jun_shards, jun_p),
        "far_oot_curve": _cum_curve(far_shards, far_p),
    }
    print(f"[tickssm3 jun2025] 60s VolIC={out['jun2025_metrics']['60s']['vol_ic']:+.4f} QL={out['jun2025_metrics']['60s']['qlike']:.3f} RetIC={out['jun2025_metrics']['60s']['ret_ic']:+.4f} Net={out['jun2025_curve']['cum_net_bps'][-1]:+.1f}", flush=True)
    print(f"[tickssm3 far_oot] 60s VolIC={out['far_oot_metrics']['60s']['vol_ic']:+.4f} QL={out['far_oot_metrics']['60s']['qlike']:.3f} RetIC={out['far_oot_metrics']['60s']['ret_ic']:+.4f} Net={out['far_oot_curve']['cum_net_bps'][-1]:+.1f}", flush=True)

    out_p = Path("results/v4_sota_sprint/tickssm3_l2_eval.json")
    out_p.write_text(json.dumps(out, indent=2))
    print(f"Saved {out_p}")


if __name__ == "__main__":
    main()
