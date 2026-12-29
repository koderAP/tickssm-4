"""Canonical non-overlapping calendar-bucket evaluator for TickSSM 4 & all L2 baselines.

Evaluates every model on identical non-overlapping decision buckets (e.g., 15s and 60s)
across held-out OOT shards, computing:
  - Volatility Spearman RankIC & Patton's QLIKE (proper scoring rule)
  - Directional Mid-Return Spearman RankIC
  - Tail Jump AUROC
  - Cost-Aware Executable Taker PnL (net of real L1 bid-ask spread via net_long_bps / net_short_bps!)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from tickssm4.data import L2BinaryShard, slice_to_tensors
from tickssm4.schema import N_HORIZONS, V4_HORIZONS_SEC


def non_overlapping_bucket_indices(ts_us: np.ndarray, bucket_sec: float, warmup_sec: float = 60.0) -> np.ndarray:
    """Return last event index in each non-overlapping wall-clock bucket after warmup."""
    t0 = ts_us[0] + int(round(warmup_sec * 1e6))
    valid = np.nonzero(ts_us >= t0)[0]
    if len(valid) == 0:
        return np.empty(0, dtype=np.int64)
    b_us = int(round(bucket_sec * 1e6))
    buckets = (ts_us[valid] - t0) // b_us
    # Take first index of each new bucket (strictly causal non-overlapping decision points)
    _, first_pos = np.unique(buckets, return_index=True)
    return valid[first_pos]


def compute_qlike(rv_pred: np.ndarray, rv_true: np.ndarray, floor: float = 0.05) -> float:
    """Patton's QLIKE loss: mean(v_true / v_pred - log(v_true / v_pred) - 1)."""
    vp = np.maximum(rv_pred.astype(np.float64), floor) ** 2
    vt = np.maximum(rv_true.astype(np.float64), floor) ** 2
    r = np.clip(vt / vp, 1e-4, 1e4)
    return float(np.mean(r - np.log(r) - 1.0))


def compute_metrics_at_horizon(
    preds: dict[str, np.ndarray],
    tgt_rv: np.ndarray,
    tgt_ret: np.ndarray,
    tgt_net_long: np.ndarray,
    tgt_net_short: np.ndarray,
    tgt_jump: np.ndarray,
    valid_mask: np.ndarray,
    h_idx: int,
    edge_thresh_bps: float = 0.0,
) -> dict[str, float]:
    """Compute all accuracy, calibration, and cost-aware execution metrics at horizon h_idx."""
    m = valid_mask[:, h_idx] > 0.5
    if m.sum() < 20:
        return {}

    rv_p = preds["rv_bps"][m, h_idx]
    rv_t = tgt_rv[m, h_idx]
    ret_p = preds["ret_bps"][m, h_idx]
    ret_t = tgt_ret[m, h_idx]
    nl_p = preds["net_long_bps"][m, h_idx]
    ns_p = preds["net_short_bps"][m, h_idx]
    nl_t = tgt_net_long[m, h_idx]
    ns_t = tgt_net_short[m, h_idx]
    jmp_p = preds["jump_prob"][m, h_idx]
    jmp_t = (tgt_jump[m, h_idx] > 0.5).astype(np.int32)

    vol_ic = float(spearmanr(rv_p, rv_t).statistic)
    qlike = compute_qlike(rv_p, rv_t)
    ret_ic = float(spearmanr(ret_p, ret_t).statistic) if np.std(ret_p) > 1e-9 else 0.0
    if jmp_t.sum() >= 5 and (len(jmp_t) - jmp_t.sum()) >= 5 and np.std(jmp_p) > 1e-9:
        jump_auroc = float(roc_auc_score(jmp_t, jmp_p))
    else:
        jump_auroc = float("nan")

    # Gross directional L/S (sign of predicted mid return, zero cost)
    gross_dir_pnl = np.sign(ret_p) * ret_t
    gross_pnl_bps = float(np.sum(gross_dir_pnl))

    # Execution-aware net-of-spread taker policy:
    # Go long iff predicted net_long > edge_thresh and > net_short;
    # Go short iff predicted net_short > edge_thresh and > net_long; else stay flat (0 cost!).
    go_long = (nl_p > edge_thresh_bps) & (nl_p >= ns_p)
    go_short = (ns_p > edge_thresh_bps) & (ns_p > nl_p)
    net_pnl_arr = np.where(go_long, nl_t, np.where(go_short, ns_t, 0.0))
    n_trades = int(go_long.sum() + go_short.sum())
    net_pnl_bps = float(np.sum(net_pnl_arr))
    avg_trade_bps = float(net_pnl_bps / max(n_trades, 1))

    return {
        "n_buckets": int(m.sum()),
        "vol_ic": vol_ic,
        "qlike": qlike,
        "ret_ic": ret_ic,
        "jump_auroc": jump_auroc,
        "gross_ls_bps": gross_pnl_bps,
        "exec_net_bps": net_pnl_bps,
        "exec_trades": n_trades,
        "exec_bps_per_trade": avg_trade_bps,
    }


@torch.no_grad()
def predict_neural_on_shard(
    model: torch.nn.Module,
    shard: L2BinaryShard,
    device: torch.device,
    chunk_len: int = 2048,
    max_events: int = 0,
) -> dict[str, np.ndarray]:
    """Run neural model over a shard in contiguous chunks with TRUE CONTINUOUS STATE CARRY (zero resets)."""
    model.eval()
    n = len(shard) if max_events <= 0 else min(len(shard), max_events)
    out = {
        "rv_bps": np.zeros((n, N_HORIZONS), dtype=np.float32),
        "ret_bps": np.zeros((n, N_HORIZONS), dtype=np.float32),
        "net_long_bps": np.zeros((n, N_HORIZONS), dtype=np.float32),
        "net_short_bps": np.zeros((n, N_HORIZONS), dtype=np.float32),
        "jump_prob": np.zeros((n, N_HORIZONS), dtype=np.float32),
    }
    states = model.init_states(1, device) if hasattr(model, "init_states") else None
    gru_h = None
    for start in range(0, n, chunk_len):
        end = min(start + chunk_len, n)
        d = slice_to_tensors(shard, start, end)
        if states is not None:
            p, states = model(
                d["x_scalar"].unsqueeze(0).to(device),
                d["x_book"].unsqueeze(0).to(device),
                d["x_causal"].unsqueeze(0).to(device),
                d["har_raw"].unsqueeze(0).to(device),
                d["dt_sec"].unsqueeze(0).to(device),
                states=states,
                return_states=True,
            )
        elif hasattr(model, "forward_stateful"):
            p, gru_h = model.forward_stateful(
                d["x_scalar"].unsqueeze(0).to(device),
                d["x_book"].unsqueeze(0).to(device),
                d["x_causal"].unsqueeze(0).to(device),
                d["har_raw"].unsqueeze(0).to(device),
                d["dt_sec"].unsqueeze(0).to(device),
                h0=gru_h,
            )
        else:
            p = model(
                d["x_scalar"].unsqueeze(0).to(device),
                d["x_book"].unsqueeze(0).to(device),
                d["x_causal"].unsqueeze(0).to(device),
                d["har_raw"].unsqueeze(0).to(device),
                d["dt_sec"].unsqueeze(0).to(device),
            )
        out["rv_bps"][start:end] = p["rv_bps"].squeeze(0).cpu().numpy()
        out["ret_bps"][start:end] = p["ret_bps"].squeeze(0).cpu().numpy()
        out["net_long_bps"][start:end] = p["net_long_bps"].squeeze(0).cpu().numpy()
        out["net_short_bps"][start:end] = p["net_short_bps"].squeeze(0).cpu().numpy()
        out["jump_prob"][start:end] = torch.sigmoid(p["jump_logits"]).squeeze(0).cpu().numpy()
    return out


def evaluate_predictions_on_shards(
    shards: list[L2BinaryShard],
    preds_per_shard: list[dict[str, np.ndarray]],
    horizons: tuple[int, ...] = (1, 2, 4),  # 5s, 15s, 60s
) -> dict[str, dict[str, float]]:
    """Aggregate non-overlapping bucket metrics across a list of OOT shards."""
    results: dict[str, dict[str, float]] = {}
    for h_idx in horizons:
        h_sec = V4_HORIZONS_SEC[h_idx]
        all_p: dict[str, list[np.ndarray]] = {k: [] for k in ("rv_bps", "ret_bps", "net_long_bps", "net_short_bps", "jump_prob")}
        all_rv, all_ret, all_nl, all_ns, all_jmp, all_vm = [], [], [], [], [], []

        for sh, pr in zip(shards, preds_per_shard):
            n = len(pr["rv_bps"])
            idx = non_overlapping_bucket_indices(np.asarray(sh.events["timestamp_us"][:n]), bucket_sec=h_sec, warmup_sec=60.0)
            if len(idx) == 0:
                continue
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

        if not all_rv:
            continue
        cat_p = {k: np.concatenate(v, axis=0) for k, v in all_p.items()}
        results[f"{int(h_sec)}s"] = compute_metrics_at_horizon(
            preds=cat_p,
            tgt_rv=np.concatenate(all_rv, axis=0),
            tgt_ret=np.concatenate(all_ret, axis=0),
            tgt_net_long=np.concatenate(all_nl, axis=0),
            tgt_net_short=np.concatenate(all_ns, axis=0),
            tgt_jump=np.concatenate(all_jmp, axis=0),
            valid_mask=np.concatenate(all_vm, axis=0),
            h_idx=h_idx,
        )
    return results
