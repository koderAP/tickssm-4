"""Fast vectorized Tardis Binance-Futures L2 (book_snapshot_25) + Trades shard builder.

Downloads free 1st-of-month Tardis archives (no API key required), merges 10-level L2
order-book updates with tick-by-tick trades in strict microsecond order, computes 24
strictly causal O(1) microstructure + multi-level OFI features, and writes zero-copy
TickSSM 4 L2BinaryShards with execution-aware multi-horizon targets.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import urllib.request
from pathlib import Path

import numpy as np

from tickssm4.schema import (
    CAUSAL_L2_FEATURE_DTYPE,
    EVENT_BOOK_UPDATE,
    EVENT_TRADE,
    LOB_BOOK_DTYPE,
    LOB_EVENT_DTYPE,
    N_HORIZONS,
    N_LOB_LEVELS,
    TARGET_V4_DTYPE,
    V4_HORIZONS_SEC,
)

TARDIS_BASE = "https://datasets.tardis.dev/v1"


def download_tardis_file(
    exchange: str,
    data_type: str,
    date_str: str,
    symbol: str,
    raw_dir: Path,
) -> Path:
    """Download a Tardis CSV.gz archive if not already cached."""
    yyyy, mm, dd = date_str.split("-")
    out_path = raw_dir / exchange / data_type / date_str / f"{symbol}.csv.gz"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and out_path.stat().st_size > 1024:
        return out_path
    url = f"{TARDIS_BASE}/{exchange}/{data_type}/{yyyy}/{mm}/{dd}/{symbol}.csv.gz"
    tmp_path = out_path.with_suffix(".gz.tmp")
    urllib.request.urlretrieve(url, tmp_path)
    tmp_path.rename(out_path)
    return out_path


def _parse_book_snapshot_gz(path: Path, max_rows: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Parse top-K levels from Tardis book_snapshot_25 CSV.gz.

    Returns:
      ts_us: (Nb,) int64
      ask_p: (Nb, K) float32
      ask_v: (Nb, K) float32
      bid_p: (Nb, K) float32
      bid_v: (Nb, K) float32
    """
    ts_list: list[int] = []
    ap_list: list[list[float]] = []
    av_list: list[list[float]] = []
    bp_list: list[list[float]] = []
    bv_list: list[list[float]] = []

    with gzip.open(path, "rt", encoding="utf-8") as f:
        header = f.readline().strip().split(",")
        col_idx = {name: i for i, name in enumerate(header)}
        ts_i = col_idx["timestamp"]
        ap_i = [col_idx[f"asks[{k}].price"] for k in range(N_LOB_LEVELS)]
        av_i = [col_idx[f"asks[{k}].amount"] for k in range(N_LOB_LEVELS)]
        bp_i = [col_idx[f"bids[{k}].price"] for k in range(N_LOB_LEVELS)]
        bv_i = [col_idx[f"bids[{k}].amount"] for k in range(N_LOB_LEVELS)]

        for line in f:
            parts = line.rstrip("\n").split(",")
            if len(parts) <= bv_i[-1]:
                continue
            try:
                ts = int(parts[ts_i])
                ap = [float(parts[i]) if parts[i] else 0.0 for i in ap_i]
                av = [float(parts[i]) if parts[i] else 0.0 for i in av_i]
                bp = [float(parts[i]) if parts[i] else 0.0 for i in bp_i]
                bv = [float(parts[i]) if parts[i] else 0.0 for i in bv_i]
            except ValueError:
                continue
            if ap[0] <= 0.0 or bp[0] <= 0.0 or ap[0] < bp[0]:
                continue
            ts_list.append(ts)
            ap_list.append(ap)
            av_list.append(av)
            bp_list.append(bp)
            bv_list.append(bv)
            if max_rows > 0 and len(ts_list) >= max_rows:
                break

    return (
        np.asarray(ts_list, dtype=np.int64),
        np.asarray(ap_list, dtype=np.float32),
        np.asarray(av_list, dtype=np.float32),
        np.asarray(bp_list, dtype=np.float32),
        np.asarray(bv_list, dtype=np.float32),
    )


def _parse_trades_gz(path: Path, max_ts_us: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Parse Tardis trades CSV.gz -> (ts_us, side, price, amount)."""
    ts_list: list[int] = []
    side_list: list[float] = []
    price_list: list[float] = []
    amt_list: list[float] = []

    with gzip.open(path, "rt", encoding="utf-8") as f:
        header = f.readline().strip().split(",")
        col_idx = {name: i for i, name in enumerate(header)}
        ts_i = col_idx["timestamp"]
        side_i = col_idx["side"]
        price_i = col_idx["price"]
        amt_i = col_idx["amount"]

        for line in f:
            parts = line.rstrip("\n").split(",")
            if len(parts) <= amt_i:
                continue
            try:
                ts = int(parts[ts_i])
                if max_ts_us > 0 and ts > max_ts_us:
                    break
                p = float(parts[price_i])
                a = float(parts[amt_i])
            except ValueError:
                continue
            s = 1.0 if parts[side_i] == "buy" else -1.0
            ts_list.append(ts)
            side_list.append(s)
            price_list.append(p)
            amt_list.append(a)

    return (
        np.asarray(ts_list, dtype=np.int64),
        np.asarray(side_list, dtype=np.float32),
        np.asarray(price_list, dtype=np.float32),
        np.asarray(amt_list, dtype=np.float32),
    )


def _causal_ewma_vec(x: np.ndarray, dt_sec: np.ndarray, tau_sec: float) -> np.ndarray:
    """Strictly causal physical-time EWMA: y[t] = a*y[t-1] + (1-a)*x[t], a = exp(-dt/tau)."""
    n = len(x)
    out = np.empty(n, dtype=np.float32)
    if n == 0:
        return out
    decay = np.exp(-np.minimum(dt_sec / tau_sec, 50.0)).astype(np.float64)
    y = float(x[0])
    out[0] = y
    for i in range(1, n):
        a = decay[i]
        y = a * y + (1.0 - a) * float(x[i])
        out[i] = y
    return out


def _causal_window_sums(ts_us: np.ndarray, vals: np.ndarray, window_sec: float) -> np.ndarray:
    """Exact causal rolling sum over (t - window_sec, t] using searchsorted + prefix sums."""
    n = len(ts_us)
    if n == 0:
        return np.empty(0, dtype=np.float32)
    win_us = int(round(window_sec * 1e6))
    left = np.searchsorted(ts_us, ts_us - win_us, side="right")
    csum = np.empty(n + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(vals.astype(np.float64), out=csum[1:])
    return (csum[1:] - csum[left]).astype(np.float32)


def _compute_ml_ofi(
    ask_p: np.ndarray,
    ask_v: np.ndarray,
    bid_p: np.ndarray,
    bid_v: np.ndarray,
) -> np.ndarray:
    """Multi-level Cont-Kukanov-Stoikov Order Flow Imbalance per event for K levels.

    Returns (N, K) float32 array of instantaneous level-k OFI normalized by median depth.
    """
    n, k = ask_p.shape
    ofi = np.zeros((n, k), dtype=np.float32)
    if n <= 1:
        return ofi
    # Bid side contribution
    bp_curr, bp_prev = bid_p[1:], bid_p[:-1]
    bv_curr, bv_prev = bid_v[1:], bid_v[:-1]
    e_bid = np.where(
        bp_curr > bp_prev,
        bv_curr,
        np.where(bp_curr < bp_prev, -bv_prev, bv_curr - bv_prev),
    )
    # Ask side contribution
    ap_curr, ap_prev = ask_p[1:], ask_p[:-1]
    av_curr, av_prev = ask_v[1:], ask_v[:-1]
    e_ask = np.where(
        ap_curr < ap_prev,
        av_curr,
        np.where(ap_curr > ap_prev, -av_prev, av_curr - av_prev),
    )
    raw = e_bid - e_ask
    scale = np.maximum(np.median(bid_v + ask_v, axis=0, keepdims=True), 1e-6)
    ofi[1:] = np.clip(raw / scale, -50.0, 50.0)
    return ofi


def build_l2_shard_from_arrays(
    ts_us: np.ndarray,
    is_trade: np.ndarray,
    side: np.ndarray,
    trade_price: np.ndarray,
    trade_size: np.ndarray,
    ask_p: np.ndarray,
    ask_v: np.ndarray,
    bid_p: np.ndarray,
    bid_v: np.ndarray,
    out_dir: Path,
    meta_extra: dict,
) -> dict:
    """Build a complete TickSSM 4 L2BinaryShard on disk from synchronized L2+Trade arrays."""
    n = len(ts_us)
    assert n > 1000, f"Shard too short: {n} events"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Core event & L1 metrics
    dt_us = np.empty(n, dtype=np.int64)
    dt_us[0] = 100_000
    dt_us[1:] = np.maximum(ts_us[1:] - ts_us[:-1], 1)
    dt_sec = np.maximum(dt_us.astype(np.float64) * 1e-6, 1e-6).astype(np.float32)
    log_dt = np.log(dt_sec + 1e-6).astype(np.float32)

    best_ask = ask_p[:, 0].astype(np.float64)
    best_bid = bid_p[:, 0].astype(np.float64)
    mid = 0.5 * (best_ask + best_bid)
    spread_bps = np.maximum((best_ask - best_bid) / np.maximum(mid, 1e-9) * 1e4, 0.0).astype(np.float32)

    dmid_bps = np.zeros(n, dtype=np.float32)
    dmid_bps[1:] = np.clip(
        (mid[1:] - mid[:-1]) / np.maximum(mid[:-1], 1e-9) * 1e4, -500.0, 500.0
    ).astype(np.float32)

    # Microprice offset in bps
    q_bid0 = np.maximum(bid_v[:, 0].astype(np.float64), 1e-9)
    q_ask0 = np.maximum(ask_v[:, 0].astype(np.float64), 1e-9)
    micro = (best_bid * q_ask0 + best_ask * q_bid0) / (q_bid0 + q_ask0)
    micro_off_bps = np.clip((micro - mid) / np.maximum(mid, 1e-9) * 1e4, -100.0, 100.0).astype(np.float32)

    trade_vs_mid_bps = np.where(
        is_trade > 0.5,
        np.clip((trade_price.astype(np.float64) - mid) / np.maximum(mid, 1e-9) * 1e4, -200.0, 200.0),
        0.0,
    ).astype(np.float32)

    log_size = np.where(is_trade > 0.5, np.log1p(np.maximum(trade_size, 0.0)), 0.0).astype(np.float32)
    # Causal z-score of log_size (EWMA mean & var over 300s)
    sz_mean = _causal_ewma_vec(log_size, dt_sec, 300.0)
    sz_sq = _causal_ewma_vec(log_size * log_size, dt_sec, 300.0)
    sz_std = np.sqrt(np.maximum(sz_sq - sz_mean * sz_mean, 1e-4))
    z_log_size = np.where(is_trade > 0.5, np.clip((log_size - sz_mean) / sz_std, -8.0, 8.0), 0.0).astype(np.float32)

    # 2. Scale-invariant (N, K=10, 4) L2 book tensor
    mid_col = mid[:, None]
    ask_off = np.arcsinh(np.clip((ask_p.astype(np.float64) - mid_col) / np.maximum(mid_col, 1e-9) * 1e4, 0.0, 5000.0))
    bid_off = np.arcsinh(np.clip((mid_col - bid_p.astype(np.float64)) / np.maximum(mid_col, 1e-9) * 1e4, 0.0, 5000.0))
    log_av = np.log1p(np.maximum(ask_v, 0.0))
    log_bv = np.log1p(np.maximum(bid_v, 0.0))
    mean_lv = 0.5 * (log_av.mean(axis=1, keepdims=True) + log_bv.mean(axis=1, keepdims=True))
    rel_av = (log_av - mean_lv).astype(np.float32)
    rel_bv = (log_bv - mean_lv).astype(np.float32)
    book_levels = np.stack([ask_off.astype(np.float32), bid_off.astype(np.float32), rel_av, rel_bv], axis=-1)

    # 3. 24 Strictly causal O(1) microstructure + multi-level L2 features
    dmid_sq = (dmid_bps.astype(np.float64) ** 2).astype(np.float32)
    ones = np.ones(n, dtype=np.float32)
    signed_sz = (side * trade_size * is_trade).astype(np.float32)
    abs_sz = (np.abs(trade_size) * is_trade).astype(np.float32)

    rv_1s = np.sqrt(np.maximum(_causal_window_sums(ts_us, dmid_sq, 1.0), 0.0))
    rv_5s = np.sqrt(np.maximum(_causal_window_sums(ts_us, dmid_sq, 5.0), 0.0))
    rv_30s = np.sqrt(np.maximum(_causal_window_sums(ts_us, dmid_sq, 30.0), 0.0))
    rv_300s = np.sqrt(np.maximum(_causal_window_sums(ts_us, dmid_sq, 300.0), 0.0))

    rate_1s = _causal_window_sums(ts_us, ones, 1.0) / 1.0
    rate_5s = _causal_window_sums(ts_us, ones, 5.0) / 5.0
    rate_30s = _causal_window_sums(ts_us, ones, 30.0) / 30.0
    rate_300s = _causal_window_sums(ts_us, ones, 300.0) / 300.0

    tofi_1s = _causal_window_sums(ts_us, signed_sz, 1.0) / np.maximum(_causal_window_sums(ts_us, abs_sz, 1.0), 1e-6)
    tofi_5s = _causal_window_sums(ts_us, signed_sz, 5.0) / np.maximum(_causal_window_sums(ts_us, abs_sz, 5.0), 1e-6)
    tofi_30s = _causal_window_sums(ts_us, signed_sz, 30.0) / np.maximum(_causal_window_sums(ts_us, abs_sz, 30.0), 1e-6)
    tofi_300s = _causal_window_sums(ts_us, signed_sz, 300.0) / np.maximum(_causal_window_sums(ts_us, abs_sz, 300.0), 1e-6)

    # Multi-level Cont-Kukanov-Stoikov OFI (5s causal window sum)
    mlofi_raw = _compute_ml_ofi(ask_p, ask_v, bid_p, bid_v)
    mlofi_l1 = _causal_window_sums(ts_us, mlofi_raw[:, 0], 5.0)
    mlofi_l3 = _causal_window_sums(ts_us, mlofi_raw[:, :3].mean(axis=1), 5.0)
    mlofi_l5 = _causal_window_sums(ts_us, mlofi_raw[:, :5].mean(axis=1), 5.0)
    mlofi_l10 = _causal_window_sums(ts_us, mlofi_raw.mean(axis=1), 5.0)

    # Instantaneous L2 imbalances
    def _imb(k: int) -> np.ndarray:
        bs = bid_v[:, :k].sum(axis=1)
        as_ = ask_v[:, :k].sum(axis=1)
        return ((bs - as_) / np.maximum(bs + as_, 1e-6)).astype(np.float32)

    imb_l1, imb_l3, imb_l5, imb_l10 = _imb(1), _imb(3), _imb(5), _imb(10)
    l1_tot = bid_v[:, 0] + ask_v[:, 0]
    l5_tot = bid_v[:, :5].sum(axis=1) + ask_v[:, :5].sum(axis=1)
    depth_ratio_l1_l5 = (l1_tot / np.maximum(l5_tot, 1e-6)).astype(np.float32)

    # Book slope difference (log depth growth from L1 to L10 divided by price distance)
    bid_dist = np.maximum((mid - bid_p[:, -1].astype(np.float64)) / np.maximum(mid, 1e-9) * 1e4, 0.1)
    ask_dist = np.maximum((ask_p[:, -1].astype(np.float64) - mid) / np.maximum(mid, 1e-9) * 1e4, 0.1)
    bid_slope = np.log1p(bid_v.sum(axis=1)) / bid_dist
    ask_slope = np.log1p(ask_v.sum(axis=1)) / ask_dist
    book_slope_diff = np.clip((bid_slope - ask_slope) / np.maximum(bid_slope + ask_slope, 1e-6), -5.0, 5.0).astype(np.float32)

    spread_ewma_30s = _causal_ewma_vec(spread_bps, dt_sec, 30.0)
    elapsed_sec = (ts_us - ts_us[0]).astype(np.float64) * 1e-6
    warmup_frac = np.clip(elapsed_sec / 300.0, 0.0, 1.0).astype(np.float32)

    # 4. Execution-aware multi-horizon future targets (strictly future: (t, t+H])
    csum_dmid_sq = np.empty(n + 1, dtype=np.float64)
    csum_dmid_sq[0] = 0.0
    np.cumsum(dmid_sq.astype(np.float64), out=csum_dmid_sq[1:])

    csum_ssz = np.empty(n + 1, dtype=np.float64)
    csum_ssz[0] = 0.0
    np.cumsum(signed_sz.astype(np.float64), out=csum_ssz[1:])

    csum_asz = np.empty(n + 1, dtype=np.float64)
    csum_asz[0] = 0.0
    np.cumsum(abs_sz.astype(np.float64), out=csum_asz[1:])

    tgt_rv = np.zeros((n, N_HORIZONS), dtype=np.float32)
    tgt_ret = np.zeros((n, N_HORIZONS), dtype=np.float32)
    tgt_net_long = np.zeros((n, N_HORIZONS), dtype=np.float32)
    tgt_net_short = np.zeros((n, N_HORIZONS), dtype=np.float32)
    tgt_ofi = np.zeros((n, N_HORIZONS), dtype=np.float32)
    tgt_jump = np.zeros((n, N_HORIZONS), dtype=np.float32)
    valid_mask = np.zeros(n, dtype=np.uint32)

    ts_end = ts_us[-1]
    for h_idx, h_sec in enumerate(V4_HORIZONS_SEC):
        h_us = int(round(h_sec * 1e6))
        right = np.searchsorted(ts_us, ts_us + h_us, side="right") - 1
        right = np.clip(right, 0, n - 1)
        valid = (ts_us + h_us) <= ts_end
        valid_mask |= np.where(valid, np.uint32(1 << h_idx), np.uint32(0))

        # Future RV over (i, right[i]]
        rv_sq = np.maximum(csum_dmid_sq[right + 1] - csum_dmid_sq[np.arange(n) + 1], 0.0)
        tgt_rv[:, h_idx] = np.sqrt(rv_sq).astype(np.float32)

        # Mid-to-mid return & executable spread-crossing returns
        tgt_ret[:, h_idx] = np.clip((mid[right] - mid) / np.maximum(mid, 1e-9) * 1e4, -1000.0, 1000.0).astype(np.float32)
        tgt_net_long[:, h_idx] = np.clip((best_bid[right] - best_ask) / np.maximum(mid, 1e-9) * 1e4, -1000.0, 1000.0).astype(np.float32)
        tgt_net_short[:, h_idx] = np.clip((best_bid - best_ask[right]) / np.maximum(mid, 1e-9) * 1e4, -1000.0, 1000.0).astype(np.float32)

        # Future trade OFI over (i, right[i]]
        f_ssz = csum_ssz[right + 1] - csum_ssz[np.arange(n) + 1]
        f_asz = csum_asz[right + 1] - csum_asz[np.arange(n) + 1]
        tgt_ofi[:, h_idx] = np.where(f_asz > 1e-9, f_ssz / np.maximum(f_asz, 1e-9), 0.0).astype(np.float32)

        # Jump: |ret| > max(3 * scaled_rv_300s, 2 * spread_bps, 2.0 bps)
        scale_h = math.sqrt(h_sec / 300.0)
        thresh = np.maximum(np.maximum(3.0 * rv_300s * scale_h, 2.0 * spread_bps), 2.0)
        tgt_jump[:, h_idx] = (np.abs(tgt_ret[:, h_idx]) > thresh).astype(np.float32)

    # 5. Write zero-copy binary files
    ev_arr = np.zeros(n, dtype=LOB_EVENT_DTYPE)
    ev_arr["timestamp_us"] = ts_us
    ev_arr["dt_sec"] = dt_sec
    ev_arr["log_dt"] = log_dt
    ev_arr["event_type"] = is_trade
    ev_arr["side"] = side
    ev_arr["log_size"] = log_size
    ev_arr["z_log_size"] = z_log_size
    ev_arr["mid_price"] = mid.astype(np.float32)
    ev_arr["best_bid"] = best_bid.astype(np.float32)
    ev_arr["best_ask"] = best_ask.astype(np.float32)
    ev_arr["spread_bps"] = spread_bps
    ev_arr["dmid_bps"] = dmid_bps
    ev_arr["trade_vs_mid_bps"] = trade_vs_mid_bps
    ev_arr["micro_off_bps"] = micro_off_bps
    ev_arr.tofile(out_dir / "events.bin")

    bk_arr = np.zeros(n, dtype=LOB_BOOK_DTYPE)
    bk_arr["levels"] = book_levels
    bk_arr.tofile(out_dir / "books.bin")

    cf_arr = np.zeros(n, dtype=CAUSAL_L2_FEATURE_DTYPE)
    for name, vec in [
        ("rv_1s", rv_1s), ("rv_5s", rv_5s), ("rv_30s", rv_30s), ("rv_300s", rv_300s),
        ("rate_1s", rate_1s), ("rate_5s", rate_5s), ("rate_30s", rate_30s), ("rate_300s", rate_300s),
        ("tofi_1s", tofi_1s), ("tofi_5s", tofi_5s), ("tofi_30s", tofi_30s), ("tofi_300s", tofi_300s),
        ("mlofi_l1", mlofi_l1), ("mlofi_l3", mlofi_l3), ("mlofi_l5", mlofi_l5), ("mlofi_l10", mlofi_l10),
        ("imb_l1", imb_l1), ("imb_l3", imb_l3), ("imb_l5", imb_l5), ("imb_l10", imb_l10),
        ("depth_ratio_l1_l5", depth_ratio_l1_l5), ("book_slope_diff", book_slope_diff),
        ("spread_ewma_30s", spread_ewma_30s), ("warmup_frac", warmup_frac),
    ]:
        cf_arr[name] = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    cf_arr.tofile(out_dir / "features.bin")

    tg_arr = np.zeros(n, dtype=TARGET_V4_DTYPE)
    tg_arr["rv_bps"] = tgt_rv
    tg_arr["ret_bps"] = tgt_ret
    tg_arr["net_long_bps"] = tgt_net_long
    tg_arr["net_short_bps"] = tgt_net_short
    tg_arr["ofi"] = tgt_ofi
    tg_arr["jump"] = tgt_jump
    tg_arr["valid_mask"] = valid_mask
    tg_arr.tofile(out_dir / "targets.bin")

    meta = {
        "schema": "tickssm4_l2_v1",
        "num_events": int(n),
        "num_trades": int((is_trade > 0.5).sum()),
        "num_book_updates": int((is_trade <= 0.5).sum()),
        "n_lob_levels": N_LOB_LEVELS,
        "horizons_sec": list(V4_HORIZONS_SEC),
        "duration_sec": float((ts_us[-1] - ts_us[0]) * 1e-6),
        "mean_spread_bps": float(np.mean(spread_bps)),
        "median_dt_ms": float(np.median(dt_sec) * 1e3),
        **meta_extra,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def ingest_tardis_day(
    exchange: str,
    symbol: str,
    date_str: str,
    raw_dir: Path,
    out_root: Path,
    max_book_rows: int = 0,
    include_trades: bool = True,
) -> dict:
    """Download and build a merged L2+Trade shard for one (exchange, symbol, date)."""
    shard_dir = out_root / f"{exchange}_{symbol}_{date_str}"
    if (shard_dir / "meta.json").exists():
        return json.loads((shard_dir / "meta.json").read_text())

    book_gz = download_tardis_file(exchange, "book_snapshot_25", date_str, symbol, raw_dir)
    b_ts, b_ap, b_av, b_bp, b_bv = _parse_book_snapshot_gz(book_gz, max_rows=max_book_rows)
    if len(b_ts) < 1000:
        raise RuntimeError(f"Too few book snapshots in {book_gz}: {len(b_ts)}")

    if include_trades:
        tr_gz = download_tardis_file(exchange, "trades", date_str, symbol, raw_dir)
        t_ts, t_side, t_price, t_amt = _parse_trades_gz(tr_gz, max_ts_us=int(b_ts[-1]))
        # Keep only trades at or after the first book snapshot so L2 state is always valid
        keep = t_ts >= b_ts[0]
        t_ts, t_side, t_price, t_amt = t_ts[keep], t_side[keep], t_price[keep], t_amt[keep]

        # Merge book updates and trades in chronological order
        nb, nt = len(b_ts), len(t_ts)
        all_ts = np.concatenate([b_ts, t_ts])
        all_kind = np.concatenate([np.zeros(nb, dtype=np.uint8), np.ones(nt, dtype=np.uint8)])
        # Stable sort: book updates before trades at identical timestamps
        order = np.argsort(all_ts, kind="mergesort")
        ts_us = all_ts[order]
        kind = all_kind[order]

        # Map each merged event to the latest book snapshot index <= event
        b_idx = np.searchsorted(b_ts, ts_us, side="right") - 1
        b_idx = np.clip(b_idx, 0, nb - 1)

        ask_p = b_ap[b_idx]
        ask_v = b_av[b_idx]
        bid_p = b_bp[b_idx]
        bid_v = b_bv[b_idx]

        n_tot = len(ts_us)
        is_trade = (kind == 1).astype(np.float32)
        side = np.zeros(n_tot, dtype=np.float32)
        trade_price = np.zeros(n_tot, dtype=np.float32)
        trade_size = np.zeros(n_tot, dtype=np.float32)

        t_pos = np.nonzero(kind == 1)[0]
        t_src = order[t_pos] - nb
        side[t_pos] = t_side[t_src]
        trade_price[t_pos] = t_price[t_src]
        trade_size[t_pos] = t_amt[t_src]
    else:
        ts_us = b_ts
        ask_p, ask_v, bid_p, bid_v = b_ap, b_av, b_bp, b_bv
        nb = len(b_ts)
        is_trade = np.zeros(nb, dtype=np.float32)
        side = np.zeros(nb, dtype=np.float32)
        trade_price = np.zeros(nb, dtype=np.float32)
        trade_size = np.zeros(nb, dtype=np.float32)

    return build_l2_shard_from_arrays(
        ts_us=ts_us,
        is_trade=is_trade,
        side=side,
        trade_price=trade_price,
        trade_size=trade_size,
        ask_p=ask_p,
        ask_v=ask_v,
        bid_p=bid_p,
        bid_v=bid_v,
        out_dir=shard_dir,
        meta_extra={"exchange": exchange, "symbol": symbol, "date": date_str, "source": "tardis_l2_trades"},
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Ingest Tardis L2 + Trades into TickSSM 4 binary shards.")
    ap.add_argument("--exchange", default="binance-futures")
    ap.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT", "SOLUSDT"])
    ap.add_argument("--dates", nargs="+", default=["2025-01-01"])
    ap.add_argument("--raw-dir", type=Path, default=Path("data/raw_tardis"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/shards_l2"))
    ap.add_argument("--max-book-rows", type=int, default=0, help="0 = full day")
    args = ap.parse_args()

    for sym in args.symbols:
        for dt in args.dates:
            print(f"[ingest] {args.exchange} {sym} {dt} ...", flush=True)
            try:
                meta = ingest_tardis_day(
                    exchange=args.exchange,
                    symbol=sym,
                    date_str=dt,
                    raw_dir=args.raw_dir,
                    out_root=args.out_dir,
                    max_book_rows=args.max_book_rows,
                )
                print(
                    f"  OK: {meta['num_events']:,} events ({meta['num_trades']:,} trades, "
                    f"{meta['num_book_updates']:,} book), spread={meta['mean_spread_bps']:.2f} bps",
                    flush=True,
                )
            except Exception as e:
                print(f"  WARN: skipped {sym} {dt}: {e}", flush=True)


if __name__ == "__main__":
    main()
