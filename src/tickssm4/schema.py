"""Binary shard schema for TickSSM 4 unified L2 Order-Book + Trade event streams.

All records are packed little-endian C structs for zero-copy np.memmap streaming
across Python, Rust (zoh4-rs), and CUDA (zoh4-cuda).
"""

from __future__ import annotations

import numpy as np

# Number of L2 order-book depth levels stored per event (bid 0..K-1, ask 0..K-1)
N_LOB_LEVELS: int = 10

# Multi-horizon wall-clock targets in seconds (sub-second to 5-minute)
V4_HORIZONS_SEC: tuple[float, ...] = (1.0, 5.0, 15.0, 30.0, 60.0, 300.0)
N_HORIZONS: int = len(V4_HORIZONS_SEC)

# Event type flags
EVENT_BOOK_UPDATE: int = 0
EVENT_TRADE: int = 1

# Core L1 + Trade + Timing record (64 bytes, 8-byte aligned)
LOB_EVENT_DTYPE = np.dtype(
    [
        ("timestamp_us", "<i8"),       # Exchange timestamp in microseconds
        ("dt_sec", "<f4"),             # Physical inter-arrival time (seconds, clamped >= 1e-6)
        ("log_dt", "<f4"),             # log1p(dt_sec * 1e3) or log(dt_sec + 1e-6)
        ("event_type", "<f4"),         # 0.0 = book update, 1.0 = trade
        ("side", "<f4"),               # +1 buy, -1 sell, 0 book-only update
        ("log_size", "<f4"),           # log1p(trade_size) or 0
        ("z_log_size", "<f4"),         # causally z-scored log_size
        ("mid_price", "<f4"),          # (best_bid + best_ask) / 2
        ("best_bid", "<f4"),           # L1 bid price
        ("best_ask", "<f4"),           # L1 ask price
        ("spread_bps", "<f4"),         # (best_ask - best_bid) / mid * 1e4
        ("dmid_bps", "<f4"),           # (mid_t - mid_{t-1}) / mid_{t-1} * 1e4
        ("trade_vs_mid_bps", "<f4"),   # (trade_price - mid_t) / mid_t * 1e4 (0 for book updates)
        ("micro_off_bps", "<f4"),      # (microprice - mid) / mid * 1e4
        ("pad0", "<f4"),
    ],
    align=False,
)
assert LOB_EVENT_DTYPE.itemsize == 64

# 10-level L2 Order-Book Snapshot per event:
# Stored as scale-invariant (K=10, 4) float32 tensor:
#   [:, 0] = arcsinh(ask_offset_bps) = arcsinh((ask_p[k] - mid) / mid * 1e4)
#   [:, 1] = arcsinh(bid_offset_bps) = arcsinh((mid - bid_p[k]) / mid * 1e4)
#   [:, 2] = rel_log_ask_vol         = log1p(ask_v[k]) - mean(log1p(all_v))
#   [:, 3] = rel_log_bid_vol         = log1p(bid_v[k]) - mean(log1p(all_v))
LOB_BOOK_DTYPE = np.dtype([("levels", "<f4", (N_LOB_LEVELS, 4))], align=False)
assert LOB_BOOK_DTYPE.itemsize == 160

# 24 strictly causal O(1) streaming microstructure + multi-level L2 features (96 bytes)
CAUSAL_L2_FEATURE_NAMES: tuple[str, ...] = (
    # Multi-scale realized volatility (HAR backbone, 4)
    "rv_1s", "rv_5s", "rv_30s", "rv_300s",
    # Multi-scale event/trade arrival rates (4)
    "rate_1s", "rate_5s", "rate_30s", "rate_300s",
    # Multi-scale trade OFI (4)
    "tofi_1s", "tofi_5s", "tofi_30s", "tofi_300s",
    # Multi-level Cont-Kukanov-Stoikov book OFI (EWMA 5s) across depths (4)
    "mlofi_l1", "mlofi_l3", "mlofi_l5", "mlofi_l10",
    # Instantaneous L2 book imbalance across depths (4)
    "imb_l1", "imb_l3", "imb_l5", "imb_l10",
    # Book shape, liquidity concentration, and warmup indicator (4)
    "depth_ratio_l1_l5",   # L1 depth / (L1..L5 depth + eps)
    "book_slope_diff",     # (bid_slope - ask_slope) normalized
    "spread_ewma_30s",     # trailing 30s EWMA spread_bps
    "warmup_frac",         # min(1.0, elapsed_sec / 300.0)
)
assert len(CAUSAL_L2_FEATURE_NAMES) == 24
CAUSAL_L2_FEATURE_DTYPE = np.dtype([(n, "<f4") for n in CAUSAL_L2_FEATURE_NAMES], align=False)
assert CAUSAL_L2_FEATURE_DTYPE.itemsize == 96

# Multi-horizon + execution-aware targets (6 horizons x 6 quantities + mask = 152 bytes)
TARGET_V4_DTYPE = np.dtype(
    [
        ("rv_bps", "<f4", (N_HORIZONS,)),         # Future realized mid-price volatility (bps)
        ("ret_bps", "<f4", (N_HORIZONS,)),        # Future mid-to-mid return (bps)
        ("net_long_bps", "<f4", (N_HORIZONS,)),   # (bid_{t+h} - ask_t) / mid_t * 1e4
        ("net_short_bps", "<f4", (N_HORIZONS,)),  # (bid_t - ask_{t+h}) / mid_t * 1e4
        ("ofi", "<f4", (N_HORIZONS,)),            # Future signed flow imbalance in [-1, 1]
        ("jump", "<f4", (N_HORIZONS,)),           # 1.0 if |ret_bps| > threshold else 0.0
        ("valid_mask", "<u4"),                    # bit h set iff horizon h has full future window
        ("pad0", "<u4"),
    ],
    align=False,
)
assert TARGET_V4_DTYPE.itemsize == 152

# Scalar event vector dimension (excluding the (K, 4) spatial book tensor):
# 10 event dims + 24 causal L2 dims = 34 scalar dims
N_EVENT_SCALAR_DIMS: int = 10
N_CAUSAL_DIMS: int = len(CAUSAL_L2_FEATURE_NAMES)
N_TOTAL_SCALAR_DIMS: int = N_EVENT_SCALAR_DIMS + N_CAUSAL_DIMS  # 34
