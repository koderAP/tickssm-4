"""Zero-copy memory-mapped L2+Trade dataset and PyTorch Dataset for TickSSM 4."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from tickssm4.schema import (
    CAUSAL_L2_FEATURE_DTYPE,
    CAUSAL_L2_FEATURE_NAMES,
    LOB_BOOK_DTYPE,
    LOB_EVENT_DTYPE,
    N_HORIZONS,
    TARGET_V4_DTYPE,
)


class L2BinaryShard:
    """Memory-mapped view of a single TickSSM 4 L2+Trade shard directory."""

    def __init__(self, shard_dir: Path | str) -> None:
        self.shard_dir = Path(shard_dir)
        self.meta = json.loads((self.shard_dir / "meta.json").read_text())
        self.events = np.memmap(self.shard_dir / "events.bin", dtype=LOB_EVENT_DTYPE, mode="r")
        self.books = np.memmap(self.shard_dir / "books.bin", dtype=LOB_BOOK_DTYPE, mode="r")
        self.features = np.memmap(self.shard_dir / "features.bin", dtype=CAUSAL_L2_FEATURE_DTYPE, mode="r")
        self.targets = np.memmap(self.shard_dir / "targets.bin", dtype=TARGET_V4_DTYPE, mode="r")
        n = int(self.meta["num_events"])
        assert len(self.events) == len(self.books) == len(self.features) == len(self.targets) == n

    def __len__(self) -> int:
        return int(self.meta["num_events"])

    def causal_matrix(self, start: int = 0, end: int | None = None) -> np.ndarray:
        """Return (T, 24) float32 causal microstructure feature matrix."""
        sl = self.features[start:end]
        return np.column_stack([sl[name] for name in CAUSAL_L2_FEATURE_NAMES]).astype(np.float32, copy=False)

    def tabular_matrix(self, start: int = 0, end: int | None = None) -> np.ndarray:
        """Return (T, 74) flat tabular matrix for LightGBM/HAR baselines:
        10 event scalars + 24 causal L2 features + 40 flattened L2 book levels."""
        ev = self.events[start:end]
        bk = self.books[start:end]["levels"]
        cf = self.causal_matrix(start, end)
        ev_mat = build_event_scalar_array(ev)
        return np.concatenate([ev_mat, cf, bk.reshape(len(ev), -1)], axis=-1).astype(np.float32, copy=False)


def build_event_scalar_array(ev: np.ndarray) -> np.ndarray:
    """Extract (T, 10) normalized event+L1 scalar features from LOB_EVENT_DTYPE slice."""
    return np.column_stack(
        [
            np.asarray(ev["log_dt"], dtype=np.float32),
            np.asarray(ev["event_type"], dtype=np.float32),
            np.asarray(ev["side"], dtype=np.float32),
            np.asarray(ev["log_size"], dtype=np.float32),
            np.clip(np.asarray(ev["z_log_size"], dtype=np.float32), -8.0, 8.0),
            np.arcsinh(np.asarray(ev["dmid_bps"], dtype=np.float32)),
            np.arcsinh(np.asarray(ev["trade_vs_mid_bps"], dtype=np.float32)),
            np.clip(np.asarray(ev["spread_bps"], dtype=np.float32), 0.0, 200.0) / 10.0,
            np.log1p(np.maximum(np.asarray(ev["spread_bps"], dtype=np.float32), 0.0)),
            np.arcsinh(np.asarray(ev["micro_off_bps"], dtype=np.float32)),
        ]
    ).astype(np.float32, copy=False)


def normalize_causal_features(cf: np.ndarray) -> np.ndarray:
    """Scale causal L2 features into a well-conditioned range while preserving exact monotonicity."""
    out = np.empty_like(cf, dtype=np.float32)
    # 0..3: rv_1s..300s (bps) -> log1p
    out[:, 0:4] = np.log1p(np.maximum(cf[:, 0:4], 0.0))
    # 4..7: rate_1s..300s (events/s) -> log1p
    out[:, 4:8] = np.log1p(np.maximum(cf[:, 4:8], 0.0))
    # 8..11: tofi_1s..300s -> already in [-1, 1]
    out[:, 8:12] = np.clip(cf[:, 8:12], -1.0, 1.0)
    # 12..15: mlofi_l1..l10 -> arcsinh
    out[:, 12:16] = np.arcsinh(cf[:, 12:16])
    # 16..19: imb_l1..l10 -> already in [-1, 1]
    out[:, 16:20] = np.clip(cf[:, 16:20], -1.0, 1.0)
    # 20: depth_ratio_l1_l5 in [0, 1]
    out[:, 20] = np.clip(cf[:, 20], 0.0, 1.0)
    # 21: book_slope_diff
    out[:, 21] = np.clip(cf[:, 21], -5.0, 5.0)
    # 22: spread_ewma_30s -> log1p
    out[:, 22] = np.log1p(np.maximum(cf[:, 22], 0.0))
    # 23: warmup_frac in [0, 1]
    out[:, 23] = np.clip(cf[:, 23], 0.0, 1.0)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def slice_to_tensors(shard: L2BinaryShard, start: int, end: int) -> dict[str, torch.Tensor]:
    """Convert a contiguous slice [start:end] of an L2BinaryShard into model input & target tensors."""
    ev = shard.events[start:end]
    bk = np.asarray(shard.books[start:end]["levels"], dtype=np.float32)
    cf_raw = shard.causal_matrix(start, end)
    cf_norm = normalize_causal_features(cf_raw)
    ev_scal = build_event_scalar_array(ev)
    tgt = shard.targets[start:end]

    # Raw HAR volatility anchor inputs: [rv_1s, rv_5s, rv_30s, rv_300s, spread_ewma_30s] + warmup_frac
    har_raw = np.column_stack(
        [
            np.maximum(cf_raw[:, 0:4], 1e-3),
            np.maximum(cf_raw[:, 22:23], 1e-3),
            np.clip(cf_raw[:, 23:24], 0.0, 1.0),
        ]
    ).astype(np.float32, copy=False)

    valid_bits = np.asarray(tgt["valid_mask"], dtype=np.uint32)
    valid_h = np.stack([(valid_bits >> h) & 1 for h in range(N_HORIZONS)], axis=-1).astype(np.float32)

    return {
        "x_scalar": torch.from_numpy(np.concatenate([ev_scal, cf_norm], axis=-1)),  # (T, 34)
        "x_book": torch.from_numpy(np.nan_to_num(bk, nan=0.0, posinf=0.0, neginf=0.0).copy()),  # (T, 10, 4)
        "x_causal": torch.from_numpy(cf_norm),                                       # (T, 24)
        "har_raw": torch.from_numpy(har_raw),                                        # (T, 6)
        "dt_sec": torch.from_numpy(np.maximum(np.asarray(ev["dt_sec"], dtype=np.float32), 1e-6)),  # (T,)
        "spread_bps": torch.from_numpy(np.maximum(np.asarray(ev["spread_bps"], dtype=np.float32), 0.0)),  # (T,)
        "tgt_rv": torch.from_numpy(np.maximum(np.asarray(tgt["rv_bps"], dtype=np.float32), 0.0).copy()),
        "tgt_ret": torch.from_numpy(np.asarray(tgt["ret_bps"], dtype=np.float32).copy()),
        "tgt_net_long": torch.from_numpy(np.asarray(tgt["net_long_bps"], dtype=np.float32).copy()),
        "tgt_net_short": torch.from_numpy(np.asarray(tgt["net_short_bps"], dtype=np.float32).copy()),
        "tgt_ofi": torch.from_numpy(np.asarray(tgt["ofi"], dtype=np.float32).copy()),
        "tgt_jump": torch.from_numpy(np.asarray(tgt["jump"], dtype=np.float32).copy()),
        "valid_mask": torch.from_numpy(valid_h),                                     # (T, 6)
    }


class L2WindowDataset(Dataset):
    """Strided contiguous sequence window dataset over multiple L2BinaryShards."""

    def __init__(
        self,
        shard_dirs: list[Path | str],
        seq_len: int = 512,
        stride: int = 256,
        min_valid_horizon: int = 4,  # require at least 60s horizon valid at window end
    ) -> None:
        self.seq_len = int(seq_len)
        self.shards = [L2BinaryShard(d) for d in sorted(shard_dirs)]
        self.index: list[tuple[int, int]] = []
        for s_idx, sh in enumerate(self.shards):
            n = len(sh)
            if n < self.seq_len + 1:
                continue
            vm = np.asarray(sh.targets["valid_mask"], dtype=np.uint32)
            req_bit = np.uint32(1 << min_valid_horizon)
            for start in range(0, n - self.seq_len, stride):
                if (vm[start + self.seq_len - 1] & req_bit) != 0:
                    self.index.append((s_idx, start))

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        s_idx, start = self.index[idx]
        return slice_to_tensors(self.shards[s_idx], start, start + self.seq_len)
