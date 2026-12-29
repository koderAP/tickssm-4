"""FI-2010 (Nasdaq Nordic 10-Level L2 Equities) loader -> TickSSM 4 L2BinaryShard.

Converts standard FI-2010 raw/normalized 10-level LOB text files (40 LOB columns:
ask_p1, ask_v1, bid_p1, bid_v1, ..., ask_p10, ask_v10, bid_p10, bid_v10) into
TickSSM 4 shards so DeepLOB, LightGBM, GRU, and TickSSM 4 share one exact pipeline.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from tickssm4.ingest_tardis import build_l2_shard_from_arrays
from tickssm4.schema import N_LOB_LEVELS


def ingest_fi2010_txt(txt_path: Path, out_dir: Path, nominal_dt_ms: float = 100.0) -> dict:
    """Convert an FI-2010 .txt matrix (149 x N or N x 149) into an L2BinaryShard."""
    raw = np.loadtxt(txt_path, dtype=np.float32)
    if raw.shape[0] < raw.shape[1]:
        raw = raw.T  # (N, 149)
    n = raw.shape[0]
    lob = raw[:, : 4 * N_LOB_LEVELS].reshape(n, N_LOB_LEVELS, 4)
    # FI-2010 column order per level k: ask_p, ask_v, bid_p, bid_v
    ask_p = np.maximum(lob[:, :, 0], 1e-4)
    ask_v = np.maximum(lob[:, :, 1], 0.0)
    bid_p = np.maximum(lob[:, :, 2], 1e-4)
    bid_v = np.maximum(lob[:, :, 3], 0.0)

    # Synthetic uniform timestamp grid (FI-2010 omits raw timestamps)
    ts_us = (np.arange(n, dtype=np.int64) * int(nominal_dt_ms * 1000.0))
    zeros = np.zeros(n, dtype=np.float32)
    return build_l2_shard_from_arrays(
        ts_us=ts_us,
        is_trade=zeros,
        side=zeros,
        trade_price=zeros,
        trade_size=zeros,
        ask_p=ask_p,
        ask_v=ask_v,
        bid_p=bid_p,
        bid_v=bid_v,
        out_dir=out_dir,
        meta_extra={"exchange": "nasdaq-nordic", "symbol": txt_path.stem, "source": "fi2010"},
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert FI-2010 txt file into TickSSM 4 L2 shard.")
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    meta = ingest_fi2010_txt(args.input, args.out_dir)
    print(f"[fi2010] built {args.out_dir}: {meta['num_events']:,} events")


if __name__ == "__main__":
    main()
