"""Zero-shot Cross-Market Evaluation of L1 TickSSM 4 (Nano 173K & Base 1.41M)
across 5 non-crypto / cross-market venues (strictly read-only over flowssm cross-market shards):
  1. US Equities (NASDAQ ITCH: AAPL, AMZN, GOOG, INTC, MSFT, SPY)
  2. FX (EURUSDT)
  3. Gold (PAXGUSDT)
  4. Spot Crypto (BTCUSDT, ETHUSDT)
  5. Live Polymarket CLOBs (4 contracts)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_classic_60day_sui import ReadOnlyV3Shard, _compute_v3_60s_targets, slice_v3_to_v4_tensors

from tickssm4.eval import compute_qlike, non_overlapping_bucket_indices
from tickssm4.model import TickSSM4, TickSSM4Config

FLOW_DATA = Path("/mnt/bigdisk/netgen/flowssm/data")

VENUES = {
    "US_Equities": [
        FLOW_DATA / "shards_cross_market" / f"NASDAQ_{s}_2012-06-21"
        for s in ("AAPL", "AMZN", "GOOG", "INTC", "MSFT", "SPY")
    ],
    "FX_EUR": [FLOW_DATA / "shards_cross_market" / "FX_EURUSDT_5d"],
    "Gold_XAU": [FLOW_DATA / "shards_cross_market" / "GOLD_PAXGUSDT_5d"],
    "Spot_Crypto": [
        FLOW_DATA / "shards_cross_market" / "SPOT_BTCUSDT_2025-01-16",
        FLOW_DATA / "shards_cross_market" / "SPOT_ETHUSDT_2025-01-16",
    ],
    "Polymarket": sorted(
        [p for p in (FLOW_DATA / "shards_polymarket").iterdir() if p.is_dir() and (p / "meta.json").exists()]
    ),
}


@torch.no_grad()
def eval_model_on_venue(model: TickSSM4, shard_dirs: list[Path], device: torch.device, chunk_len: int = 2048) -> dict:
    rv_ps, rv_ts, ret_ps, ret_ts = [], [], [], []
    per_shard = {}
    for p in shard_dirs:
        if not (p / "meta.json").exists():
            continue
        sh = ReadOnlyV3Shard(p)
        n = min(len(sh), 500_000)
        ts = np.asarray(sh.events["timestamp_us"][:n], dtype=np.int64)
        px = np.asarray(sh.events["price"][:n], dtype=np.float32)
        lr = np.asarray(sh.events["log_return_bps"][:n], dtype=np.float32)
        rv_t, ret_t, vm = _compute_v3_60s_targets(ts, px, lr)

        rv_p = np.zeros(n, dtype=np.float32)
        ret_p = np.zeros(n, dtype=np.float32)
        st = model.init_states(1, device)
        for s in range(0, n, chunk_len):
            e = min(s + chunk_len, n)
            d = slice_v3_to_v4_tensors(sh, s, e)
            out, st = model(
                d["x_scalar"].unsqueeze(0).to(device),
                d["x_book"].unsqueeze(0).to(device),
                d["x_causal"].unsqueeze(0).to(device),
                d["har_raw"].unsqueeze(0).to(device),
                d["dt_sec"].unsqueeze(0).to(device),
                states=st,
                return_states=True,
            )
            rv_p[s:e] = out["rv_bps"].squeeze(0)[:, 4].cpu().numpy()
            ret_p[s:e] = out["ret_bps"].squeeze(0)[:, 4].cpu().numpy()

        idx = non_overlapping_bucket_indices(ts, bucket_sec=60.0, warmup_sec=60.0)
        m = vm[idx, 4] > 0.5
        if m.sum() < 10:
            continue
        yp, yt = rv_p[idx][m], rv_t[idx, 4][m]
        rp, rt = ret_p[idx][m], ret_t[idx, 4][m]
        vic = float(spearmanr(yp, yt).statistic) if np.std(yp) > 1e-9 and np.std(yt) > 1e-9 else 0.0
        ql = compute_qlike(yp, yt)
        per_shard[p.name] = {"n_buckets": int(m.sum()), "vol_ic": vic, "qlike": ql}
        rv_ps.append(yp); rv_ts.append(yt)
        ret_ps.append(rp); ret_ts.append(rt)

    if not rv_ps:
        return {}
    yp_all = np.concatenate(rv_ps)
    yt_all = np.concatenate(rv_ts)
    mean_ic = float(np.mean([v["vol_ic"] for v in per_shard.values()]))
    pooled_ic = float(spearmanr(yp_all, yt_all).statistic)
    ql_all = compute_qlike(yp_all, yt_all)
    return {
        "n_shards": len(per_shard),
        "n_buckets": int(len(yp_all)),
        "mean_vol_ic": mean_ic,
        "pooled_vol_ic": pooled_ic,
        "qlike": ql_all,
        "per_shard": per_shard,
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = {}
    for tier, ckpt in [
        ("nano_l1", Path("results/classic_60day_sui/tickssm4_nano_l1_best.pt")),
        ("base_l1", Path("results/classic_60day_sui/tickssm4_base_l1_best.pt")),
    ]:
        ck = torch.load(ckpt, map_location=device, weights_only=False)
        m = TickSSM4(TickSSM4Config.from_dict(ck["config"])).to(device).eval()
        m.load_state_dict(ck["state_dict"])
        out[tier] = {}
        for vname, dirs in VENUES.items():
            res = eval_model_on_venue(m, dirs, device)
            out[tier][vname] = res
            if res:
                print(
                    f"[{tier:7s}] {vname:14s}: n={res['n_buckets']:5d} mean_IC={res['mean_vol_ic']:+.4f} "
                    f"pooled_IC={res['pooled_vol_ic']:+.4f} QLIKE={res['qlike']:.3f}",
                    flush=True,
                )

    out_p = Path("results/v42_upgrade/cross_market_zero_shot.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2))
    print(f"Saved {out_p}")


if __name__ == "__main__":
    main()
