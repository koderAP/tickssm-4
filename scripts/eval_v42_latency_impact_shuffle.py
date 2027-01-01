"""TickSSM 4 v2 Diagnostic Suite:
1. Execution Latency Delay Sweep (delta_lat in {0, 50, 100, 250, 500, 1000} ms) on Jun 2025 & Far-OOT.
2. 50-Shuffle Within-Day Permutation Sanity Test (proves zero AS-MM-style metric artifact).
3. Jump Probability Calibration (Brier Score & ECE) alongside AUROC at 5s, 15s, 60s.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import brier_score_loss

from tickssm4.baselines import DeepLOBGRU, LightGBML2Baseline
from tickssm4.data import L2BinaryShard
from tickssm4.eval import non_overlapping_bucket_indices, predict_neural_on_shard
from tickssm4.model import TickSSM4, TickSSM4Config
from tickssm4.quant import set_qat_mode
from tickssm4.schema import N_HORIZONS


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        m = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        if m.sum() > 0:
            ece += (m.sum() / n) * abs(float(y_true[m].mean()) - float(y_prob[m].mean()))
    return float(ece)


def eval_latency_and_shuffle(
    shards: list[L2BinaryShard],
    preds_list: list[dict[str, np.ndarray]],
    latencies_ms: tuple[int, ...] = (0, 50, 100, 250, 500, 1000),
    n_shuffles: int = 50,
) -> dict:
    """Evaluate 60s Net-of-Spread PnL under real entry latency delta_lat (entering at ask/bid at t + delta_lat),
    plus 50-shuffle within-day permutation sanity check and 5s/15s/60s Jump Brier/ECE.
    """
    h_us = 60_000_000
    lat_totals = {str(ms): 0.0 for ms in latencies_ms}
    lat_trades = {str(ms): 0 for ms in latencies_ms}
    rng = np.random.default_rng(42)
    shuf_totals = np.zeros(n_shuffles, dtype=np.float64)

    # Jump calibration across 5s (1), 15s (2), 60s (4)
    jmp_store = {h: ([], []) for h in (1, 2, 4)}

    for sh, pr in zip(shards, preds_list):
        ts = np.asarray(sh.events["timestamp_us"], dtype=np.int64)
        ask = np.asarray(sh.events["best_ask"], dtype=np.float64)
        bid = np.asarray(sh.events["best_bid"], dtype=np.float64)
        mid = np.asarray(sh.events["mid_price"], dtype=np.float64)
        n = len(ts)

        # Jump calibration on non-overlapping buckets
        for h_i, h_s in ((1, 5.0), (2, 15.0), (4, 60.0)):
            b_idx = non_overlapping_bucket_indices(ts, bucket_sec=h_s, warmup_sec=60.0)
            tg = sh.targets[b_idx]
            vm = ((np.asarray(tg["valid_mask"], dtype=np.uint32) >> h_i) & 1) > 0
            jmp_store[h_i][0].append((np.asarray(tg["jump"], dtype=np.float32)[vm, h_i] > 0.5).astype(np.int32))
            jmp_store[h_i][1].append(np.clip(pr["jump_prob"][b_idx][vm, h_i], 1e-6, 1.0 - 1e-6))

        # 60s decision buckets
        idx = non_overlapping_bucket_indices(ts, bucket_sec=60.0, warmup_sec=60.0)
        tg = sh.targets[idx]
        m = ((np.asarray(tg["valid_mask"], dtype=np.uint32) >> 4) & 1) > 0
        idx = idx[m]
        nl_p = pr["net_long_bps"][idx, 4]
        ns_p = pr["net_short_bps"][idx, 4]
        go_l = (nl_p > 0.0) & (nl_p >= ns_p)
        go_s = (ns_p > 0.0) & (ns_p > nl_p)

        # Exit index at t + 60s
        t_exit = np.clip(np.searchsorted(ts, ts[idx] + h_us, side="right") - 1, 0, n - 1)
        m0 = np.maximum(mid[idx], 1e-9)

        for ms in latencies_ms:
            if ms == 0:
                t_ent = idx
            else:
                t_ent = np.clip(np.searchsorted(ts, ts[idx] + ms * 1000, side="left"), 0, n - 1)
            nl_real = np.clip((bid[t_exit] - ask[t_ent]) / m0 * 1e4, -1000.0, 1000.0)
            ns_real = np.clip((bid[t_ent] - ask[t_exit]) / m0 * 1e4, -1000.0, 1000.0)
            pnl = np.where(go_l, nl_real, np.where(go_s, ns_real, 0.0))
            lat_totals[str(ms)] += float(pnl.sum())
            lat_trades[str(ms)] += int(go_l.sum() + go_s.sum())

        # 50-shuffle within-day permutation test at 0ms latency
        nl_0 = np.clip((bid[t_exit] - ask[idx]) / m0 * 1e4, -1000.0, 1000.0)
        ns_0 = np.clip((bid[idx] - ask[t_exit]) / m0 * 1e4, -1000.0, 1000.0)
        for s_i in range(n_shuffles):
            perm = rng.permutation(len(idx))
            pnl_s = np.where(go_l[perm], nl_0, np.where(go_s[perm], ns_0, 0.0))
            shuf_totals[s_i] += float(pnl_s.sum())

    jmp_cal = {}
    for h_i, h_lbl in ((1, "5s"), (2, "15s"), (4, "60s")):
        yt = np.concatenate(jmp_store[h_i][0])
        yp = np.concatenate(jmp_store[h_i][1])
        jmp_cal[h_lbl] = {
            "brier": float(brier_score_loss(yt, yp)),
            "ece": compute_ece(yt, yp),
            "base_rate": float(yt.mean()),
        }

    return {
        "latency_net_bps": {k: round(v, 2) for k, v in lat_totals.items()},
        "n_trades": lat_trades["0"],
        "shuffle50_mean_bps": float(shuf_totals.mean()),
        "shuffle50_std_bps": float(shuf_totals.std(ddof=1)),
        "shuffle50_min_bps": float(shuf_totals.min()),
        "shuffle50_max_bps": float(shuf_totals.max()),
        "jump_calibration": jmp_cal,
    }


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
        ("deeplob_gru_fair", Path("results/v4_sota_sprint/deeplob_gru_fair_best.pt"), True, False),
        ("nano_v4_qat", Path("results/v43_bounded/nano_v4_qat_best.pt"), False, True),
        ("base_v4", Path("results/v43_bounded/base_v4_best.pt"), False, False),
        ("base_v4_qat", Path("results/v43_bounded/base_v4_qat_best.pt"), False, True),
    ]

    out = {"jun2025": {}, "far_oot": {}}
    for name, ckpt, is_gru, qat in models:
        ck = torch.load(ckpt, map_location=device, weights_only=False)
        if is_gru:
            m = DeepLOBGRU(d_lob=32, d_model=144, n_layers=2, dropout=0.05, use_lob_delta=True).to(device).eval()
        else:
            m = TickSSM4(TickSSM4Config.from_dict(ck["config"])).to(device).eval()
        m.load_state_dict(ck["state_dict"])
        if qat and isinstance(m, TickSSM4):
            set_qat_mode(m, True)

        for split, shs in (("jun2025", jun_shards), ("far_oot", far_shards)):
            pr = [predict_neural_on_shard(m, sh, device) for sh in shs]
            res = eval_latency_and_shuffle(shs, pr)
            out[split][name] = res
            print(
                f"[{split:7s}] {name:16s} 0ms={res['latency_net_bps']['0']:+7.1f} "
                f"100ms={res['latency_net_bps']['100']:+7.1f} 500ms={res['latency_net_bps']['500']:+7.1f} "
                f"1000ms={res['latency_net_bps']['1000']:+7.1f} | shuf50={res['shuffle50_mean_bps']:+7.1f}+/-{res['shuffle50_std_bps']:.0f} "
                f"| 60s Brier={res['jump_calibration']['60s']['brier']:.4f}",
                flush=True,
            )

    out_p = Path("results/v42_upgrade/latency_shuffle_jump.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2))
    print(f"Saved {out_p}")


if __name__ == "__main__":
    main()
