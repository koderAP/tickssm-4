"""Extract all SOTA reviewer-requested diagnostics in one fast GPU run:
  1. HAR-L2 & LightGBM-L2 (74f) on all 10 Far-OOT shards (Aug+Oct 2025, 8.37M events) + cum PnL curve
  2. Triton Real+Complex ZOH vs. PyTorch sequence-length scaling sweep (T in 128..2048) + DeepLOB-GRU A40 Seq
  3. DOGEUSDT streaming Layer-0 state-norm trajectory (Unbounded vs. Bounded-Drive Convex ZOH)
  4. Fee/Slippage buffer sweep (c in 0..2.0 bps) + 1-hour block-bootstrap 95% CIs on Jun 2025
  5. Daily 60-day SUIUSDT QLIKE & Vol-60s RankIC trajectories (Oct 14 - Dec 12, 2026)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from tickssm4.baselines import DeepLOBGRU, HARL2Baseline, LightGBML2Baseline
from tickssm4.data import L2BinaryShard, slice_to_tensors
from tickssm4.eval import (
    compute_qlike,
    evaluate_predictions_on_shards,
    non_overlapping_bucket_indices,
    predict_neural_on_shard,
)
from tickssm4.model import TickSSM4, TickSSM4Config
from tickssm4.quant import set_qat_mode
from tickssm4.schema import N_HORIZONS
from tickssm4.ssm4 import parallel_complex_zoh_scan, parallel_real_zoh_scan
from tickssm4.triton_scan4 import triton_complex_zoh_scan, triton_real_zoh_scan


def run_triton_seq_sweep(device: torch.device) -> dict:
    """Measure Triton vs PyTorch Real+Complex ZOH fwd+bwd across T in {128, 256, 512, 1024, 2048}."""
    B, D, Nr, No = 16, 192, 4, 2
    out = {}
    for T in (128, 256, 512, 1024, 2048):
        a_r = (torch.rand(B, T, D, Nr, device=device) * 0.5 + 0.4).requires_grad_(True)
        u_r = torch.randn(B, T, D, Nr, device=device, requires_grad=True)
        a_re = (torch.rand(B, T, D, No, device=device) * 0.5 + 0.4).requires_grad_(True)
        a_im = ((torch.rand(B, T, D, No, device=device) - 0.5) * 0.3).requires_grad_(True)
        u_re = torch.randn(B, T, D, No, device=device, requires_grad=True)
        u_im = torch.randn(B, T, D, No, device=device, requires_grad=True)

        def _time(fn, iters=10):
            for _ in range(3):
                fn()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                fn()
            torch.cuda.synchronize()
            return (time.perf_counter() - t0) * 1e3 / iters

        def pt():
            sr = parallel_real_zoh_scan(a_r, u_r)
            ore, oim = parallel_complex_zoh_scan(a_re, a_im, u_re, u_im)
            (sr.sum() + ore.sum() + oim.sum()).backward()
            for t in (a_r, u_r, a_re, a_im, u_re, u_im):
                t.grad = None

        def tr():
            sr = triton_real_zoh_scan(a_r, u_r)
            ore, oim = triton_complex_zoh_scan(a_re, a_im, u_re, u_im)
            (sr.sum() + ore.sum() + oim.sum()).backward()
            for t in (a_r, u_r, a_re, a_im, u_re, u_im):
                t.grad = None

        pt_ms = _time(pt, iters=5 if T >= 1024 else 10)
        tr_ms = _time(tr, iters=15)
        out[str(T)] = {"pytorch_ms": pt_ms, "triton_ms": tr_ms, "speedup_x": pt_ms / max(tr_ms, 1e-6)}
        print(f"[triton T={T:4d}] pt={pt_ms:.2f}ms tr={tr_ms:.2f}ms ({pt_ms/tr_ms:.1f}x)", flush=True)

    # Also measure DeepLOB-GRU A40 sequence throughput (B=32, T=512)
    gru = DeepLOBGRU(d_lob=32, d_model=144, n_layers=2, dropout=0.05, use_lob_delta=True).to(device).eval()
    x_sc = torch.randn(32, 512, 34, device=device)
    x_bk = torch.randn(32, 512, 10, 4, device=device)
    x_cf = torch.randn(32, 512, 24, device=device)
    har = torch.rand(32, 512, 6, device=device) + 0.5
    dt = torch.full((32, 512), 0.01, device=device)
    with torch.no_grad():
        for _ in range(5):
            gru(x_sc, x_bk, x_cf, har, dt)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(30):
            gru(x_sc, x_bk, x_cf, har, dt)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1e3 / 30
    out["deeplob_gru_seq_32x512"] = {"ms_per_batch": ms, "us_per_tick": (ms * 1e3) / (32 * 512), "ticks_per_sec": (32 * 512 * 1e3) / ms}
    print(f"[deeplob_gru seq 32x512] {ms:.2f}ms -> {(32*512*1e3)/ms:,.0f} ticks/s", flush=True)
    return out


def run_doge_state_drift(device: torch.device) -> dict:
    """Measure Layer-0 max |h_real| streaming trajectory across 600K ticks on unseen DOGEUSDT."""
    sh = L2BinaryShard("data/shards_l2/binance-futures_DOGEUSDT_2025-06-01")
    n = min(len(sh), 600_000)
    res = {}
    for label, ckpt_path, bounded in [
        ("unbounded_micro", Path("results/v42_tickssm4/micro_v4_best.pt"), False),
        ("bounded_micro", Path("results/v43_bounded/micro_v4_best.pt"), True),
    ]:
        if not ckpt_path.exists():
            continue
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        cfg_d = dict(ck["config"])
        cfg_d["use_bounded_drive"] = bounded
        m = TickSSM4(TickSSM4Config.from_dict(cfg_d)).to(device).eval()
        m.load_state_dict(ck["state_dict"])
        st = m.init_states(1, device)
        xs, max_h, p99_h = [], [], []
        with torch.no_grad():
            for i in range(0, n, 4096):
                en = min(i + 4096, n)
                d = slice_to_tensors(sh, i, en)
                _, st = m(
                    d["x_scalar"].unsqueeze(0).to(device),
                    d["x_book"].unsqueeze(0).to(device),
                    d["x_causal"].unsqueeze(0).to(device),
                    d["har_raw"].unsqueeze(0).to(device),
                    d["dt_sec"].unsqueeze(0).to(device),
                    states=st,
                    return_states=True,
                )
                hr = st.ssm_states[0].h_real.abs().flatten()
                xs.append(en)
                max_h.append(float(hr.max().item()))
                p99_h.append(float(torch.quantile(hr, 0.99).item()))
        res[label] = {"ticks": xs, "max_abs_h0": max_h, "p99_abs_h0": p99_h}
        print(f"[doge drift {label}] peak max|h0|={max(max_h):.3f}", flush=True)
    return res


def run_far_oot_tabular() -> dict:
    """Fit HAR-L2 and LightGBM-L2 (74f) on the 12 Jan-Apr train shards and eval on 10 Far-OOT shards (8.37M events)."""
    train_paths = [
        Path(f"data/shards_l2/binance-futures_{s}_{dt}")
        for dt in ("2025-01-01", "2025-02-01", "2025-03-01", "2025-04-01")
        for s in ("BTCUSDT", "ETHUSDT", "SOLUSDT")
    ]
    far_paths = [
        Path(f"data/shards_l2/binance-futures_{s}_{dt}")
        for dt in ("2025-08-01", "2025-10-01")
        for s in ("BTCUSDT", "ETHUSDT", "SOLUSDT", "SUIUSDT", "AVAXUSDT")
    ]
    tr_X, tr_har, tr_rv, tr_ret, tr_nl, tr_ns, tr_jmp, tr_vm = [], [], [], [], [], [], [], []
    for p in train_paths:
        sh = L2BinaryShard(p)
        idx = np.arange(0, len(sh), 25)
        tr_X.append(sh.tabular_matrix()[idx])
        cf = sh.causal_matrix()[idx]
        tr_har.append(np.column_stack([np.maximum(cf[:, 0:4], 1e-3), np.maximum(cf[:, 22:23], 1e-3), np.clip(cf[:, 23:24], 0.0, 1.0)]))
        tg = sh.targets[idx]
        tr_rv.append(np.asarray(tg["rv_bps"], dtype=np.float32))
        tr_ret.append(np.asarray(tg["ret_bps"], dtype=np.float32))
        tr_nl.append(np.asarray(tg["net_long_bps"], dtype=np.float32))
        tr_ns.append(np.asarray(tg["net_short_bps"], dtype=np.float32))
        tr_jmp.append(np.asarray(tg["jump"], dtype=np.float32))
        vb = np.asarray(tg["valid_mask"], dtype=np.uint32)
        tr_vm.append(np.stack([(vb >> h) & 1 for h in range(N_HORIZONS)], axis=-1).astype(np.float32))

    har = HARL2Baseline()
    har.fit(np.concatenate(tr_har), np.concatenate(tr_rv), np.concatenate(tr_vm))
    lgbm = LightGBML2Baseline(horizons=(1, 2, 4), n_estimators=250, num_leaves=31)
    lgbm.fit(np.concatenate(tr_X), np.concatenate(tr_rv), np.concatenate(tr_ret), np.concatenate(tr_nl), np.concatenate(tr_ns), np.concatenate(tr_jmp), np.concatenate(tr_vm))
    print("[far_oot tabular] fitted HAR-L2 & LightGBM-L2 (74f)", flush=True)

    far_objs = [L2BinaryShard(p) for p in far_paths]
    har_preds, lgbm_preds = [], []
    lgbm_net_steps = []
    for sh in far_objs:
        n = len(sh)
        cf = sh.causal_matrix(0, n)
        har_raw = np.column_stack([np.maximum(cf[:, 0:4], 1e-3), np.maximum(cf[:, 22:23], 1e-3), np.clip(cf[:, 23:24], 0.0, 1.0)])
        zeros = np.zeros((n, N_HORIZONS), dtype=np.float32)
        har_preds.append({"rv_bps": har.predict_rv(har_raw), "ret_bps": zeros, "net_long_bps": np.full((n, N_HORIZONS), -1.0, dtype=np.float32), "net_short_bps": np.full((n, N_HORIZONS), -1.0, dtype=np.float32), "jump_prob": zeros})
        pr = lgbm.predict(sh.tabular_matrix(0, n))
        lgbm_preds.append(pr)
        idx = non_overlapping_bucket_indices(np.asarray(sh.events["timestamp_us"]), bucket_sec=60.0, warmup_sec=60.0)
        tg = sh.targets[idx]
        m = ((np.asarray(tg["valid_mask"], dtype=np.uint32) >> 4) & 1) > 0
        nl_p, ns_p = pr["net_long_bps"][idx][m, 4], pr["net_short_bps"][idx][m, 4]
        nl_t, ns_t = np.asarray(tg["net_long_bps"], dtype=np.float32)[m, 4], np.asarray(tg["net_short_bps"], dtype=np.float32)[m, 4]
        go_l = (nl_p > 0.0) & (nl_p >= ns_p)
        go_s = (ns_p > 0.0) & (ns_p > nl_p)
        lgbm_net_steps.append(np.where(go_l, nl_t, np.where(go_s, ns_t, 0.0)))

    cum_lgbm = np.cumsum(np.concatenate(lgbm_net_steps))
    n_pts = len(cum_lgbm)
    step = max(n_pts // 200, 1)
    xs = list(range(0, n_pts, step))
    if xs[-1] != n_pts - 1:
        xs.append(n_pts - 1)

    res = {
        "har_l2": evaluate_predictions_on_shards(far_objs, har_preds, horizons=(1, 2, 4)),
        "lgbm_l2": evaluate_predictions_on_shards(far_objs, lgbm_preds, horizons=(1, 2, 4)),
        "lgbm_cum_net_60s": {"x_idx": xs, "cum_net_bps": [float(cum_lgbm[i]) for i in xs]},
    }
    print(f"[far_oot tabular] 60s HAR VolIC={res['har_l2']['60s']['vol_ic']:+.4f} QL={res['har_l2']['60s']['qlike']:.3f} | LGBM VolIC={res['lgbm_l2']['60s']['vol_ic']:+.4f} QL={res['lgbm_l2']['60s']['qlike']:.3f} Net={res['lgbm_l2']['60s']['exec_net_bps']:+.1f}", flush=True)
    return res


def run_fee_buffer_and_bootstrap(device: torch.device) -> dict:
    """Compute fee/slippage buffer sweep (0..2.0 bps extra fee) & 1-hour block-bootstrap 95% CIs on Jun 2025."""
    jun_shards = [
        L2BinaryShard(f"data/shards_l2/binance-futures_{a}_2025-06-01")
        for a in ("BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT", "XRPUSDT")
    ]
    fees = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
    models = [
        ("deeplob_gru", Path("results/v41_l2_12day/deeplob_gru_best.pt"), True, False),
        ("nano_v4_qat", Path("results/v43_bounded/nano_v4_qat_best.pt"), False, True),
        ("base_v4", Path("results/v43_bounded/base_v4_best.pt"), False, False),
    ]
    rng = np.random.default_rng(42)
    out = {}
    for name, ckpt, is_gru, qat in models:
        ck = torch.load(ckpt, map_location=device, weights_only=False)
        if is_gru:
            m = DeepLOBGRU(d_lob=32, d_model=144, n_layers=2, dropout=0.05).to(device).eval()
        else:
            m = TickSSM4(TickSSM4Config.from_dict(ck["config"])).to(device).eval()
        m.load_state_dict(ck["state_dict"])
        if qat and isinstance(m, TickSSM4):
            set_qat_mode(m, True)

        rv_p_all, rv_t_all, ret_p_all, ret_t_all, pnl_all, traded_all = [], [], [], [], [], []
        for sh in jun_shards:
            pr = predict_neural_on_shard(m, sh, device)
            idx = non_overlapping_bucket_indices(np.asarray(sh.events["timestamp_us"]), bucket_sec=60.0, warmup_sec=60.0)
            tg = sh.targets[idx]
            valid = ((np.asarray(tg["valid_mask"], dtype=np.uint32) >> 4) & 1) > 0
            rv_p_all.append(pr["rv_bps"][idx][valid, 4])
            rv_t_all.append(np.asarray(tg["rv_bps"], dtype=np.float32)[valid, 4])
            ret_p_all.append(pr["ret_bps"][idx][valid, 4])
            ret_t_all.append(np.asarray(tg["ret_bps"], dtype=np.float32)[valid, 4])
            nl_p, ns_p = pr["net_long_bps"][idx][valid, 4], pr["net_short_bps"][idx][valid, 4]
            nl_t, ns_t = np.asarray(tg["net_long_bps"], dtype=np.float32)[valid, 4], np.asarray(tg["net_short_bps"], dtype=np.float32)[valid, 4]
            go_l = (nl_p > 0.0) & (nl_p >= ns_p)
            go_s = (ns_p > 0.0) & (ns_p > nl_p)
            pnl_all.append(np.where(go_l, nl_t, np.where(go_s, ns_t, 0.0)))
            traded_all.append((go_l | go_s).astype(np.float32))

        rv_p = np.concatenate(rv_p_all); rv_t = np.concatenate(rv_t_all)
        ret_p = np.concatenate(ret_p_all); ret_t = np.concatenate(ret_t_all)
        pnl = np.concatenate(pnl_all); trd = np.concatenate(traded_all)

        # Fee buffer sweep
        fee_curve = {str(f): float(np.sum(pnl - f * trd)) for f in fees}

        # 1-hour (60-bucket) contiguous block bootstrap (1,000 draws) for 95% CIs
        blk = 60
        n_blk = len(rv_p) // blk
        b_vol, b_ql, b_ret, b_pnl = [], [], [], []
        for _ in range(1000):
            sel = rng.integers(0, n_blk, size=n_blk)
            idx_b = np.concatenate([np.arange(s * blk, (s + 1) * blk) for s in sel])
            b_vol.append(float(spearmanr(rv_p[idx_b], rv_t[idx_b]).statistic))
            b_ql.append(compute_qlike(rv_p[idx_b], rv_t[idx_b]))
            b_ret.append(float(spearmanr(ret_p[idx_b], ret_t[idx_b]).statistic))
            b_pnl.append(float(np.sum(pnl[idx_b])))
        out[name] = {
            "fee_buffer_bps": fee_curve,
            "ci95_vol_ic": [float(np.percentile(b_vol, 2.5)), float(np.percentile(b_vol, 97.5))],
            "ci95_qlike": [float(np.percentile(b_ql, 2.5)), float(np.percentile(b_ql, 97.5))],
            "ci95_ret_ic": [float(np.percentile(b_ret, 2.5)), float(np.percentile(b_ret, 97.5))],
            "ci95_net_pnl": [float(np.percentile(b_pnl, 2.5)), float(np.percentile(b_pnl, 97.5))],
        }
        print(f"[ci95 {name}] vol={out[name]['ci95_vol_ic']} ret={out[name]['ci95_ret_ic']} pnl={out[name]['ci95_net_pnl']}", flush=True)
    return out


def run_60d_daily_trajectories(device: torch.device) -> dict:
    """Extract day-by-day 60-day SUIUSDT QLIKE & Vol-60s RankIC for TickSSM 4 Base & Nano (L1)."""
    import sys
    sys.path.insert(0, "scripts")
    from run_classic_60day_sui import ReadOnlyV3Shard, _compute_v3_60s_targets, slice_v3_to_v4_tensors

    sui_root = Path("/mnt/bigdisk/netgen/flowssm/data/shards_60d_continuous")
    sui_dirs = sorted([
        p for p in sui_root.iterdir()
        if p.is_dir() and p.name.startswith("SUIUSDT_2026-") and "2026-10-14" <= p.name.split("_")[1] <= "2026-12-12"
    ])
    out = {}
    for tier in ("nano", "base"):
        ckpt_p = Path(f"results/classic_60day_sui/tickssm4_{tier}_l1_best.pt")
        if not ckpt_p.exists():
            continue
        ck = torch.load(ckpt_p, map_location=device, weights_only=False)
        m = TickSSM4(TickSSM4Config.from_dict(ck["config"])).to(device).eval()
        m.load_state_dict(ck["state_dict"])
        dates, ics, qls = [], [], []
        for d in sui_dirs:
            sh = ReadOnlyV3Shard(d)
            n = len(sh)
            ts = np.asarray(sh.events["timestamp_us"])
            rv_t, _, vm = _compute_v3_60s_targets(ts, np.asarray(sh.events["price"]), np.asarray(sh.events["log_return_bps"]))
            rv_p = np.zeros(n, dtype=np.float32)
            st = m.init_states(1, device)
            with torch.no_grad():
                for i in range(0, n, 2048):
                    en = min(i + 2048, n)
                    td = slice_v3_to_v4_tensors(sh, i, en)
                    o, st = m(td["x_scalar"].unsqueeze(0).to(device), td["x_book"].unsqueeze(0).to(device), td["x_causal"].unsqueeze(0).to(device), td["har_raw"].unsqueeze(0).to(device), td["dt_sec"].unsqueeze(0).to(device), states=st, return_states=True)
                    rv_p[i:en] = o["rv_bps"].squeeze(0)[:, 4].cpu().numpy()
            t0 = ts[0] + 300_000_000
            valid_ev = np.nonzero((ts >= t0) & (vm[:, 4] > 0.5))[0]
            buckets = (ts[valid_ev] - t0) // 60_000_000
            _, first_pos = np.unique(buckets, return_index=True)
            idx = valid_ev[first_pos]
            dates.append(d.name.split("_")[1])
            ics.append(float(spearmanr(rv_p[idx], rv_t[idx, 4]).statistic))
            qls.append(compute_qlike(rv_p[idx], rv_t[idx, 4], floor=0.1))
        out[tier] = {"dates": dates, "daily_vol_ic": ics, "daily_qlike": qls}
        print(f"[60d daily {tier}] {len(dates)} days, mean_ql={np.mean(qls):.3f}", flush=True)
    return out


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path("results/v4_sota_sprint")
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {
        "triton_seq_sweep": run_triton_seq_sweep(device),
        "doge_state_drift": run_doge_state_drift(device),
        "far_oot_tabular": run_far_oot_tabular(),
        "fee_and_bootstrap": run_fee_buffer_and_bootstrap(device),
        "sui_60d_daily": run_60d_daily_trajectories(device),
    }
    (out_dir / "sota_diagnostics.json").write_text(json.dumps(res, indent=2))
    print("[DONE] saved results/v4_sota_sprint/sota_diagnostics.json")


if __name__ == "__main__":
    main()
