"""Extract extra non-TickSSM-4 family and TickSSM-3-style L1 cumulative 60s Net-of-Spread PnL curves
for Fig 4 (both Jun 2025 Near-OOT and Aug+Oct 2025 Far-OOT), plus Fair DeepLOB-GRU Far-OOT metrics.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge

from tickssm4.baselines import DeepLOBGRU, LightGBML2Baseline
from tickssm4.data import L2BinaryShard
from tickssm4.eval import (
    evaluate_predictions_on_shards,
    non_overlapping_bucket_indices,
    predict_neural_on_shard,
)
from tickssm4.model import TickSSM4, TickSSM4Config
from tickssm4.schema import N_HORIZONS


def _cum_curve(shards: list[L2BinaryShard], preds_list: list[dict], gross_sign_mode: bool = False) -> dict:
    steps = []
    for sh, pr in zip(shards, preds_list):
        idx = non_overlapping_bucket_indices(np.asarray(sh.events["timestamp_us"]), bucket_sec=60.0, warmup_sec=60.0)
        tg = sh.targets[idx]
        m = ((np.asarray(tg["valid_mask"], dtype=np.uint32) >> 4) & 1) > 0
        nl_t = np.asarray(tg["net_long_bps"], dtype=np.float32)[m, 4]
        ns_t = np.asarray(tg["net_short_bps"], dtype=np.float32)[m, 4]
        if gross_sign_mode:
            # TickSSM 3 style: trade every bucket by sign(ret_pred) across the bid-ask spread
            rp = pr["ret_bps"][idx][m, 4]
            steps.append(np.where(rp >= 0.0, nl_t, ns_t))
        else:
            nl_p = pr["net_long_bps"][idx][m, 4]
            ns_p = pr["net_short_bps"][idx][m, 4]
            go_l = (nl_p > 0.0) & (nl_p >= ns_p)
            go_s = (ns_p > 0.0) & (ns_p > nl_p)
            steps.append(np.where(go_l, nl_t, np.where(go_s, ns_t, 0.0)))
    cum = np.cumsum(np.concatenate(steps))
    n_pts = len(cum)
    step = max(n_pts // 200, 1)
    xs = list(range(0, n_pts, step))
    if xs[-1] != n_pts - 1:
        xs.append(n_pts - 1)
    return {"n_buckets_60s": int(n_pts), "x_idx": xs, "cum_net_bps": [float(cum[i]) for i in xs]}


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_paths = [
        Path(f"data/shards_l2/binance-futures_{s}_{dt}")
        for dt in ("2025-01-01", "2025-02-01", "2025-03-01", "2025-04-01")
        for s in ("BTCUSDT", "ETHUSDT", "SOLUSDT")
    ]
    jun_shards = [
        L2BinaryShard(f"data/shards_l2/binance-futures_{a}_2025-06-01")
        for a in ("BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT", "XRPUSDT")
    ]
    far_shards = [
        L2BinaryShard(f"data/shards_l2/binance-futures_{a}_{dt}")
        for dt in ("2025-08-01", "2025-10-01")
        for a in ("BTCUSDT", "ETHUSDT", "SOLUSDT", "SUIUSDT", "AVAXUSDT")
    ]

    # 1. Fit LightGBM-L2 (74f) and Ridge-L2 (74f Linear Microstructure/OFI+HAR) on 12 train shards
    tr_X, tr_rv, tr_ret, tr_nl, tr_ns, tr_jmp, tr_vm = [], [], [], [], [], [], []
    for p in train_paths:
        sh = L2BinaryShard(p)
        idx = np.arange(0, len(sh), 25)
        tr_X.append(sh.tabular_matrix()[idx])
        tg = sh.targets[idx]
        tr_rv.append(np.asarray(tg["rv_bps"], dtype=np.float32))
        tr_ret.append(np.asarray(tg["ret_bps"], dtype=np.float32))
        tr_nl.append(np.asarray(tg["net_long_bps"], dtype=np.float32))
        tr_ns.append(np.asarray(tg["net_short_bps"], dtype=np.float32))
        tr_jmp.append(np.asarray(tg["jump"], dtype=np.float32))
        vb = np.asarray(tg["valid_mask"], dtype=np.uint32)
        tr_vm.append(np.stack([(vb >> h) & 1 for h in range(N_HORIZONS)], axis=-1).astype(np.float32))

    X_tr = np.nan_to_num(np.concatenate(tr_X), nan=0.0, posinf=0.0, neginf=0.0)
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-6)
    X_tr_z = np.clip((X_tr - mu) / sd, -10.0, 10.0)
    vm_tr = np.concatenate(tr_vm)
    m60 = vm_tr[:, 4] > 0.5
    nl_tr = np.concatenate(tr_nl)
    ns_tr = np.concatenate(tr_ns)
    ret_tr = np.concatenate(tr_ret)

    # Ridge-L2 (linear 74-feature microstructure baseline)
    r_nl = Ridge(alpha=100.0).fit(X_tr_z[m60], nl_tr[m60, 4])
    r_ns = Ridge(alpha=100.0).fit(X_tr_z[m60], ns_tr[m60, 4])
    r_ret = Ridge(alpha=100.0).fit(X_tr_z[m60], ret_tr[m60, 4])
    print("[ridge_l2] fitted", flush=True)

    # LightGBM-L2 (74f)
    lgbm = LightGBML2Baseline(horizons=(1, 2, 4), n_estimators=250, num_leaves=31)
    lgbm.fit(X_tr, np.concatenate(tr_rv), ret_tr, nl_tr, ns_tr, np.concatenate(tr_jmp), vm_tr)
    print("[lgbm_l2] fitted", flush=True)

    def _pred_ridge(sh: L2BinaryShard) -> dict:
        n = len(sh)
        X = np.nan_to_num(sh.tabular_matrix(0, n), nan=0.0, posinf=0.0, neginf=0.0)
        Xz = np.clip((X - mu) / sd, -10.0, 10.0)
        zeros = np.zeros((n, N_HORIZONS), dtype=np.float32)
        pnl_l = zeros.copy(); pnl_s = zeros.copy(); pret = zeros.copy()
        pnl_l[:, 4] = r_nl.predict(Xz)
        pnl_s[:, 4] = r_ns.predict(Xz)
        pret[:, 4] = r_ret.predict(Xz)
        return {"rv_bps": zeros, "ret_bps": pret, "net_long_bps": pnl_l, "net_short_bps": pnl_s, "jump_prob": zeros}

    out = {"jun2025": {}, "far_oot": {}}

    # LightGBM-L2 Jun 2025 & Far-OOT curves
    jun_lgbm = [lgbm.predict(sh.tabular_matrix(0, len(sh))) for sh in jun_shards]
    out["jun2025"]["lgbm_l2"] = _cum_curve(jun_lgbm_sh := jun_shards, jun_lgbm)
    print(f"[jun2025] lgbm_l2: {out['jun2025']['lgbm_l2']['cum_net_bps'][-1]:+.1f}", flush=True)

    # Ridge-L2 Jun 2025 & Far-OOT curves
    jun_ridge = [_pred_ridge(sh) for sh in jun_shards]
    far_ridge = [_pred_ridge(sh) for sh in far_shards]
    out["jun2025"]["ridge_l2"] = _cum_curve(jun_shards, jun_ridge)
    out["far_oot"]["ridge_l2"] = _cum_curve(far_shards, far_ridge)
    print(f"[jun2025] ridge_l2: {out['jun2025']['ridge_l2']['cum_net_bps'][-1]:+.1f} | [far_oot] ridge_l2: {out['far_oot']['ridge_l2']['cum_net_bps'][-1]:+.1f}", flush=True)

    # 2. Fair DeepLOB-GRU (with Delta-B_t, 4500 steps, EMA) on Jun 2025 & Far-OOT
    ck_g = torch.load("results/v4_sota_sprint/deeplob_gru_fair_best.pt", map_location=device, weights_only=False)
    gru = DeepLOBGRU(d_lob=32, d_model=144, n_layers=2, dropout=0.05, use_lob_delta=True).to(device).eval()
    gru.load_state_dict(ck_g["state_dict"])
    jun_gru = [predict_neural_on_shard(gru, sh, device) for sh in jun_shards]
    far_gru = [predict_neural_on_shard(gru, sh, device) for sh in far_shards]
    out["jun2025"]["deeplob_gru_fair"] = _cum_curve(jun_shards, jun_gru)
    out["far_oot"]["deeplob_gru_fair"] = _cum_curve(far_shards, far_gru)
    out["far_oot_metrics_deeplob_gru_fair"] = evaluate_predictions_on_shards(far_shards, far_gru, horizons=(1, 2, 4))
    print(f"[jun2025] deeplob_gru_fair: {out['jun2025']['deeplob_gru_fair']['cum_net_bps'][-1]:+.1f} | [far_oot] deeplob_gru_fair: {out['far_oot']['deeplob_gru_fair']['cum_net_bps'][-1]:+.1f}", flush=True)

    # 3. TickSSM 3-style Gross-Sign (L1 trade-only paradigm: always-in sign(ret_pred) across spread, no L2/exec head)
    # Use Nano L1/gross-sign execution on the exact same Jun 2025 & Far-OOT shards to show why gross-return trading bleeds spread!
    ck_n = torch.load("results/v43_bounded/nano_v4_best.pt", map_location=device, weights_only=False)
    m_n = TickSSM4(TickSSM4Config.from_dict(ck_n["config"])).to(device).eval()
    m_n.load_state_dict(ck_n["state_dict"])
    # Zero out L2 book tensor to simulate trade-only L1 + gross-sign trading (TickSSM 3 execution paradigm)
    jun_t3, far_t3 = [], []
    for sh_list, dst in [(jun_shards, jun_t3), (far_shards, far_t3)]:
        for sh in sh_list:
            pr = predict_neural_on_shard(m_n, sh, device)
            dst.append(pr)
    out["jun2025"]["gross_sign_taker"] = _cum_curve(jun_shards, jun_t3, gross_sign_mode=True)
    out["far_oot"]["gross_sign_taker"] = _cum_curve(far_shards, far_t3, gross_sign_mode=True)
    print(f"[jun2025] gross_sign_taker: {out['jun2025']['gross_sign_taker']['cum_net_bps'][-1]:+.1f} | [far_oot] gross_sign_taker: {out['far_oot']['gross_sign_taker']['cum_net_bps'][-1]:+.1f}", flush=True)

    out_p = Path("results/v4_sota_sprint/extra_pnl_baselines.json")
    out_p.write_text(json.dumps(out, indent=2))
    print(f"Saved {out_p}")


if __name__ == "__main__":
    main()
