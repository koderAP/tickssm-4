"""Classic Last-60-Days Continuous OOS Benchmark (Oct 14 - Dec 12, 2026, Unseen SUIUSDT).

Strictly READ-ONLY over existing TickSSM 3 trade-only shards (63 Jan 6-10 2025 train shards ->
60 consecutive SUIUSDT days Oct 14 - Dec 12 2026, 21 months OOT) so we compare TickSSM 4's
core architecture (Bounded-Drive Oscillatory ZOH + Hybrid GRU + Log-HAR + Capped QLIKE)
apples-to-apples against EWMA, HAR, LightGBM (20f), TickSSM v2.0.0, and TickSSM 3 (3.54M).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from torch.utils.data import DataLoader, Dataset

from tickssm4.model import TickSSM4, TickSSM4Config, tickssm4_loss
from tickssm4.schema import N_HORIZONS

V3_EVENT_DTYPE = np.dtype(
    [
        ("timestamp_us", "<i8"),
        ("dt_sec", "<f4"),
        ("log_dt", "<f4"),
        ("side", "<f4"),
        ("log_size", "<f4"),
        ("z_log_size", "<f4"),
        ("dprice_ticks", "<f4"),
        ("log_return_bps", "<f4"),
        ("price", "<f4"),
    ],
    align=False,
)
V3_FEAT_NAMES = [
    "ofi_1s", "ofi_5s", "ofi_30s", "ofi_300s",
    "rate_1s", "rate_5s", "rate_30s", "rate_300s",
    "vol_1s", "vol_5s", "vol_30s", "vol_300s",
    "vol_sum_1s", "vol_sum_5s", "vol_sum_30s", "vol_sum_300s",
    "ret_1s", "ret_5s", "ret_30s", "ret_300s",
]
V3_FEAT_DTYPE = np.dtype([(n, "<f4") for n in V3_FEAT_NAMES], align=False)


class ReadOnlyV3Shard:
    def __init__(self, shard_dir: Path) -> None:
        self.shard_dir = shard_dir
        self.meta = json.loads((shard_dir / "meta.json").read_text())
        self.events = np.memmap(shard_dir / "events.bin", dtype=V3_EVENT_DTYPE, mode="r")
        self.features = np.memmap(shard_dir / "features.bin", dtype=V3_FEAT_DTYPE, mode="r")

    def __len__(self) -> int:
        return int(self.meta["num_events"])


def _compute_v3_60s_targets(ts_us: np.ndarray, price: np.ndarray, log_ret_bps: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact forward 5s/15s/30s/60s/300s RV & Ret targets using searchsorted."""
    n = len(ts_us)
    horizons = (1.0, 5.0, 15.0, 30.0, 60.0, 300.0)
    r2 = np.clip(log_ret_bps.astype(np.float64), -500.0, 500.0) ** 2
    csum_r2 = np.empty(n + 1, dtype=np.float64)
    csum_r2[0] = 0.0
    np.cumsum(r2, out=csum_r2[1:])
    p = np.maximum(price.astype(np.float64), 1e-9)

    rv = np.zeros((n, N_HORIZONS), dtype=np.float32)
    ret = np.zeros((n, N_HORIZONS), dtype=np.float32)
    vm = np.zeros((n, N_HORIZONS), dtype=np.float32)
    ts_end = ts_us[-1]
    idx_arange = np.arange(n) + 1
    for h_i, h_sec in enumerate(horizons):
        h_us = int(round(h_sec * 1e6))
        right = np.clip(np.searchsorted(ts_us, ts_us + h_us, side="right") - 1, 0, n - 1)
        valid = (ts_us + h_us) <= ts_end
        vm[:, h_i] = valid.astype(np.float32)
        rv[:, h_i] = np.sqrt(np.maximum(csum_r2[right + 1] - csum_r2[idx_arange], 0.0)).astype(np.float32)
        ret[:, h_i] = np.clip((p[right] - p) / p * 1e4, -1000.0, 1000.0).astype(np.float32)
    return rv, ret, vm


def slice_v3_to_v4_tensors(sh: ReadOnlyV3Shard, start: int, end: int, precomp_tgts: tuple | None = None) -> dict[str, torch.Tensor]:
    ev = sh.events[start:end]
    ft = sh.features[start:end]
    n = len(ev)

    ev_scal = np.column_stack([
        np.asarray(ev["log_dt"], dtype=np.float32),
        np.asarray(ev["side"], dtype=np.float32),
        np.asarray(ev["log_size"], dtype=np.float32),
        np.clip(np.asarray(ev["z_log_size"], dtype=np.float32), -8.0, 8.0),
        np.arcsinh(np.asarray(ev["dprice_ticks"], dtype=np.float32)),
        np.arcsinh(np.asarray(ev["log_return_bps"], dtype=np.float32)),
    ])
    cf_cols = []
    for name in V3_FEAT_NAMES:
        v = np.asarray(ft[name], dtype=np.float32)
        if name.startswith(("vol_", "rate_")):
            cf_cols.append(np.log1p(np.maximum(v, 0.0)))
        elif name.startswith("ofi_"):
            cf_cols.append(np.clip(v, -1.0, 1.0))
        else:
            cf_cols.append(np.arcsinh(v))
    cf_norm = np.nan_to_num(np.column_stack(cf_cols), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    x_scalar = np.concatenate([ev_scal, cf_norm], axis=-1).astype(np.float32)  # (T, 26)

    ts0 = int(sh.events["timestamp_us"][0])
    elapsed = (np.asarray(ev["timestamp_us"], dtype=np.int64) - ts0).astype(np.float64) * 1e-6
    warmup = np.clip(elapsed / 300.0, 0.0, 1.0).astype(np.float32)
    har_raw = np.column_stack([
        np.maximum(np.asarray(ft["vol_1s"], dtype=np.float32), 1e-3),
        np.maximum(np.asarray(ft["vol_5s"], dtype=np.float32), 1e-3),
        np.maximum(np.asarray(ft["vol_30s"], dtype=np.float32), 1e-3),
        np.maximum(np.asarray(ft["vol_300s"], dtype=np.float32), 1e-3),
        np.maximum(np.asarray(ft["rate_30s"], dtype=np.float32), 1e-3),
        warmup,
    ]).astype(np.float32)

    dt_sec = np.maximum(np.asarray(ev["dt_sec"], dtype=np.float32), 1e-6)
    out = {
        "x_scalar": torch.from_numpy(x_scalar),
        "x_book": torch.zeros((n, 10, 4), dtype=torch.float32),
        "x_causal": torch.from_numpy(cf_norm),
        "har_raw": torch.from_numpy(har_raw),
        "dt_sec": torch.from_numpy(dt_sec),
    }
    if precomp_tgts is not None:
        rv, ret, vm = precomp_tgts
        rv_s = rv[start:end]
        ret_s = ret[start:end]
        vm_s = vm[start:end]
        out["tgt_rv"] = torch.from_numpy(rv_s.copy())
        out["tgt_ret"] = torch.from_numpy(ret_s.copy())
        out["tgt_net_long"] = torch.from_numpy((ret_s - 0.5).copy())
        out["tgt_net_short"] = torch.from_numpy((-ret_s - 0.5).copy())
        out["tgt_ofi"] = torch.zeros((n, N_HORIZONS), dtype=torch.float32)
        v300 = np.maximum(np.asarray(ft["vol_300s"], dtype=np.float32), 1.0)[:, None]
        out["tgt_jump"] = torch.from_numpy((np.abs(ret_s) > 3.0 * v300 * 0.45).astype(np.float32))
        out["valid_mask"] = torch.from_numpy(vm_s.copy())
    return out


class V3TrainDataset(Dataset):
    def __init__(self, shard_dirs: list[Path], seq_len: int = 512, stride: int = 512) -> None:
        self.seq_len = seq_len
        self.shards: list[ReadOnlyV3Shard] = []
        self.tgts: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self.index: list[tuple[int, int]] = []
        for p in sorted(shard_dirs):
            if not (p / "meta.json").exists():
                continue
            sh = ReadOnlyV3Shard(p)
            if len(sh) < seq_len + 100:
                continue
            rv, ret, vm = _compute_v3_60s_targets(
                np.asarray(sh.events["timestamp_us"]),
                np.asarray(sh.events["price"]),
                np.asarray(sh.events["log_return_bps"]),
            )
            s_idx = len(self.shards)
            self.shards.append(sh)
            self.tgts.append((rv, ret, vm))
            for st in range(0, len(sh) - seq_len, stride):
                if vm[st + seq_len - 1, 4] > 0.5:
                    self.index.append((s_idx, st))

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        s_idx, st = self.index[idx]
        return slice_v3_to_v4_tensors(self.shards[s_idx], st, st + self.seq_len, self.tgts[s_idx])


def make_l1_v4_config(tier: str) -> TickSSM4Config:
    if tier == "nano":
        return TickSSM4Config(scalar_dim=26, causal_dim=20, d_model=64, n_layers=2, d_state=8, expand=2, dropout=0.05, a_min=1e-3, use_l2_book=False, use_har_anchor=True, use_feature_skip=True, use_hybrid_gru=True, use_lob_delta=False)
    if tier == "base":
        return TickSSM4Config(scalar_dim=26, causal_dim=20, d_model=160, n_layers=3, d_state=16, expand=2, dropout=0.12, a_min=1e-3, use_l2_book=False, use_har_anchor=True, use_feature_skip=True, use_hybrid_gru=True, use_lob_delta=False)
    raise ValueError(tier)


@torch.no_grad()
def eval_60day_sui(model: TickSSM4, sui_dirs: list[Path], device: torch.device) -> dict:
    model.eval()
    day_ics, day_qlikes, day_vars, day_pnls = [], [], [], []
    all_rv_p, all_rv_t, all_ret_p, all_ret_t = [], [], [], []

    for d in sorted(sui_dirs):
        sh = ReadOnlyV3Shard(d)
        n = len(sh)
        ts = np.asarray(sh.events["timestamp_us"])
        rv_t, ret_t, vm = _compute_v3_60s_targets(ts, np.asarray(sh.events["price"]), np.asarray(sh.events["log_return_bps"]))

        rv_p = np.zeros(n, dtype=np.float32)
        ret_p = np.zeros(n, dtype=np.float32)
        states = model.init_states(1, device)
        for st in range(0, n, 2048):
            en = min(st + 2048, n)
            tdict = slice_v3_to_v4_tensors(sh, st, en)
            out, states = model(
                tdict["x_scalar"].unsqueeze(0).to(device),
                tdict["x_book"].unsqueeze(0).to(device),
                tdict["x_causal"].unsqueeze(0).to(device),
                tdict["har_raw"].unsqueeze(0).to(device),
                tdict["dt_sec"].unsqueeze(0).to(device),
                states=states,
                return_states=True,
            )
            rv_p[st:en] = out["rv_bps"].squeeze(0)[:, 4].cpu().numpy()   # 60s horizon (idx 4)
            ret_p[st:en] = out["ret_bps"].squeeze(0)[:, 4].cpu().numpy()

        # Non-overlapping 60s calendar buckets after 300s warmup
        t0 = ts[0] + 300_000_000
        valid_ev = np.nonzero((ts >= t0) & (vm[:, 4] > 0.5))[0]
        if len(valid_ev) < 50:
            continue
        buckets = (ts[valid_ev] - t0) // 60_000_000
        _, first_pos = np.unique(buckets, return_index=True)
        idx = valid_ev[first_pos]

        p_rv, t_rv = rv_p[idx], rv_t[idx, 4]
        p_ret, t_ret = ret_p[idx], ret_t[idx, 4]
        ic = float(spearmanr(p_rv, t_rv).statistic)
        vp = np.maximum(p_rv.astype(np.float64), 0.1) ** 2
        vt = np.maximum(t_rv.astype(np.float64), 0.1) ** 2
        r = np.clip(vt / vp, 1e-4, 1e4)
        ql = float(np.mean(r - np.log(r) - 1.0))
        # VaR-95 exceedance error (pp)
        exc = float(np.mean(np.abs(t_ret) > 1.96 * np.maximum(p_rv, 0.1)))
        var_err = abs(exc - 0.05) * 100.0
        pnl = float(np.sum(np.sign(p_ret) * t_ret))

        day_ics.append(ic)
        day_qlikes.append(ql)
        day_vars.append(var_err)
        day_pnls.append(pnl)
        all_rv_p.append(p_rv)
        all_rv_t.append(t_rv)
        all_ret_p.append(p_ret)
        all_ret_t.append(t_ret)

    return {
        "n_days": len(day_ics),
        "mean_daily_vol_ic": float(np.mean(day_ics)),
        "pooled_vol_ic": float(spearmanr(np.concatenate(all_rv_p), np.concatenate(all_rv_t)).statistic),
        "mean_daily_qlike": float(np.mean(day_qlikes)),
        "mean_var95_err_pp": float(np.mean(day_vars)),
        "total_60d_direct_ls_bps": float(np.sum(day_pnls)),
        "win_days": int(sum(1 for p in day_pnls if p > 0.0)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-root", type=Path, default=Path("/mnt/bigdisk/netgen/flowssm/data/shards_v2_multimarket"))
    ap.add_argument("--sui-root", type=Path, default=Path("/mnt/bigdisk/netgen/flowssm/data/shards_60d_continuous"))
    ap.add_argument("--out-dir", type=Path, default=Path("results/classic_60day_sui"))
    ap.add_argument("--tiers", nargs="+", default=["nano", "base"])
    ap.add_argument("--steps", type=int, default=4000)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_dirs = sorted([p for p in args.train_root.iterdir() if p.is_dir()])
    # Exact classic 60-day window: Oct 14 - Dec 12, 2026 (60 consecutive days)
    sui_dirs = sorted([
        p for p in args.sui_root.iterdir()
        if p.is_dir() and p.name.startswith("SUIUSDT_2026-") and "2026-10-14" <= p.name.split("_")[1] <= "2026-12-12"
    ])
    print(f"[60d] train_shards={len(train_dirs)}, sui_60d_shards={len(sui_dirs)}", flush=True)

    ds = V3TrainDataset(train_dirs, seq_len=512, stride=512)
    loader = DataLoader(ds, batch_size=16, shuffle=True, drop_last=True, num_workers=2, pin_memory=True)
    print(f"[60d] train_windows={len(ds):,}", flush=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    summary = {}
    for tier in args.tiers:
        torch.manual_seed(42)
        model = TickSSM4(make_l1_v4_config(tier)).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3 if tier == "nano" else 8e-4, weight_decay=1e-2)
        ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
        t0 = time.time()
        step = 0
        model.train()
        while step < args.steps:
            for batch in loader:
                if step >= args.steps:
                    break
                warm = max(int(0.05 * args.steps), 20)
                lr_base = 1e-3 if tier == "nano" else 8e-4
                cur_lr = lr_base * (step + 1) / warm if step < warm else lr_base * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warm) / max(args.steps - warm, 1))))
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr
                batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                opt.zero_grad(set_to_none=True)
                preds = model(batch["x_scalar"], batch["x_book"], batch["x_causal"], batch["har_raw"], batch["dt_sec"])
                loss, m = tickssm4_loss(preds, batch, ofi_weight=0.0, exec_weight=0.0)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                with torch.no_grad():
                    d_ema = min(0.995, (1.0 + step) / (10.0 + step))
                    for k, v in model.state_dict().items():
                        if v.is_floating_point():
                            ema[k].mul_(d_ema).add_(v.detach(), alpha=1.0 - d_ema)
                        else:
                            ema[k].copy_(v)
                step += 1
                if step % 500 == 0 or step == args.steps:
                    print(f"[60d {tier}] step {step}/{args.steps} ({time.time()-t0:.1f}s) loss={m['total']:.3f} ql={m['qlike']:.3f} ret={m['ret']:.3f}", flush=True)

        model.load_state_dict(ema)
        torch.save({"tier": tier, "params": model.count_parameters(), "config": model.config.to_dict(), "state_dict": model.state_dict()}, args.out_dir / f"tickssm4_{tier}_l1_best.pt")
        res = eval_60day_sui(model, sui_dirs, device)
        res["params"] = model.count_parameters()
        summary[tier] = res
        print(f"[60d {tier}] RESULT: {json.dumps(res, indent=2)}", flush=True)

    (args.out_dir / "classic_60day_sui_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
