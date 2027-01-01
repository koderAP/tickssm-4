"""Unified training & OOT benchmarking script for TickSSM 4 and matched L2 baselines."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from tickssm4.baselines import DeepLOBGRU, HARL2Baseline, LightGBML2Baseline, LOBTransformer
from tickssm4.data import L2BinaryShard, L2WindowDataset
from tickssm4.eval import (
    evaluate_predictions_on_shards,
    non_overlapping_bucket_indices,
    predict_neural_on_shard,
)
from tickssm4.model import (
    TickSSM4,
    base_v4_preset,
    micro_v4_preset,
    nano_v4_preset,
    tickssm4_loss,
)
from tickssm4.quant import set_qat_mode
from tickssm4.schema import N_HORIZONS


def build_model(arch: str) -> torch.nn.Module:
    if arch == "nano_v4":
        return TickSSM4(nano_v4_preset())
    if arch == "micro_v4":
        return TickSSM4(micro_v4_preset())
    if arch == "base_v4":
        return TickSSM4(base_v4_preset())
    if arch == "v3_l1_ablation":
        cfg = micro_v4_preset()
        cfg.use_l2_book = False
        cfg.use_har_anchor = False
        cfg.use_feature_skip = False
        return TickSSM4(cfg)
    if arch == "deeplob_gru":
        return DeepLOBGRU(d_lob=32, d_model=144, n_layers=2, dropout=0.05, use_lob_delta=False)
    if arch == "deeplob_gru_fair":
        return DeepLOBGRU(d_lob=32, d_model=144, n_layers=2, dropout=0.05, use_lob_delta=True)
    if arch == "lob_transformer":
        return LOBTransformer(d_lob=32, d_model=128, n_layers=2, n_heads=4, mlp_ratio=2.0, dropout=0.05, window=512, use_lob_delta=True)
    # True 1-factor controlled ablations on Nano (holding all else identical, a_min=1e-3)
    if arch.startswith("nano_abl_"):
        cfg = nano_v4_preset()
        cfg.a_min = 1e-3
        if arch == "nano_abl_no_complex":
            cfg.use_complex_modes = False
        elif arch == "nano_abl_unbounded":
            cfg.use_bounded_drive = False
        elif arch == "nano_abl_no_gru":
            cfg.use_hybrid_gru = False
        elif arch == "nano_abl_no_delta":
            cfg.use_lob_delta = False
        elif arch == "nano_abl_no_har":
            cfg.use_har_anchor = False
        else:
            raise ValueError(f"Unknown ablation arch: {arch}")
        return TickSSM4(cfg)
    raise ValueError(f"Unknown arch: {arch}")


def train_neural(
    arch: str,
    train_shards: list[Path],
    val_shards: list[Path],
    test_shards: list[Path],
    out_dir: Path,
    steps: int = 3000,
    batch_size: int = 32,
    seq_len: int = 512,
    lr: float = 1e-3,
    qat_start_frac: float = 0.7,
    seed: int = 42,
    eval_max_events: int = 0,
    init_ckpt: Path | None = None,
    save_name: str | None = None,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds = L2WindowDataset(train_shards, seq_len=seq_len, stride=seq_len // 2)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=2, pin_memory=True)

    model = build_model(arch).to(device)
    if init_ckpt is not None:
        ck = torch.load(init_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["state_dict"])
        print(f"[{arch}] initialized weights from {init_ckpt}", flush=True)
    n_params = model.count_parameters()
    tag = save_name or arch
    print(f"[{tag}] params={n_params:,}, train_windows={len(ds):,}, device={device}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    qat_step = int(steps * qat_start_frac)
    qat_on = False

    # Exponential Moving Average (EMA) of weights for rock-solid OOT generalization
    ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    ema_decay = 0.995

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    step = 0
    running_loss = 0.0
    model.train()

    while step < steps:
        for batch in loader:
            if step >= steps:
                break
            if not qat_on and qat_start_frac < 1.0 and step >= qat_step and isinstance(model, TickSSM4):
                n_q = set_qat_mode(model, True)
                qat_on = True
                print(f"[{arch}] step={step}: enabled STE INT8 QAT on {n_q} layers", flush=True)

            # Cosine LR with 5% linear warmup
            warm = max(int(0.05 * steps), 20)
            if step < warm:
                cur_lr = lr * (step + 1) / warm
            else:
                prog = (step - warm) / max(steps - warm, 1)
                cur_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            opt.zero_grad(set_to_none=True)
            preds = model(
                batch["x_scalar"],
                batch["x_book"],
                batch["x_causal"],
                batch["har_raw"],
                batch["dt_sec"],
            )
            loss, m = tickssm4_loss(preds, batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            # Update EMA weights
            with torch.no_grad():
                d_ema = min(ema_decay, (1.0 + step) / (10.0 + step))
                for k, v in model.state_dict().items():
                    if v.is_floating_point():
                        ema_state[k].mul_(d_ema).add_(v.detach(), alpha=1.0 - d_ema)
                    else:
                        ema_state[k].copy_(v)

            running_loss = 0.95 * running_loss + 0.05 * m["total"] if step > 0 else m["total"]
            step += 1
            if step % 250 == 0 or step == steps:
                print(
                    f"[{arch}] step {step}/{steps} ({time.time()-t0:.1f}s) "
                    f"loss={running_loss:.4f} qlike={m['qlike']:.3f} logrv={m['logrv']:.3f} "
                    f"ret={m['ret']:.3f} exec={m['exec']:.3f} jmp={m['jump']:.3f}",
                    flush=True,
                )

    # Load EMA weights for final save & OOT evaluation
    model.load_state_dict(ema_state)
    ckpt = {
        "arch": tag,
        "params": n_params,
        "config": model.config.to_dict() if hasattr(model, "config") else {},
        "state_dict": model.state_dict(),
    }
    torch.save(ckpt, out_dir / f"{tag}_best.pt")

    # Evaluate on OOT test shards
    test_objs = [L2BinaryShard(p) for p in test_shards]
    preds_list = [predict_neural_on_shard(model, sh, device, max_events=eval_max_events) for sh in test_objs]
    metrics = evaluate_predictions_on_shards(test_objs, preds_list, horizons=(1, 2, 4))
    res = {"arch": tag, "params": n_params, "steps": steps, "qat": qat_on, "oot_metrics": metrics}
    (out_dir / f"{tag}_eval.json").write_text(json.dumps(res, indent=2))
    print(f"[{tag}] OOT results: {json.dumps(metrics, indent=2)}", flush=True)
    return res


def run_tabular_baselines(
    train_shards: list[Path],
    test_shards: list[Path],
    out_dir: Path,
    sample_stride: int = 25,
    eval_max_events: int = 0,
) -> dict:
    """Fit & evaluate HAR-L2 and LightGBM-L2 (74 features) on the exact same train/OOT shards."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tr_X, tr_har, tr_rv, tr_ret, tr_nl, tr_ns, tr_jmp, tr_vm = [], [], [], [], [], [], [], []
    for p in train_shards:
        sh = L2BinaryShard(p)
        idx = np.arange(0, len(sh), sample_stride)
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

    X_tr = np.concatenate(tr_X, axis=0)
    har_tr = np.concatenate(tr_har, axis=0)
    rv_tr = np.concatenate(tr_rv, axis=0)
    ret_tr = np.concatenate(tr_ret, axis=0)
    nl_tr = np.concatenate(tr_nl, axis=0)
    ns_tr = np.concatenate(tr_ns, axis=0)
    jmp_tr = np.concatenate(tr_jmp, axis=0)
    vm_tr = np.concatenate(tr_vm, axis=0)
    print(f"[tabular] fitted on {len(X_tr):,} sampled L2 rows ({X_tr.shape[1]} feats)", flush=True)

    har = HARL2Baseline()
    har.fit(har_tr, rv_tr, vm_tr)

    lgbm = LightGBML2Baseline(horizons=(1, 2, 4), n_estimators=250, num_leaves=31)
    lgbm.fit(X_tr, rv_tr, ret_tr, nl_tr, ns_tr, jmp_tr, vm_tr)

    test_objs = [L2BinaryShard(p) for p in test_shards]
    har_preds, lgbm_preds = [], []
    for sh in test_objs:
        n = len(sh) if eval_max_events <= 0 else min(len(sh), eval_max_events)
        cf = sh.causal_matrix(0, n)
        har_raw = np.column_stack([np.maximum(cf[:, 0:4], 1e-3), np.maximum(cf[:, 22:23], 1e-3), np.clip(cf[:, 23:24], 0.0, 1.0)])
        zeros = np.zeros((n, N_HORIZONS), dtype=np.float32)
        har_preds.append({
            "rv_bps": har.predict_rv(har_raw),
            "ret_bps": zeros,
            "net_long_bps": np.full((n, N_HORIZONS), -1.0, dtype=np.float32),
            "net_short_bps": np.full((n, N_HORIZONS), -1.0, dtype=np.float32),
            "jump_prob": zeros,
        })
        X_te = sh.tabular_matrix(0, n)
        lgbm_preds.append(lgbm.predict(X_te))

    res = {
        "har_l2": evaluate_predictions_on_shards(test_objs, har_preds, horizons=(1, 2, 4)),
        "lgbm_l2": evaluate_predictions_on_shards(test_objs, lgbm_preds, horizons=(1, 2, 4)),
    }
    (out_dir / "tabular_baselines_eval.json").write_text(json.dumps(res, indent=2))
    print(f"[tabular] OOT results: {json.dumps(res, indent=2)}", flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--arch",
        required=True,
        choices=[
            "nano_v4", "micro_v4", "base_v4", "v3_l1_ablation",
            "deeplob_gru", "deeplob_gru_fair", "lob_transformer", "tabular",
            "nano_abl_no_complex", "nano_abl_unbounded", "nano_abl_no_gru",
            "nano_abl_no_delta", "nano_abl_no_har",
        ],
    )
    ap.add_argument("--train-shards", nargs="+", type=Path, required=True)
    ap.add_argument("--val-shards", nargs="+", type=Path, default=[])
    ap.add_argument("--test-shards", nargs="+", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("results/run1"))
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--qat-start-frac", type=float, default=1.1, help=">=1.0 disables QAT (FP32); e.g. 0.7 enables STE INT8 QAT")
    ap.add_argument("--init-ckpt", type=Path, default=None, help="Optional FP32 checkpoint to warm-start / QAT fine-tune")
    ap.add_argument("--save-name", type=str, default=None, help="Optional output prefix (defaults to --arch)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-max-events", type=int, default=0)
    args = ap.parse_args()

    if args.arch == "tabular":
        run_tabular_baselines(args.train_shards, args.test_shards, args.out_dir, eval_max_events=args.eval_max_events)
    else:
        train_neural(
            arch=args.arch,
            train_shards=args.train_shards,
            val_shards=args.val_shards,
            test_shards=args.test_shards,
            out_dir=args.out_dir,
            steps=args.steps,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            lr=args.lr,
            qat_start_frac=args.qat_start_frac,
            seed=args.seed,
            eval_max_events=args.eval_max_events,
            init_ckpt=args.init_ckpt,
            save_name=args.save_name,
        )


if __name__ == "__main__":
    main()
