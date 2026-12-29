"""Clean PyTorch + Fused Triton CPU & GPU latency/throughput benchmark for TickSSM 4 family.

Measures:
  1. Single-event streaming step() latency (p50/p95/p99, ticks/s) at B=1 on CPU & GPU
  2. Batched streaming step() throughput at B in {1, 16, 64, 256} on GPU
  3. Sequence scan throughput (B=32, T=512): Fused Triton Real+Complex ZOH vs. Pure PyTorch scan
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from tickssm4.baselines import DeepLOBGRU
from tickssm4.model import TickSSM4, base_v4_preset, micro_v4_preset, nano_v4_preset
from tickssm4.ssm4 import parallel_complex_zoh_scan, parallel_real_zoh_scan
from tickssm4.triton_scan4 import HAS_TRITON, triton_complex_zoh_scan, triton_real_zoh_scan


def bench_step_latency(model: torch.nn.Module, device: torch.device, batch_size: int = 1, warmup: int = 30, iters: int = 300) -> dict:
    model.eval()
    x_sc = torch.randn(batch_size, 34, device=device)
    x_bk = torch.randn(batch_size, 10, 4, device=device)
    x_cf = torch.randn(batch_size, 24, device=device)
    har = torch.rand(batch_size, 6, device=device) + 0.5
    dt = torch.full((batch_size,), 0.01, device=device)
    is_v4 = isinstance(model, TickSSM4)
    states = model.init_states(batch_size, device) if is_v4 else None
    gru_h = None

    with torch.no_grad():
        for _ in range(warmup):
            if is_v4:
                _, states = model.step(x_sc, x_bk, x_cf, har, dt, states)
            else:
                _, gru_h = model.forward_stateful(x_sc.unsqueeze(1), x_bk.unsqueeze(1), x_cf.unsqueeze(1), har.unsqueeze(1), dt.unsqueeze(1), h0=gru_h)
        if device.type == "cuda":
            torch.cuda.synchronize()

        lats_us = []
        for _ in range(iters):
            t0 = time.perf_counter()
            if is_v4:
                _, states = model.step(x_sc, x_bk, x_cf, har, dt, states)
            else:
                _, gru_h = model.forward_stateful(x_sc.unsqueeze(1), x_bk.unsqueeze(1), x_cf.unsqueeze(1), har.unsqueeze(1), dt.unsqueeze(1), h0=gru_h)
            if device.type == "cuda":
                torch.cuda.synchronize()
            lats_us.append((time.perf_counter() - t0) * 1e6)

    arr = np.sort(np.asarray(lats_us, dtype=np.float64))
    mean_us = float(np.mean(arr))
    return {
        "batch_size": batch_size,
        "p50_us": float(np.percentile(arr, 50)),
        "p95_us": float(np.percentile(arr, 95)),
        "p99_us": float(np.percentile(arr, 99)),
        "mean_us": mean_us,
        "us_per_tick": mean_us / batch_size,
        "ticks_per_sec": (batch_size * 1e6) / mean_us,
    }


def bench_triton_vs_pytorch_scan(device: torch.device, B: int = 32, T: int = 512, D: int = 192, Nr: int = 4, No: int = 2) -> dict:
    """Measure Fused Triton Real+Complex ZOH scan vs. pure PyTorch O(log T) associative scan (fwd+bwd)."""
    if device.type != "cuda" or not HAS_TRITON:
        return {}
    a_r = (torch.rand(B, T, D, Nr, device=device) * 0.5 + 0.4).requires_grad_(True)
    u_r = torch.randn(B, T, D, Nr, device=device, requires_grad=True)
    a_re = (torch.rand(B, T, D, No, device=device) * 0.5 + 0.4).requires_grad_(True)
    a_im = ((torch.rand(B, T, D, No, device=device) - 0.5) * 0.3).requires_grad_(True)
    u_re = torch.randn(B, T, D, No, device=device, requires_grad=True)
    u_im = torch.randn(B, T, D, No, device=device, requires_grad=True)

    def _time_fn(fn, iters: int = 20) -> float:
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1e3 / iters  # ms

    def pt_fwd_bwd():
        sr = parallel_real_zoh_scan(a_r, u_r)
        ore, oim = parallel_complex_zoh_scan(a_re, a_im, u_re, u_im)
        (sr.sum() + ore.sum() + oim.sum()).backward()
        for t in (a_r, u_r, a_re, a_im, u_re, u_im):
            t.grad = None

    def tr_fwd_bwd():
        sr = triton_real_zoh_scan(a_r, u_r)
        ore, oim = triton_complex_zoh_scan(a_re, a_im, u_re, u_im)
        (sr.sum() + ore.sum() + oim.sum()).backward()
        for t in (a_r, u_r, a_re, a_im, u_re, u_im):
            t.grad = None

    pt_ms = _time_fn(pt_fwd_bwd, iters=10)
    tr_ms = _time_fn(tr_fwd_bwd, iters=20)
    return {
        "shape": f"B={B}, T={T}, D={D}, Nr={Nr}, No={No}",
        "pytorch_fwd_bwd_ms": pt_ms,
        "triton_fwd_bwd_ms": tr_ms,
        "speedup_x": pt_ms / max(tr_ms, 1e-6),
        "triton_ticks_per_sec": (B * T * 1e3) / tr_ms,
    }


def bench_batched_sequence_gpu(model: TickSSM4, device: torch.device, B: int = 32, T: int = 512) -> dict:
    """Measure full TickSSM 4 forward inference throughput on GPU with Fused Triton scan."""
    model.eval()
    x_sc = torch.randn(B, T, 34, device=device)
    x_bk = torch.randn(B, T, 10, 4, device=device)
    x_cf = torch.randn(B, T, 24, device=device)
    har = torch.rand(B, T, 6, device=device) + 0.5
    dt = torch.full((B, T), 0.01, device=device)
    with torch.no_grad():
        for _ in range(5):
            model(x_sc, x_bk, x_cf, har, dt)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        iters = 30
        for _ in range(iters):
            model(x_sc, x_bk, x_cf, har, dt)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1e3 / iters
    return {
        "B": B,
        "T": T,
        "ms_per_batch": ms,
        "us_per_tick": (ms * 1e3) / (B * T),
        "ticks_per_sec": (B * T * 1e3) / ms,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    if args.device == "cpu":
        torch.set_num_threads(args.threads)
    device = torch.device(args.device)

    models = {
        "nano_v4": TickSSM4(nano_v4_preset()).to(device).eval(),
        "micro_v4": TickSSM4(micro_v4_preset()).to(device).eval(),
        "base_v4": TickSSM4(base_v4_preset()).to(device).eval(),
        "deeplob_gru": DeepLOBGRU(d_lob=32, d_model=144, n_layers=2, dropout=0.05).to(device).eval(),
    }

    res: dict = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "device": args.device,
        "gpu_name": torch.cuda.get_device_name(0) if args.device == "cuda" else None,
        "threads": args.threads,
        "step_b1": {},
        "step_batched_gpu": {},
        "triton_seq_gpu": {},
    }

    for name, m in models.items():
        r1 = bench_step_latency(m, device, batch_size=1, warmup=20, iters=200)
        r1["params"] = m.count_parameters()
        res["step_b1"][name] = r1
        print(f"[{args.device} B=1 {name:12s}] p50={r1['p50_us']:.1f} us, p99={r1['p99_us']:.1f} us ({r1['ticks_per_sec']:.0f} ticks/s)", flush=True)

        if args.device == "cuda":
            res["step_batched_gpu"][name] = {}
            for B in (16, 64, 256):
                rb = bench_step_latency(m, device, batch_size=B, warmup=15, iters=100)
                res["step_batched_gpu"][name][str(B)] = rb
                print(f"  [cuda B={B:3d} {name:12s}] {rb['us_per_tick']:.2f} us/tick ({rb['ticks_per_sec']:,.0f} ticks/s)", flush=True)
            if isinstance(m, TickSSM4):
                rs = bench_batched_sequence_gpu(m, device, B=32, T=512)
                res["triton_seq_gpu"][name] = rs
                print(f"  [cuda seq32x512 {name:8s}] {rs['ms_per_batch']:.2f} ms -> {rs['us_per_tick']:.2f} us/tick ({rs['ticks_per_sec']:,.0f} ticks/s)", flush=True)

    if args.device == "cuda":
        res["triton_vs_pytorch_scan"] = bench_triton_vs_pytorch_scan(device)
        print(f"[triton vs pytorch scan] {json.dumps(res['triton_vs_pytorch_scan'], indent=2)}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2))
    print(f"[bench] saved {args.out}")


if __name__ == "__main__":
    main()
