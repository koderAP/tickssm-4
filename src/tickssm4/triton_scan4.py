"""Fused Triton forward & exact backward kernels for TickSSM 4 Real + Complex Oscillatory ZOH scans.

Supports optional initial state (h_init) so long shards can be evaluated continuously
in GPU chunks with zero state resets.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _real_scan_fwd_kernel(
        a_ptr, u_ptr, h_init_ptr, out_ptr,
        T: tl.constexpr, DN: tl.constexpr, HAS_INIT: tl.constexpr, BLOCK_C: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_c = tl.program_id(1)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask = c_offs < DN
        base = pid_b * T * DN + c_offs
        if HAS_INIT:
            h = tl.load(h_init_ptr + pid_b * DN + c_offs, mask=mask, other=0.0).to(tl.float32)
        else:
            h = tl.zeros((BLOCK_C,), dtype=tl.float32)
        for t in range(T):
            off = base + t * DN
            a_t = tl.load(a_ptr + off, mask=mask, other=0.0).to(tl.float32)
            u_t = tl.load(u_ptr + off, mask=mask, other=0.0).to(tl.float32)
            h = a_t * h + u_t
            tl.store(out_ptr + off, h, mask=mask)

    @triton.jit
    def _real_scan_bwd_kernel(
        a_ptr, h_ptr, h_init_ptr, go_ptr, ga_ptr, gu_ptr, gh0_ptr,
        T: tl.constexpr, DN: tl.constexpr, HAS_INIT: tl.constexpr, BLOCK_C: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_c = tl.program_id(1)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask = c_offs < DN
        base = pid_b * T * DN + c_offs
        g = tl.zeros((BLOCK_C,), dtype=tl.float32)
        a_next = tl.zeros((BLOCK_C,), dtype=tl.float32)
        for rev_i in range(T):
            t = T - 1 - rev_i
            off = base + t * DN
            go_t = tl.load(go_ptr + off, mask=mask, other=0.0).to(tl.float32)
            g = go_t + a_next * g
            tl.store(gu_ptr + off, g, mask=mask)
            if t > 0:
                h_prev = tl.load(h_ptr + base + (t - 1) * DN, mask=mask, other=0.0).to(tl.float32)
            elif HAS_INIT:
                h_prev = tl.load(h_init_ptr + pid_b * DN + c_offs, mask=mask, other=0.0).to(tl.float32)
            else:
                h_prev = tl.zeros((BLOCK_C,), dtype=tl.float32)
            tl.store(ga_ptr + off, g * h_prev, mask=mask)
            a_next = tl.load(a_ptr + off, mask=mask, other=0.0).to(tl.float32)
        if HAS_INIT:
            tl.store(gh0_ptr + pid_b * DN + c_offs, a_next * g, mask=mask)

    @triton.jit
    def _complex_scan_fwd_kernel(
        ar_ptr, ai_ptr, ur_ptr, ui_ptr, hr0_ptr, hi0_ptr, or_ptr, oi_ptr,
        T: tl.constexpr, DN: tl.constexpr, HAS_INIT: tl.constexpr, BLOCK_C: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_c = tl.program_id(1)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask = c_offs < DN
        base = pid_b * T * DN + c_offs
        if HAS_INIT:
            hr = tl.load(hr0_ptr + pid_b * DN + c_offs, mask=mask, other=0.0).to(tl.float32)
            hi = tl.load(hi0_ptr + pid_b * DN + c_offs, mask=mask, other=0.0).to(tl.float32)
        else:
            hr = tl.zeros((BLOCK_C,), dtype=tl.float32)
            hi = tl.zeros((BLOCK_C,), dtype=tl.float32)
        for t in range(T):
            off = base + t * DN
            ar = tl.load(ar_ptr + off, mask=mask, other=0.0).to(tl.float32)
            ai = tl.load(ai_ptr + off, mask=mask, other=0.0).to(tl.float32)
            ur = tl.load(ur_ptr + off, mask=mask, other=0.0).to(tl.float32)
            ui = tl.load(ui_ptr + off, mask=mask, other=0.0).to(tl.float32)
            nhr = ar * hr - ai * hi + ur
            nhi = ar * hi + ai * hr + ui
            hr = nhr
            hi = nhi
            tl.store(or_ptr + off, hr, mask=mask)
            tl.store(oi_ptr + off, hi, mask=mask)

    @triton.jit
    def _complex_scan_bwd_kernel(
        ar_ptr, ai_ptr, hr_ptr, hi_ptr, hr0_ptr, hi0_ptr, gor_ptr, goi_ptr,
        gar_ptr, gai_ptr, gur_ptr, gui_ptr, ghr0_ptr, ghi0_ptr,
        T: tl.constexpr, DN: tl.constexpr, HAS_INIT: tl.constexpr, BLOCK_C: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_c = tl.program_id(1)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask = c_offs < DN
        base = pid_b * T * DN + c_offs
        gr = tl.zeros((BLOCK_C,), dtype=tl.float32)
        gi = tl.zeros((BLOCK_C,), dtype=tl.float32)
        ar_next = tl.zeros((BLOCK_C,), dtype=tl.float32)
        ai_next = tl.zeros((BLOCK_C,), dtype=tl.float32)
        for rev_i in range(T):
            t = T - 1 - rev_i
            off = base + t * DN
            gor = tl.load(gor_ptr + off, mask=mask, other=0.0).to(tl.float32)
            goi = tl.load(goi_ptr + off, mask=mask, other=0.0).to(tl.float32)
            ngr = gor + ar_next * gr + ai_next * gi
            ngi = goi - ai_next * gr + ar_next * gi
            gr = ngr
            gi = ngi
            tl.store(gur_ptr + off, gr, mask=mask)
            tl.store(gui_ptr + off, gi, mask=mask)
            if t > 0:
                hr_p = tl.load(hr_ptr + base + (t - 1) * DN, mask=mask, other=0.0).to(tl.float32)
                hi_p = tl.load(hi_ptr + base + (t - 1) * DN, mask=mask, other=0.0).to(tl.float32)
            elif HAS_INIT:
                hr_p = tl.load(hr0_ptr + pid_b * DN + c_offs, mask=mask, other=0.0).to(tl.float32)
                hi_p = tl.load(hi0_ptr + pid_b * DN + c_offs, mask=mask, other=0.0).to(tl.float32)
            else:
                hr_p = tl.zeros((BLOCK_C,), dtype=tl.float32)
                hi_p = tl.zeros((BLOCK_C,), dtype=tl.float32)
            tl.store(gar_ptr + off, gr * hr_p + gi * hi_p, mask=mask)
            tl.store(gai_ptr + off, -gr * hi_p + gi * hr_p, mask=mask)
            ar_next = tl.load(ar_ptr + off, mask=mask, other=0.0).to(tl.float32)
            ai_next = tl.load(ai_ptr + off, mask=mask, other=0.0).to(tl.float32)
        if HAS_INIT:
            tl.store(ghr0_ptr + pid_b * DN + c_offs, ar_next * gr + ai_next * gi, mask=mask)
            tl.store(ghi0_ptr + pid_b * DN + c_offs, -ai_next * gr + ar_next * gi, mask=mask)

    class _TritonRealZOHScan(torch.autograd.Function):
        @staticmethod
        def forward(ctx, a: torch.Tensor, u: torch.Tensor, h_init: torch.Tensor | None) -> torch.Tensor:
            B, T, D, N = a.shape
            DN = D * N
            a_f = a.contiguous().float()
            u_f = u.contiguous().float()
            has_init = h_init is not None
            h0_f = h_init.contiguous().float() if has_init else a_f.new_empty(1)
            out_f = torch.empty_like(u_f)
            BLOCK_C = 128
            grid = (B, triton.cdiv(DN, BLOCK_C))
            _real_scan_fwd_kernel[grid](a_f, u_f, h0_f, out_f, T=T, DN=DN, HAS_INIT=has_init, BLOCK_C=BLOCK_C, num_warps=4)
            ctx.save_for_backward(a_f, out_f, h0_f if has_init else torch.empty(0, device=a.device))
            ctx.has_init = has_init
            return out_f

        @staticmethod
        def backward(ctx, go: torch.Tensor):
            a_f, out_f, h0_f = ctx.saved_tensors
            has_init = ctx.has_init
            B, T, D, N = a_f.shape
            DN = D * N
            go_f = go.contiguous().float()
            ga = torch.empty_like(a_f)
            gu = torch.empty_like(a_f)
            gh0 = torch.empty((B, D, N), device=a_f.device, dtype=torch.float32) if has_init else a_f.new_empty(1)
            BLOCK_C = 128
            grid = (B, triton.cdiv(DN, BLOCK_C))
            _real_scan_bwd_kernel[grid](a_f, out_f, h0_f, go_f, ga, gu, gh0, T=T, DN=DN, HAS_INIT=has_init, BLOCK_C=BLOCK_C, num_warps=4)
            return ga, gu, (gh0 if has_init else None)

    class _TritonComplexZOHScan(torch.autograd.Function):
        @staticmethod
        def forward(ctx, ar: torch.Tensor, ai: torch.Tensor, ur: torch.Tensor, ui: torch.Tensor, hr0: torch.Tensor | None, hi0: torch.Tensor | None):
            B, T, D, N = ar.shape
            DN = D * N
            ar_f = ar.contiguous().float()
            ai_f = ai.contiguous().float()
            ur_f = ur.contiguous().float()
            ui_f = ui.contiguous().float()
            has_init = hr0 is not None and hi0 is not None
            hr0_f = hr0.contiguous().float() if has_init else ar_f.new_empty(1)
            hi0_f = hi0.contiguous().float() if has_init else ar_f.new_empty(1)
            or_f = torch.empty_like(ur_f)
            oi_f = torch.empty_like(ui_f)
            BLOCK_C = 128
            grid = (B, triton.cdiv(DN, BLOCK_C))
            _complex_scan_fwd_kernel[grid](
                ar_f, ai_f, ur_f, ui_f, hr0_f, hi0_f, or_f, oi_f,
                T=T, DN=DN, HAS_INIT=has_init, BLOCK_C=BLOCK_C, num_warps=4,
            )
            ctx.save_for_backward(ar_f, ai_f, or_f, oi_f, hr0_f if has_init else torch.empty(0, device=ar.device), hi0_f if has_init else torch.empty(0, device=ar.device))
            ctx.has_init = has_init
            return or_f, oi_f

        @staticmethod
        def backward(ctx, gor: torch.Tensor, goi: torch.Tensor):
            ar_f, ai_f, or_f, oi_f, hr0_f, hi0_f = ctx.saved_tensors
            has_init = ctx.has_init
            B, T, D, N = ar_f.shape
            DN = D * N
            gor_f = gor.contiguous().float()
            goi_f = goi.contiguous().float()
            gar = torch.empty_like(ar_f)
            gai = torch.empty_like(ai_f)
            gur = torch.empty_like(ar_f)
            gui = torch.empty_like(ai_f)
            ghr0 = torch.empty((B, D, N), device=ar_f.device, dtype=torch.float32) if has_init else ar_f.new_empty(1)
            ghi0 = torch.empty((B, D, N), device=ar_f.device, dtype=torch.float32) if has_init else ar_f.new_empty(1)
            BLOCK_C = 128
            grid = (B, triton.cdiv(DN, BLOCK_C))
            _complex_scan_bwd_kernel[grid](
                ar_f, ai_f, or_f, oi_f, hr0_f, hi0_f, gor_f, goi_f,
                gar, gai, gur, gui, ghr0, ghi0,
                T=T, DN=DN, HAS_INIT=has_init, BLOCK_C=BLOCK_C, num_warps=4,
            )
            return gar, gai, gur, gui, (ghr0 if has_init else None), (ghi0 if has_init else None)


def triton_real_zoh_scan(a: torch.Tensor, u: torch.Tensor, h_init: torch.Tensor | None = None) -> torch.Tensor:
    return _TritonRealZOHScan.apply(a, u, h_init)


def triton_complex_zoh_scan(
    ar: torch.Tensor,
    ai: torch.Tensor,
    ur: torch.Tensor,
    ui: torch.Tensor,
    hr0: torch.Tensor | None = None,
    hi0: torch.Tensor | None = None,
):
    return _TritonComplexZOHScan.apply(ar, ai, ur, ui, hr0, hi0)
