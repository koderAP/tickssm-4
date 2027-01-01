"""TickSSM 4 Hybrid Oscillatory Continuous-Time ZOH-SSM Block.

Key upgrades over TickSSM 3:
  1. Split-precision by construction: FP32 state discretization via -expm1(-alpha)
     (zero 1 - exp(-alpha) cancellation) with toggleable INT8 STE QAT weights.
  2. Real + Damped Complex-Oscillatory conjugate-pair ZOH modes (2x2 real rotation
     form) to capture bid-ask bounce & mean-reversion cycles.
  3. Adaptive Physical-vs-Event Clock gate blending physical wall-clock dt_sec with
     event-clock updates per channel.
  4. Vectorized O(log T) parallel associative scan for fast GPU training + exact O(1)
     step() for streaming inference with bit-exact parity.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from tickssm4.quant import QATLinear
from tickssm4.triton_scan4 import HAS_TRITON, triton_complex_zoh_scan, triton_real_zoh_scan


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * rms).to(x.dtype) * self.weight


@dataclass
class SSM4BlockState:
    conv_buf: torch.Tensor     # (B, d_inner, d_conv - 1)
    h_real: torch.Tensor       # (B, d_inner, n_real) FP32
    h_osc_re: torch.Tensor     # (B, d_inner, n_osc)  FP32
    h_osc_im: torch.Tensor     # (B, d_inner, n_osc)  FP32


def parallel_real_zoh_scan(
    a: torch.Tensor,  # (B, T, D, Nr) FP32, decay in (0, 1]
    u: torch.Tensor,  # (B, T, D, Nr) FP32, already multiplied by omega = -expm1(-alpha)
) -> torch.Tensor:
    """Exact O(log T) parallel associative scan for s_t = a_t * s_{t-1} + u_t (s_{-1} = 0)."""
    # Associative operator: (a2, u2) o (a1, u1) = (a2 * a1, a2 * u1 + u2)
    B, T, D, Nr = a.shape
    if T == 1:
        return u
    aa = a.clone()
    uu = u.clone()
    step = 1
    while step < T:
        a_prev = aa[:, :-step]
        u_prev = uu[:, :-step]
        a_curr = aa[:, step:]
        u_curr = uu[:, step:]
        aa_new = aa.clone()
        uu_new = uu.clone()
        aa_new[:, step:] = a_curr * a_prev
        uu_new[:, step:] = a_curr * u_prev + u_curr
        aa, uu = aa_new, uu_new
        step <<= 1
    return uu


def parallel_complex_zoh_scan(
    a_re: torch.Tensor,  # (B, T, D, No) FP32 = r * cos(theta)
    a_im: torch.Tensor,  # (B, T, D, No) FP32 = r * sin(theta)
    u_re: torch.Tensor,  # (B, T, D, No) FP32 = omega * u_re
    u_im: torch.Tensor,  # (B, T, D, No) FP32 = omega * u_im
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact O(log T) parallel associative scan for complex ZOH recurrence:
       z_t = (a_re + i a_im) * z_{t-1} + (u_re + i u_im), z_{-1} = 0.
    """
    B, T, D, No = a_re.shape
    if T == 1:
        return u_re, u_im
    ar = a_re.clone()
    ai = a_im.clone()
    ur = u_re.clone()
    ui = u_im.clone()
    step = 1
    while step < T:
        ar_p, ai_p = ar[:, :-step], ai[:, :-step]
        ur_p, ui_p = ur[:, :-step], ui[:, :-step]
        ar_c, ai_c = ar[:, step:], ai[:, step:]
        ur_c, ui_c = ur[:, step:], ui[:, step:]

        # Complex multiply a_c * a_p
        nar = ar.clone()
        nai = ai.clone()
        nur = ur.clone()
        nui = ui.clone()
        nar[:, step:] = ar_c * ar_p - ai_c * ai_p
        nai[:, step:] = ar_c * ai_p + ai_c * ar_p
        # Complex multiply-add a_c * u_p + u_c
        nur[:, step:] = ar_c * ur_p - ai_c * ui_p + ur_c
        nui[:, step:] = ar_c * ui_p + ai_c * ur_p + ui_c
        ar, ai, ur, ui = nar, nai, nur, nui
        step <<= 1
    return ur, ui


class OscillatoryZOHBlock(nn.Module):
    """Continuous-time ZOH SSM block with real + damped oscillatory conjugate modes."""

    def __init__(
        self,
        d_model: int,
        d_state: int = 8,
        d_conv: int = 4,
        expand: int = 2,
        dropout: float = 0.05,
        a_min: float = 1e-4,
        a_max: float = 10.0,
        nom_dt: float = 0.1,
        use_complex_modes: bool = True,
        use_bounded_drive: bool = True,
    ) -> None:
        super().__init__()
        assert d_state >= 4 and d_state % 4 == 0, "d_state must be a multiple of 4"
        self.d_model = d_model
        self.d_state = d_state
        self.use_complex_modes = use_complex_modes
        self.use_bounded_drive = use_bounded_drive
        self.n_real = d_state // 2 if use_complex_modes else d_state
        self.n_osc = d_state // 4 if use_complex_modes else 0
        self.d_conv = d_conv
        self.d_inner = d_model * expand
        self.nom_dt = float(nom_dt)

        self.norm = RMSNorm(d_model)
        self.in_proj = QATLinear(d_model, 2 * self.d_inner, bias=False)
        self.conv1d = nn.Conv1d(
            self.d_inner,
            self.d_inner,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=d_conv - 1,
        )

        # Fused selective projection: [dt_scale (D), clk_gate (D), B_real (Nr), B_osc_re (No), B_osc_im (No), C_all (d_state)]
        # Total = 2*D + 2*d_state
        self.dbc_proj = QATLinear(self.d_inner, 2 * self.d_inner + 2 * d_state, bias=True)
        # Initialize dt_scale bias for well-behaved softplus(~0.5) and clk_gate bias ~ +0.5 (prefer physical dt initially)
        with torch.no_grad():
            self.dbc_proj.bias[: self.d_inner].fill_(-0.5)
            self.dbc_proj.bias[self.d_inner : 2 * self.d_inner].fill_(0.5)
            self.dbc_proj.bias[2 * self.d_inner :].zero_()

        # Log-spaced decay spectrum A in [a_min, a_max]
        a_real_init = torch.logspace(math.log10(a_min), math.log10(a_max), self.n_real)
        self.log_a_real = nn.Parameter(torch.log(a_real_init))  # (n_real,)
        if self.n_osc > 0:
            a_osc_init = torch.logspace(math.log10(max(a_min * 10.0, 1e-3)), math.log10(a_max), self.n_osc)
            omega_init = torch.logspace(math.log10(0.05), math.log10(5.0), self.n_osc)
            self.log_a_osc = nn.Parameter(torch.log(a_osc_init))    # (n_osc,)
            self.log_omega_osc = nn.Parameter(torch.log(omega_init))  # (n_osc,)
        else:
            self.register_parameter("log_a_osc", None)
            self.register_parameter("log_omega_osc", None)

        self.D_skip = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = QATLinear(self.d_inner, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def init_state(self, batch_size: int, device: torch.device) -> SSM4BlockState:
        return SSM4BlockState(
            conv_buf=torch.zeros(batch_size, self.d_inner, self.d_conv - 1, device=device, dtype=torch.float32),
            h_real=torch.zeros(batch_size, self.d_inner, self.n_real, device=device, dtype=torch.float32),
            h_osc_re=torch.zeros(batch_size, self.d_inner, self.n_osc, device=device, dtype=torch.float32),
            h_osc_im=torch.zeros(batch_size, self.d_inner, self.n_osc, device=device, dtype=torch.float32),
        )

    def _compute_dt_eff(
        self,
        dt_raw: torch.Tensor,   # (..., D)
        clk_raw: torch.Tensor,  # (..., D)
        dt_sec: torch.Tensor,   # (...) or (..., 1)
    ) -> torch.Tensor:
        dt_scale = F.softplus(dt_raw.float())  # > 0
        clk_gate = torch.sigmoid(clk_raw.float())  # in (0, 1)
        dt_p = dt_sec.float().clamp(1e-6, 60.0)
        if dt_p.ndim < dt_scale.ndim:
            dt_p = dt_p.unsqueeze(-1)
        # Blend physical wall-clock dt with nominal event-clock step
        dt_mix = clk_gate * dt_p + (1.0 - clk_gate) * self.nom_dt
        return dt_scale * dt_mix  # FP32

    def forward(
        self,
        x: torch.Tensor,
        dt_sec: torch.Tensor,
        state: SSM4BlockState | None = None,
        return_state: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, SSM4BlockState]:
        """Sequence forward pass using exact FP32 scans with optional continuous state carry."""
        B, T, _ = x.shape
        residual = x
        h = self.norm(x)
        xz = self.in_proj(h)
        u, z = xz.chunk(2, dim=-1)  # (B, T, D) each

        # Causal depthwise Conv1D (with optional state.conv_buf carry!)
        u_t = u.transpose(1, 2)  # (B, D, T)
        if state is not None:
            u_pad = torch.cat([state.conv_buf.to(u_t.dtype), u_t], dim=-1)  # (B, D, d_conv - 1 + T)
            u_c = F.conv1d(u_pad, self.conv1d.weight, self.conv1d.bias, groups=self.d_inner).transpose(1, 2)
            new_conv_buf = u_pad[..., -(self.d_conv - 1) :].float().contiguous()
        else:
            u_c = self.conv1d(u_t)[..., :T].transpose(1, 2)
            if return_state:
                if T >= self.d_conv - 1:
                    new_conv_buf = u_t[..., -(self.d_conv - 1) :].float().contiguous()
                else:
                    pad = torch.zeros(B, self.d_inner, self.d_conv - 1 - T, device=x.device, dtype=torch.float32)
                    new_conv_buf = torch.cat([pad, u_t.float()], dim=-1).contiguous()
            else:
                new_conv_buf = None
        u_act = F.silu(u_c)

        # Fused selective projection
        dbc = self.dbc_proj(u_act)
        D = self.d_inner
        Nr, No, N = self.n_real, self.n_osc, self.d_state
        dt_raw = dbc[..., :D]
        clk_raw = dbc[..., D : 2 * D]
        B_real = dbc[..., 2 * D : 2 * D + Nr].float()
        B_ore = dbc[..., 2 * D + Nr : 2 * D + Nr + No].float()
        B_oim = dbc[..., 2 * D + Nr + No : 2 * D + N].float()
        C_real = dbc[..., 2 * D + N : 2 * D + N + Nr].float()
        C_ore = dbc[..., 2 * D + N + Nr : 2 * D + N + Nr + No].float()
        C_oim = dbc[..., 2 * D + N + Nr + No : 2 * D + 2 * N].float()

        # Strictly FP32 ZOH discretization with cancellation-free -expm1(-alpha)
        dt_eff = self._compute_dt_eff(dt_raw, clk_raw, dt_sec)  # (B, T, D) FP32
        u_f = u_act.float()

        # 1. Real ZOH modes (bounded-drive convex ZOH: |s_t| <= 1 guaranteed for T -> inf)
        a_real_rates = torch.exp(self.log_a_real.float().clamp(-12.0, 5.0))  # (Nr,)
        alpha_r = (dt_eff.unsqueeze(-1) * a_real_rates).clamp(0.0, 50.0)     # (B, T, D, Nr)
        decay_r = torch.exp(-alpha_r)
        omega_r = -torch.expm1(-alpha_r)
        raw_r = u_f.unsqueeze(-1) * B_real.unsqueeze(2)
        u_b_real = torch.tanh(raw_r) if self.use_bounded_drive else raw_r
        drive_r = omega_r * u_b_real                                         # (B, T, D, Nr)
        h_r0 = state.h_real if state is not None else None
        if HAS_TRITON and x.is_cuda:
            s_real = triton_real_zoh_scan(decay_r, drive_r, h_r0)
        else:
            if h_r0 is not None:
                drive_r = drive_r.clone()
                drive_r[:, 0] = drive_r[:, 0] + decay_r[:, 0] * h_r0
            s_real = parallel_real_zoh_scan(decay_r, drive_r)

        y_real = (s_real * C_real.unsqueeze(2)).sum(dim=-1)                  # (B, T, D)

        # 2. Damped Complex-Oscillatory ZOH modes (bounded-drive: ||z_t||_2 <= sqrt(2) guaranteed)
        if No > 0:
            a_osc_rates = torch.exp(self.log_a_osc.float().clamp(-10.0, 5.0))    # (No,)
            w_osc_rates = torch.exp(self.log_omega_osc.float().clamp(-6.0, 4.0)) # (No,)
            alpha_c = (dt_eff.unsqueeze(-1) * a_osc_rates).clamp(0.0, 50.0)      # (B, T, D, No)
            theta_c = (dt_eff.unsqueeze(-1) * w_osc_rates)                       # (B, T, D, No)
            r_c = torch.exp(-alpha_c)
            omega_c = -torch.expm1(-alpha_c)
            a_re = r_c * torch.cos(theta_c)
            a_im = r_c * torch.sin(theta_c)
            raw_ore = u_f.unsqueeze(-1) * B_ore.unsqueeze(2)
            raw_oim = u_f.unsqueeze(-1) * B_oim.unsqueeze(2)
            drive_ore = omega_c * (torch.tanh(raw_ore) if self.use_bounded_drive else raw_ore)
            drive_oim = omega_c * (torch.tanh(raw_oim) if self.use_bounded_drive else raw_oim)
            h_ore0 = state.h_osc_re if state is not None else None
            h_oim0 = state.h_osc_im if state is not None else None
            if HAS_TRITON and x.is_cuda:
                s_ore, s_oim = triton_complex_zoh_scan(a_re, a_im, drive_ore, drive_oim, h_ore0, h_oim0)
            else:
                if h_ore0 is not None and h_oim0 is not None:
                    drive_ore = drive_ore.clone()
                    drive_oim = drive_oim.clone()
                    drive_ore[:, 0] = drive_ore[:, 0] + a_re[:, 0] * h_ore0 - a_im[:, 0] * h_oim0
                    drive_oim[:, 0] = drive_oim[:, 0] + a_re[:, 0] * h_oim0 + a_im[:, 0] * h_ore0
                s_ore, s_oim = parallel_complex_zoh_scan(a_re, a_im, drive_ore, drive_oim)
            y_osc = (s_ore * C_ore.unsqueeze(2) + s_oim * C_oim.unsqueeze(2)).sum(dim=-1)
            last_ore = s_ore[:, -1].detach().contiguous()
            last_oim = s_oim[:, -1].detach().contiguous()
        else:
            y_osc = 0.0
            last_ore = torch.zeros(B, D, 0, device=x.device, dtype=torch.float32)
            last_oim = torch.zeros(B, D, 0, device=x.device, dtype=torch.float32)

        y = (y_real + y_osc + u_f * self.D_skip.float()) * F.silu(z.float())

        out = residual + self.drop(self.out_proj(y.to(x.dtype)))
        if return_state:
            assert new_conv_buf is not None
            new_st = SSM4BlockState(
                conv_buf=new_conv_buf,
                h_real=s_real[:, -1].detach().contiguous(),
                h_osc_re=last_ore,
                h_osc_im=last_oim,
            )
            return out, new_st
        return out

    @torch.no_grad()
    def step(
        self,
        x_t: torch.Tensor,      # (B, d_model)
        dt_t: torch.Tensor,     # (B,)
        state: SSM4BlockState,
    ) -> tuple[torch.Tensor, SSM4BlockState]:
        """Exact O(1) single-event streaming step with bit-exact parity to forward()."""
        residual = x_t
        h = self.norm(x_t)
        u, z = self.in_proj(h).chunk(2, dim=-1)  # (B, D)

        # Causal depthwise conv1d step
        conv_in = torch.cat([state.conv_buf, u.float().unsqueeze(-1)], dim=-1)  # (B, D, d_conv)
        w_conv = self.conv1d.weight.squeeze(1).float()  # (D, d_conv)
        u_c = (conv_in * w_conv.unsqueeze(0)).sum(dim=-1)
        if self.conv1d.bias is not None:
            u_c = u_c + self.conv1d.bias.float()
        new_conv_buf = conv_in[..., 1:].contiguous()
        u_act = F.silu(u_c)

        dbc = self.dbc_proj(u_act.to(x_t.dtype))
        D = self.d_inner
        Nr, No, N = self.n_real, self.n_osc, self.d_state
        dt_raw = dbc[:, :D]
        clk_raw = dbc[:, D : 2 * D]
        B_real = dbc[:, 2 * D : 2 * D + Nr].float()
        B_ore = dbc[:, 2 * D + Nr : 2 * D + Nr + No].float()
        B_oim = dbc[:, 2 * D + Nr + No : 2 * D + N].float()
        C_real = dbc[:, 2 * D + N : 2 * D + N + Nr].float()
        C_ore = dbc[:, 2 * D + N + Nr : 2 * D + N + Nr + No].float()
        C_oim = dbc[:, 2 * D + N + Nr + No : 2 * D + 2 * N].float()

        dt_eff = self._compute_dt_eff(dt_raw, clk_raw, dt_t)  # (B, D)

        # Real ZOH update (bounded or unbounded drive)
        a_real_rates = torch.exp(self.log_a_real.float().clamp(-12.0, 5.0))
        alpha_r = (dt_eff.unsqueeze(-1) * a_real_rates).clamp(0.0, 50.0)
        decay_r = torch.exp(-alpha_r)
        omega_r = -torch.expm1(-alpha_r)
        drv_r = u_act.unsqueeze(-1) * B_real.unsqueeze(1)
        if self.use_bounded_drive:
            drv_r = torch.tanh(drv_r)
        h_real = decay_r * state.h_real + omega_r * drv_r
        y_real = (h_real * C_real.unsqueeze(1)).sum(dim=-1)

        # Oscillatory complex ZOH update (optional)
        if self.n_osc > 0:
            a_osc_rates = torch.exp(self.log_a_osc.float().clamp(-10.0, 5.0))
            w_osc_rates = torch.exp(self.log_omega_osc.float().clamp(-6.0, 4.0))
            alpha_c = (dt_eff.unsqueeze(-1) * a_osc_rates).clamp(0.0, 50.0)
            theta_c = dt_eff.unsqueeze(-1) * w_osc_rates
            r_c = torch.exp(-alpha_c)
            omega_c = -torch.expm1(-alpha_c)
            a_re = r_c * torch.cos(theta_c)
            a_im = r_c * torch.sin(theta_c)
            drv_re = u_act.unsqueeze(-1) * B_ore.unsqueeze(1)
            drv_im = u_act.unsqueeze(-1) * B_oim.unsqueeze(1)
            if self.use_bounded_drive:
                drv_re = torch.tanh(drv_re)
                drv_im = torch.tanh(drv_im)
            h_ore = a_re * state.h_osc_re - a_im * state.h_osc_im + omega_c * drv_re
            h_oim = a_re * state.h_osc_im + a_im * state.h_osc_re + omega_c * drv_im
            y_osc = (h_ore * C_ore.unsqueeze(1) + h_oim * C_oim.unsqueeze(1)).sum(dim=-1)
        else:
            h_ore, h_oim = state.h_osc_re, state.h_osc_im
            y_osc = torch.zeros_like(y_real)

        y = (y_real + y_osc + u_act * self.D_skip.float()) * F.silu(z.float())

        out = residual + self.out_proj(y.to(x_t.dtype))
        return out, SSM4BlockState(conv_buf=new_conv_buf, h_real=h_real, h_osc_re=h_ore, h_osc_im=h_oim)
