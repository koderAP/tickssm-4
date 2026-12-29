"""Unit tests verifying TickSSM 4 forward/step exact parity, QAT, and gradient flow."""

from __future__ import annotations

import torch

from tickssm4.model import (
    TickSSM4,
    base_v4_preset,
    micro_v4_preset,
    nano_v4_preset,
    tickssm4_loss,
)
from tickssm4.quant import set_qat_mode
from tickssm4.schema import N_CAUSAL_DIMS, N_HORIZONS, N_LOB_LEVELS, N_TOTAL_SCALAR_DIMS


def _make_dummy_batch(B: int = 2, T: int = 32) -> dict[str, torch.Tensor]:
    torch.manual_seed(0)
    return {
        "x_scalar": torch.randn(B, T, N_TOTAL_SCALAR_DIMS),
        "x_book": torch.randn(B, T, N_LOB_LEVELS, 4),
        "x_causal": torch.randn(B, T, N_CAUSAL_DIMS),
        "har_raw": torch.cat([torch.rand(B, T, 5) * 5.0 + 0.5, torch.rand(B, T, 1)], dim=-1),
        "dt_sec": torch.exp(torch.randn(B, T) * 2.0 - 3.0).clamp(1e-5, 5.0),
        "spread_bps": torch.rand(B, T) * 2.0 + 0.1,
        "tgt_rv": torch.rand(B, T, N_HORIZONS) * 10.0 + 0.5,
        "tgt_ret": torch.randn(B, T, N_HORIZONS) * 5.0,
        "tgt_net_long": torch.randn(B, T, N_HORIZONS) * 5.0 - 0.5,
        "tgt_net_short": torch.randn(B, T, N_HORIZONS) * 5.0 - 0.5,
        "tgt_ofi": torch.tanh(torch.randn(B, T, N_HORIZONS)),
        "tgt_jump": (torch.rand(B, T, N_HORIZONS) > 0.92).float(),
        "valid_mask": torch.ones(B, T, N_HORIZONS),
    }


def test_presets_and_forward_step_parity() -> None:
    for name, cfg in [("nano", nano_v4_preset()), ("micro", micro_v4_preset()), ("base", base_v4_preset())]:
        model = TickSSM4(cfg).eval()
        n_params = model.count_parameters()
        print(f"[{name}] params = {n_params:,}")
        assert n_params > 100_000

    # Strict parity check on nano_v4 in both FP32 and QAT mode
    cfg = nano_v4_preset()
    cfg.dropout = 0.0
    model = TickSSM4(cfg).eval()
    batch = _make_dummy_batch(B=2, T=24)

    for qat in (False, True):
        set_qat_mode(model, qat)
        with torch.no_grad():
            out_par = model(
                batch["x_scalar"],
                batch["x_book"],
                batch["x_causal"],
                batch["har_raw"],
                batch["dt_sec"],
            )
            states = model.init_states(2, batch["x_scalar"].device)
            step_rvs, step_rets, step_h = [], [], []
            for t in range(24):
                o_t, states = model.step(
                    batch["x_scalar"][:, t],
                    batch["x_book"][:, t],
                    batch["x_causal"][:, t],
                    batch["har_raw"][:, t],
                    batch["dt_sec"][:, t],
                    states,
                )
                step_rvs.append(o_t["rv_bps"])
                step_rets.append(o_t["ret_bps"])
                step_h.append(o_t["hidden"])

            rv_diff = (out_par["rv_bps"] - torch.stack(step_rvs, dim=1)).abs().max().item()
            ret_diff = (out_par["ret_bps"] - torch.stack(step_rets, dim=1)).abs().max().item()
            h_diff = (out_par["hidden"] - torch.stack(step_h, dim=1)).abs().max().item()
            print(f"[parity qat={qat}] rv_diff={rv_diff:.2e}, ret_diff={ret_diff:.2e}, h_diff={h_diff:.2e}")
            assert rv_diff < 1e-4, f"rv parity failed: {rv_diff}"
            assert ret_diff < 1e-4, f"ret parity failed: {ret_diff}"
            assert h_diff < 1e-4, f"hidden parity failed: {h_diff}"

            # Check horizon monotonicity of rv_bps
            rv_seq = out_par["rv_bps"]
            assert (rv_seq[..., 1:] >= rv_seq[..., :-1] - 1e-5).all(), "RV monotonicity violated!"


def test_training_backward_no_nans() -> None:
    model = TickSSM4(nano_v4_preset()).train()
    set_qat_mode(model, True)
    batch = _make_dummy_batch(B=2, T=32)
    preds = model(
        batch["x_scalar"],
        batch["x_book"],
        batch["x_causal"],
        batch["har_raw"],
        batch["dt_sec"],
    )
    loss, metrics = tickssm4_loss(preds, batch)
    assert torch.isfinite(loss), f"Non-finite loss: {metrics}"
    loss.backward()
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad in {name}"
