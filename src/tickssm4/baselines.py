"""Strong matched L2 baselines for TickSSM 4:
  1. DeepLOBGRU: Spatial L2 Conv encoder + 2-layer GRU (matched params, exact same inputs/losses).
  2. HARL2Baseline: Multi-scale HAR-RV + Spread analytical baseline (with cold-start handling).
  3. LightGBML2Baseline: Full 74-feature L2+Causal LightGBM per horizon & target.
"""

from __future__ import annotations

import math
from typing import Any

import lightgbm as lgb
import numpy as np
import torch
import torch.nn as nn

from tickssm4.model import DecisionHeadV4, SpatialLOBEncoder
from tickssm4.schema import N_CAUSAL_DIMS, N_HORIZONS, N_LOB_LEVELS, N_TOTAL_SCALAR_DIMS


class DeepLOBGRU(nn.Module):
    """Matched-budget DeepLOB-style Spatial L2 Conv + 2-layer GRU baseline."""

    def __init__(
        self,
        scalar_dim: int = N_TOTAL_SCALAR_DIMS,
        causal_dim: int = N_CAUSAL_DIMS,
        n_lob_levels: int = N_LOB_LEVELS,
        d_lob: int = 32,
        d_model: int = 96,
        n_layers: int = 2,
        dropout: float = 0.05,
        use_lob_delta: bool = False,
    ) -> None:
        super().__init__()
        self.use_lob_delta = use_lob_delta
        self.lob_encoder = SpatialLOBEncoder(n_lob_levels, d_lob, in_ch=8 if use_lob_delta else 4)
        self.in_proj = nn.Sequential(
            nn.Linear(scalar_dim + d_lob, d_model),
            nn.SiLU(),
        )
        self.gru = nn.GRU(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        self.head = DecisionHeadV4(
            d_model=d_model,
            causal_dim=causal_dim,
            n_horizons=N_HORIZONS,
            use_har_anchor=True,
            use_feature_skip=True,
        )

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward_stateful(
        self,
        x_scalar: torch.Tensor,
        x_book: torch.Tensor,
        x_causal: torch.Tensor,
        har_raw: torch.Tensor,
        dt_sec: torch.Tensor,
        h0: torch.Tensor | tuple | None = None,
    ) -> tuple[dict[str, torch.Tensor], tuple[torch.Tensor, torch.Tensor | None]]:
        if isinstance(h0, tuple):
            gru_h0, prev_bk = h0
        else:
            gru_h0, prev_bk = h0, None
        if self.use_lob_delta:
            p0 = prev_bk.unsqueeze(1) if prev_bk is not None else x_book[:, :1]
            shifted = torch.cat([p0, x_book[:, :-1]], dim=1)
            delta = (x_book - shifted).clamp(-10.0, 10.0)
            bk_in = torch.cat([x_book, delta], dim=-1)
            next_prev_bk = x_book[:, -1].detach().contiguous()
        else:
            bk_in = x_book
            next_prev_bk = None
        lob_emb = self.lob_encoder(bk_in)
        h = self.in_proj(torch.cat([x_scalar, lob_emb], dim=-1))
        h, h_last = self.gru(h, gru_h0)
        out = self.head(h, x_causal, har_raw)
        out["hidden"] = h
        return out, (h_last.detach(), next_prev_bk)

    def forward(
        self,
        x_scalar: torch.Tensor,
        x_book: torch.Tensor,
        x_causal: torch.Tensor,
        har_raw: torch.Tensor,
        dt_sec: torch.Tensor,  # unused by discrete GRU
    ) -> dict[str, torch.Tensor]:
        out, _ = self.forward_stateful(x_scalar, x_book, x_causal, har_raw, dt_sec, h0=None)
        return out


class _CausalTransformerBlock(nn.Module):
    """Pre-norm causal multi-head self-attention with RoPE + GELU MLP."""

    def __init__(self, d_model: int = 128, n_heads: int = 4, mlp_ratio: float = 2.0, dropout: float = 0.05) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        d_ff = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _apply_rope(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        # x: (B, H, T, Dh), pos: (T,)
        freqs = torch.outer(pos.to(x.dtype), self.inv_freq.to(x.dtype))  # (T, Dh/2)
        cos = freqs.cos()[None, None, :, :]
        sin = freqs.sin()[None, None, :, :]
        x1, x2 = x[..., ::2], x[..., 1::2]
        out1 = x1 * cos - x2 * sin
        out2 = x1 * sin + x2 * cos
        return torch.stack([out1, out2], dim=-1).flatten(-2)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        window: int = 512,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        B, T, D = x.shape
        qkv = self.qkv(self.norm1(x)).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, T, Dh)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if kv_cache is not None:
            k_prev, v_prev = kv_cache
            P = k_prev.shape[2]
            k_all = torch.cat([k_prev, k], dim=2)
            v_all = torch.cat([v_prev, v], dim=2)
        else:
            P = 0
            k_all, v_all = k, v

        L = k_all.shape[2]
        pos_k = torch.arange(L, device=x.device)
        pos_q = pos_k[P:]
        q_r = self._apply_rope(q, pos_q)
        k_r = self._apply_rope(k_all, pos_k)

        if kv_cache is None and T <= window:
            y = torch.nn.functional.scaled_dot_product_attention(
                q_r, k_r, v_all, is_causal=True, dropout_p=self.drop.p if self.training else 0.0
            )
        else:
            # Strict causal sliding-window mask: 0 <= (q_pos - k_pos) < window
            diff = pos_q[:, None] - pos_k[None, :]
            attn_mask = (diff >= 0) & (diff < window)
            y = torch.nn.functional.scaled_dot_product_attention(
                q_r, k_r, v_all, attn_mask=attn_mask, dropout_p=self.drop.p if self.training else 0.0
            )

        y = y.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.drop(self.proj(y))
        x = x + self.mlp(self.norm2(x))
        # Retain sliding KV cache of size window-1 for streaming O(W) state carry
        keep = min(L, max(window - 1, 1))
        next_kv = (k_all[:, :, -keep:].detach().contiguous(), v_all[:, :, -keep:].detach().contiguous())
        return x, next_kv


class LOBTransformer(nn.Module):
    """Matched-budget Causal LOB-Transformer (Spatial L2+Delta Conv + RoPE Causal Transformer + DecisionHeadV4)."""

    def __init__(
        self,
        scalar_dim: int = N_TOTAL_SCALAR_DIMS,
        causal_dim: int = N_CAUSAL_DIMS,
        n_lob_levels: int = N_LOB_LEVELS,
        d_lob: int = 32,
        d_model: int = 128,
        n_layers: int = 2,
        n_heads: int = 4,
        mlp_ratio: float = 2.0,
        dropout: float = 0.05,
        window: int = 512,
        use_lob_delta: bool = True,
    ) -> None:
        super().__init__()
        self.use_lob_delta = use_lob_delta
        self.window = window
        self.lob_encoder = SpatialLOBEncoder(n_lob_levels, d_lob, in_ch=8 if use_lob_delta else 4)
        self.in_proj = nn.Sequential(
            nn.Linear(scalar_dim + d_lob, d_model),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList(
            [_CausalTransformerBlock(d_model, n_heads, mlp_ratio, dropout) for _ in range(n_layers)]
        )
        self.norm_f = nn.LayerNorm(d_model)
        self.head = DecisionHeadV4(
            d_model=d_model,
            causal_dim=causal_dim,
            n_horizons=N_HORIZONS,
            use_har_anchor=True,
            use_feature_skip=True,
        )

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward_stateful(
        self,
        x_scalar: torch.Tensor,
        x_book: torch.Tensor,
        x_causal: torch.Tensor,
        har_raw: torch.Tensor,
        dt_sec: torch.Tensor,
        h0: tuple | None = None,
    ) -> tuple[dict[str, torch.Tensor], tuple[list[tuple[torch.Tensor, torch.Tensor]], torch.Tensor | None]]:
        if h0 is not None:
            kv_list, prev_bk = h0
        else:
            kv_list, prev_bk = [None] * len(self.blocks), None
        if self.use_lob_delta:
            p0 = prev_bk.unsqueeze(1) if prev_bk is not None else x_book[:, :1]
            shifted = torch.cat([p0, x_book[:, :-1]], dim=1)
            delta = (x_book - shifted).clamp(-10.0, 10.0)
            bk_in = torch.cat([x_book, delta], dim=-1)
            next_prev_bk = x_book[:, -1].detach().contiguous()
        else:
            bk_in = x_book
            next_prev_bk = None
        lob_emb = self.lob_encoder(bk_in)
        h = self.in_proj(torch.cat([x_scalar, lob_emb], dim=-1))
        next_kvs = []
        for blk, kv in zip(self.blocks, kv_list):
            h, nkv = blk(h, kv_cache=kv, window=self.window)
            next_kvs.append(nkv)
        h = self.norm_f(h)
        out = self.head(h, x_causal, har_raw)
        out["hidden"] = h
        return out, (next_kvs, next_prev_bk)

    def forward(
        self,
        x_scalar: torch.Tensor,
        x_book: torch.Tensor,
        x_causal: torch.Tensor,
        har_raw: torch.Tensor,
        dt_sec: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        out, _ = self.forward_stateful(x_scalar, x_book, x_causal, har_raw, dt_sec, h0=None)
        return out


class HARL2Baseline:
    """Log-linear Multi-Scale HAR-RV + Spread baseline fitted by Ridge regression per horizon."""

    def __init__(self, alpha: float = 10.0) -> None:
        self.alpha = alpha
        self.weights: dict[int, np.ndarray] = {}

    @staticmethod
    def _design(har_raw: np.ndarray) -> np.ndarray:
        # har_raw: (N, 6) = [rv_1s, rv_5s, rv_30s, rv_300s, spread_30s, warmup_frac]
        x = np.log1p(np.maximum(har_raw[:, :5], 0.0))
        return np.column_stack([np.ones(len(x), dtype=np.float64), x, har_raw[:, 5:6]])

    def fit(self, har_raw: np.ndarray, tgt_rv: np.ndarray, valid_mask: np.ndarray) -> None:
        X = self._design(har_raw)
        for h in range(N_HORIZONS):
            m = valid_mask[:, h] > 0.5
            Xh = X[m]
            yh = np.log1p(np.maximum(tgt_rv[m, h], 0.0)).astype(np.float64)
            reg = self.alpha * np.eye(Xh.shape[1], dtype=np.float64)
            reg[0, 0] = 0.0
            self.weights[h] = np.linalg.solve(Xh.T @ Xh + reg, Xh.T @ yh)

    def predict_rv(self, har_raw: np.ndarray) -> np.ndarray:
        X = self._design(har_raw)
        out = np.zeros((len(X), N_HORIZONS), dtype=np.float32)
        for h in range(N_HORIZONS):
            out[:, h] = np.maximum(np.expm1(np.clip(X @ self.weights[h], 0.0, 10.0)), 1e-2)
        return out


class LightGBML2Baseline:
    """Full 74-feature L2+Causal LightGBM baseline across key horizons."""

    def __init__(self, horizons: tuple[int, ...] = (1, 2, 4), n_estimators: int = 200, num_leaves: int = 31) -> None:
        self.horizons = horizons  # indices into (1s, 5s, 15s, 30s, 60s, 300s) -> default 5s, 15s, 60s
        self.n_estimators = n_estimators
        self.num_leaves = num_leaves
        self.models: dict[tuple[str, int], Any] = {}

    def fit(
        self,
        X: np.ndarray,
        tgt_rv: np.ndarray,
        tgt_ret: np.ndarray,
        tgt_net_long: np.ndarray,
        tgt_net_short: np.ndarray,
        tgt_jump: np.ndarray,
        valid_mask: np.ndarray,
    ) -> None:
        base_params = dict(
            n_estimators=self.n_estimators,
            num_leaves=self.num_leaves,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            n_jobs=8,
            random_state=42,
            verbose=-1,
        )
        for h in self.horizons:
            m = valid_mask[:, h] > 0.5
            Xh = X[m]
            # 1. Volatility (log1p RV)
            m_rv = lgb.LGBMRegressor(**base_params)
            m_rv.fit(Xh, np.log1p(np.maximum(tgt_rv[m, h], 0.0)))
            self.models[("rv", h)] = m_rv

            # 2. Mid Return (arcsinh)
            m_ret = lgb.LGBMRegressor(**base_params)
            m_ret.fit(Xh, np.arcsinh(tgt_ret[m, h]))
            self.models[("ret", h)] = m_ret

            # 3. Executable Net Long & Net Short
            m_nl = lgb.LGBMRegressor(**base_params)
            m_nl.fit(Xh, np.arcsinh(tgt_net_long[m, h]))
            self.models[("net_long", h)] = m_nl

            m_ns = lgb.LGBMRegressor(**base_params)
            m_ns.fit(Xh, np.arcsinh(tgt_net_short[m, h]))
            self.models[("net_short", h)] = m_ns

            # 4. Tail Jump classifier
            yj = (tgt_jump[m, h] > 0.5).astype(np.int32)
            if yj.sum() >= 10 and (len(yj) - yj.sum()) >= 10:
                m_jmp = lgb.LGBMClassifier(**base_params)
                m_jmp.fit(Xh, yj)
                self.models[("jump", h)] = m_jmp

    def predict(self, X: np.ndarray) -> dict[str, np.ndarray]:
        n = len(X)
        out = {
            "rv_bps": np.full((n, N_HORIZONS), 1.0, dtype=np.float32),
            "ret_bps": np.zeros((n, N_HORIZONS), dtype=np.float32),
            "net_long_bps": np.full((n, N_HORIZONS), -1.0, dtype=np.float32),
            "net_short_bps": np.full((n, N_HORIZONS), -1.0, dtype=np.float32),
            "jump_prob": np.zeros((n, N_HORIZONS), dtype=np.float32),
        }
        for h in self.horizons:
            out["rv_bps"][:, h] = np.maximum(np.expm1(np.clip(self.models[("rv", h)].predict(X), 0.0, 10.0)), 1e-2)
            out["ret_bps"][:, h] = np.sinh(np.clip(self.models[("ret", h)].predict(X), -6.0, 6.0))
            out["net_long_bps"][:, h] = np.sinh(np.clip(self.models[("net_long", h)].predict(X), -6.0, 6.0))
            out["net_short_bps"][:, h] = np.sinh(np.clip(self.models[("net_short", h)].predict(X), -6.0, 6.0))
            if ("jump", h) in self.models:
                out["jump_prob"][:, h] = self.models[("jump", h)].predict_proba(X)[:, 1]
        return out
