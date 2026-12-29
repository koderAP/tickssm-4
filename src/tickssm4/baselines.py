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
