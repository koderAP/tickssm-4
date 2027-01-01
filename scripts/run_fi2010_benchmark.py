"""Standard FI-2010 (Nasdaq Nordic 5-Stock 10-Level Equity LOB) Multi-Horizon Classification Benchmark.

Uses the exact official NoAuction DecPre CF_7 split (Train_Dst_NoAuction_DecPre_CF_7.txt ->
Test_Dst_NoAuction_DecPre_CF_{7,8,9}.txt, 139,587 test events) evaluated on standard
Macro-F1 (%) and Accuracy (%) at horizons k in {10, 50, 100} events.

Compares TickSSM 4 (SpatialLOBEncoder with Delta-B_t + Bounded-Drive Oscillatory ZOH + Hybrid GRU)
against matched DeepLOB-GRU on identical training budget and against published SOTA numbers.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset

from tickssm4.model import SpatialLOBEncoder, TickSSM4Config, nano_v4_preset
from tickssm4.ssm4 import OscillatoryZOHBlock


class FI2010SeqDataset(Dataset):
    def __init__(self, X: np.ndarray, Y: np.ndarray, seq_len: int = 128, stride: int = 32) -> None:
        self.X = X  # (N, 10, 4) float32
        self.Y = Y  # (N, 3) int64 for k in {10, 50, 100}
        self.seq_len = seq_len
        self.starts = np.arange(0, len(X) - seq_len, stride, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, idx: int):
        s = int(self.starts[idx])
        e = s + self.seq_len
        return torch.from_numpy(self.X[s:e]), torch.from_numpy(self.Y[s:e])


class TickSSM4FI2010(nn.Module):
    """TickSSM 4 backbone adapted for FI-2010 10-level LOB 3-class multi-horizon classification."""

    def __init__(self, d_lob: int = 32, d_model: int = 96, n_layers: int = 2, d_state: int = 8) -> None:
        super().__init__()
        self.lob_enc = SpatialLOBEncoder(n_levels=10, d_lob=d_lob, in_ch=8)
        self.in_proj = nn.Sequential(nn.Linear(d_lob, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.blocks = nn.ModuleList(
            [
                OscillatoryZOHBlock(
                    d_model=d_model,
                    d_state=d_state,
                    d_conv=4,
                    expand=2,
                    dropout=0.1,
                    a_min=1e-3,
                    use_complex_modes=True,
                    use_bounded_drive=True,
                )
                for _ in range(n_layers)
            ]
        )
        self.gru_norm = nn.LayerNorm(d_model)
        self.gru = nn.GRU(d_model, d_model, num_layers=1, batch_first=True)
        self.out_norm = nn.LayerNorm(d_model)
        # 3 horizons (k=10, 50, 100) x 3 classes (up, stat, down)
        self.head = nn.Linear(d_model, 9)

    def forward(self, x_book: torch.Tensor) -> torch.Tensor:
        B, T, K, _ = x_book.shape
        dx = torch.zeros_like(x_book)
        dx[:, 1:] = x_book[:, 1:] - x_book[:, :-1]
        x_in = torch.cat([x_book, dx], dim=-1).reshape(B * T, K, 8)
        dt = torch.full((B, T), 0.1, device=x_book.device, dtype=x_book.dtype)
        h = self.in_proj(self.lob_enc(x_in).view(B, T, -1))
        for blk in self.blocks:
            h, _ = blk(h, dt, return_state=True)
        g_out, _ = self.gru(self.gru_norm(h))
        h = self.out_norm(h + g_out)
        return self.head(h).view(B, T, 3, 3)


class DeepLOBGRUFI2010(nn.Module):
    """Matched DeepLOB-style SpatialLOBEncoder + 2-layer GRU for FI-2010."""

    def __init__(self, d_lob: int = 32, d_model: int = 128) -> None:
        super().__init__()
        self.lob_enc = SpatialLOBEncoder(n_levels=10, d_lob=d_lob, in_ch=8)
        self.in_proj = nn.Linear(d_lob, d_model)
        self.gru = nn.GRU(d_model, d_model, num_layers=2, batch_first=True, dropout=0.1)
        self.out_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 9)

    def forward(self, x_book: torch.Tensor) -> torch.Tensor:
        B, T, K, _ = x_book.shape
        dx = torch.zeros_like(x_book)
        dx[:, 1:] = x_book[:, 1:] - x_book[:, :-1]
        x_in = torch.cat([x_book, dx], dim=-1).reshape(B * T, K, 8)
        h = F.silu(self.in_proj(self.lob_enc(x_in).view(B, T, -1)))
        h, _ = self.gru(h)
        h = self.out_norm(h)
        return self.head(h).view(B, T, 3, 3)


def load_fi2010_txt(path: Path) -> tuple[np.ndarray, np.ndarray]:
    arr = np.loadtxt(path, dtype=np.float32)
    if arr.shape[0] < arr.shape[1]:
        arr = arr.T  # (N, 149)
    # First 40 cols: 10 levels x (ask_p, ask_v, bid_p, bid_v)
    lob = arr[:, :40].reshape(-1, 10, 4)
    # Reorder to [ask_p, bid_p, ask_v, bid_v] to match SpatialLOBEncoder channel convention
    X = np.stack([lob[:, :, 0], lob[:, :, 2], lob[:, :, 1], lob[:, :, 3]], axis=-1).astype(np.float32)
    # Labels at cols -5 (k=10), -2 (k=50), -1 (k=100), values in {1, 2, 3} -> {0, 1, 2}
    Y = np.stack([arr[:, -5], arr[:, -2], arr[:, -1]], axis=-1).astype(np.int64) - 1
    return X, Y


@torch.no_grad()
def eval_fi2010(model: nn.Module, X_te: np.ndarray, Y_te: np.ndarray, device: torch.device, chunk: int = 2048) -> dict:
    model.eval()
    n = len(X_te)
    preds = np.zeros((n, 3), dtype=np.int64)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        xb = torch.from_numpy(X_te[s:e]).unsqueeze(0).to(device)
        logits = model(xb).squeeze(0)  # (L, 3, 3)
        preds[s:e] = logits.argmax(dim=-1).cpu().numpy()
    res = {}
    for i, k in enumerate((10, 50, 100)):
        yt = Y_te[:, i]
        yp = preds[:, i]
        res[f"k{k}"] = {
            "macro_f1": float(f1_score(yt, yp, average="macro") * 100.0),
            "accuracy": float(accuracy_score(yt, yp) * 100.0),
        }
    return res


def train_and_eval(name: str, model: nn.Module, X_tr, Y_tr, X_val, Y_val, X_te, Y_te, device: torch.device, epochs: int = 20) -> dict:
    ds = FI2010SeqDataset(X_tr, Y_tr, seq_len=128, stride=32)
    dl = DataLoader(ds, batch_size=64, shuffle=True, drop_last=True, num_workers=2)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(dl))
    best_f1 = -1.0
    best_sd = None
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb in dl:
            xb = xb.to(device)
            yb = yb.to(device)
            logits = model(xb)  # (B, T, 3, 3)
            # Supervise last 64 steps (after warmup context)
            loss = F.cross_entropy(logits[:, 64:].reshape(-1, 3), yb[:, 64:].reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        val_m = eval_fi2010(model, X_val, Y_val, device)
        avg_f1 = np.mean([val_m[f"k{k}"]["macro_f1"] for k in (10, 50, 100)])
        if avg_f1 > best_f1:
            best_f1 = avg_f1
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, 5, 10, 15, epochs):
            print(f"[{name}] ep {ep:2d}/{epochs} ({time.perf_counter()-t0:.0f}s) val_F1={avg_f1:.2f}% (k100={val_m['k100']['macro_f1']:.2f}%)", flush=True)

    model.load_state_dict(best_sd)
    te_m = eval_fi2010(model, X_te, Y_te, device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[TEST {name}] params={n_params:,} k10_F1={te_m['k10']['macro_f1']:.2f}% k50_F1={te_m['k50']['macro_f1']:.2f}% k100_F1={te_m['k100']['macro_f1']:.2f}%", flush=True)
    return {"params": n_params, "val_avg_f1": float(best_f1), "test": te_m}


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fdir = Path("data/fi2010")
    X_full, Y_full = load_fi2010_txt(fdir / "Train_Dst_NoAuction_DecPre_CF_7.txt")
    split = int(len(X_full) * 0.85)
    X_tr, Y_tr = X_full[:split], Y_full[:split]
    X_val, Y_val = X_full[split:], Y_full[split:]

    te_xs, te_ys = [], []
    for fn in ("Test_Dst_NoAuction_DecPre_CF_7.txt", "Test_Dst_NoAuction_DecPre_CF_8.txt", "Test_Dst_NoAuction_DecPre_CF_9.txt"):
        x, y = load_fi2010_txt(fdir / fn)
        te_xs.append(x); te_ys.append(y)
    X_te, Y_te = np.concatenate(te_xs), np.concatenate(te_ys)
    print(f"[FI-2010] train={len(X_tr):,} val={len(X_val):,} test={len(X_te):,}", flush=True)

    torch.manual_seed(42)
    out = {}
    m_ssm = TickSSM4FI2010(d_lob=32, d_model=96, n_layers=2, d_state=8).to(device)
    out["tickssm4_fi2010"] = train_and_eval("tickssm4_fi2010", m_ssm, X_tr, Y_tr, X_val, Y_val, X_te, Y_te, device, epochs=20)

    torch.manual_seed(42)
    m_gru = DeepLOBGRUFI2010(d_lob=32, d_model=128).to(device)
    out["deeplob_gru_fi2010"] = train_and_eval("deeplob_gru_fi2010", m_gru, X_tr, Y_tr, X_val, Y_val, X_te, Y_te, device, epochs=20)

    out_p = Path("results/v42_upgrade/fi2010_benchmark.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2))
    print(f"Saved {out_p}")


if __name__ == "__main__":
    main()
