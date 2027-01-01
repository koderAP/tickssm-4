# TickSSM 4

**Bounded-Drive Oscillatory State Space Models for Full Limit Order Book Microstructure Forecasting**

[![arXiv](https://img.shields.io/badge/arXiv-2612.47039-b31b1b.svg?style=flat-square)](https://arxiv.org/abs/2612.47039)
[![HuggingFace Collection](https://img.shields.io/badge/🤗%20HuggingFace-TickSSM%204%20Collection-FFD21E?style=flat-square)](https://huggingface.co/collections/koderAP/tickssm-4-6b33ed20b4cfd3cb0cd662ef)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue?style=flat-square)](https://www.apache.org/licenses/LICENSE-2.0)

**TickSSM 4** is a unified 10-level L2 order-book and trade-stream state space model family (**Nano** 178.6K, **Micro** 389.0K, **Base** 1.43M) featuring:
- Scale-invariant 10-level L2 + instantaneous book-delta ($\Delta B_t$) spatial encoding
- **Bounded-Drive Oscillatory ZOH** pairing real exponential modes and $2{\times}2$ damped rotary complex modes under a convex $\tanh$ drive ($|s_t^{(r)}| \le 1$, $\|z_t^{(c)}\|_2 \le \sqrt{2}$, cutting unseen-asset peak state norm $10.1\times$ from $9.63$ to $0.96$)
- Residual hybrid GRU + exact Log-HAR residual volatility anchoring
- Execution-aware spread-crossing multi-horizon head (`1s, 5s, 15s, 30s, 60s, 300s`)
- Custom **Fused FP32 Triton Real + Complex ZOH kernels** ($21.0\times$ to $51.9\times$ faster than PyTorch loops, $0.00$ chunk-carry error)

---

## Pretrained Model Family (HuggingFace)

All checkpoints include both **FP32 EMA** (`model.safetensors`) and **STE INT8 QAT** (`model_int8_qat.safetensors`) weights plus `config.json`:

| Model Tier | Params | Near-OOT Jun 2025 (60s Net) | Far-OOT Aug+Oct 2025 (60s Net / QLIKE) | 60-Day `SUIUSDT` (21m OOT) | HuggingFace Repo |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **TickSSM 4 Nano** | 178.6K | +961.8 / **+992.1 bps** (I8) | -10.9 / -63.0 bps (0.225 QL) | VolIC +0.802 / QL 0.405 | [`koderAP/tickssm-4-nano`](https://huggingface.co/koderAP/tickssm-4-nano) |
| **TickSSM 4 Micro** | 389.0K | +862.7 / +844.5 bps (I8) | -91.2 / -408.0 bps (**+0.8950** VolIC) | - | [`koderAP/tickssm-4-micro`](https://huggingface.co/koderAP/tickssm-4-micro) |
| **TickSSM 4 Base** | 1.43M | **+1,015.0** / +810.3 bps (I8) | +129.0 / **+344.4 bps** (**0.210** QL) | **VolIC +0.816 / QL 0.346** | [`koderAP/tickssm-4-base`](https://huggingface.co/koderAP/tickssm-4-base) |

---

## Detailed Model Specifications

| Model | $d_{\text{lob}}$ | $d_{\text{model}}$ | Layers ($L$) | Modes $(N_r, N_c)$ | $A_{\min}$ | Params | Full FP32 $O(1)$ State | Training Steps / Peak LR / QAT LR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TickSSM 4 Nano** | 24 | 64 | 2 | $(4, 2)$ | $10^{-4}$ | 178,557 | **11.4 KB** | 4,500 / `1.2e-3` / `1.5e-4` |
| **TickSSM 4 Micro** | 32 | 96 | 2 | $(4, 2)$ | $10^{-3}$ | 389,021 | **17.0 KB** | 4,500 / `1.0e-3` / `1.5e-4` |
| **TickSSM 4 Base** | 48 | 160 | 3 | $(8, 4)$ | $10^{-3}$ | 1,434,717 | **72.0 KB** | 4,500 / `8.0e-4` / `1.0e-4` |
| `DeepLOB-GRU (Fair)` | 32 | 144 | 2 | - | - | 359,357 | 1.3 KB | 4,500 / `1.0e-3` / - |
| `TickSSM 3 (L1, prior)` | - | 216 | 6 | $(16, 0)$ | $10^{-4}$ | 3.54M | 124.4 KB | Trade-only L1 baseline |

*Full FP32 streaming state includes `conv_buf`, real & complex ZOH states, hybrid GRU hidden state, and `prev_book`.*

---

## CPU & GPU Runtime Benchmarks (PyTorch + Fused Triton)

### 1. Streaming `step()` Latency & Batched Sequence Throughput
| Model | Params | State (KB) | Apple M3 Pro 1T `step()` ($p_{50}$) | Intel Xeon 6526Y 1T `step()` ($p_{50}$) | NVIDIA A40 `step()` $B=1$ | NVIDIA A40 `step()` $B=256$ | NVIDIA A40 Fused Triton Seq ($32 \times 512$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TickSSM 4 Nano** | 178.6K | 11.4 | **645.3 µs** | **897.0 µs** | 4,360 µs | **18.18 µs/t (55.0k/s)** | **2.23 µs/t (447.9k/s)** |
| **TickSSM 4 Micro** | 389.0K | 17.0 | 670.1 µs | 976.2 µs | 4,382 µs | 18.58 µs/t (53.8k/s) | **2.59 µs/t (385.5k/s)** |
| **TickSSM 4 Base** | 1.43M | 72.0 | 1,039.4 µs | 1,478.6 µs | 3,916 µs | 18.40 µs/t (54.4k/s) | 10.42 µs/t (96.0k/s) |
| `DeepLOB-GRU` (cuDNN) | 359.0K | 1.3 | 276.2 µs | 390.8 µs | 3,462 µs | 15.04 µs/t (66.5k/s) | 1.19 µs/t (839.2k/s) |

### 2. Fused FP32 Triton Real + Complex ZOH Kernel Scaling (NVIDIA A40, $B=16, D=192$)
| Sequence Length ($T$) | PyTorch Loop (fwd+bwd) | Fused Triton Scan (fwd+bwd) | Speedup | Numerical Parity |
| :---: | :---: | :---: | :---: | :---: |
| **128** | 40.84 ms | **1.95 ms** | **21.0x** | Fwd max err: `9.54e-7` |
| **256** | 106.81 ms | **2.97 ms** | **36.0x** | Bwd max err: `<= 5.72e-6` |
| **512** | 225.21 ms | **5.33 ms** | **42.2x** | Chunk-carry err: `0.00` |
| **1024** | 510.37 ms | **9.84 ms** | **51.9x** | Bit-exact streaming state |
| **2048** | 1,112.99 ms | **22.61 ms** | **49.2x** | Linear $O(T)$ scaling |

---

## Quickstart

```bash
pip install -e .
pip install huggingface_hub safetensors
```

```python
import json
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from tickssm4.model import TickSSM4, TickSSM4Config

repo_id = "koderAP/tickssm-4-nano"  # or tickssm-4-micro / tickssm-4-base
cfg = TickSSM4Config.from_dict(json.loads(open(hf_hub_download(repo_id, "config.json")).read()))
model = TickSSM4(cfg).eval()
model.load_state_dict(load_file(hf_hub_download(repo_id, "model.safetensors")))
```

## Key Accuracy Highlights vs. TickSSM 3 & Baselines

- **Near-OOT Jun 2025 (3.53M events, seen `BTC/ETH/SOL` + unseen `DOGE*/XRP*`):** Every TickSSM 4 tier (FP32 and INT8 QAT) beats `HAR-L2` (0.0), `Ridge-L2` (+142.8), `LightGBM-L2 (74f)` (+670.8), frozen 3.54M `TickSSM 3` (-554.7), matched `LOB-Transformer` (+645.4; 1,022 KB KV cache), and matched `DeepLOB-GRU (Fair)` (+782.0; 3-seed `+740 ± 96 bps`) on 60s net-of-spread PnL, reaching **+1,015.0 bps** (`Base`, 3-seed `+763 ± 219 bps`, lowest QLIKE `0.377 ± 0.006`) and **+992.1 bps** (`Nano` INT8, 3-seed FP32 `+766 ± 252 bps`; **+0.2057** 60s Return IC, $2.01\times$ LightGBM).
- **Real Execution Latency (`0..1000 ms`) & 50-Shuffle Sanity:** Even under a full **1,000 ms entry delay**, `Nano` INT8 retains **+627.9 bps** on Jun 2025 ($7.4\sigma$ above its 50-shuffle null `-378 ± 184 bps`, $2.05\times$ `LOB-Transformer`'s `+306.1 bps`), and `Base` INT8 stays profitable at every latency up to **1,000 ms** on Far-OOT (**+344.4 -> +31.9 bps**, vs. `LOB-Transformer` `-797.2 bps` and `DeepLOB-GRU Fair` `-907.7 bps`).
- **4 to 6 Month Far-OOT Stress Test (8.37M events, Aug+Oct 2025, unseen `SUI*/AVAX*`):** `LightGBM-L2` (-813.0), `TickSSM 3` (-422.6), `DeepLOB-GRU (Fair)` (-403.9), `Ridge-L2` (-398.2), and `LOB-Transformer` (-305.2) all turn deeply negative at 60s, while **`TickSSM 4 Base` INT8** stays strictly profitable at **+344.4 bps** with **0.210 QLIKE** ($35\%$ lower than LightGBM).
- **FI-2010 10-Level Nasdaq Nordic Equity LOB (139,587 test events):** **`TickSSM 4`** (343K) achieves **77.76%** (`k=10`), **85.20%** (`k=50`), and **89.37%** (`k=100`) test Macro-F1, beating matched `DeepLOB-GRU` (`73.22 / 79.93 / 82.68%`) by **+4.54 to +6.69 pp** and surpassing published DeepLOB (`80.6%`) and TransLOB (`81.5%`).
- **Zero-Shot Cross-Market Transfer (5 Non-Futures Venues, 23,909 buckets):** Frozen Jan 2025 L1 `TickSSM 4 Base` transfers strictly zero-shot to **US Equities (NASDAQ ITCH 6 stocks: +0.4534 VolIC / 0.573 QLIKE)**, **FX (`EURUSDT`: +0.8325 / 0.910)**, **Gold (`PAXGUSDT`: +0.4512)**, **Spot Crypto (+0.7326)**, and **Polymarket CLOBs (+0.3865)**.
- **21-Month OOT 60-Day `SUIUSDT` (L1 mode):** **`TickSSM 4 Base`** achieves **+0.816** pooled Volatility RankIC and **0.346 QLIKE** ($3.42\times$ lower than `TickSSM 3` and $18.4\times$ lower than `LightGBM`).

## Citation

```bibtex
@article{pandey2026tickssm4,
  title   = {TickSSM 4: Bounded-Drive Oscillatory State Space Models for Full Limit Order Book Microstructure Forecasting},
  author  = {Pandey, Anubhav},
  journal = {arXiv preprint arXiv:2612.47039},
  year    = {2026}
}
```

Contact: `anubhavpandey.iitd@gmail.com`
