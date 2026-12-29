# TickSSM 4

**Bounded-Drive Oscillatory State Space Models for Full Limit Order Book Microstructure Forecasting**

[![HuggingFace Collection](https://img.shields.io/badge/🤗%20HuggingFace-TickSSM%204%20Collection-FFD21E?style=flat-square)](https://huggingface.co/collections/koderAP/tickssm-4-6b33ed20b4cfd3cb0cd662ef)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue?style=flat-square)](https://www.apache.org/licenses/LICENSE-2.0)

**TickSSM 4** is a unified 10-level L2 order-book + trade-stream state space model family (**Nano** 178.6K, **Micro** 389.0K, **Base** 1.43M) with provably BIBO-bounded real and $2{\times}2$ damped rotary complex ZOH recurrences ($|s_t^{(r)}|\le 1$, $\|z_t^{(c)}\|_2\le\sqrt{2}$), a residual hybrid GRU, exact Log-HAR residual anchoring, execution-aware spread-crossing heads, and custom fused FP32 Triton kernels ($21\times$--$52\times$ faster than PyTorch loops, $0.00$ chunk-carry error).

---

## Pretrained Model Family (HuggingFace)

| Model Tier | Params | Architecture | $O(1)$ FP32 State | Near-OOT Jun 2025 (60s Net) | Far-OOT Aug+Oct 2025 (60s Net / QLIKE) | HuggingFace Repo |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **TickSSM 4 Nano** | 178.6K | `d=64, L=2, (4,2)` | 11.4 KB | +961.8 / **+992.1 bps** (I8) | -10.9 / -63.0 bps (0.225 QL) | [`koderAP/tickssm-4-nano`](https://huggingface.co/koderAP/tickssm-4-nano) |
| **TickSSM 4 Micro** | 389.0K | `d=96, L=2, (4,2)` | 17.0 KB | +862.7 / +844.5 bps (I8) | -91.2 / -408.0 bps (**+0.8950** VolIC) | [`koderAP/tickssm-4-micro`](https://huggingface.co/koderAP/tickssm-4-micro) |
| **TickSSM 4 Base** | 1.43M | `d=160, L=3, (8,4)` | 72.0 KB | **+1,015.0** / +810.3 bps (I8) | +129.0 / **+344.4 bps** (**0.210** QL) | [`koderAP/tickssm-4-base`](https://huggingface.co/koderAP/tickssm-4-base) |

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

## Key Benchmarks

- **Near-OOT Jun 2025 (3.53M events, seen `BTC/ETH/SOL` + unseen `DOGE*/XRP*`):** Every TickSSM 4 tier (FP32 and INT8 QAT) beats `HAR-L2` (0.0), `Ridge-L2` (+142.8), `LightGBM-L2 (74f)` (+670.8), frozen 3.54M `TickSSM 3` (-554.7), and matched `DeepLOB-GRU (Fair)` (+782.0) on 60s net-of-spread PnL, reaching **+1,015.0 bps** (`Base`) and **+992.1 bps** (`Nano` INT8; **+0.2057** 60s Return IC, $2.01\times$ LightGBM).
- **4–6 Month Far-OOT Stress Test (8.37M events, Aug+Oct 2025, unseen `SUI*/AVAX*`):** `LightGBM-L2` (-813.0), `TickSSM 3` (-422.6), `DeepLOB-GRU (Fair)` (-403.9), and `Ridge-L2` (-398.2) all turn deeply negative at 60s, while **`TickSSM 4 Base` INT8** stays strictly profitable at **+344.4 bps** with **0.210 QLIKE** ($35\%$ lower than LightGBM).
- **21-Month OOT 60-Day `SUIUSDT` (L1 mode):** **`TickSSM 4 Base`** achieves **+0.816** pooled Volatility RankIC and **0.346 QLIKE** ($3.42\times$ lower than `TickSSM 3` and $18.4\times$ lower than `LightGBM`).
- **Fused FP32 Triton Real + Complex ZOH Kernels:** $21.0\times$--$51.9\times$ forward+backward speedup over PyTorch loops across $T\in\{128,\dots,2048\}$ with $0.00$ chunk-carry error and up to **447.9k ticks/s** on an NVIDIA A40 GPU.

## Repository Structure

```
src/tickssm4/
  schema.py        # Scale-invariant 10-level L2 + Trade + 24 causal features + 6-horizon targets
  triton_scan4.py  # Fused FP32 Triton forward & backward Real + 2x2 Complex Rotary ZOH kernels
  ssm4.py          # Bounded-Drive Oscillatory ZOH block & adaptive physical-vs-event clock
  model.py         # SpatialLOBEncoder, TickSSM4 (Nano/Micro/Base), DecisionHeadV4
  quant.py         # Optional STE per-channel INT8 QAT
  baselines.py     # HAR-L2, LightGBM-L2 (74f), DeepLOB-GRU (Fair)
  train.py, eval.py, data.py, ingest_tardis.py, ingest_fi2010.py
paper/
  tickssm4_arxiv.tex, tickssm4_arxiv.pdf, figures/
tests/
  test_tickssm4.py # Bit-exact forward() vs step() parity & monotonicity tests
```

## Citation

```bibtex
@article{pandey2026tickssm4,
  title   = {TickSSM 4: Bounded-Drive Oscillatory State Space Models for Full Limit Order Book Microstructure Forecasting},
  author  = {Pandey, Anubhav},
  journal = {arXiv preprint},
  year    = {2026}
}
```

Contact: `anubhavpandey.iitd@gmail.com`
