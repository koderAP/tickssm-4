"""Publish the TickSSM 4 Model Family (Nano, Micro, Base) to HuggingFace under koderAP
as 3 separate .safetensors repos grouped under a single HuggingFace Collection.
Strictly isolated from KDD 2027 (pure PyTorch + Triton only; zero Rust/KDD files).
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import torch
from huggingface_hub import HfApi
from safetensors.torch import save_file

ROOT = Path("/Users/anubhaviitd/Documents/QauntIdea/tickssm4")
RES = ROOT / "results" / "v43_bounded"
NAMESPACE = "koderAP"

TIERS = [
    {
        "repo_id": f"{NAMESPACE}/tickssm-4-nano",
        "title": "TickSSM 4 Nano",
        "params": "178,557 (178.6K)",
        "state_kb": "11.4 KB",
        "dims": "d_lob=24, d_model=64, L=2, N_r=4, N_c=2, a_min=1e-4",
        "f32_ckpt": RES / "nano_v4_best.pt",
        "qat_ckpt": RES / "nano_v4_qat_best.pt",
        "role": "Ultra-compact edge & high-throughput tier (447.9k ticks/s on A40 Fused Triton; #1 60s Return IC +0.2057; +992.1 bps Near-OOT Net PnL in INT8 QAT).",
        "metrics_md": """| Benchmark | Metric | FP32 EMA | INT8 QAT |
| :--- | :--- | :---: | :---: |
| **Near-OOT Jun 2025 (3.53M)** | 60s Vol RankIC | +0.8182 | +0.8176 |
| **Near-OOT Jun 2025 (3.53M)** | 60s QLIKE (↓) | 0.378 | 0.380 |
| **Near-OOT Jun 2025 (3.53M)** | 60s Mid-Return IC | **+0.2057** | +0.2048 |
| **Near-OOT Jun 2025 (3.53M)** | 60s Net-of-Spread PnL | +961.8 bps | **+992.1 bps** |
| **Far-OOT Aug+Oct 2025 (8.37M)** | 60s Vol RankIC / QLIKE | +0.8835 / 0.226 | +0.8848 / 0.225 |
| **Compute (NVIDIA A40)** | Fused Triton 32×512 | **447.9k ticks/s** (2.23 µs/t) | — |""",
    },
    {
        "repo_id": f"{NAMESPACE}/tickssm-4-micro",
        "title": "TickSSM 4 Micro",
        "params": "389,021 (389.0K)",
        "state_kb": "17.0 KB",
        "dims": "d_lob=32, d_model=96, L=2, N_r=4, N_c=2, a_min=1e-3",
        "f32_ckpt": RES / "micro_v4_best.pt",
        "qat_ckpt": RES / "micro_v4_qat_best.pt",
        "role": "Short-horizon Far-OOT powerhouse (#1 Far-OOT Volatility RankIC across all 3 horizons: +0.7439 / +0.8352 / +0.8950; #1 Far-OOT 5s/15s Net PnL: +5,620 / +2,444 bps).",
        "metrics_md": """| Benchmark | Metric | FP32 EMA | INT8 QAT |
| :--- | :--- | :---: | :---: |
| **Near-OOT Jun 2025 (3.53M)** | 60s Vol RankIC | +0.8060 | +0.7992 |
| **Near-OOT Jun 2025 (3.53M)** | 60s QLIKE (↓) | 0.421 | 0.410 |
| **Near-OOT Jun 2025 (3.53M)** | 60s Net-of-Spread PnL | +862.7 bps | +844.5 bps |
| **Far-OOT Aug+Oct 2025 (8.37M)** | 5s / 15s / 60s Vol RankIC | **+0.7439 / +0.8352 / +0.8950** | +0.7402 / +0.8323 / +0.8948 |
| **Far-OOT Aug+Oct 2025 (8.37M)** | 5s / 15s Net-of-Spread PnL | **+5,620 / +2,444 bps** | +5,543 / +2,374 bps |
| **Compute (NVIDIA A40)** | Fused Triton 32×512 | **385.5k ticks/s** (2.59 µs/t) | — |""",
    },
    {
        "repo_id": f"{NAMESPACE}/tickssm-4-base",
        "title": "TickSSM 4 Base",
        "params": "1,434,717 (1.43M)",
        "state_kb": "72.0 KB",
        "dims": "d_lob=48, d_model=160, L=3, N_r=8, N_c=4, a_min=1e-3",
        "f32_ckpt": RES / "base_v4_best.pt",
        "qat_ckpt": RES / "base_v4_qat_best.pt",
        "role": "Flagship multi-month OOT calibration & institutional robustness tier (#1 Near-OOT 60s Net PnL +1,015.0 bps; sole model strictly profitable on 4–6 month Far-OOT 60s at +344.4 bps & 0.210 QLIKE; #1 21-month OOT 60-day SUIUSDT VolIC +0.816 & QLIKE 0.346).",
        "metrics_md": """| Benchmark | Metric | FP32 EMA | INT8 QAT |
| :--- | :--- | :---: | :---: |
| **Near-OOT Jun 2025 (3.53M)** | 60s Vol RankIC / QLIKE (↓) | +0.8140 / 0.383 | +0.8112 / 0.392 |
| **Near-OOT Jun 2025 (3.53M)** | 60s Net-of-Spread PnL | **+1,015.0 bps** (+1.05/trade) | +810.3 bps |
| **Far-OOT Aug+Oct 2025 (8.37M)** | 60s Vol RankIC / QLIKE (↓) | +0.8913 / 0.213 | +0.8903 / **0.210** |
| **Far-OOT Aug+Oct 2025 (8.37M)** | 60s Net-of-Spread PnL | +129.0 bps | **+344.4 bps** (sole > 0) |
| **60-Day SUIUSDT (21m OOT, L1)** | Pooled VolIC / QLIKE (↓) | **+0.816 / 0.346** | — |
| **Compute (NVIDIA A40)** | Fused Triton 32×512 | 96.0k ticks/s (10.42 µs/t) | — |""",
    },
]


def build_readme(tier: dict, collection_url: str) -> str:
    return f"""---
license: apache-2.0
library_name: pytorch
tags:
  - state-space-model
  - time-series-forecasting
  - limit-order-book
  - finance
  - market-microstructure
  - triton
  - tickssm
pipeline_tag: time-series-forecasting
---

# {tier["title"]}

**{tier["title"]}** is part of the **[TickSSM 4 Model Family]({collection_url})** (*Bounded-Drive Oscillatory State Space Models for Full Limit Order Book Microstructure Forecasting*, Anubhav Pandey, IIT Delhi).

- **Parameters:** {tier["params"]}
- **Architecture:** `{tier["dims"]}`
- **$O(1)$ Full FP32 Streaming State:** {tier["state_kb"]}
- **Role:** {tier["role"]}
- **Contact:** `anubhavpandey.iitd@gmail.com`

## Model Family Overview

| Tier | Params | State (FP32) | Jun 2025 60s Net | Far-OOT 60s Net / QLIKE | Repo |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **TickSSM 4 Nano** | 178.6K | 11.4 KB | +961.8 / **+992.1** (I8) | -10.9 / -63.0 (0.225 QL) | [`koderAP/tickssm-4-nano`](https://huggingface.co/koderAP/tickssm-4-nano) |
| **TickSSM 4 Micro** | 389.0K | 17.0 KB | +862.7 / +844.5 (I8) | -91.2 / -408.0 (**+0.895** VolIC) | [`koderAP/tickssm-4-micro`](https://huggingface.co/koderAP/tickssm-4-micro) |
| **TickSSM 4 Base** | 1.43M | 72.0 KB | **+1,015.0** / +810.3 (I8) | +129.0 / **+344.4** (**0.210** QL) | [`koderAP/tickssm-4-base`](https://huggingface.co/koderAP/tickssm-4-base) |

## Benchmarks

{tier["metrics_md"]}

## Files Included

- `model.safetensors`: Full FP32 EMA weights (`decay=0.995`).
- `model_int8_qat.safetensors`: Straight-through estimator (STE) per-channel INT8 QAT fine-tuned weights (with FP32 ZOH state accumulation).
- `config.json`: Complete `TickSSM4Config` JSON specification.

## Quickstart (PyTorch + Safetensors)

```python
import json
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from tickssm4.model import TickSSM4, TickSSM4Config

repo_id = "{tier["repo_id"]}"
cfg = TickSSM4Config.from_dict(json.loads(open(hf_hub_download(repo_id, "config.json")).read()))
model = TickSSM4(cfg).eval()
model.load_state_dict(load_file(hf_hub_download(repo_id, "model.safetensors")))
```

## Citation

```bibtex
@article{{pandey2026tickssm4,
  title   = {{TickSSM 4: Bounded-Drive Oscillatory State Space Models for Full Limit Order Book Microstructure Forecasting}},
  author  = {{Pandey, Anubhav}},
  journal = {{arXiv preprint}},
  year    = {{2026}}
}}
```
"""


def main() -> None:
    api = HfApi()
    me = api.whoami()
    print(f"Authenticated as: {me['name']}", flush=True)

    # 1. Create or reuse the TickSSM 4 Collection first so we have its exact URL
    col_url = None
    for c in api.list_collections(owner=NAMESPACE):
        if c.title == "TickSSM 4":
            col = c
            col_url = f"https://huggingface.co/collections/{c.slug}"
            print(f"Reusing existing collection: {col_url}", flush=True)
            break
    if col_url is None:
        col = api.create_collection(
            title="TickSSM 4",
            namespace=NAMESPACE,
            description="Bounded-Drive Oscillatory State Space Models (Nano 179K, Micro 389K, Base 1.43M) for Full Limit Order Book Microstructure Forecasting.",
            private=False,
        )
        col_url = f"https://huggingface.co/collections/{col.slug}"
        print(f"Created collection: {col_url}", flush=True)

    # 2. Export .safetensors + config.json + README.md and push each tier repo
    for tier in TIERS:
        repo_id = tier["repo_id"]
        api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            ck_f32 = torch.load(tier["f32_ckpt"], map_location="cpu", weights_only=False)
            ck_qat = torch.load(tier["qat_ckpt"], map_location="cpu", weights_only=False)

            sd_f32 = {k: v.contiguous() for k, v in ck_f32["state_dict"].items()}
            sd_qat = {k: v.contiguous() for k, v in ck_qat["state_dict"].items()}
            save_file(sd_f32, td / "model.safetensors")
            save_file(sd_qat, td / "model_int8_qat.safetensors")

            cfg_out = dict(ck_f32["config"])
            cfg_out["architectures"] = ["TickSSM4"]
            cfg_out["model_type"] = "tickssm4"
            (td / "config.json").write_text(json.dumps(cfg_out, indent=2))
            (td / "README.md").write_text(build_readme(tier, col_url))

            api.upload_folder(
                folder_path=str(td),
                repo_id=repo_id,
                repo_type="model",
                commit_message=f"Upload {tier['title']} FP32 + INT8 QAT safetensors, config, and Model Card",
            )
            print(f"Uploaded: https://huggingface.co/{repo_id}", flush=True)

        # Add to collection (ignore if already added)
        try:
            api.add_collection_item(
                collection_slug=col.slug,
                item_id=repo_id,
                item_type="model",
                note=tier["role"][:180],
                exists_ok=True,
            )
        except Exception as e:
            print(f"Note adding {repo_id} to collection: {e}", flush=True)

    out_meta = {
        "namespace": NAMESPACE,
        "collection_slug": col.slug,
        "collection_url": col_url,
        "repos": [f"https://huggingface.co/{t['repo_id']}" for t in TIERS],
    }
    (ROOT / "results" / "hf_release_urls.json").write_text(json.dumps(out_meta, indent=2))
    print("DONE! Collection URL:", col_url)


if __name__ == "__main__":
    main()
