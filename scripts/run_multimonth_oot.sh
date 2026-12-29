#!/usr/bin/env bash
set -euo pipefail

cd /mnt/bigdisk/netgen/tickssm4
PY=/mnt/bigdisk/netgen/.venv/bin/python
export PYTHONPATH=src
export OMP_NUM_THREADS=8

echo "=== [1/2] Ingesting Multi-Month OOT L2 Shards (Aug & Oct 2025, incl. unseen SUI & AVAX) ==="
$PY -m tickssm4.ingest_tardis \
  --symbols BTCUSDT ETHUSDT SOLUSDT SUIUSDT AVAXUSDT \
  --dates 2025-08-01 2025-10-01 \
  --max-book-rows 250000

OOT_SHARDS=(
  data/shards_l2/binance-futures_BTCUSDT_2025-08-01
  data/shards_l2/binance-futures_ETHUSDT_2025-08-01
  data/shards_l2/binance-futures_SOLUSDT_2025-08-01
  data/shards_l2/binance-futures_SUIUSDT_2025-08-01
  data/shards_l2/binance-futures_AVAXUSDT_2025-08-01
  data/shards_l2/binance-futures_BTCUSDT_2025-10-01
  data/shards_l2/binance-futures_ETHUSDT_2025-10-01
  data/shards_l2/binance-futures_SOLUSDT_2025-10-01
  data/shards_l2/binance-futures_SUIUSDT_2025-10-01
  data/shards_l2/binance-futures_AVAXUSDT_2025-10-01
)

echo "=== [2/2] Evaluating All TickSSM 4 Tiers + DeepLOB-GRU Zero-Shot on 10 Multi-Month OOT Shards ==="
$PY scripts/eval_multimonth_oot.py \
  --shards "${OOT_SHARDS[@]}" \
  --v4-dir results/v43_bounded \
  --gru-ckpt results/v41_l2_12day/deeplob_gru_best.pt \
  --out-json results/v43_bounded/multimonth_oot_eval.json

echo "=== DONE MULTI-MONTH OOT ==="
