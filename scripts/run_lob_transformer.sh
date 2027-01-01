#!/usr/bin/env bash
set -euo pipefail
cd /mnt/bigdisk/netgen/tickssm4
PY=/mnt/bigdisk/netgen/.venv/bin/python
export PYTHONPATH=/mnt/bigdisk/netgen/tickssm4/src

TRAIN_SHARDS=(
  data/shards_l2/binance-futures_BTCUSDT_2025-01-01
  data/shards_l2/binance-futures_ETHUSDT_2025-01-01
  data/shards_l2/binance-futures_SOLUSDT_2025-01-01
  data/shards_l2/binance-futures_BTCUSDT_2025-02-01
  data/shards_l2/binance-futures_ETHUSDT_2025-02-01
  data/shards_l2/binance-futures_SOLUSDT_2025-02-01
  data/shards_l2/binance-futures_BTCUSDT_2025-03-01
  data/shards_l2/binance-futures_ETHUSDT_2025-03-01
  data/shards_l2/binance-futures_SOLUSDT_2025-03-01
  data/shards_l2/binance-futures_BTCUSDT_2025-04-01
  data/shards_l2/binance-futures_ETHUSDT_2025-04-01
  data/shards_l2/binance-futures_SOLUSDT_2025-04-01
)
JUN_SHARDS=(
  data/shards_l2/binance-futures_BTCUSDT_2025-06-01
  data/shards_l2/binance-futures_ETHUSDT_2025-06-01
  data/shards_l2/binance-futures_SOLUSDT_2025-06-01
  data/shards_l2/binance-futures_DOGEUSDT_2025-06-01
  data/shards_l2/binance-futures_XRPUSDT_2025-06-01
)

echo "=== Training Matched Causal LOB-Transformer (354K, 4500 steps, EMA, seed 42) ==="
$PY -m tickssm4.train \
  --arch lob_transformer \
  --train-shards "${TRAIN_SHARDS[@]}" \
  --test-shards "${JUN_SHARDS[@]}" \
  --out-dir results/v42_upgrade \
  --save-name lob_transformer \
  --steps 4500 --batch-size 16 --seq-len 512 --lr 1e-3 --qat-start-frac 1.1 --seed 42

echo "=== Evaluating LOB-Transformer on Far-OOT + Latency + 50-Shuffle + Jump Cal ==="
$PY scripts/eval_lob_transformer_full.py

echo "=== DONE LOB-TRANSFORMER ==="
