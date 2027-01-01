#!/usr/bin/env bash
set -euo pipefail
cd /mnt/bigdisk/netgen/tickssm4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=src
PY=/mnt/bigdisk/netgen/.venv/bin/python
OUT=results/v42_upgrade
mkdir -p "$OUT"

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
TEST_SHARDS=(
  data/shards_l2/binance-futures_BTCUSDT_2025-06-01
  data/shards_l2/binance-futures_ETHUSDT_2025-06-01
  data/shards_l2/binance-futures_SOLUSDT_2025-06-01
  data/shards_l2/binance-futures_DOGEUSDT_2025-06-01
  data/shards_l2/binance-futures_XRPUSDT_2025-06-01
)

echo "=== [1/2] 2 Extra Seeds for DeepLOB-GRU (Fair, Delta-B_t, 4500 steps, EMA) ==="
for SD in 123 456; do
  $PY -m tickssm4.train \
    --arch deeplob_gru_fair --seed "$SD" \
    --steps 4500 --batch-size 16 --lr 1e-3 --seq-len 512 \
    --train-shards "${TRAIN_SHARDS[@]}" \
    --test-shards "${TEST_SHARDS[@]}" \
    --out-dir "$OUT" --save-name "deeplob_gru_fair_s${SD}"
done

echo "=== [2/2] 2 Extra Seeds for TickSSM 4 Base (4500 steps, EMA) ==="
for SD in 123 456; do
  $PY -m tickssm4.train \
    --arch base_v4 --seed "$SD" \
    --steps 4500 --batch-size 16 --lr 8e-4 --seq-len 512 \
    --train-shards "${TRAIN_SHARDS[@]}" \
    --test-shards "${TEST_SHARDS[@]}" \
    --out-dir "$OUT" --save-name "base_v4_s${SD}"
done

echo "=== DONE V4.2 MULTISEED SPRINT ==="
