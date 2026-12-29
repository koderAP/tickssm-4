#!/usr/bin/env bash
set -euo pipefail

cd /mnt/bigdisk/netgen/tickssm4
PY=/mnt/bigdisk/netgen/.venv/bin/python
export PYTHONPATH=src
export OMP_NUM_THREADS=8

echo "=== [1/3] Ingesting Train L2+Trade Shards (Jan & Mar 2025) ==="
$PY -m tickssm4.ingest_tardis \
  --symbols BTCUSDT ETHUSDT SOLUSDT \
  --dates 2025-01-01 2025-03-01 \
  --max-book-rows 300000

echo "=== [2/3] Ingesting OOT Test L2+Trade Shards (Jun 2025, incl. unseen DOGE & XRP) ==="
$PY -m tickssm4.ingest_tardis \
  --symbols BTCUSDT ETHUSDT SOLUSDT DOGEUSDT XRPUSDT \
  --dates 2025-06-01 \
  --max-book-rows 300000

TRAIN_SHARDS=(
  data/shards_l2/binance-futures_BTCUSDT_2025-01-01
  data/shards_l2/binance-futures_ETHUSDT_2025-01-01
  data/shards_l2/binance-futures_SOLUSDT_2025-01-01
  data/shards_l2/binance-futures_BTCUSDT_2025-03-01
  data/shards_l2/binance-futures_ETHUSDT_2025-03-01
  data/shards_l2/binance-futures_SOLUSDT_2025-03-01
)

TEST_SHARDS=(
  data/shards_l2/binance-futures_BTCUSDT_2025-06-01
  data/shards_l2/binance-futures_ETHUSDT_2025-06-01
  data/shards_l2/binance-futures_SOLUSDT_2025-06-01
  data/shards_l2/binance-futures_DOGEUSDT_2025-06-01
  data/shards_l2/binance-futures_XRPUSDT_2025-06-01
)

OUT=results/v4_l2_benchmark_run1

echo "=== [3/3] Running All Models on Exact Same L2 Shards ==="
if [ ! -f "$OUT/tabular_baselines_eval.json" ]; then
  $PY -m tickssm4.train --arch tabular --train-shards "${TRAIN_SHARDS[@]}" --test-shards "${TEST_SHARDS[@]}" --out-dir "$OUT"
fi
$PY -m tickssm4.train --arch v3_l1_ablation --train-shards "${TRAIN_SHARDS[@]}" --test-shards "${TEST_SHARDS[@]}" --out-dir "$OUT" --steps 3000 --batch-size 32 --seq-len 512 --lr 1e-3
$PY -m tickssm4.train --arch deeplob_gru --train-shards "${TRAIN_SHARDS[@]}" --test-shards "${TEST_SHARDS[@]}" --out-dir "$OUT" --steps 3000 --batch-size 32 --seq-len 512 --lr 1e-3
$PY -m tickssm4.train --arch nano_v4 --train-shards "${TRAIN_SHARDS[@]}" --test-shards "${TEST_SHARDS[@]}" --out-dir "$OUT" --steps 3000 --batch-size 32 --seq-len 512 --lr 1.2e-3
$PY -m tickssm4.train --arch micro_v4 --train-shards "${TRAIN_SHARDS[@]}" --test-shards "${TEST_SHARDS[@]}" --out-dir "$OUT" --steps 3000 --batch-size 32 --seq-len 512 --lr 1e-3

echo "=== DONE ==="
