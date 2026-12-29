#!/usr/bin/env bash
set -euo pipefail

cd /mnt/bigdisk/netgen/tickssm4
PY=/mnt/bigdisk/netgen/.venv/bin/python
export PYTHONPATH=src
export OMP_NUM_THREADS=8

echo "=== [1/3] Ingesting 12 Train L2+Trade Shards (Jan, Feb, Mar, Apr 2025) ==="
$PY -m tickssm4.ingest_tardis \
  --symbols BTCUSDT ETHUSDT SOLUSDT \
  --dates 2025-01-01 2025-02-01 2025-03-01 2025-04-01 \
  --max-book-rows 300000

echo "=== [2/3] Ensuring 5 OOT Test Shards (Jun 2025, incl. unseen DOGE & XRP) ==="
$PY -m tickssm4.ingest_tardis \
  --symbols BTCUSDT ETHUSDT SOLUSDT DOGEUSDT XRPUSDT \
  --dates 2025-06-01 \
  --max-book-rows 300000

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

OUT=results/v41_l2_12day

echo "=== [3/3] Running v4.1 (Log-HAR + Corr Loss + Stateful Eval) on 12-Day Multi-Regime L2 ==="
if [ ! -f "$OUT/tabular_baselines_eval.json" ]; then
  $PY -m tickssm4.train --arch tabular --train-shards "${TRAIN_SHARDS[@]}" --test-shards "${TEST_SHARDS[@]}" --out-dir "$OUT"
fi
$PY -m tickssm4.train --arch deeplob_gru --train-shards "${TRAIN_SHARDS[@]}" --test-shards "${TEST_SHARDS[@]}" --out-dir "$OUT" --steps 4000 --batch-size 32 --seq-len 512 --lr 1e-3
$PY -m tickssm4.train --arch nano_v4 --train-shards "${TRAIN_SHARDS[@]}" --test-shards "${TEST_SHARDS[@]}" --out-dir "$OUT" --steps 4000 --batch-size 32 --seq-len 512 --lr 1.2e-3
$PY -m tickssm4.train --arch micro_v4 --train-shards "${TRAIN_SHARDS[@]}" --test-shards "${TEST_SHARDS[@]}" --out-dir "$OUT" --steps 4000 --batch-size 32 --seq-len 512 --lr 1e-3

echo "=== DONE v4.1 ==="
