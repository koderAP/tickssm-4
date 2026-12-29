#!/usr/bin/env bash
set -euo pipefail

cd /mnt/bigdisk/netgen/tickssm4
PY=/mnt/bigdisk/netgen/.venv/bin/python
export PYTHONPATH=src
export OMP_NUM_THREADS=8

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

OUT=results/v42_tickssm4
mkdir -p "$OUT"
# Symlink frozen baselines from v41_l2_12day so summarize_v4_results.py compares side-by-side without re-running them!
ln -sf ../v41_l2_12day/tabular_baselines_eval.json "$OUT/tabular_baselines_eval.json"
ln -sf ../v41_l2_12day/deeplob_gru_eval.json "$OUT/deeplob_gru_eval.json"

echo "=== Training ONLY TickSSM 4.2 (Hybrid OscillatoryZOH + Residual GRU + L2+Delta + EMA, FP32) ==="
$PY -m tickssm4.train --arch micro_v4 --train-shards "${TRAIN_SHARDS[@]}" --test-shards "${TEST_SHARDS[@]}" --out-dir "$OUT" --steps 4500 --batch-size 32 --seq-len 512 --lr 1e-3 --qat-start-frac 1.1
$PY -m tickssm4.train --arch nano_v4  --train-shards "${TRAIN_SHARDS[@]}" --test-shards "${TEST_SHARDS[@]}" --out-dir "$OUT" --steps 4500 --batch-size 32 --seq-len 512 --lr 1.2e-3 --qat-start-frac 1.1

echo "=== DONE v4.2 ==="
