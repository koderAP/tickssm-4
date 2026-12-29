#!/usr/bin/env bash
set -euo pipefail

cd /mnt/bigdisk/netgen/tickssm4
PY=/mnt/bigdisk/netgen/.venv/bin/python
export PYTHONPATH=src
export OMP_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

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

FAR_SHARDS=(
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

OUT=results/v4_sota_sprint
mkdir -p "$OUT"

echo "=== [1/4] Fast SOTA Diagnostics (Far-OOT HAR/LGBM, Triton T-sweep, DOGE drift, Fee/CI95, 60d Daily) ==="
$PY scripts/extract_sota_diagnostics.py

echo "=== [2/4] Fair DeepLOB-GRU (with Delta-B_t, 4500 steps, EMA) ==="
$PY -m tickssm4.train --arch deeplob_gru_fair --save-name deeplob_gru_fair \
  --train-shards "${TRAIN_SHARDS[@]}" --test-shards "${TEST_SHARDS[@]}" \
  --out-dir "$OUT" --steps 4500 --batch-size 16 --seq-len 512 --lr 1e-3 --seed 42

echo "=== [3/4] True 1-Factor Controlled Ablations on Nano (4500 steps, EMA, seed 42) ==="
for ABL in nano_abl_no_complex nano_abl_unbounded nano_abl_no_gru nano_abl_no_delta nano_abl_no_har; do
  $PY -m tickssm4.train --arch "$ABL" --save-name "$ABL" \
    --train-shards "${TRAIN_SHARDS[@]}" --test-shards "${TEST_SHARDS[@]}" \
    --out-dir "$OUT" --steps 4500 --batch-size 16 --seq-len 512 --lr 1.2e-3 --qat-start-frac 1.1 --seed 42
done

echo "=== [4/4] Multi-Seed Variance (Seeds 123 & 456) on TickSSM 4 Nano ==="
for SD in 123 456; do
  $PY -m tickssm4.train --arch nano_v4 --save-name "nano_v4_s${SD}" \
    --train-shards "${TRAIN_SHARDS[@]}" --test-shards "${TEST_SHARDS[@]}" \
    --out-dir "$OUT" --steps 4500 --batch-size 16 --seq-len 512 --lr 1.2e-3 --qat-start-frac 1.1 --seed "$SD"
done

echo "=== DONE STAGE 1 SOTA SPRINT ==="
