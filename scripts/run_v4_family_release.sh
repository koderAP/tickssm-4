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

OUT=results/v43_bounded

echo "=== [1/4] 600-step STE INT8 QAT fine-tune: TickSSM 4 Nano ==="
$PY -m tickssm4.train --arch nano_v4 --init-ckpt "$OUT/nano_v4_best.pt" --save-name nano_v4_qat \
  --train-shards "${TRAIN_SHARDS[@]}" --test-shards "${TEST_SHARDS[@]}" \
  --out-dir "$OUT" --steps 600 --batch-size 16 --seq-len 512 --lr 1.5e-4 --qat-start-frac 0.0

echo "=== [2/4] 600-step STE INT8 QAT fine-tune: TickSSM 4 Micro ==="
$PY -m tickssm4.train --arch micro_v4 --init-ckpt "$OUT/micro_v4_best.pt" --save-name micro_v4_qat \
  --train-shards "${TRAIN_SHARDS[@]}" --test-shards "${TEST_SHARDS[@]}" \
  --out-dir "$OUT" --steps 600 --batch-size 16 --seq-len 512 --lr 1.5e-4 --qat-start-frac 0.0

echo "=== [3/4] Train Flagship TickSSM 4 Base (~1.45M, FP32+EMA) ==="
$PY -m tickssm4.train --arch base_v4 --save-name base_v4 \
  --train-shards "${TRAIN_SHARDS[@]}" --test-shards "${TEST_SHARDS[@]}" \
  --out-dir "$OUT" --steps 4500 --batch-size 16 --seq-len 512 --lr 8e-4 --qat-start-frac 1.1

echo "=== [4/4] 600-step STE INT8 QAT fine-tune: TickSSM 4 Base ==="
$PY -m tickssm4.train --arch base_v4 --init-ckpt "$OUT/base_v4_best.pt" --save-name base_v4_qat \
  --train-shards "${TRAIN_SHARDS[@]}" --test-shards "${TEST_SHARDS[@]}" \
  --out-dir "$OUT" --steps 600 --batch-size 16 --seq-len 512 --lr 1e-4 --qat-start-frac 0.0

echo "=== DONE FULL TICKSSM 4 FAMILY ==="
