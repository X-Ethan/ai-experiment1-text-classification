#!/bin/bash
set -euo pipefail
cd /workspace/ai-homework3-cifar10
PY=/workspace/venv-cifar10/bin/python
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export CIFAR_DATA=/workspace/data/cifar10
LOG=results/train_all.log
mkdir -p results figures checkpoints
{
  echo "===== START $(date) ====="
  $PY -u main.py --experiment secnn_aug --epochs 30 --patience 7 --batch-size 128 --num-workers 2
  echo "===== secnn_aug DONE $(date) ====="
  $PY -u main.py --experiment secnn_noaug --epochs 30 --patience 7 --batch-size 128 --num-workers 2
  echo "===== secnn_noaug DONE $(date) ====="
  $PY -u main.py --experiment mobilenet --mnet-epochs 8 --mnet-patience 3 --batch-size 128 --num-workers 2
  echo "===== mobilenet DONE $(date) ====="
  $PY -u main.py --eval-only --experiment all
  echo "===== ALL DONE $(date) ====="
} 2>&1 | tee -a "$LOG"
