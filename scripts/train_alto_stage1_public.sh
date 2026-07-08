#!/usr/bin/env bash
set -euo pipefail

# Public portfolio launcher for ALTo-Doc Stage-1 mask tokenizer training.
# Replace placeholder paths/configs before using it in a private environment.

export PYTHONPATH="${PYTHONPATH:-}:$(pwd)"

GPUS="${GPUS:-4}"
MASTER_PORT="${MASTER_PORT:-29501}"
CONFIG_PATH="${CONFIG_PATH:-config/config_alto_stage1_segformer.py}"

torchrun \
  --nproc_per_node="${GPUS}" \
  --master_port="${MASTER_PORT}" \
  trainers/main_multi_nodes.py \
  "config=${CONFIG_PATH}"
