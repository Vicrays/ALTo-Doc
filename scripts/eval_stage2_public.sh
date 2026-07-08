#!/usr/bin/env bash
set -euo pipefail

# Public portfolio launcher for ALTo-Doc Stage-2 evaluation.
# Extra CLI arguments are forwarded to eval_test_stage2-all-cls.py.

export PYTHONPATH="${PYTHONPATH:-}:$(pwd)"

CHECKPOINT_PATH="${1:?Usage: scripts/eval_stage2_public.sh CKPT TEST_JSON OUT_DIR [extra args...]}"
TEST_JSON="${2:?Usage: scripts/eval_stage2_public.sh CKPT TEST_JSON OUT_DIR [extra args...]}"
OUT_DIR="${3:?Usage: scripts/eval_stage2_public.sh CKPT TEST_JSON OUT_DIR [extra args...]}"
shift 3

python eval_test_stage2-all-cls.py \
  --checkpoint "${CHECKPOINT_PATH}" \
  --test_json "${TEST_JSON}" \
  --output_dir "${OUT_DIR}" \
  "$@"
