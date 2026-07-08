#!/usr/bin/env bash
set -euo pipefail
set -x

# Public portfolio launcher for ALTo-Doc Stage-2 SFT.
# This keeps the training shape visible while using placeholder paths.

export PYTHONPATH="${PYTHONPATH:-}:$(pwd)"
export TF_CPP_MIN_LOG_LEVEL=3
export LAUNCHER=pytorch

GPUS="${GPUS:-4}"
BATCH_SIZE="${BATCH_SIZE:-16}"
PER_DEVICE_BATCH_SIZE="${PER_DEVICE_BATCH_SIZE:-2}"
GRADIENT_ACC=$((BATCH_SIZE / PER_DEVICE_BATCH_SIZE / GPUS))
MASTER_PORT="${MASTER_PORT:-34229}"

MODEL_NAME_OR_PATH="${MODEL_NAME_OR_PATH:-/path/to/InternVL2_5-8B}"
META_PATH="${META_PATH:-/path/to/public_or_private_train_manifest.json}"
OUTPUT_DIR="${OUTPUT_DIR:-./runs/stage2_alto_doc_public}"
DECODER_WEIGHTS="${DECODER_WEIGHTS:-/path/to/stage1_decoder_weights.pth}"
DEEPSPEED_CONFIG="${DEEPSPEED_CONFIG:-config/zero_stage2_config.json}"

mkdir -p "${OUTPUT_DIR}"

torchrun \
  --nnodes=1 \
  --node_rank=0 \
  --master_addr=127.0.0.1 \
  --nproc_per_node="${GPUS}" \
  --master_port="${MASTER_PORT}" \
  internvl/train/internvl_chat_finetune.py \
  --model_name_or_path "${MODEL_NAME_OR_PATH}" \
  --conv_style "internvl2_5" \
  --use_fast_tokenizer False \
  --output_dir "${OUTPUT_DIR}" \
  --meta_path "${META_PATH}" \
  --overwrite_output_dir True \
  --force_image_size 448 \
  --max_dynamic_patch 2 \
  --freeze_llm False \
  --freeze_mlp False \
  --freeze_backbone False \
  --dataloader_num_workers 4 \
  --num_train_epochs 1 \
  --per_device_train_batch_size "${PER_DEVICE_BATCH_SIZE}" \
  --gradient_accumulation_steps "${GRADIENT_ACC}" \
  --evaluation_strategy "no" \
  --save_strategy "steps" \
  --save_steps 600 \
  --save_total_limit 1 \
  --learning_rate 4e-5 \
  --weight_decay 0.05 \
  --warmup_ratio 0.03 \
  --lr_scheduler_type "cosine" \
  --logging_steps 1 \
  --max_seq_length 1024 \
  --do_train True \
  --grad_checkpoint True \
  --dynamic_image_size True \
  --use_thumbnail True \
  --ps_version "v2" \
  --deepspeed "${DEEPSPEED_CONFIG}" \
  --report_to "tensorboard" \
  --decoder_weights "${DECODER_WEIGHTS}" \
  --freeze_decoder True \
  --num_token_trained 32 \
  --mask_loss_weight 1.0 \
  2>&1 | tee -a "${OUTPUT_DIR}/training_log.txt"
