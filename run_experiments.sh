#!/usr/bin/env bash
set -euo pipefail

OUTPUT_DIR="${OUTPUT_DIR:-outputs}"
TRAIN_STEPS="${TRAIN_STEPS:-50000}"
TIMESTEPS="${TIMESTEPS:-1000}"
BATCH_SIZE="${BATCH_SIZE:-128}"
SAVE_EVERY="${SAVE_EVERY:-5000}"
LOG_EVERY="${LOG_EVERY:-100}"
BUCKET_COUNT="${BUCKET_COUNT:-10}"
USE_WANDB="${USE_WANDB:-0}"
WANDB_PROJECT="${WANDB_PROJECT:-noise-schedule-geometry}"
WANDB_ENTITY="${WANDB_ENTITY:-}"
DEVICE_INFO="$(python - <<'PY'
import torch
print("cuda" if torch.cuda.is_available() else "cpu")
PY
)"

echo "Running on ${DEVICE_INFO}"

WANDB_ARGS=()
if [ "${USE_WANDB}" = "1" ]; then
  WANDB_ARGS+=(--use-wandb --wandb-project "${WANDB_PROJECT}")
  if [ -n "${WANDB_ENTITY}" ]; then
    WANDB_ARGS+=(--wandb-entity "${WANDB_ENTITY}")
  fi
fi

for SCHEDULE in linear cosine exponential; do
  python train.py \
    --schedule "${SCHEDULE}" \
    --output-dir "${OUTPUT_DIR}" \
    --train-steps "${TRAIN_STEPS}" \
    --timesteps "${TIMESTEPS}" \
    --batch-size "${BATCH_SIZE}" \
    --save-every "${SAVE_EVERY}" \
    --log-every "${LOG_EVERY}" \
    --bucket-count "${BUCKET_COUNT}" \
    "${WANDB_ARGS[@]}"

  python sample.py \
    --schedule "${SCHEDULE}" \
    --checkpoint "${OUTPUT_DIR}/${SCHEDULE}/checkpoints/step_$(printf "%06d" "${TRAIN_STEPS}").pt" \
    --output-dir "${OUTPUT_DIR}" \
    --timesteps "${TIMESTEPS}" \
    "${WANDB_ARGS[@]}"
done

python plot_metrics.py --output-dir "${OUTPUT_DIR}"
