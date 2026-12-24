#!/usr/bin/env bash
set -euo pipefail

checkpoint_args=()
if [[ -n "${CHECKPOINT:-}" ]]; then
  checkpoint_args=(--checkpoint "$CHECKPOINT")
fi
INPUT_DIR="${INPUT_DIR:?Set INPUT_DIR to your input package directory}"
OUTPUT_DIR="${OUTPUT_DIR:-./outputs/worldverse_ar}"
NUM_GPUS="${NUM_GPUS:-1}"

if [[ "$NUM_GPUS" -eq 1 ]]; then
  python infer.py \
    --config configs/worldverse_ar.yaml \
    "${checkpoint_args[@]}" \
    --input "$INPUT_DIR" \
    --output "$OUTPUT_DIR" \
    --no-resident-models \
    "$@"
else
  # Multi-GPU WorldVerse-AR (4 steps, no CFG): SP = NUM_GPUS (divides gcd(40, 16) = 8).
  torchrun --standalone --nproc_per_node="$NUM_GPUS" infer.py \
    --config configs/worldverse_ar.yaml \
    "${checkpoint_args[@]}" \
    --input "$INPUT_DIR" \
    --output "$OUTPUT_DIR" \
    --sequence-parallel-size "$NUM_GPUS" \
    "$@"
fi
