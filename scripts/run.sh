#!/usr/bin/env bash
set -euo pipefail

checkpoint_args=()
if [[ -n "${CHECKPOINT:-}" ]]; then
  checkpoint_args=(--checkpoint "$CHECKPOINT")
fi
INPUT_DIR="${INPUT_DIR:?Set INPUT_DIR to your input package directory}"
OUTPUT_DIR="${OUTPUT_DIR:-./outputs/worldverse}"
NUM_GPUS="${NUM_GPUS:-1}"

if [[ "$NUM_GPUS" -eq 1 ]]; then
  python infer.py \
    --config configs/worldverse.yaml \
    "${checkpoint_args[@]}" \
    --input "$INPUT_DIR" \
    --output "$OUTPUT_DIR" \
    --no-resident-models \
    "$@"
else
  # Multi-GPU WorldVerse (35 steps, CFG 5): CFG2 x SP(NUM_GPUS/2).
  # SP size must divide gcd(40, 16) = 8, so use NUM_GPUS in {2, 4, 8, 16}.
  if (( NUM_GPUS % 2 != 0 )); then
    echo "Error: multi-GPU WorldVerse CFG parallelism requires an even NUM_GPUS (e.g. 2, 4, or 8), got $NUM_GPUS" >&2
    exit 1
  fi
  torchrun --standalone --nproc_per_node="$NUM_GPUS" infer.py \
    --config configs/worldverse.yaml \
    "${checkpoint_args[@]}" \
    --input "$INPUT_DIR" \
    --output "$OUTPUT_DIR" \
    --cfg-parallel --sequence-parallel-size $((NUM_GPUS / 2)) \
    "$@"
fi
