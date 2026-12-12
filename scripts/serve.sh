#!/usr/bin/env bash
# Starts the OpenAI-compatible server. Extra arguments are passed to llama-server.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

[[ -f "$MODEL_PATH" ]] || die "model not found: $MODEL_PATH (run scripts/download-model.sh)"

# --n-gpu-layers 999 : put every layer on the GPU...
# --n-cpu-moe N      : ...except the expert weights of N layers, kept in RAM
# --jinja            : use the model's chat template (required for tool calling)
exec llama-server \
  --model "$MODEL_PATH" \
  --alias "$MODEL_ALIAS" \
  --host "$HOST" --port "$PORT" \
  --n-gpu-layers 999 \
  --n-cpu-moe "$N_CPU_MOE" \
  --ctx-size "$CTX_SIZE" \
  --cache-type-k "$CACHE_TYPE" --cache-type-v "$CACHE_TYPE" \
  --flash-attn on \
  --threads "$THREADS" \
  --jinja \
  --temp "$TEMP" --top-p "$TOP_P" --top-k "$TOP_K" \
  --repeat-penalty "$REPEAT_PENALTY" \
  "$@"
