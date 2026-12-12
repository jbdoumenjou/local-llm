#!/usr/bin/env bash
# Downloads the GGUF model from Hugging Face (resumable) and verifies its checksum.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

if [[ -f "$MODEL_PATH" ]]; then
  info "Model already present: $MODEL_PATH"
  exit 0
fi

mkdir -p "$MODEL_DIR"

free_bytes=$(df --output=avail -B1 "$MODEL_DIR" | tail -1)
(( free_bytes > MODEL_SIZE_BYTES + 1000000000 )) \
  || die "not enough disk space in $MODEL_DIR (need ~$((MODEL_SIZE_BYTES / 1000000000)) GB)"

url="https://huggingface.co/$MODEL_REPO/resolve/main/$MODEL_FILE"
part="$MODEL_PATH.part"

info "Downloading $MODEL_FILE (~$((MODEL_SIZE_BYTES / 1000000000)) GB)"
info "Interrupted? Re-run this script: the download resumes."
curl --fail --location --continue-at - --output "$part" "$url"

info "Verifying SHA-256"
echo "$MODEL_SHA256  $part" | sha256sum --check --status \
  || die "checksum mismatch: delete $part and re-run"

mv "$part" "$MODEL_PATH"
info "Model ready: $MODEL_PATH"
info "Next: scripts/serve.sh"
