#!/usr/bin/env bash
# Smoke test against a running server: health, model list, one completion with speed.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

info "Health: $BASE_URL/health"
curl --fail --silent "$BASE_URL/health" | jq -c . \
  || die "server not reachable: start it with scripts/serve.sh"

info "Models"
curl --fail --silent "$BASE_URL/v1/models" | jq -r '.data[].id'

info "Test completion"
response=$(curl --fail --silent "$BASE_URL/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d "$(jq -n --arg m "$MODEL_ALIAS" '{
        model: $m,
        max_tokens: 200,
        messages: [{role: "user",
                    content: "Write a Go function that reverses a string correctly for Unicode. Code only."}]
      }')")

echo "$response" | jq -r '.choices[0].message.content'
echo
echo "$response" | jq -r '.timings
  | "prompt: \(.prompt_per_second | floor) tok/s   generation: \(.predicted_per_second | floor) tok/s"'
