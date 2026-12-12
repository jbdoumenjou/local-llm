#!/usr/bin/env bash
# Installs the Pi coding agent and registers the local server as a Pi provider.
#
# The provider is merged into Pi's models.json: other providers and settings
# already in that file are kept, and the previous file is backed up.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

PI_PACKAGE="@earendil-works/pi-coding-agent"
PI_PROVIDER="llama-local"
PI_DIR="${PI_CODING_AGENT_DIR:-$HOME/.pi/agent}"
MODELS_JSON="$PI_DIR/models.json"

# --- 1. Node.js >= 22.19 ------------------------------------------------------
command -v node >/dev/null || die "Node.js is required: sudo pacman -S nodejs npm"
node_version=$(node -p 'process.versions.node')
if ! node -e '
  const [maj, min] = process.versions.node.split(".").map(Number);
  process.exit(maj > 22 || (maj === 22 && min >= 19) ? 0 : 1);'; then
  die "Pi needs Node.js >= 22.19 (found $node_version)"
fi
info "Node.js $node_version"

# --- 2. Install Pi --------------------------------------------------------------
# --ignore-scripts: do not run install scripts from the dependency tree,
# as recommended by the Pi README for npm installs.
info "Installing $PI_PACKAGE@$PI_VERSION"
npm install -g --ignore-scripts "$PI_PACKAGE@$PI_VERSION"
command -v pi >/dev/null \
  || die "pi is not on PATH: add \"\$(npm prefix -g)/bin\" to PATH"
info "Installed: $(pi --version 2>/dev/null || echo "pi $PI_VERSION")"

# --- 3. Register the local server in models.json --------------------------------
provider=$(jq -n \
  --arg baseUrl "$BASE_URL/v1" \
  --arg id "$MODEL_ALIAS" \
  --argjson ctx "$CTX_SIZE" \
  --argjson maxTokens "$PI_MAX_TOKENS" '{
    name: "llama.cpp (local)",
    baseUrl: $baseUrl,
    api: "openai-completions",
    apiKey: "local",
    models: [{
      id: $id,
      name: "Qwen3-Coder-30B-A3B (local)",
      reasoning: false,
      input: ["text"],
      contextWindow: $ctx,
      maxTokens: $maxTokens,
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 }
    }]
  }')

mkdir -p "$PI_DIR"
if [[ -f "$MODELS_JSON" ]]; then
  jq empty "$MODELS_JSON" 2>/dev/null \
    || die "$MODELS_JSON is not plain JSON (comments or trailing commas?): fix it and re-run"
  backup="$MODELS_JSON.bak.$(date +%Y%m%d-%H%M%S)"
  cp "$MODELS_JSON" "$backup"
  info "Backed up existing models.json to $backup"
  current=$(cat "$MODELS_JSON")
else
  current='{"$schema": "https://pi.dev/schemas/models.schema.json"}'
fi

tmp=$(mktemp "$PI_DIR/models.json.XXXXXX")
jq --arg key "$PI_PROVIDER" --argjson p "$provider" \
  '.providers = ((.providers // {}) + {($key): $p})' <<<"$current" > "$tmp"
mv "$tmp" "$MODELS_JSON"
info "Provider \"$PI_PROVIDER\" written to $MODELS_JSON"

cat <<EOF

Start the server (scripts/serve.sh), then in a project directory:

    pi --provider $PI_PROVIDER --model $MODEL_ALIAS

To make it the default, pick it with /model inside Pi and press Ctrl+S.
EOF
