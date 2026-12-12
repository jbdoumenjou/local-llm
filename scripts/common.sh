# Sourced by the other scripts: loads the configuration.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# shellcheck source=../config/llm.env
source "$ROOT/config/llm.env"
if [[ -f "$ROOT/config/llm.local.env" ]]; then
  # shellcheck source=/dev/null
  source "$ROOT/config/llm.local.env"
fi

MODEL_PATH="$MODEL_DIR/$MODEL_FILE"
BASE_URL="http://$HOST:$PORT"

die() { echo "error: $*" >&2; exit 1; }
info() { echo "==> $*"; }
