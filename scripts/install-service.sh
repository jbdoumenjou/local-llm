#!/usr/bin/env bash
# Optional: installs a systemd *user* service so the server can run in the background.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

unit_dir="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
unit="$unit_dir/local-llm.service"
mkdir -p "$unit_dir"

cat > "$unit" <<EOF
[Unit]
Description=Local LLM server (llama.cpp, Vulkan, $MODEL_ALIAS)

[Service]
ExecStart=$ROOT/scripts/serve.sh
Restart=on-failure
RestartSec=5

[Install]
WantedBy=default.target
EOF

systemctl --user daemon-reload
info "Installed $unit"
echo "    start now:        systemctl --user start local-llm"
echo "    start at login:   systemctl --user enable local-llm"
echo "    logs:             journalctl --user -u local-llm -f"
