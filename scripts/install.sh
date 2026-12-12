#!/usr/bin/env bash
# Installs llama.cpp and its Vulkan backend from the official Arch/Manjaro repos.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

info "Installing llama-cpp, ggml-vulkan and vulkan-tools (needs sudo)"
sudo pacman -S --needed llama-cpp ggml-vulkan vulkan-tools curl jq

info "Checking that Vulkan sees a GPU"
if ! vulkaninfo --summary 2>/dev/null | grep -q 'deviceName'; then
  die "vulkaninfo found no device: install vulkan-radeon (AMD) and reboot"
fi
vulkaninfo --summary 2>/dev/null | grep -E 'deviceName' | sed 's/^\s*/    /'

info "Checking that llama.cpp loads the Vulkan backend"
if llama-server --list-devices 2>&1 | grep -qi vulkan; then
  llama-server --list-devices 2>&1 | grep -i vulkan | sed 's/^\s*/    /'
else
  die "llama-server does not list a Vulkan device (is ggml-vulkan installed?)"
fi

info "Done. Next: scripts/download-model.sh"
