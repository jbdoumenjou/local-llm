# Thin wrapper around scripts/: no logic here, every target calls one script.
# Extra arguments for the server: make serve ARGS="--ctx-size 32768"

.DEFAULT_GOAL := help
.PHONY: help setup install download serve check service pi

help: ## List available targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F ':.*## ' '{printf "  %-10s %s\n", $$1, $$2}'

setup: install download ## Install llama.cpp, then download the model

install: ## Install llama.cpp and the Vulkan backend (sudo)
	./scripts/install.sh

download: ## Download and verify the model (~18.6 GB, resumable)
	./scripts/download-model.sh

serve: ## Start the server (extra flags: ARGS="...")
	./scripts/serve.sh $(ARGS)

check: ## Smoke-test the running server and print its speed
	./scripts/check.sh

service: ## Install the systemd user service
	./scripts/install-service.sh

pi: ## Install the Pi coding agent and register the local server
	./scripts/install-pi.sh
