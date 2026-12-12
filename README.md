# local-llm

A local coding model on a Linux desktop with an AMD GPU, tuned to give the best
quality-to-speed ratio this hardware allows.

**Stack:** `llama.cpp` (Vulkan backend) serving **Qwen3-Coder-30B-A3B** (Q4_K_M)
through an OpenAI-compatible API on `http://127.0.0.1:8080/v1`.

```bash
./scripts/install.sh          # llama.cpp + Vulkan backend (official repos)
./scripts/download-model.sh   # ~18.6 GB, resumable, checksum-verified
./scripts/serve.sh            # start the server
./scripts/check.sh            # smoke test + measured speed (in another terminal)
```

---

## Contents

1. [Target hardware](#1-target-hardware)
2. [Tools and why they were chosen](#2-tools-and-why-they-were-chosen)
3. [Alternatives considered](#3-alternatives-considered)
4. [Installation](#4-installation)
5. [Using the model](#5-using-the-model)
6. [Tuning](#6-tuning)
7. [Troubleshooting](#7-troubleshooting)
8. [What to expect](#8-what-to-expect)
9. [Repository layout](#9-repository-layout)
10. [References](#10-references)

---

## 1. Target hardware

| Component | Spec | Consequence |
|---|---|---|
| CPU | AMD Ryzen 9 3900X, 12 cores / 24 threads | Runs the model layers kept in RAM |
| RAM | 32 GB | Holds most of the model weights |
| GPU | AMD Radeon RX 5700 XT (Navi 10, gfx1010), 8 GB VRAM | Too small for the whole model; **not officially supported by ROCm** |
| OS | Manjaro Linux | Official Arch repos ship llama.cpp with a Vulkan backend |

Two constraints drive every choice below:

- **GPU API:** ROCm (AMD's CUDA equivalent) does not officially support gfx1010.
  **Vulkan** works out of the box with the Mesa RADV driver, so the engine must
  have a good Vulkan backend.
- **Memory:** 8 GB of VRAM cannot hold a capable coding model. The model must
  run well when split between GPU and system RAM.

## 2. Tools and why they were chosen

### Inference engine: llama.cpp with the Vulkan backend

- **What:** C/C++ inference engine for GGUF models, with `llama-server`, an
  HTTP server exposing an OpenAI-compatible API.
- **Packages:** `llama-cpp` and `ggml-vulkan`, from the official `extra` repo.
- **Why:**
  - Its Vulkan backend is the most mature way to use this GPU without ROCm.
  - `--n-cpu-moe` places the expert weights of a Mixture-of-Experts (MoE)
    model in RAM and everything else on the GPU. This is the key to running a
    30B model fast on 8 GB of VRAM (see below).
  - Fine control over context size, KV-cache precision and threads.
  - Official repo packages: signed, updated with the system, no AUR build.
    The Vulkan backend is a separate plugin (`/usr/lib/ggml/libggml-vulkan.so`)
    that `llama-server` loads at startup.
- **Refs:** <https://github.com/ggml-org/llama.cpp>,
  [server docs](https://github.com/ggml-org/llama.cpp/tree/master/tools/server),
  [package](https://archlinux.org/packages/extra/x86_64/llama-cpp/)

### Model: Qwen3-Coder-30B-A3B-Instruct

- **What:** Alibaba's coding model, 30.5B parameters in total, **3.3B active
  per token** (Mixture-of-Experts, 128 experts, 8 used per token).
  Apache-2.0 license.
- **Why:**
  - **MoE suits this hardware.** Each token only computes about 3B parameters,
    so it runs at roughly the speed of a 3B model while having the knowledge of
    a 30B one. The bulk of the weights (the experts) can sit in RAM: the CPU
    only touches the 8 experts selected for each token.
  - Trained specifically for code and **agentic use (tool calling)**, which is
    what editors and coding agents need.
  - Long native context (256k), so 64k is well within what it was trained for.
- **Why not the alternatives:**
  - A dense 7–8B model fits entirely in VRAM and is faster, but is clearly
    weaker at coding and at following agent instructions.
  - A dense 27–32B model is stronger but would run mostly from RAM at a few
    tokens per second.
  - General Qwen MoE models (e.g. Qwen3.6-35B-A3B, Qwen4-35B-A3B) are a good
    swap if you want more general reasoning and design discussion and less
    pure coding. Only `MODEL_REPO` / `MODEL_FILE` in `config/llm.env` change.
- **Refs:** [Qwen3-Coder](https://github.com/QwenLM/Qwen3-Coder),
  [model card](https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct)

### Quantization: Q4_K_M GGUF from Unsloth

- **What:** 4-bit quantization (~4.8 bits/weight on average), 18.6 GB file.
- **Why:** The usual sweet spot. The quality loss versus 8-bit is small, while
  the size is half. Larger quantizations would not fit well in 32 GB of RAM
  together with the OS and your apps; smaller ones (Q3, Q2) degrade code
  quality noticeably. Unsloth publishes well-maintained GGUF conversions with
  fixed chat templates.
- **Ref:** <https://huggingface.co/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF>

### Server settings and memory layout

```
 Client (editor, agent, curl)
        │  OpenAI-compatible HTTP API, 127.0.0.1:8080
        ▼
 llama-server ── Vulkan ──► GPU, 8 GB VRAM
        │                    attention + shared weights (~1.5 GB)
        │                    KV cache, 64k tokens at q8_0 (~3.3 GB)
        │                    experts of the first few layers
        │
        └──── CPU, 12 threads ► RAM, 32 GB
                             experts of the other layers (~16 GB)
```

| Setting | Value | Why |
|---|---|---|
| `--n-gpu-layers 999` | all | Every layer goes to the GPU by default... |
| `--n-cpu-moe` | 44 of 48 | ...except the experts of 44 layers, kept in RAM. Starting value; [tune it](#6-tuning) |
| `--ctx-size` | 65536 | Enough for an agent to read several files and keep a conversation |
| `--cache-type-k/v` | `q8_0` | Halves KV-cache memory versus f16, with negligible quality loss |
| `--flash-attn` | on | Less memory and faster attention; required for a quantized V cache |
| `--threads` | 12 | One per physical core; hyper-threads do not help here |
| `--jinja` | on | Uses the model's own chat template; required for tool calling |
| Sampling | temp 0.7, top-p 0.8, top-k 20, repeat 1.05 | Values recommended by the Qwen3-Coder model card |

All values live in `config/llm.env`.

### Clients (optional)

Any tool that speaks the OpenAI API can use the server. Three are set up here:

| Tool | Kind | Why | Ref |
|---|---|---|---|
| **Pi** | Minimal terminal coding agent (reads/edits files, runs commands) | Small, fast system prompt, which suits a local model with limited context; open source; one of the agents Splash launches | <https://pi.dev> |
| **opencode** | Terminal coding agent (reads/edits files, runs commands) | Open source, any OpenAI-compatible provider | <https://opencode.ai> |
| **aider** | Pair-programming CLI working through git commits | Works well with mid-size models: edits as diffs, every change is a reviewable commit | <https://aider.chat> |

`llama-server` also has a built-in chat page at <http://127.0.0.1:8080>.

## 3. Alternatives considered

| Option | Verdict |
|---|---|
| **Ollama** (`ollama-vulkan`) | Easiest to use and uses llama.cpp underneath, but gives less control over MoE offloading and context, which is exactly what matters on 8 GB of VRAM. Reasonable fallback if simplicity matters more than speed. |
| **LM Studio** | GUI around llama.cpp with Vulkan support and an "offload experts to CPU" option. Near-identical performance; closed-source app, not scriptable. Good choice if you prefer a GUI. |
| **vLLM / SGLang** | Fastest engines on NVIDIA or supported ROCm GPUs, but they need the whole model in VRAM and ROCm support. Not usable here. |
| **ROCm with `HSA_OVERRIDE_GFX_VERSION`** | Unofficial hack to make ROCm accept gfx1010. Fragile across updates, and Vulkan performance on RDNA1 is comparable. Not worth it. |
| **Splash** (incoai/splash) | Very fast engine built around Qwen models, but Apple silicon (M3+) and macOS only: Metal kernels and the Neural Engine. |
| **AUR `llama.cpp-vulkan-*`** | Not needed now that the official repo ships `llama-cpp` + `ggml-vulkan`. |

## 4. Installation

Requirements: about 20 GB of free disk space, and the Mesa Vulkan driver
(`vulkan-radeon`, installed by default on Manjaro with an AMD GPU).

### 4.1 Install llama.cpp

```bash
./scripts/install.sh
```

This runs `sudo pacman -S --needed llama-cpp ggml-vulkan vulkan-tools curl jq`,
then checks that Vulkan sees the GPU and that `llama-server` loads the Vulkan
backend. Expected output includes a line like `Vulkan0: AMD Radeon RX 5700 XT (RADV NAVI10)`.

### 4.2 Download the model

```bash
./scripts/download-model.sh
```

Downloads `Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf` (18.6 GB) into
`~/.local/share/llm/models/`. The download resumes if interrupted (re-run the
script) and the SHA-256 is checked against the value published on Hugging Face
before the file is put in place.

### 4.3 Start the server

```bash
./scripts/serve.sh
```

Loading takes up to a minute. The server is ready when it logs
`server is listening on http://127.0.0.1:8080`. Any extra argument is passed
to `llama-server`, e.g. `./scripts/serve.sh --ctx-size 32768`.

### 4.4 Check it works

In another terminal:

```bash
./scripts/check.sh
```

It calls `/health` and `/v1/models`, asks for a small Go function, and prints
the measured prompt and generation speeds.

### 4.5 Run it in the background (optional)

```bash
./scripts/install-service.sh
systemctl --user start local-llm      # now
systemctl --user enable local-llm     # at every login
journalctl --user -u local-llm -f     # logs
```

The server keeps about 20 GB of RAM and most of the VRAM while running. Stop
it when you need them: `systemctl --user stop local-llm`.

## 5. Using the model

**Endpoint:** `http://127.0.0.1:8080/v1`. **Model name:** `qwen3-coder-30b`.
**API key:** none required (use any string if a client insists).

### Pi

```bash
./scripts/install-pi.sh
cd your-project && pi --provider llama-local --model qwen3-coder-30b
```

The script:

1. checks Node.js is 22.19 or newer (Pi's requirement);
2. installs `@earendil-works/pi-coding-agent` with npm, pinned to `PI_VERSION`
   from `config/llm.env`, with `--ignore-scripts` as the Pi README recommends;
3. adds a `llama-local` provider to `~/.pi/agent/models.json` (or
   `$PI_CODING_AGENT_DIR/models.json`), built from `config/llm.env` so the URL,
   model name and context size always match the server. Other providers in
   that file are kept, and the previous version is backed up as
   `models.json.bak.<date>`.

Re-run it after changing `PORT`, `MODEL_ALIAS` or `CTX_SIZE`. To start Pi on
the local model by default, select it with `/model` inside Pi and press
<kbd>Ctrl</kbd>+<kbd>S</kbd>.

The Pi package moved from `@mariozechner/pi-coding-agent` (now deprecated) to
`@earendil-works/pi-coding-agent`. If you installed the old one, remove it
first: `npm uninstall -g @mariozechner/pi-coding-agent`.

### opencode

```bash
cp clients/opencode.json ~/.config/opencode/opencode.json   # or merge into it
opencode
```

### aider

```bash
cp clients/aider.conf.yml ~/.aider.conf.yml
cd your-project && aider
```

### Raw API

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-coder-30b","messages":[{"role":"user","content":"Hello"}]}'
```

### Network exposure

> [!WARNING]
> The server listens on `127.0.0.1` only and has **no authentication**. Keep it
> that way unless you need access from another machine.

If you change `HOST` to `0.0.0.0` (or a LAN address), anyone who can reach the
port can use the model, read the conversations it is sent, and load your GPU
and CPU. In that case:

- require a key: `./scripts/serve.sh --api-key "$(openssl rand -hex 32)"`, and
  set the same key in your clients instead of `local`;
- restrict the port with a firewall to the machines that need it;
- never expose it directly to the internet. Put it behind a VPN or an SSH
  tunnel instead: `ssh -L 8080:127.0.0.1:8080 your-desktop`.

## 6. Tuning

Put overrides in `config/llm.local.env` (gitignored) rather than editing
`config/llm.env`.

**`N_CPU_MOE`: the main speed knob.** Each layer's experts moved from RAM to
VRAM speeds up generation. To find the best value:

1. Lower it by 2–4 (e.g. `N_CPU_MOE=40`) and restart the server.
2. Run `./scripts/check.sh` and note the generation speed.
3. Repeat until the server fails to start with an out-of-memory error, then
   go back up by 2 to keep a margin for the desktop and browser, which also use VRAM.

Watch VRAM use with `cat /sys/class/drm/card*/device/mem_info_vram_used`.

**Trade-offs:**

| Need | Change |
|---|---|
| More speed, shorter tasks | `CTX_SIZE=32768` frees ~1.6 GB of VRAM, then lower `N_CPU_MOE` |
| Longer context | `CTX_SIZE=131072` and raise `N_CPU_MOE` to make room |
| Slightly better quality | Swap for `Qwen3-Coder-30B-A3B-Instruct-UD-Q4_K_XL.gguf` (update `MODEL_FILE`, `MODEL_SHA256`, `MODEL_SIZE_BYTES`) |
| More general reasoning | Swap for a general Qwen 35B-A3B MoE model |

## 7. Troubleshooting

| Symptom | Fix |
|---|---|
| `install.sh`: no Vulkan device | `sudo pacman -S vulkan-radeon` and reboot |
| Server fails with out-of-memory / `ErrorOutOfDeviceMemory` | Raise `N_CPU_MOE` or lower `CTX_SIZE` |
| Generation very slow (< 5 tok/s) | Check the log says the layers are offloaded to `Vulkan0`; close GPU-heavy apps |
| Unknown option `--n-cpu-moe` or `--flash-attn on` | `llama-cpp` is too old: `sudo pacman -Syu` |
| Model missing from Pi's `/model` list | Re-run `./scripts/install-pi.sh`; check `~/.pi/agent/models.json` has the `llama-local` provider |
| Agent cannot call tools | Make sure `--jinja` is set (it is in `serve.sh`) and the client uses the model name `qwen3-coder-30b` |
| Checksum mismatch | Delete the `.part` file in `~/.local/share/llm/models/` and re-run the download |

## 8. What to expect

These are estimates for this hardware; `check.sh` measures the real numbers.

- **Speed:** roughly 15–25 tokens/s for generation; large prompts take a few seconds to process.
- **Good at:** completion, writing and refactoring functions, tests, explaining
  code, regexes, scripts, small multi-file changes.
- **Weaker at:** long agentic tasks across many files, deep debugging, and
  technical architecture (system design, trade-offs, reviewing a large codebase).
  For those, hosted frontier models are clearly ahead. A practical split:
  this local model for routine, private or offline work, a hosted model for
  architecture and complex tasks.
- **To go further locally:** a GPU with 24 GB of VRAM (e.g. a used RTX 3090)
  or a machine with 64 GB+ of unified memory would allow larger dense models
  at good speed.

## 9. Repository layout

```
.
├── LICENSE                     # MIT
├── README.md
├── config/
│   └── llm.env                 # all settings (model, server, sampling)
├── scripts/
│   ├── common.sh               # loads config, shared helpers
│   ├── install.sh              # installs llama.cpp + Vulkan backend
│   ├── download-model.sh       # resumable, checksum-verified download
│   ├── serve.sh                # starts llama-server
│   ├── check.sh                # smoke test + speed measurement
│   ├── install-service.sh      # optional systemd user service
│   └── install-pi.sh           # installs Pi and registers the local server
└── clients/
    ├── opencode.json           # opencode provider config
    └── aider.conf.yml          # aider config
```

## License

[MIT](LICENSE)

## 10. References

- llama.cpp: <https://github.com/ggml-org/llama.cpp>
- llama-server documentation: <https://github.com/ggml-org/llama.cpp/tree/master/tools/server>
- Arch package `llama-cpp`: <https://archlinux.org/packages/extra/x86_64/llama-cpp/>
- Arch package `ggml-vulkan`: <https://archlinux.org/packages/extra/x86_64/ggml-vulkan/>
- Qwen3-Coder: <https://github.com/QwenLM/Qwen3-Coder>
- Model card: <https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct>
- GGUF quantizations: <https://huggingface.co/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF>
- Mesa RADV (Vulkan driver): <https://docs.mesa3d.org/drivers/radv.html>
- ROCm supported GPUs: <https://rocm.docs.amd.com/projects/install-on-linux/en/latest/reference/system-requirements.html>
- Pi coding agent: <https://github.com/earendil-works/pi/tree/main/packages/coding-agent>
- Pi custom models (`models.json`): <https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/models.md>
- opencode: <https://opencode.ai/docs/providers/>
- aider with OpenAI-compatible APIs: <https://aider.chat/docs/llms/openai-compat.html>
- Splash (macOS only): <https://github.com/incoai/splash>
