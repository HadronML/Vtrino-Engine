# Vtrino-Engine

**Dedicated local inference engine for [`HadronML/Vtrino-V1-Flash`](https://huggingface.co/HadronML/Vtrino-V1-Flash) on consumer NVIDIA GPUs (12 GB+) and Apple Silicon (32 GB+ unified memory).**

`vtrino-engine` brings a 48-layer, 512-expert NVFP4 Mixture-of-Experts model with a **262k context window** to local workstations — with a clean three-command CLI:
- **`vtrino chat`** — Ollama-style interactive terminal chat (`>>> `)
- **`vtrino run`** — one-command auto-configured local API server (OpenAI + Anthropic)
- **`vtrino serve`** — strict, fully configurable API server for scripts, benchmarks, and production tuning

---

## Highlights

- **Consumer-Hardware Friendly**: Runs `Vtrino-V1-Flash` locally on **12 GB+ NVIDIA GPUs** (with 32 GB+ system RAM) and **32 GB+ Apple Silicon Macs** via custom CUDA/Triton and Apple Metal (MLX) kernels.
- **Zero-Friction Startup & Preflight**: `vtrino chat` and `vtrino run` automatically detect CUDA or Apple Metal, verify RAM / VRAM / Metal / disk capacity **before** downloading, pull and SHA-256-verify the official model, and enable optimal backend settings.
- **Dual API Compatibility**: Serves both OpenAI (`/v1/chat/completions`, `/v1/models`) and Anthropic (`/v1/messages`) endpoints simultaneously over loopback — connects directly to **Claude Code**, OpenAI SDKs, and custom agents.
- **Engineered for Sparse MoE Speed**:
  - **Prompt-to-Pool Routing (P2PR)** + dynamic LRU/two-tier expert residency across VRAM, host RAM (Direct UVA / C handshake worker), and NVMe.
  - **DFlash2 Speculative Decoding** (block size 4) with zero-recompute state capture on partial accepts.
  - **Compressed KV Cache** (`K` in FP8 + `V` in NVFP4) with multi-turn KV reuse (`splice` and `prompt-prefix`).
  - **Verified Integrity**: Every model load checks the pinned SHA-256 of `vtrino-manifest.json` and distribution files before executing.

---

## Quick Start

### 1. Install

**macOS (Apple Silicon) & Linux (NVIDIA CUDA):**

```bash
curl -fsSL https://raw.githubusercontent.com/HadronML/Vtrino-Engine/main/install.sh | sh
```

**Windows (PowerShell, NVIDIA CUDA via WSL2):**

```powershell
irm https://raw.githubusercontent.com/HadronML/Vtrino-Engine/main/install.ps1 | iex
```

- On **macOS / Linux**, `install.sh` installs [`uv`](https://docs.astral.sh/uv/) if needed, auto-detects Apple Silicon (`mlx`) or NVIDIA CUDA (`cuda`), sets up Python 3.12 + dependencies, builds the native CUDA/CPU helper on Linux, and puts `vtrino` in `~/.local/bin/vtrino`.
- On **Windows**, `install.ps1` sets up the CUDA backend inside **WSL2** (and offers to raise `%USERPROFILE%\.wslconfig` memory if WSL2 is capped at 50%) and installs a `vtrino` command directly into PowerShell — `vtrino check`, `vtrino chat`, `vtrino run`, `vtrino top`, and `http://127.0.0.1:18085` work seamlessly from Windows.
- Re-run the same command anytime to update.

Check that your machine is ready:

```bash
vtrino check
```

<details>
<summary>Install from source (developers)</summary>

Requires **Python 3.12** and [`uv`](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/HadronML/Vtrino-Engine.git
cd Vtrino-Engine

# NVIDIA CUDA (Linux)
uv sync --extra cuda
uv run python -m vtrino_engine.backends.cpu.native build  # optional native CPU/UVA helper

# Apple Silicon (macOS, M1–M6)
uv sync --extra mlx
```

Then run commands via `uv run vtrino ...`.

</details>

### 2. Chat in the Terminal (`vtrino chat`)

```bash
vtrino chat
```

```text
Vtrino-V1-Flash (MLX / Metal) — /? for help, /bye to exit
>>> Hello!
Thinking...
...done thinking.

Hello! How can I help you today?

>>> /bye
```

- Supports multi-line input (`""" ... """` or trailing `\`), live thinking display, Ctrl-C to cancel generation, and slash commands (`/?`, `/think off|low|medium|xhigh`, `/show-thinking on|off`, `/system`, `/set`, `/stats`, `/clear`, `/bye`).
- Single-shot / pipe mode: `vtrino chat -p "Explain KV cache quantization"`
- Speed-priority mode (opt-in): `vtrino chat --fast` (uses 5x per-layer P2PR thresholds for +25–37% faster decode with a slight quality tradeoff)
- Attach to an already-running API server: plain `vtrino chat` auto-attaches if a server is already running on `127.0.0.1:18085` (or pass `--attach --port <PORT>` / `--url <URL>`).
- Try the REPL immediately without downloading weights: `vtrino chat --toy`

### 3. Run the Local API Server (`vtrino run`)

```bash
vtrino run
```

`vtrino run` automatically selects the CUDA GPU with the most free VRAM (or Apple Metal MLX), checks port availability and memory/disk headroom before downloading, downloads & verifies [`HadronML/Vtrino-V1-Flash`](https://huggingface.co/HadronML/Vtrino-V1-Flash) into `~/.cache/vtrino/Vtrino-V1-Flash` (override via `$VTRINO_MODEL_DIR`), and starts the loopback OpenAI + Anthropic API server on `http://127.0.0.1:18085`. On multi-GPU hosts, launch additional instances on separate ports (`vtrino run --port 18086`, which automatically picks the next free GPU).

Run `vtrino connect` to print ready-to-paste client snippets:

#### Claude Code (Anthropic Messages API)

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:18085
export ANTHROPIC_AUTH_TOKEN=vtrino-local
export ANTHROPIC_MODEL=Vtrino-V1-Flash
claude
```

#### OpenAI Python SDK

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:18085/v1", api_key="vtrino-local")
stream = client.chat.completions.create(
    model="Vtrino-V1-Flash",
    messages=[{"role": "user", "content": "Write a lock-free ring buffer in Rust."}],
    reasoning_effort="medium",
    stream=True,
)
for chunk in stream:
    delta = chunk.choices[0].delta
    if getattr(delta, "reasoning_content", None):
        print(delta.reasoning_content, end="", flush=True)
    if delta.content:
        print(delta.content, end="", flush=True)
```

#### Live Terminal Monitor

```bash
vtrino top
```

---

## Supported Hardware

| Hardware | Backend | Notes |
|---|---|---|
| **NVIDIA GPU (12 GB+ VRAM)** + 32 GB+ RAM (Linux / Windows WSL2) | CUDA (`torch`) | Two-tier VRAM/RAM cache, CUDA graphs, Triton QSA, speculative block 4 |
| **Apple Silicon (M1–M6)**, 32 GB+ unified memory (macOS) | Metal (`mlx`) | 1-blob 24-expert NVFP4 MoE, 128B-coalesced FP8, `gdn_solve_tril`, speculative block 4 |

---

## CLI Reference

| Command | Purpose |
|---|---|
| `vtrino chat [MODEL_DIR] [--fast]` | Interactive terminal chat (`>>> ` REPL). Auto-detects hardware, downloads & verifies the model if needed, or attaches to a running server (`--attach` / `--url`). |
| `vtrino run [MODEL_DIR] [--fast]` | Auto-configured API server (OpenAI + Anthropic). Auto-detects CUDA/MLX, runs preflight checks, pulls & verifies the official model if absent, and starts on `127.0.0.1:18085`. Pass `--fast` for opt-in speed-priority P2PR thresholds. |
| `vtrino serve --root PATH --manifest-sha256 SHA --backend ...` | Strict, fully configurable API server exposing every CUDA/MLX/P2PR/kernel tuning flag (no implicit defaults or auto-downloads). |
| `vtrino pull [--dir PATH]` | Downloads `HadronML/Vtrino-V1-Flash` from Hugging Face and verifies the official manifest SHA-256 pin. |
| `vtrino connect [--port 18085]` | Verifies a running server's health and prints OpenAI, Anthropic, `vtrino chat --url`, and `curl` connection settings. |
| `vtrino top [--port 18085]` | Live terminal dashboard showing uptime, `tok/s`, TTFT, KV reuse, hit rate, and memory usage. |
| `vtrino check [--target ...]` | Auto-detects this machine's GPU, RAM, Metal limit, and disk space to verify compatibility and show optimal settings (or evaluates a design `--target` / `--model-config`). |

### Configurable Explicit API Launch (`vtrino serve`)

For reproducible scripts, benchmarks, or multi-GPU deployments where every flag should be pinned explicitly:

```bash
# NVIDIA CUDA
uv run vtrino serve \
  --root /path/to/Vtrino-V1-Flash \
  --manifest-sha256 7375acb9d7de93a80509629f91be10a29decae0d8896bd7df20440603f18bffc \
  --backend torch --device cuda:0 \
  --malloc fixed-trim

# Apple Silicon (MLX)
uv run vtrino serve \
  --root /path/to/Vtrino-V1-Flash \
  --manifest-sha256 7375acb9d7de93a80509629f91be10a29decae0d8896bd7df20440603f18bffc \
  --backend mlx
```

---

## Architecture Overview

```mermaid
flowchart LR
    Client["vtrino chat · Claude Code · OpenAI SDK"] --> HTTP["HTTP Server (Loopback)<br/>/v1/chat/completions · /v1/messages"]
    HTTP --> Sched["Single-Concurrency Scheduler<br/>& Multi-turn KV Reuse (splice / prefix)"]
    Sched --> Eng["Vtrino Engine Core<br/>P2PR Router · DFlash2 Speculative (B=4)"]
    Eng --> CUDA["CUDA Backend<br/>Two-Tier VRAM/RAM · Direct UVA<br/>CUDA Graphs · Triton QSA · FLA GDN"]
    Eng --> MLX["MLX Metal Backend (M1–M6)<br/>1-Blob 24-Exp NVFP4 · 128B FP8<br/>Fused GDN + Exact solve_tril"]
```

- **Distribution Format**: Safetensors weights with NVFP4 routed experts, NVFP4 DFlash2 drafter, and BF16 / block-128 FP8 dense projections.
- **Default Execution Policy**: 48 per-layer P2PR load thresholds (`LAYER_THRESHOLDS_14`, ~14 expert loads/tok), 5,500-slot logical LRU budget, 2,560-token prefill chunking, K-FP8 / V-NVFP4 KV cache (`ram_pinned` auto-selected on <32 GB CUDA GPUs).
- **HTTP Endpoints**:
  - `GET /health`, `GET /v1/models` — Health & model listing
  - `POST /v1/chat/completions` — OpenAI Chat Completions (streaming & non-streaming, tools, `reasoning_effort`)
  - `POST /v1/messages` — Anthropic Messages API (streaming & non-streaming, tool use, thinking)
  - `GET /v1/vtrino/info`, `GET /v1/vtrino/stats`, `GET /v1/vtrino/memory` — Live diagnostics & telemetry

---

## Known Limitations

- **Single-Concurrency Engine**: Designed for local single-user / per-GPU serving (concurrent requests wait in `--max-queue`, returning HTTP `429` when full; alternating unrelated conversations evicts the single-slot KV cache).
- **Text-Only Input**: Image / multimodal content blocks and the OpenAI Responses API are not supported yet.
- **Speculative Block Size**: Block size `4` (and `off`/`1`) is supported at runtime; block size `8` is currently rejected.
- **Malformed Tool Calls**: If a model turn emits an unclosed or schema-invalid `<tool_call>` XML block, `vtrino-engine` falls back to returning the raw text in `content` without crashing the server, reporting the reason in `x_vtrino.tool_call_malformed`.
- **Loopback by Default**: The server binds to `127.0.0.1` only unless `--allow-remote` is passed explicitly.

---

## Development & Tests

```bash
uv sync --extra dev
uv run python -m pytest -q
uv run ruff check .
uv run mypy src
```

---

## License

- Engine source code: **Apache-2.0** (see [`LICENSE`](LICENSE)).
- Model weights and third-party notices (including Qwen-derived assets and parser attributions): see [`THIRD_PARTY_NOTICES`](THIRD_PARTY_NOTICES).
