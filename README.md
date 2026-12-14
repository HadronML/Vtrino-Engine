# Vtrino-Engine

**Dedicated local inference engine for [`HadronML/Vtrino-V1-Flash`](https://huggingface.co/HadronML/Vtrino-V1-Flash) on consumer NVIDIA GPUs (12 GB+) and Apple Silicon (32 GB+ unified memory).**

`vtrino-engine` brings a 48-layer, 512-expert NVFP4 Mixture-of-Experts model with a **262k context window** to local workstations with a single command — serving a **built-in Web UI**, an **OpenAI-compatible Chat Completions API**, and an **Anthropic-compatible Messages API** (works directly with Claude Code).

---

## Highlights

- **Consumer-Hardware Friendly**: Runs `Vtrino-V1-Flash` locally on **12 GB NVIDIA GPUs** (e.g., RTX 3060 + 32 GB RAM), **24 GB GPUs** (RTX 3090 / RTX A5000), and **32 GB+ Apple Silicon Macs** via custom CUDA/Triton and Apple Metal (MLX) kernels.
- **One-Command Launch + Built-in Web UI**: Run `vtrino run --open` to auto-detect your accelerator, download and SHA-256-verify the official distribution, start the local API server, and open a zero-dependency Web UI with live reasoning view, streaming Markdown, and real-time `tok/s` / KV-reuse / memory telemetry.
- **Dual API Compatibility**: Serves both OpenAI (`/v1/chat/completions`, `/v1/models`) and Anthropic (`/v1/messages`) endpoints simultaneously over loopback, with streaming reasoning (`reasoning_content` / `thinking`) and XML tool-call parsing.
- **Engineered for Sparse MoE Speed**:
  - **Prompt-to-Pool Routing (P2PR)** + dynamic LRU/two-tier expert residency across VRAM, host RAM (Direct UVA / C handshake worker), and NVMe.
  - **DFlash2 Speculative Decoding** (block size 4) with zero-recompute state capture on partial accepts.
  - **Compressed KV Cache** (`K` in FP8 + `V` in NVFP4) with multi-turn KV reuse (`splice` and `prompt-prefix`).
  - **Verified Integrity**: Every model load checks the pinned SHA-256 of `vtrino-manifest.json` and distribution files before executing.

---

## Quick Start

### 1. Install

Requires **Python 3.12** and [`uv`](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/HadronML/Vtrino-Engine.git
cd Vtrino-Engine

# NVIDIA CUDA (Linux)
uv sync --extra cuda

# Apple Silicon (macOS, M1–M6)
uv sync --extra mlx
```

> **Note:** On NVIDIA CUDA hosts with a C compiler, build the optional native CPU/UVA helper once for maximum throughput:
> ```bash
> uv run python -m vtrino_engine.backends.cpu.native build
> ```

### 2. Launch with One Command

```bash
uv run vtrino run --open
```

`vtrino run` automatically:
1. Detects **NVIDIA CUDA** or **Apple Silicon Metal (MLX)**.
2. Downloads [`HadronML/Vtrino-V1-Flash`](https://huggingface.co/HadronML/Vtrino-V1-Flash) into `~/.cache/vtrino/Vtrino-V1-Flash` (override via `$VTRINO_MODEL_DIR` or a positional path) and verifies the official SHA-256 manifest pin.
3. Starts the local server on `http://127.0.0.1:18085` and opens the built-in Web UI.

Want to preview the Web UI and APIs immediately without downloading model weights?

```bash
uv run vtrino run --toy --open
```

### 3. Connect Your Tools

Once running, open **`http://127.0.0.1:18085/`** in your browser, or run `uv run vtrino connect` to print ready-to-paste client snippets:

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
uv run vtrino top
```

---

## Built-in Web UI

Every `vtrino run` and `vtrino serve` instance serves a lightweight, zero-dependency Web UI at `GET /`:

- **Streaming Chat & Markdown**: Real-time SSE output with syntax-clean fenced code blocks, one-click Copy, Stop/Abort, and Regenerate.
- **Reasoning Controls**: Collapsible `<think>` / `reasoning_content` drawer with live elapsed timer and per-turn effort selector (`Off`, `Low`, `Medium`, `High`, `xHigh`).
- **Live Telemetry Inspector**: Polls `/v1/vtrino/stats` to display last `tok/s`, TTFT, KV cache path (`splice` / `prompt-prefix` / `new`) and reuse %, CUDA VRAM / Apple Metal / Host RSS memory, and recent requests.
- **API Quick-Connect Modal**: Auto-populated copy-paste snippets for Claude Code, OpenAI Python, Anthropic Python, and `curl`.

---

## Verified Hardware & Benchmarks

All numbers below are measured directly on real hardware using the official `HadronML/Vtrino-V1-Flash` distribution (manifest `81b670dd...`).

| Hardware | Backend | Configuration | Decode | Prefill | Notes |
|---|---|---|---:|---:|---|
| **RTX 3060 12 GB** + 32 GB RAM | CUDA (`torch`) | Default fast path, spec block 4 | **42.2 tok/s** | **617–679 tok/s** | Minimum NVIDIA target (`--gpu-standin balanced`, two-tier VRAM/RAM) |
| **RTX A5000 24 GB** (ECC off) | CUDA (`torch`) | Exact routing (`--gpu-standin 0`), Direct UVA, spec block 4 | **40–56.6 tok/s** | — | ~130 tok/s aggregate on 4× A5000; 91–100% multi-turn KV reuse |
| **Apple Silicon (M1–M6)** 32 GB+ | Metal (`mlx`) | 1-blob 24-expert NVFP4 MoE, 128B-coalesced FP8, `gdn_solve_tril`, spec block 4 | *M6 re-bench in progress* | *M6 re-bench in progress* | M2 kernel ceiling: **73.5 GB/s** NVFP4 MoE (98.5% of BF16 peak), **76.8 GB/s** FP8; M6 32 GB end-to-end verified (71.7% draft acceptance, 3.15 tok/step) |

### Agentic Evaluation (Exact Routing)

- **DeepSWE v1.1 (fixed 8-task official harness, `--gpu-standin 0`, up to 261.7k context)**: **6 / 8 PASS (75.0%)**, `8/8` graded, `0` invalid, `0` OOM across 1,078 turns.

---

## CLI Reference

| Command | Purpose |
|---|---|
| `vtrino run [MODEL_DIR]` | One-command launcher: auto-detects CUDA/MLX, pulls & verifies the official model if absent, starts the server with a ready banner, and optionally opens the Web UI (`--open`). |
| `vtrino pull [--dir PATH]` | Downloads `HadronML/Vtrino-V1-Flash` from Hugging Face and verifies the official manifest SHA-256 pin. |
| `vtrino serve --root PATH --manifest-sha256 SHA --backend ...` | Strict explicit server interface for scripting, CI, and production deployments (no implicit defaults or auto-downloads). |
| `vtrino connect [--port 18085]` | Verifies a running server's health and prints Web UI, OpenAI, Anthropic, and `curl` connection settings. |
| `vtrino top [--port 18085]` | Live terminal dashboard showing uptime, `tok/s`, TTFT, KV reuse, hit rate, and memory usage. |
| `vtrino check --target ...` | Evaluates hardware capacity plans (`nvidia-32gb-12gb`, `nvidia-12gb-5070`, `apple-32gb`, or custom JSON). |

### Strict Explicit Launch (`vtrino serve`)

For reproducible scripts or multi-GPU deployments where every flag should be pinned explicitly:

```bash
# NVIDIA CUDA (24 GB GPU, exact routing, Direct UVA)
uv run vtrino serve \
  --root /path/to/Vtrino-V1-Flash \
  --manifest-sha256 81b670ddc3798efb66a0b4f52d9a632bc5cd97ca2870cdbc6c5f1a4ef6d75b4f \
  --backend torch --device cuda:0 \
  --gpu-standin 0 --direct-uva --malloc fixed-trim

# Apple Silicon (MLX)
uv run vtrino serve \
  --root /path/to/Vtrino-V1-Flash \
  --manifest-sha256 81b670ddc3798efb66a0b4f52d9a632bc5cd97ca2870cdbc6c5f1a4ef6d75b4f \
  --backend mlx
```

---

## Architecture Overview

```mermaid
flowchart LR
    Client["Web UI · Claude Code · OpenAI SDK"] --> HTTP["HTTP Server (Loopback)<br/>/ · /v1/chat/completions · /v1/messages"]
    HTTP --> Sched["Single-Concurrency Scheduler<br/>& Multi-turn KV Reuse (splice / prefix)"]
    Sched --> Eng["Vtrino Engine Core<br/>P2PR Router · DFlash2 Speculative (B=4)"]
    Eng --> CUDA["CUDA Backend<br/>Two-Tier VRAM/RAM · Direct UVA<br/>CUDA Graphs · Triton QSA · FLA GDN"]
    Eng --> MLX["MLX Metal Backend (M1–M6)<br/>1-Blob 24-Exp NVFP4 · 128B FP8<br/>Fused GDN + Exact solve_tril"]
```

- **Distribution Format**: Safetensors weights with NVFP4 routed experts, NVFP4 DFlash2 drafter, and BF16 / block-128 FP8 dense projections.
- **Default Execution Policy**: 48 per-layer P2PR load thresholds (`LAYER_THRESHOLDS_14`, ~14 expert loads/tok), 5,500-slot logical LRU budget, 2,560-token prefill chunking, K-FP8 / V-NVFP4 KV cache (`ram_pinned` auto-selected on <32 GB CUDA GPUs).
- **HTTP Endpoints**:
  - `GET /` — Built-in Web UI
  - `GET /health`, `GET /v1/models` — Health & model listing
  - `POST /v1/chat/completions` — OpenAI Chat Completions (streaming & non-streaming, tools, `reasoning_effort`)
  - `POST /v1/messages` — Anthropic Messages API (streaming & non-streaming, tool use, thinking)
  - `GET /v1/vtrino/info`, `GET /v1/vtrino/stats`, `GET /v1/vtrino/memory` — Live diagnostics & telemetry

For detailed design records, qualification criteria, and experiment logs, see [`technical_note.md`](technical_note.md) and [`technical_note/`](technical_note/).

---

## Known Limitations

- **Single-Concurrency Engine**: Designed for local single-user / per-GPU serving (concurrent requests wait in `--max-queue`, returning HTTP `429` when full).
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
