<div align="center">

<img src="assets/icon.svg" width="84" height="84" alt="Tachyon logo" />

# Tachyon

**High-throughput local CUDA 13 LLM host with OpenAI & Anthropic compatibility, Qwen4 MTP speculative decoding, PLE n-gram disk streaming, 5-stage context compression, and 1Hz GPU + CPU power telemetry.**

[![Runtime: Bun](https://img.shields.io/badge/Runtime-Bun-f472b6?style=flat-square&logo=bun)](https://bun.sh/)
[![Backend: TypeScript](https://img.shields.io/badge/TypeScript-5.8-3178c6?style=flat-square&logo=typescript)](https://www.typescriptlang.org/)
[![UI: React 19](https://img.shields.io/badge/UI-React%2019%20%2B%20Tailwind%20v4-38bdf8?style=flat-square&logo=react)](https://react.dev/)
[![Inference: llama.cpp CUDA 13](https://img.shields.io/badge/CUDA-13-76b900?style=flat-square&logo=nvidia)](https://github.com/ggml-org/llama.cpp)
[![Desktop: WinForms + WebView2](https://img.shields.io/badge/Desktop-Windows%20WebView2-db2777?style=flat-square)](#desktop-app-windows)

</div>

---

## Overview

**Tachyon** wraps `llama-server` (`llama.cpp` compiled with CUDA 13) in a fast Bun/TypeScript gateway and control plane, paired with a real-time React 19 + Tailwind CSS v4 dashboard and an optional native Windows WebView2 system-tray desktop app.

It is engineered for demanding agentic harnesses, IDE copilots, and local inference workstations:

- Drop-in OpenAI (`/v1/chat/completions`, `/v1/responses`) and Anthropic (`/v1/messages`) compatibility
- Hardware-aware analytical VRAM fitting and empirical `tok/W` benchmarking
- Zero-OOM disk streaming for massive Qwen4/Gemma4 PLE n-gram embedding tables (`--ple` + `--lazy-mode on`)
- Transparent prompt KV caching and prefix-anchored multi-stage context compression
- Full-system **GPU + CPU** 1Hz power & energy telemetry (`Wh` and `tok/W`)

---

## Features

### OpenAI & Anthropic API Gateway
- Exposes `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/v1/completions`, `/v1/embeddings`, `/v1/models`, `/v1/models/:id`, and `/health`.
- Zero-buffer Server-Sent Events (SSE) streaming, permissive CORS headers, and optional Bearer / `x-api-key` authentication.
- Persists per-request prompt, cached, and completion token accounting, TTFT, throughput (`tok/s`), and compression savings in SQLite (`data/tachyon.db`, automatically migrating legacy `data/llama-host.db` in-place).
- Exposes model metadata (`capabilities.reasoning`, `capabilities.tool_calling`, `context_length`, `is_qwen4`, `mtp_supported`) with stable configured `modelAlias` matching across `/v1/models` and `/v1/models/:id`.

### Thinking & Reasoning Token Compatibility
- Configures `--reasoning`, `--reasoning-format` (`auto`, `deepseek`, `deepseek-legacy`, `none`), `--reasoning-effort`, `--reasoning-budget`, and `--reasoning-preserve`, plus live `/props` capability probing to skip unsupported flags automatically.
- Normalizes inbound client thinking fields (`reasoning_effort`, `thinking`, `enable_thinking`, `reasoning`) before forwarding to `llama-server`.
- Transforms streaming and non-streaming responses into your preferred `thinkingOutputMode`: `both`, `reasoning_content`, `reasoning`, or `inline_tags`.

### Qwen4 MTP Speculative Decoding & PLE N-gram Disk Streaming
- Built-in pure-TypeScript GGUF v2/v3 parser scans shards and sidecars without native dependencies, detecting `qwen4exp`, hybrid recurrent/full-attention layer counts, MoE expert ratios, embedded NextN/MTP heads, and standalone `mtp-*.gguf` drafts.
- Drives `llama-server` with `--spec-type draft-mtp`, `--spec-draft-n-max`, `--spec-draft-min`, and probabilistic/greedy draft sampling.
- Auto-discovers `ngram/` folders alongside model directories (`--ple`), pin-offloads `per_layer_token_embd=CPU` (`-ot per_layer_token_embd=CPU`) with `--lazy-mode on` (suppressing `--no-mmap`/`--mlock`), and excludes multi-gigabyte disk-streamed PLE tables from VRAM/RAM occupancy budgets.

### Prompt KV Caching & 5-Stage Context Compression
- Configures `--cache-prompt`, `--cache-ram`, `--ctx-checkpoints`, `--checkpoint-min-step`, and safe `--cache-reuse` suppression on hybrid recurrent architectures.
- Runs a **prefix-anchored rolling context compressor** (`hybrid` LLM summary + extractive, `extractive`, or `off`) that trims old reasoning traces, compacts noisy tool outputs while preserving heads/tails/errors, keeps tool call pairs atomic, and recovers reactively from upstream `exceed_context_size_error` HTTP 400 overflows.
- Emits per-response diagnostic headers (`X-Tachyon-Cached-Tokens`, `X-Tachyon-Context-Compressed`, `X-Tachyon-Context-Stage`).

### Analytical VRAM Optimizer & Empirical Benchmark Auto-Tuner
- **Analytical Optimizer**: Calculates exact layer weights, hybrid recurrent/attention KV cache footprint, MTP head overhead, compute buffers, and MoE partial CPU offloading (`--n-cpu-moe` / `--cpu-moe`) against either free or total GPU VRAM across four goals (`balanced`, `max_speed`, `max_context`, `low_power`).
- **Benchmark Auto-Tuner**: Executes live trials across candidate MTP depths (`draft-n-max`), KV quantizations (`f16` / `q8_0` / `q4_0`), and micro-batch sizes, scoring candidates using speed, context capacity, and combined **GPU + CPU `tok/W`**.

### 1Hz Live Hardware & Power Telemetry
- **GPU Telemetry**: Streams 1Hz `nvidia-smi` board draw, power limit, VRAM used/free, core/memory clocks, temperature, and fan speed.
- **CPU Power Telemetry**:
  - **Windows**: Native Energy Meter Interface (`\Energy Meter(*)\Power` RAPL/EMI via `typeperf`) summing CPU package domains (`*_PKG`) without double-counting `PP0`/`PP1`/`DRAM`.
  - **Linux**: Multi-package Intel RAPL (`/sys/class/powercap/**/intel-rapl:<N>/energy_uj`) with wrap-around handling.
- Combines GPU + CPU power into `totalMeasuredPowerW`, session energy (`sessionGpuEnergyWh`, `sessionCpuEnergyWh`, `sessionTotalEnergyWh`), total system efficiency (`tokPerWatt`), GPU-only efficiency (`gpuTokPerWatt`), and per-thread CPU utilization heatmaps streamed over WebSocket (`/ws/telemetry`).

### Desktop App (Windows)
- Native `.NET 10` WinForms + Edge WebView2 shell (`desktop/Tachyon.csproj` -> `desktop/dist/tachyon/Tachyon.exe`) with single-instance mutex focus restoration, dark title bar, Start Menu / Desktop shortcut installer, and system-tray background operation (`Open Tachyon`, `Copy OpenAI Endpoint`, `Restart Backend Server`, `Quit Tachyon`).

---

## Architecture

```mermaid
flowchart LR
  Client["OpenAI / Anthropic Client<br/>or Agent Harness"] -->|HTTP / SSE / WS| Gateway["Tachyon Gateway<br/>(Bun + TypeScript)"]
  UI["React 19 Web UI /<br/>WebView2 Desktop App"] -->|REST & 1Hz WebSocket| Gateway

  subgraph Engine["Tachyon Server (server/src)"]
    Gateway --> Comp["5-Stage Context Compressor<br/>& KV Cache Inject"]
    Comp --> Upstream["Managed llama-server<br/>(CUDA 13 + MTP + --ple)"]
    Opt["GGUF Parser &<br/>Analytical Optimizer"] --> Upstream
    Bench["Empirical Auto-Tuner<br/>(tok/s & tok/W)"] --> Upstream
    SQLite[("SQLite<br/>data/tachyon.db")] <--> Gateway
    Tel["1Hz TelemetryCollector<br/>(nvidia-smi + CPU EMI/RAPL)"] --> Gateway
  end
```

---

## Prerequisites

- **[Bun](https://bun.sh/)** `v1.2+` (server runtime, TypeScript execution, frontend bundler, test runner)
- **NVIDIA GPU + CUDA 13 driver** (`nvidia-smi` on `PATH` for telemetry; optional CPU fallback)
- **`.NET 10 SDK` + Windows Edge WebView2 Runtime** *(optional, Windows desktop shell only — `bun run app` falls back to standalone Edge/Chrome `--app` mode if unavailable)*
- **CMake + `nvcc`** *(optional, only if building `llama-server` from source instead of one-click downloading prebuilt binaries in the UI)*

---

## Quick Start

```bash
git clone <your-repo-url> tachyon
cd tachyon
bun install
```

### Launch Native Desktop App (Recommended on Windows)
```bash
bun run app
```
Automatically builds the web bundle and `desktop/dist/tachyon/Tachyon.exe` if needed, launches Tachyon in a standalone native window with system-tray controls, and starts the backend on port `8080`.

### Launch Headless Server + Web UI
```bash
bun run build
bun run start
```
Then open `http://localhost:8080` in your browser. Your OpenAI base URL is `http://localhost:8080/v1`.

### Other Useful Scripts
| Command | Purpose |
| --- | --- |
| `bun run dev` | Run Bun backend (`8080`) + Vite HMR dev server (`5173`) concurrently |
| `bun run app:dev` | Open native WebView2 shell pointed at Vite dev server (`5173`) |
| `bun run app:build` | Regenerate icons, build `client/dist/`, and publish `Tachyon.exe` |
| `bun run app:shortcut` | Install Windows Start Menu shortcut (`Tachyon.lnk`, pass `-Desktop` for Desktop shortcut) |
| `powershell -File scripts/build-llama-cuda13.ps1` | Build `llama-server.exe` from upstream `ggml-org/llama.cpp` source with `GGML_CUDA=ON` |

Once running, open **Runtime & CUDA 13** in the UI to download the latest CUDA 13 `llama-server` release with one click, then select a GGUF in **Models & Tuner**, click **Auto-Optimize**, and start the model.

---

## API Usage

### OpenAI Python SDK (`/v1/chat/completions`)

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key="not-needed")

stream = client.chat.completions.create(
    model="qwen4",
    messages=[{"role": "user", "content": "Explain how MTP speculative decoding speeds up inference."}],
    stream=True,
)
for chunk in stream:
    delta = chunk.choices[0].delta
    if delta.content:
        print(delta.content, end="", flush=True)
```

### OpenAI Responses API (`/v1/responses`)

```bash
curl -s http://localhost:8080/v1/responses \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4",
    "input": "Summarize the tradeoffs of Q8_0 KV cache quantization."
  }'
```

### Anthropic Messages API (`/v1/messages`)

```bash
curl -s http://localhost:8080/v1/messages \
  -H "Content-Type: application/json" \
  -H "x-api-key: optional-local-key" \
  -d '{
    "model": "qwen4",
    "max_tokens": 512,
    "messages": [{"role": "user", "content": "Hello from an Anthropic client!"}]
  }'
```

### Response Diagnostic Headers

Exposed automatically via `Access-Control-Expose-Headers`:

| Header | Meaning |
| --- | --- |
| `X-Tachyon-Cached-Tokens` | Prompt tokens served from the `llama-server` KV prefix cache |
| `X-Tachyon-Context-Compressed` | Set to `"true"` when Tachyon compacted the prompt context |
| `X-Tachyon-Context-Original-Tokens` | Estimated prompt token count before compression |
| `X-Tachyon-Context-Compressed-Tokens` | Estimated prompt token count after compression |
| `X-Tachyon-Context-Stage` | Compression stage applied (`proactive` or `overflow-recovery`) |

---

## Environment Variables

All `TACHYON_*` variables fall back automatically to legacy `LLAMA_HOST_*` names so existing setups keep working without changes.

| Variable | Legacy Fallback | Default | Description |
| --- | --- | --- | --- |
| `TACHYON_PORT` | `LLAMA_HOST_PORT` | `8080` | Public HTTP + WebSocket port for gateway and UI |
| `TACHYON_HOST` | `LLAMA_HOST_HOST` | `127.0.0.1` | Bind address. Set to `0.0.0.0` only when another machine must connect |
| `TACHYON_INTERNAL_PORT` | `LLAMA_SERVER_PORT` | `8081` | Internal loopback port used by managed `llama-server` |
| `TACHYON_API_KEY` | `LLAMA_HOST_API_KEY` | `""` | Optional Bearer / `x-api-key` secret for `/v1/*`. When set, non-loopback clients must also send it for `/api/*`, `/health`, and the telemetry WebSocket |
| `TACHYON_DATA_DIR` | `LLAMA_HOST_DATA_DIR` | `./data` | SQLite database, crash logs, and WebView2 profile folder |
| `TACHYON_RUNTIME_DIR` | `LLAMA_HOST_RUNTIME_DIR` | `./runtime/llama-cpp` | Managed `llama-server` & CUDA 13 DLL installation path |
| `TACHYON_MODELS_DIR` | `LLAMA_HOST_MODELS_DIR` | `./models` | Default GGUF model scan directory |
| `TACHYON_NGRAM_DIR` | `LLAMA_HOST_NGRAM_DIR` | `./models/ngram` | Default PLE n-gram directory |
| `LLAMA_SERVER_PATH` | — | `null` | Explicit override path to an existing `llama-server` binary |
| `TACHYON_PROJECT_DIR` | `LLAMA_HOST_PROJECT_DIR` | auto-detected | Desktop launcher project root override |
| `TACHYON_BUN_PATH` | `LLAMA_HOST_BUN_PATH` | `bun.exe` on `PATH` | Desktop launcher `bun.exe` override |

---

## Control Plane & WebSocket API

| Method & Path | Description |
| --- | --- |
| `GET /health` | Host readiness (`ok` / `loading` / `stopped` / `error`) and active model ID |
| `GET /api/status` | Process state, CUDA 13 environment, runtime binary status, settings, totals |
| `GET /api/telemetry/history` | Recent 1Hz hardware/power samples, recent API requests, lifetime totals |
| `WS /ws/telemetry` | Real-time 1Hz `telemetry`, `host_state`, `log`, `download`, and `benchmark` stream |
| `GET /api/models` / `POST /api/models/scan` | List or rescan GGUF models, MTP sidecars, and PLE n-gram files |
| `PUT\|POST\|DELETE /api/models/profile` | Save or delete per-model launch configurations in SQLite |
| `POST /api/optimize` | Run analytical VRAM, KV cache, and MoE offload optimization |
| `POST /api/benchmark/start` & `POST /api/benchmark/cancel` | Start or cancel empirical multi-trial auto-tuning |
| `GET /api/benchmark/status` | Inspect active benchmark progress and candidate scores |
| `POST /api/host/start` / `stop` / `restart` | Manage the `llama-server` child process |
| `GET /api/host/logs` | Fetch recent `llama-server` stdout/stderr log lines |
| `GET /api/runtime/cuda` | Probe `nvidia-smi`, `nvcc`, CUDA toolkit paths, and runtime binary |
| `POST /api/runtime/install` / `cancel` | Download or cancel official `llama.cpp` CUDA 13 runtime binaries |
| `GET /api/hf/files` & `POST /api/hf/download` / `cancel` | Inspect Hugging Face repos and download GGUF shards/sidecars |
| `GET\|PUT /api/settings` | Read or update gateway settings, thinking modes, compression, and directories |

---

## Repository Structure

```text
tachyon/
├── assets/                   # Vector logo (icon.svg) & generated ICO/PNG icons
├── client/                   # React 19 + Tailwind CSS v4 frontend
│   ├── public/               # PWA manifest.webmanifest
│   └── src/
│       ├── components/       # MonitorView, ModelsView, PlaygroundView, RuntimeView, Charts
│       ├── hooks/            # WebSocket/REST 1Hz telemetry store
│       └── lib/              # Typed API client & formatters
├── desktop/                  # .NET 10 WinForms + Edge WebView2 native Windows shell
├── scripts/                  # app launcher, icon generator, CUDA 13 build scripts, shortcuts
├── server/src/
│   ├── context/              # 5-stage loss-minimal context compressor & token estimator
│   ├── db/                   # SQLite schema, settings, model profiles, request telemetry
│   ├── gguf/                 # Pure-TypeScript GGUF v2/v3 parser & library/ngram scanner
│   ├── optimizer/            # Analytical VRAM calculator & empirical benchmark auto-tuner
│   ├── routes/               # Control plane REST API (/api/*) & OpenAI/Anthropic gateway (/v1/*)
│   ├── runtime/              # CUDA probe, llama.cpp/HF downloaders, llama-server manager
│   └── telemetry/            # 1Hz nvidia-smi, Windows EMI / Linux RAPL CPU power, Prometheus parser
├── shared/                   # Shared TypeScript interfaces across client & server
└── tests/                    # Unit & integration test suite (bun test)
```

---

## Testing & Verification

```bash
bun run typecheck   # TypeScript verification for server, scripts, tests, and React client
bun test            # Full unit and integration suite across 8 test files
bun run build       # Production Vite bundle -> client/dist/
bun run app:build   # Full asset, frontend, and desktop binary build -> desktop/dist/tachyon/Tachyon.exe
```
