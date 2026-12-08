<img src="assets/icon.svg" width="64" height="64" alt="">

# llama host

A modern local LLM host powered by **CUDA 13** and `llama.cpp`, built with Bun, TypeScript, SQLite, and React 19 + Tailwind CSS v4.

## Features

- **OpenAI-Compatible API Gateway** (`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/responses`, `/v1/models`, `/v1/models/:id`, `/health`) with zero-buffer SSE streaming, optional Bearer API key protection, and persistent SQLite request & token accounting.
- **CUDA 13 Runtime Manager**: Probes `nvidia-smi` (Driver/CUDA UMD 13.x), `nvcc`, and GPU compute capability (`sm_120` Blackwell, `sm_89` Ada, etc.), and provides one-click installation of official `ggml-org/llama.cpp` CUDA 13 + `cudart` runtime binaries (plus optional local build scripts in `scripts/`).
- **Qwen4 & Multi-Token Prediction (MTP) Decoding**: Pure-TypeScript GGUF v2/v3 parser inspects `qwen4exp` architecture metadata, hybrid full/recurrent attention ratios, MoE expert layers, embedded NextN/MTP layers, and standalone `mtp-*.gguf` sidecars, launching `llama-server` with `--spec-type draft-mtp` and `--spec-draft-n-max`.
- **Automatic Optimal Settings Finder**:
  - **Analytical Optimizer**: Computes VRAM budgets (free or dedicated VRAM minus configurable headroom), hybrid KV cache footprint, MTP overhead, and MoE partial expert CPU offloading (`--n-cpu-moe` / `--cpu-moe`) across four goals (`balanced`, `max_speed`, `max_context`, `low_power`).
  - **Empirical Benchmark Auto-Tuner**: Runs automated trials across candidate MTP depths (`draft-n-max`), KV precisions, and batch sizes to pick and persist the fastest verified configuration.
- **1Hz Live Performance Monitor**: Streams live GPU VRAM, GPU utilization, GPU power draw (W), efficiency (`tok/W`), session energy (`Wh`), CPU aggregate & per-thread utilization, system RAM, generation/prefill `tok/s`, MTP acceptance rate, and lifetime total tokens served over WebSocket (`/ws/telemetry`).

## Quick Start

```bash
bun install
bun run build
bun run start
```

Open `http://localhost:8080` in your browser.
Your OpenAI-compatible base URL is `http://localhost:8080/v1`.

### Development Mode

```bash
bun run dev
```

Runs the Bun backend (`server/src/index.ts` on port `8080`) and Vite React dev server (`5173`) concurrently.

### Verification

```bash
bun run typecheck
bun test
bun run build
```

## Example OpenAI API Usage

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key="not-needed")
stream = client.chat.completions.create(
    model="qwen4",
    messages=[{"role": "user", "content": "Explain how MTP speculative decoding speeds up inference."}],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```
