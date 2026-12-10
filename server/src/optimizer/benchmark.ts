import type {
  BenchmarkCandidateResult,
  BenchmarkStatus,
  GgufModelInfo,
  HostLaunchConfig,
  InferenceEngine,
  OptimizationGoal,
  VramBudgetMode,
} from "../../../shared/types.ts";
import { saveModelProfile } from "../db/database.ts";
import { getHardwareSnapshot } from "../runtime/cuda.ts";
import {
  buildServerArgs,
  engineServerName,
  LlamaServerManager,
  resolveInferenceEngine,
} from "../runtime/process.ts";
import { parsePrometheusMetrics } from "../telemetry/prometheus.ts";
import { computeOptimalSettings } from "./analytical.ts";

export interface TrialExecutionOutcome {
  generationTokPerSec: number;
  promptTokPerSec: number;
  ttftMs: number;
  peakVramMiB: number | null;
  avgGpuPowerW: number | null;
  avgCpuPowerW?: number | null;
  avgTotalPowerW?: number | null;
  mtpAcceptanceRatePct: number | null;
  mtpMeanAcceptedLen: number | null;
}

export interface PowerStatsSample {
  vramMiB: number | null;
  powerW: number | null;
  cpuPowerW?: number | null;
  totalPowerW?: number | null;
}

function averageRounded(values: number[]): number | null {
  if (values.length === 0) return null;
  return Math.round((values.reduce((a, b) => a + b, 0) / values.length) * 10) / 10;
}

export type TrialRunner = (
  config: HostLaunchConfig,
  model: GgufModelInfo,
  signal: AbortSignal
) => Promise<TrialExecutionOutcome>;

const BENCHMARK_PROMPT =
  "Write a concise TypeScript function `parseKeyValueLines(input: string): Record<string, string>` that trims whitespace, ignores `#` comments, splits on the first `=`, and handles quoted values. Show only clean code and a brief usage example.";

function scoreCandidate(
  goal: OptimizationGoal,
  cand: BenchmarkCandidateResult
): number {
  const gen = cand.generationTokPerSec ?? 0;
  const prompt = cand.promptTokPerSec ?? 0;
  const tokPerWatt = cand.tokPerWatt ?? 0;
  const ctxK = cand.config.ctxSize / 1024;

  switch (goal) {
    case "max_speed":
      return gen + prompt * 0.02;
    case "max_context":
      return ctxK * 3 + gen * 0.6;
    case "low_power":
      return tokPerWatt * 15 + gen * 0.2;
    case "balanced":
    default:
      return gen * 0.8 + prompt * 0.03 + tokPerWatt * 2.5;
  }
}

export function generateBenchmarkCandidates(
  baseConfig: HostLaunchConfig,
  model: GgufModelInfo
): Array<{ id: string; label: string; config: HostLaunchConfig }> {
  const raw: Array<{ id: string; label: string; config: HostLaunchConfig }> = [];
  const isQwen4Engine = resolveInferenceEngine(baseConfig) === "qwen4-engine";

  raw.push({
    id: "baseline",
    label: isQwen4Engine
      ? `Qwen4 Engine Baseline${baseConfig.mtpEnabled ? ` (MTP k=${baseConfig.mtpDraftNMax})` : ""}`
      : `Analytical Baseline (${baseConfig.cacheTypeK.toUpperCase()}${baseConfig.mtpEnabled ? `, MTP n=${baseConfig.mtpDraftNMax}` : ""})`,
    config: { ...baseConfig },
  });

  if (isQwen4Engine) {
    if (model.mtpEmbedded) {
      if (baseConfig.mtpEnabled) {
        raw.push({
          id: "mtp-off",
          label: "MTP Disabled (Control)",
          config: { ...baseConfig, mtpEnabled: false },
        });
      }
      for (const k of [1, 2, 3]) {
        if (baseConfig.mtpEnabled && baseConfig.mtpDraftNMax === k) continue;
        raw.push({
          id: `mtp-n${k}`,
          label: `Qwen4 Engine MTP k=${k}`,
          config: { ...baseConfig, mtpEnabled: true, mtpDraftNMax: k },
        });
      }
    }
  } else {
    appendLlamaCandidates(raw, baseConfig, model);
  }

  // Deduplicate identical CLI arg outputs, keep max 6 trials
  const seen = new Set<string>();
  const unique: Array<{ id: string; label: string; config: HostLaunchConfig }> = [];
  for (const item of raw) {
    const key = buildServerArgs(item.config, model).join(" ");
    if (seen.has(key)) continue;
    seen.add(key);
    unique.push(item);
    if (unique.length >= 6) break;
  }
  return unique;
}

function appendLlamaCandidates(
  raw: Array<{ id: string; label: string; config: HostLaunchConfig }>,
  baseConfig: HostLaunchConfig,
  model: GgufModelInfo
): void {
  if (model.mtpEmbedded || baseConfig.mtpSidecarPath) {
    if (baseConfig.mtpEnabled) {
      raw.push({
        id: "mtp-off",
        label: "MTP Disabled (Control)",
        config: { ...baseConfig, mtpEnabled: false },
      });
    }
    for (const nMax of [1, 2, 3, 4]) {
      if (baseConfig.mtpEnabled && baseConfig.mtpDraftNMax === nMax) continue;
      raw.push({
        id: `mtp-n${nMax}`,
        label: `MTP draft-n-max=${nMax}`,
        config: { ...baseConfig, mtpEnabled: true, mtpDraftNMax: nMax },
      });
    }
  }

  // KV precision & ubatch variation
  if (baseConfig.cacheTypeK !== "q8_0") {
    raw.push({
      id: "kv-q8",
      label: "KV Cache Q8_0",
      config: { ...baseConfig, cacheTypeK: "q8_0", cacheTypeV: "q8_0" },
    });
  } else {
    raw.push({
      id: "kv-f16",
      label: "KV Cache F16",
      config: { ...baseConfig, cacheTypeK: "f16", cacheTypeV: "f16" },
    });
  }

  if (baseConfig.ubatchSize !== 256) {
    raw.push({
      id: "ubatch-256",
      label: "uBatch 256",
      config: { ...baseConfig, ubatchSize: 256 },
    });
  } else {
    raw.push({
      id: "ubatch-512",
      label: "uBatch 512",
      config: { ...baseConfig, ubatchSize: 512 },
    });
  }
}

export async function runLiveLlamaTrial(
  binaryPath: string,
  config: HostLaunchConfig,
  model: GgufModelInfo,
  signal: AbortSignal,
  sampleGpuStats: () => PowerStatsSample
): Promise<TrialExecutionOutcome> {
  const manager = new LlamaServerManager();
  let peakVramMiB: number | null = null;
  const gpuPowerSamples: number[] = [];
  const cpuPowerSamples: number[] = [];
  const totalPowerSamples: number[] = [];

  const sampler = setInterval(() => {
    const g = sampleGpuStats();
    if (g.vramMiB !== null) {
      peakVramMiB = peakVramMiB === null ? g.vramMiB : Math.max(peakVramMiB, g.vramMiB);
    }
    if (g.powerW !== null && g.powerW > 0) {
      gpuPowerSamples.push(g.powerW);
    }
    if (g.cpuPowerW !== undefined && g.cpuPowerW !== null && g.cpuPowerW >= 0) {
      cpuPowerSamples.push(g.cpuPowerW);
    }
    const sampleTotal =
      g.totalPowerW !== undefined && g.totalPowerW !== null
        ? g.totalPowerW
        : g.powerW !== null || (g.cpuPowerW !== undefined && g.cpuPowerW !== null)
        ? (g.powerW ?? 0) + (g.cpuPowerW ?? 0)
        : null;
    if (sampleTotal !== null && sampleTotal > 0) {
      totalPowerSamples.push(sampleTotal);
    }
  }, 250);

  const onAbort = () => {
    void manager.stop();
  };
  signal.addEventListener("abort", onAbort, { once: true });

  try {
    const state = await manager.start(binaryPath, config, model);
    if (signal.aborted) {
      throw new Error("Benchmark cancelled");
    }
    if (state.state !== "running") {
      throw new Error(state.error || `${engineServerName(config)} failed to become ready`);
    }

    const baseUrl = `http://127.0.0.1:${config.port}`;
    let beforeMetrics = null;
    try {
      const mRes = await fetch(`${baseUrl}/metrics`, { signal: AbortSignal.timeout(1000) });
      if (mRes.ok) beforeMetrics = parsePrometheusMetrics(await mRes.text());
    } catch {
      // ignore
    }

    const tStart = performance.now();
    let ttftMs = 0;
    let completionTokens = 0;
    let promptTokens = 0;
    let serverGenTokPerSec: number | null = null;
    let serverPromptTokPerSec: number | null = null;

    const res = await fetch(`${baseUrl}/v1/chat/completions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model: config.modelAlias || model.id,
        messages: [{ role: "user", content: BENCHMARK_PROMPT }],
        max_tokens: 96,
        temperature: 0.2,
        stream: true,
        stream_options: { include_usage: true },
      }),
      signal,
    });

    if (!res.ok || !res.body) {
      throw new Error(`Completion error HTTP ${res.status}`);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const lines = buf.split(/\r?\n/);
      buf = lines.pop() ?? "";
      for (const line of lines) {
        const trimmed = line.trim();
        if (!trimmed.startsWith("data:")) continue;
        const payload = trimmed.slice(5).trim();
        if (payload === "[DONE]") continue;
        try {
          const obj = JSON.parse(payload) as {
            choices?: Array<{ delta?: { content?: string; reasoning_content?: string } }>;
            usage?: { prompt_tokens?: number; completion_tokens?: number };
            timings?: {
              predicted_per_second?: number;
              prompt_per_second?: number;
              predicted_n?: number;
              prompt_n?: number;
            };
          };
          const delta = obj.choices?.[0]?.delta;
          if ((delta?.content || delta?.reasoning_content) && ttftMs === 0) {
            ttftMs = performance.now() - tStart;
          }
          if (delta?.content || delta?.reasoning_content) {
            completionTokens += 1;
          }
          if (obj.usage?.completion_tokens) {
            completionTokens = obj.usage.completion_tokens;
          }
          if (obj.usage?.prompt_tokens) {
            promptTokens = obj.usage.prompt_tokens;
          }
          if (obj.timings?.predicted_per_second) {
            serverGenTokPerSec = obj.timings.predicted_per_second;
          }
          if (obj.timings?.prompt_per_second) {
            serverPromptTokPerSec = obj.timings.prompt_per_second;
          }
        } catch {
          // ignore malformed partial frame
        }
      }
    }

    const totalMs = Math.max(1, performance.now() - tStart);
    const decodeMs = Math.max(1, totalMs - ttftMs);
    const fallbackGenRate = (completionTokens / decodeMs) * 1000;
    const fallbackPromptRate = promptTokens > 0 && ttftMs > 0 ? (promptTokens / ttftMs) * 1000 : 0;

    let mtpAcceptanceRatePct: number | null = null;
    let mtpMeanAcceptedLen: number | null = null;
    try {
      const mRes = await fetch(`${baseUrl}/metrics`, { signal: AbortSignal.timeout(1000) });
      if (mRes.ok) {
        const afterMetrics = parsePrometheusMetrics(await mRes.text());
        const dDraftTokens =
          afterMetrics.specDraftTokensTotal - (beforeMetrics?.specDraftTokensTotal ?? 0);
        const dAccepted =
          afterMetrics.specAcceptedTokensTotal - (beforeMetrics?.specAcceptedTokensTotal ?? 0);
        const dDrafts = afterMetrics.specDraftsTotal - (beforeMetrics?.specDraftsTotal ?? 0);
        if (dDraftTokens > 0) {
          mtpAcceptanceRatePct = Math.round((dAccepted / dDraftTokens) * 1000) / 10;
        }
        if (dDrafts > 0) {
          mtpMeanAcceptedLen = Math.round((1 + dAccepted / dDrafts) * 100) / 100;
        }
      }
    } catch {
      // ignore
    }

    const avgGpuPowerW = averageRounded(gpuPowerSamples);
    const avgCpuPowerW = averageRounded(cpuPowerSamples);
    const avgTotalPowerW =
      averageRounded(totalPowerSamples) ??
      (avgGpuPowerW !== null || avgCpuPowerW !== null
        ? Math.round(((avgGpuPowerW ?? 0) + (avgCpuPowerW ?? 0)) * 10) / 10
        : null);

    return {
      generationTokPerSec: Math.round((serverGenTokPerSec ?? fallbackGenRate) * 10) / 10,
      promptTokPerSec: Math.round((serverPromptTokPerSec ?? fallbackPromptRate) * 10) / 10,
      ttftMs: Math.round(ttftMs || totalMs),
      peakVramMiB,
      avgGpuPowerW,
      avgCpuPowerW,
      avgTotalPowerW,
      mtpAcceptanceRatePct,
      mtpMeanAcceptedLen,
    };
  } finally {
    clearInterval(sampler);
    signal.removeEventListener("abort", onAbort);
    await manager.stop();
  }
}

export class BenchmarkAutoTuner {
  private status: BenchmarkStatus = {
    running: false,
    modelPath: null,
    goal: "balanced",
    currentIndex: 0,
    totalCandidates: 0,
    message: "Idle",
    winnerId: null,
    candidates: [],
  };
  private abortCtrl: AbortController | null = null;
  private listeners = new Set<(status: BenchmarkStatus) => void>();

  getStatus(): BenchmarkStatus {
    return {
      ...this.status,
      candidates: this.status.candidates.map((c) => ({ ...c })),
    };
  }

  onUpdate(fn: (status: BenchmarkStatus) => void): () => void {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  }

  private emit(): void {
    const snap = this.getStatus();
    for (const fn of this.listeners) {
      try {
        fn(snap);
      } catch {
        // ignore
      }
    }
  }

  cancel(): boolean {
    if (this.abortCtrl) {
      this.abortCtrl.abort();
      this.status.message = "Cancelling benchmark...";
      this.emit();
      return true;
    }
    return false;
  }

  async run(options: {
    model: GgufModelInfo;
    goal: OptimizationGoal;
    vramBudgetMode: VramBudgetMode;
    headroomMiB?: number;
    internalPort: number;
    hostManager: LlamaServerManager;
    binaryPath: string | null;
    engine?: InferenceEngine;
    sampleGpuStats: () => PowerStatsSample;
    trialRunner?: TrialRunner;
  }): Promise<BenchmarkStatus> {
    if (this.status.running) {
      throw new Error("A benchmark run is already active.");
    }
    if (!options.trialRunner && !options.binaryPath) {
      throw new Error(
        options.engine === "qwen4-engine"
          ? "qwen4-server binary is missing. Build qwen4-engine first."
          : "llama-server binary is missing. Install CUDA 13 runtime first."
      );
    }

    const ctrl = new AbortController();
    this.abortCtrl = ctrl;

    // Pause active host server before VRAM benchmark trials
    const prevHostState = options.hostManager.getState();
    if (prevHostState.state === "running" || prevHostState.state === "loading") {
      await options.hostManager.stop();
    }

    const hw = await getHardwareSnapshot();
    const analytical = computeOptimalSettings(options.model, hw, {
      modelPath: options.model.path,
      engine: options.engine,
      goal: options.goal,
      vramBudgetMode: options.vramBudgetMode,
      headroomMiB: options.headroomMiB,
      internalPort: options.internalPort,
    });

    const candidateConfigs = generateBenchmarkCandidates(analytical.config, options.model);
    const candidates: BenchmarkCandidateResult[] = candidateConfigs.map((c) => ({
      id: c.id,
      label: c.label,
      config: c.config,
      status: "pending",
      generationTokPerSec: null,
      promptTokPerSec: null,
      ttftMs: null,
      peakVramMiB: null,
      avgGpuPowerW: null,
      avgCpuPowerW: null,
      avgTotalPowerW: null,
      tokPerWatt: null,
      mtpAcceptanceRatePct: null,
      mtpMeanAcceptedLen: null,
      score: null,
    }));

    this.status = {
      running: true,
      modelPath: options.model.path,
      engine: options.engine,
      goal: options.goal,
      currentIndex: 0,
      totalCandidates: candidates.length,
      message: `Starting ${candidates.length}-trial empirical benchmark...`,
      winnerId: null,
      candidates,
    };
    this.emit();

    const runner: TrialRunner =
      options.trialRunner ??
      ((cfg, mdl, sig) =>
        runLiveLlamaTrial(options.binaryPath!, cfg, mdl, sig, options.sampleGpuStats));

    try {
      for (let i = 0; i < candidates.length; i++) {
        if (ctrl.signal.aborted) {
          for (let j = i; j < candidates.length; j++) {
            candidates[j].status = "skipped";
          }
          break;
        }

        const cand = candidates[i];
        cand.status = "running";
        this.status.currentIndex = i + 1;
        this.status.message = `Running trial ${i + 1}/${candidates.length}: ${cand.label}`;
        this.emit();

        try {
          const outcome = await runner(cand.config, options.model, ctrl.signal);
          cand.status = "passed";
          cand.generationTokPerSec = outcome.generationTokPerSec;
          cand.promptTokPerSec = outcome.promptTokPerSec;
          cand.ttftMs = outcome.ttftMs;
          cand.peakVramMiB = outcome.peakVramMiB;
          const avgCpuPowerW = outcome.avgCpuPowerW ?? null;
          const avgTotalPowerW =
            outcome.avgTotalPowerW ??
            (outcome.avgGpuPowerW !== null || avgCpuPowerW !== null
              ? Math.round(((outcome.avgGpuPowerW ?? 0) + (avgCpuPowerW ?? 0)) * 10) / 10
              : null);
          cand.avgGpuPowerW = outcome.avgGpuPowerW;
          cand.avgCpuPowerW = avgCpuPowerW;
          cand.avgTotalPowerW = avgTotalPowerW;
          cand.tokPerWatt =
            avgTotalPowerW && avgTotalPowerW > 0
              ? Math.round((outcome.generationTokPerSec / avgTotalPowerW) * 1000) / 1000
              : null;
          cand.mtpAcceptanceRatePct = outcome.mtpAcceptanceRatePct;
          cand.mtpMeanAcceptedLen = outcome.mtpMeanAcceptedLen;
          cand.score = Math.round(scoreCandidate(options.goal, cand) * 100) / 100;
        } catch (err) {
          cand.status = ctrl.signal.aborted ? "skipped" : "failed";
          cand.error = (err as Error).message;
        }
        this.emit();
      }

      const passing = candidates
        .filter((c) => c.status === "passed" && c.score !== null)
        .sort((a, b) => (b.score ?? 0) - (a.score ?? 0));

      const winner = passing[0] ?? null;
      this.status.winnerId = winner?.id ?? null;
      this.status.running = false;
      this.status.message = ctrl.signal.aborted
        ? "Benchmark cancelled."
        : winner
        ? `Benchmark complete. Winner: ${winner.label} (${winner.generationTokPerSec} tok/s).`
        : "Benchmark finished with no passing trials.";

      if (winner) {
        saveModelProfile(options.model.path, winner.config, candidates);
      }

      this.emit();
      return this.getStatus();
    } finally {
      this.abortCtrl = null;
      if (this.status.running) {
        this.status.running = false;
        this.emit();
      }
    }
  }
}
