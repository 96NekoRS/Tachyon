import fs from "node:fs";
import os from "node:os";
import type {
  CpuTelemetry,
  GpuTelemetry,
  MtpTelemetry,
  PowerTelemetry,
  RamTelemetry,
  TelemetrySample,
} from "../../../shared/types.ts";
import { getTokenTotals } from "../db/database.ts";
import type { LlamaServerManager } from "../runtime/process.ts";
import { parsePrometheusMetrics, type ParsedPrometheusMetrics } from "./prometheus.ts";

const HISTORY_LIMIT = 300; // 5 minutes @ 1Hz

function parseNullableNum(raw: string | undefined): number | null {
  if (!raw) return null;
  const trimmed = raw.trim();
  if (!trimmed || /N\/A|Not Supported/i.test(trimmed)) return null;
  const v = Number.parseFloat(trimmed);
  return Number.isFinite(v) ? v : null;
}

export function parseNvidiaSmiCsvLine(line: string): GpuTelemetry | null {
  const parts = line.split(",").map((p) => p.trim());
  if (parts.length < 14) return null;
  const index = Number.parseInt(parts[0], 10);
  if (!Number.isFinite(index)) return null;

  return {
    index,
    name: parts[1] || `GPU ${index}`,
    driverVersion: parts[2] || "",
    memoryUsedMiB: parseNullableNum(parts[3]) ?? 0,
    memoryTotalMiB: parseNullableNum(parts[4]) ?? 0,
    memoryFreeMiB: parseNullableNum(parts[5]) ?? 0,
    utilizationGpuPct: parseNullableNum(parts[6]),
    utilizationMemoryPct: parseNullableNum(parts[7]),
    powerDrawW: parseNullableNum(parts[8]),
    powerLimitW: parseNullableNum(parts[9]),
    temperatureC: parseNullableNum(parts[10]),
    graphicsClockMHz: parseNullableNum(parts[11]),
    memoryClockMHz: parseNullableNum(parts[12]),
    fanSpeedPct: parseNullableNum(parts[13]),
  };
}

interface CpuTimeSample {
  user: number;
  nice: number;
  sys: number;
  irq: number;
  idle: number;
}

export class TelemetryCollector {
  private hostManager: LlamaServerManager;
  private history: TelemetrySample[] = [];
  private listeners = new Set<(sample: TelemetrySample) => void>();

  private timer: ReturnType<typeof setInterval> | null = null;
  private gpuProc: ReturnType<typeof Bun.spawn> | null = null;
  private stopRequested = false;
  private gpuRestartDelayMs = 1000;

  private latestGpus = new Map<number, GpuTelemetry>();
  private prevCpuTimes: CpuTimeSample[] = os.cpus().map((c) => ({ ...c.times }));
  private cpuModel: string = os.cpus()[0]?.model?.trim() || "Unknown CPU";
  private logicalCores: number = Math.max(1, os.cpus().length);
  private physicalCores: number =
    this.logicalCores >= 16
      ? Math.round(this.logicalCores * 0.67)
      : Math.max(1, Math.floor(this.logicalCores / 2));

  private prevRaplEnergyUj: { value: number; at: number } | null = null;
  private sessionGpuEnergyWh = 0;
  private lastSampleAt = Date.now();

  // LLM throughput & session counters
  private prevProm: ParsedPrometheusMetrics | null = null;
  private lastPromGenRate = 0;
  private lastPromPromptRate = 0;
  private peakGenTokPerSec = 0;
  private inFlightStreamRequests = 0;
  private streamEvents: Array<{ at: number; tokens: number }> = [];
  private sessionPromptTokens = 0;
  private sessionCompletionTokens = 0;
  private sessionTotalTokens = 0;
  private sessionCachedTokens = 0;
  private lastPromptTokens = 0;
  private maxObservedPromptTokens = 0;

  constructor(hostManager: LlamaServerManager) {
    this.hostManager = hostManager;
  }

  getHistory(): TelemetrySample[] {
    return this.history;
  }

  getLatest(): TelemetrySample | null {
    return this.history.length > 0 ? this.history[this.history.length - 1] : null;
  }

  getLatestGpuStats(): { vramMiB: number | null; powerW: number | null } {
    const primary = this.latestGpus.get(0);
    return {
      vramMiB: primary ? primary.memoryUsedMiB : null,
      powerW: primary ? primary.powerDrawW : null,
    };
  }

  onSample(fn: (sample: TelemetrySample) => void): () => void {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  }

  beginStreamingRequest(): void {
    this.inFlightStreamRequests += 1;
  }

  endStreamingRequest(): void {
    this.inFlightStreamRequests = Math.max(0, this.inFlightStreamRequests - 1);
  }

  recordStreamTokenTick(tokens = 1): void {
    const now = Date.now();
    this.streamEvents.push({ at: now, tokens });
    const cutoff = now - 2500;
    while (this.streamEvents.length > 0 && this.streamEvents[0].at < cutoff) {
      this.streamEvents.shift();
    }
  }

  recordGatewayUsage(
    promptTokens: number,
    completionTokens: number,
    cachedTokens = 0
  ): void {
    const p = Math.max(0, Math.round(promptTokens));
    const c = Math.max(0, Math.round(completionTokens));
    const cached = Math.max(0, Math.round(cachedTokens));
    this.sessionPromptTokens += p;
    this.sessionCompletionTokens += c;
    this.sessionTotalTokens += p + c;
    this.sessionCachedTokens += cached;
    if (p > 0) {
      this.lastPromptTokens = p;
      this.maxObservedPromptTokens = Math.max(this.maxObservedPromptTokens, p);
    }
  }

  start(): void {
    if (this.timer) return;
    this.stopRequested = false;
    this.startGpuStream();
    // Collect initial sample right away so history is non-empty immediately
    void this.collectSample();
    this.timer = setInterval(() => {
      void this.collectSample();
    }, 1000);
  }

  stop(): void {
    this.stopRequested = true;
    if (this.timer) {
      clearInterval(this.timer);
      this.timer = null;
    }
    if (this.gpuProc) {
      try {
        this.gpuProc.kill();
      } catch {
        // ignore
      }
      this.gpuProc = null;
    }
  }

  private startGpuStream(): void {
    if (this.stopRequested || this.gpuProc) return;
    try {
      const proc = Bun.spawn(
        [
          "nvidia-smi",
          "--query-gpu=index,name,driver_version,memory.used,memory.total,memory.free,utilization.gpu,utilization.memory,power.draw,power.limit,temperature.gpu,clocks.gr,clocks.mem,fan.speed",
          "--format=csv,noheader,nounits",
          "-l",
          "1",
        ],
        { stdout: "pipe", stderr: "pipe" }
      );
      this.gpuProc = proc;
      this.gpuRestartDelayMs = 1000;

      void (async () => {
        if (!proc.stdout || typeof proc.stdout === "number") return;
        const reader = proc.stdout.getReader();
        const decoder = new TextDecoder();
        let carry = "";
        try {
          while (!this.stopRequested) {
            const { done, value } = await reader.read();
            if (done) break;
            carry += decoder.decode(value, { stream: true });
            const lines = carry.split(/\r?\n/);
            carry = lines.pop() ?? "";
            for (const line of lines) {
              const parsed = parseNvidiaSmiCsvLine(line);
              if (parsed) {
                this.latestGpus.set(parsed.index, parsed);
              }
            }
          }
        } catch {
          // stream ended
        }
      })();

      void proc.exited.then(() => {
        if (this.gpuProc === proc) {
          this.gpuProc = null;
        }
        if (!this.stopRequested) {
          const delay = this.gpuRestartDelayMs;
          this.gpuRestartDelayMs = Math.min(15000, this.gpuRestartDelayMs * 2);
          setTimeout(() => this.startGpuStream(), delay);
        }
      });
    } catch {
      // nvidia-smi unavailable
    }
  }

  private readCpuTelemetry(): CpuTelemetry {
    const curr = os.cpus().map((c) => ({ ...c.times }));
    const perCorePct: number[] = [];
    let sumIdle = 0;
    let sumTotal = 0;

    for (let i = 0; i < curr.length; i++) {
      const a = this.prevCpuTimes[i] ?? curr[i];
      const b = curr[i];
      const dIdle = Math.max(0, b.idle - a.idle);
      const dTotal = Math.max(
        0,
        b.user - a.user + (b.nice - a.nice) + (b.sys - a.sys) + (b.irq - a.irq) + dIdle
      );
      sumIdle += dIdle;
      sumTotal += dTotal;
      const pct = dTotal > 0 ? ((dTotal - dIdle) / dTotal) * 100 : 0;
      perCorePct.push(Math.round(pct * 10) / 10);
    }

    this.prevCpuTimes = curr;
    const usagePct = sumTotal > 0 ? Math.round(((sumTotal - sumIdle) / sumTotal) * 1000) / 10 : 0;

    return {
      usagePct,
      perCorePct,
      model: this.cpuModel,
      physicalCores: this.physicalCores,
      logicalCores: this.logicalCores,
    };
  }

  private readRamTelemetry(): RamTelemetry {
    const totalBytes = os.totalmem();
    const freeBytes = os.freemem();
    const usedBytes = Math.max(0, totalBytes - freeBytes);
    const usagePct = totalBytes > 0 ? Math.round((usedBytes / totalBytes) * 1000) / 10 : 0;
    return { usedBytes, totalBytes, freeBytes, usagePct };
  }

  private readLinuxCpuPowerW(now: number): { watts: number | null; source: "rapl" | "unavailable" } {
    if (process.platform !== "linux") {
      return { watts: null, source: "unavailable" };
    }
    try {
      const raplPath = "/sys/class/powercap/intel-rapl:0/energy_uj";
      if (!fs.existsSync(raplPath)) return { watts: null, source: "unavailable" };
      const uj = Number.parseFloat(fs.readFileSync(raplPath, "utf8").trim());
      if (!Number.isFinite(uj)) return { watts: null, source: "unavailable" };

      if (this.prevRaplEnergyUj && now > this.prevRaplEnergyUj.at && uj >= this.prevRaplEnergyUj.value) {
        const dtSec = (now - this.prevRaplEnergyUj.at) / 1000;
        const dJ = (uj - this.prevRaplEnergyUj.value) / 1e6;
        this.prevRaplEnergyUj = { value: uj, at: now };
        return { watts: Math.round((dJ / dtSec) * 10) / 10, source: "rapl" };
      }
      this.prevRaplEnergyUj = { value: uj, at: now };
    } catch {
      // unprivileged read denied
    }
    return { watts: null, source: "unavailable" };
  }

  private computeStreamingWindowTokPerSec(now: number): number {
    const cutoff = now - 2000;
    this.streamEvents = this.streamEvents.filter((e) => e.at >= cutoff);
    if (this.streamEvents.length < 2) return 0;
    const total = this.streamEvents.reduce((s, e) => s + e.tokens, 0);
    const spanSec = Math.max(0.25, (now - this.streamEvents[0].at) / 1000);
    return Math.round((total / spanSec) * 10) / 10;
  }

  private async collectSample(): Promise<void> {
    const now = Date.now();
    const dtSec = Math.max(0.1, Math.min(5, (now - this.lastSampleAt) / 1000));
    this.lastSampleAt = now;

    const gpus = [...this.latestGpus.values()].sort((a, b) => a.index - b.index);
    const primaryGpu = gpus[0] ?? null;
    const cpu = this.readCpuTelemetry();
    const ram = this.readRamTelemetry();

    const hostState = this.hostManager.getState();
    const activeConfig = hostState.activeConfig;

    let prom: ParsedPrometheusMetrics | null = null;
    if (hostState.state === "running" && activeConfig) {
      try {
        const res = await fetch(`http://127.0.0.1:${activeConfig.port}/metrics`, {
          signal: AbortSignal.timeout(700),
        });
        if (res.ok) {
          prom = parsePrometheusMetrics(await res.text());
        }
      } catch {
        // transient poll error
      }
    } else {
      this.prevProm = null;
      this.lastPromGenRate = 0;
      this.lastPromPromptRate = 0;
    }

    let genTokPerSec = this.computeStreamingWindowTokPerSec(now);
    let promptTokPerSec = 0;
    let activeRequests = this.inFlightStreamRequests;
    let deferredRequests = 0;

    if (prom) {
      activeRequests = Math.max(activeRequests, prom.requestsProcessing);
      deferredRequests = prom.requestsDeferred;

      if (this.prevProm) {
        const dPredTokens = prom.tokensPredictedTotal - this.prevProm.tokensPredictedTotal;
        const dPredSec = prom.tokensPredictedSecondsTotal - this.prevProm.tokensPredictedSecondsTotal;
        if (dPredTokens > 0 && dPredSec > 0.005) {
          this.lastPromGenRate = Math.round((dPredTokens / dPredSec) * 10) / 10;
        } else if (prom.requestsProcessing === 0 && this.inFlightStreamRequests === 0) {
          this.lastPromGenRate = 0;
        }

        const dPromptTokens = prom.promptTokensTotal - this.prevProm.promptTokensTotal;
        const dPromptSec = prom.promptSecondsTotal - this.prevProm.promptSecondsTotal;
        if (dPromptTokens > 0 && dPromptSec > 0.005) {
          this.lastPromPromptRate = Math.round((dPromptTokens / dPromptSec) * 10) / 10;
        } else if (prom.requestsProcessing === 0) {
          this.lastPromPromptRate = 0;
        }
      }
      this.prevProm = prom;

      if (this.lastPromGenRate > 0) {
        genTokPerSec = this.lastPromGenRate;
      }
      promptTokPerSec = this.lastPromPromptRate;
    }

    if (genTokPerSec > this.peakGenTokPerSec) {
      this.peakGenTokPerSec = genTokPerSec;
    }

    // Power & efficiency
    const gpuPowerW = gpus.length > 0
      ? gpus.reduce((sum, g) => sum + (g.powerDrawW ?? 0), 0)
      : null;
    const effectiveGpuPowerW =
      gpuPowerW !== null && gpus.some((g) => g.powerDrawW !== null)
        ? Math.round(gpuPowerW * 10) / 10
        : null;
    const gpuPowerLimitW =
      gpus.length > 0 && gpus.some((g) => g.powerLimitW !== null)
        ? Math.round(gpus.reduce((sum, g) => sum + (g.powerLimitW ?? 0), 0) * 10) / 10
        : null;

    if (effectiveGpuPowerW !== null) {
      this.sessionGpuEnergyWh += (effectiveGpuPowerW * dtSec) / 3600;
    }

    const cpuPwr = this.readLinuxCpuPowerW(now);
    const totalMeasuredPowerW =
      effectiveGpuPowerW !== null
        ? Math.round((effectiveGpuPowerW + (cpuPwr.watts ?? 0)) * 10) / 10
        : cpuPwr.watts;

    const tokPerWatt =
      effectiveGpuPowerW !== null && effectiveGpuPowerW > 0 && genTokPerSec > 0
        ? Math.round((genTokPerSec / effectiveGpuPowerW) * 1000) / 1000
        : null;

    const power: PowerTelemetry = {
      gpuPowerW: effectiveGpuPowerW,
      gpuPowerLimitW,
      cpuPowerW: cpuPwr.watts,
      cpuPowerSource: cpuPwr.source,
      totalMeasuredPowerW,
      sessionGpuEnergyWh: Math.round(this.sessionGpuEnergyWh * 1000) / 1000,
      tokPerWatt,
    };

    const mtp: MtpTelemetry = {
      enabled: Boolean(activeConfig?.mtpEnabled),
      draftNMax: activeConfig?.mtpDraftNMax ?? 0,
      draftTokensTotal: prom?.specDraftTokensTotal ?? 0,
      acceptedTokensTotal: prom?.specAcceptedTokensTotal ?? 0,
      draftStepsTotal: prom?.specDraftsTotal ?? 0,
      acceptanceRatePct:
        prom && prom.specDraftTokensTotal > 0
          ? Math.round((prom.specAcceptedTokensTotal / prom.specDraftTokensTotal) * 1000) / 10
          : null,
      meanAcceptedLength:
        prom && prom.specDraftsTotal > 0
          ? Math.round((1 + prom.specAcceptedTokensTotal / prom.specDraftsTotal) * 100) / 100
          : null,
      acceptedPerPosition: prom?.specAcceptedPerPos ?? {},
    };

    const totals = getTokenTotals();
    const promCached = prom?.promptTokensCachedTotal ?? 0;
    const promUncached = prom?.promptTokensTotal ?? 0;
    const sessionCachedTokens = Math.max(this.sessionCachedTokens, Math.round(promCached));
    const cacheHitRatePct =
      promCached + promUncached > 0
        ? Math.round((promCached / (promCached + promUncached)) * 1000) / 10
        : totals.promptTokens > 0 && totals.cachedTokens > 0
        ? Math.round((Math.min(totals.cachedTokens, totals.promptTokens) / totals.promptTokens) * 1000) / 10
        : null;
    const maxContextTokensObserved = Math.max(
      Math.round(prom?.maxSequenceTokens ?? 0),
      this.maxObservedPromptTokens
    );
    const activeContextLimit = hostState.slotNCtx ?? activeConfig?.ctxSize ?? 0;

    const sample: TelemetrySample = {
      timestamp: now,
      gpus,
      primaryGpu,
      cpu,
      ram,
      power,
      llm: {
        state: hostState.state,
        activeModelId: hostState.activeModel?.id ?? activeConfig?.modelAlias ?? null,
        genTokPerSec,
        promptTokPerSec,
        peakGenTokPerSec: this.peakGenTokPerSec,
        activeRequests,
        deferredRequests,
        sessionPromptTokens: this.sessionPromptTokens,
        sessionCompletionTokens: this.sessionCompletionTokens,
        sessionTotalTokens: this.sessionTotalTokens,
        lifetimePromptTokens: totals.promptTokens,
        lifetimeCompletionTokens: totals.completionTokens,
        lifetimeTotalTokens: totals.totalTokens,
        totalRequests: totals.totalRequests,
        sessionCachedTokens,
        lifetimeCachedTokens: totals.cachedTokens,
        cacheHitRatePct,
        maxContextTokensObserved,
        activeContextLimit,
        lastPromptTokens: this.lastPromptTokens,
        contextCompressions: totals.contextCompressions,
        compressedTokensSaved: totals.compressedTokensSaved,
      },
      mtp,
    };

    this.history.push(sample);
    if (this.history.length > HISTORY_LIMIT) {
      this.history.splice(0, this.history.length - HISTORY_LIMIT);
    }

    for (const fn of this.listeners) {
      try {
        fn(sample);
      } catch {
        // ignore listener errors
      }
    }
  }
}
