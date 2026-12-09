import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import type {
  CpuPowerSource,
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

export interface WindowsEnergyMeterColumnMap {
  pkgIndices: number[];
  coreIndices: number[];
  totalIndices: number[];
}

/**
 * Splits one CSV line from Windows `typeperf`, stripping surrounding quotes.
 */
export function parseTypeperfCsvRow(line: string): string[] {
  const cleaned = line.replace(/^\uFEFF/, "").trim();
  if (!cleaned) return [];

  const cells: string[] = [];
  let current = "";
  let inQuotes = false;

  for (let i = 0; i < cleaned.length; i++) {
    const ch = cleaned[i];
    if (ch === '"') {
      if (inQuotes && cleaned[i + 1] === '"') {
        current += '"';
        i += 1;
      } else {
        inQuotes = !inQuotes;
      }
    } else if (ch === "," && !inQuotes) {
      cells.push(current.trim());
      current = "";
    } else {
      current += ch;
    }
  }
  cells.push(current.trim());
  return cells;
}

/**
 * Maps `typeperf "\Energy Meter(*)\Power"` header columns into package, core, and _Total buckets
 * so package readings are summed without double-counting PP0/PP1 sub-domains.
 */
export function parseWindowsEnergyMeterHeader(line: string): WindowsEnergyMeterColumnMap | null {
  if (!/PDH-CSV|\\Energy Meter\(/i.test(line)) return null;
  const cols = parseTypeperfCsvRow(line);
  if (cols.length < 2) return null;

  const pkgIndices: number[] = [];
  const coreIndices: number[] = [];
  const totalIndices: number[] = [];

  for (let i = 1; i < cols.length; i++) {
    const col = cols[i];
    if (!/energy meter/i.test(col)) continue;
    const match = col.match(/\(([^)]+)\)/);
    if (!match) continue;
    const instance = match[1].trim();

    if (/_pkg$/i.test(instance) || /^rapl_package\d+$/i.test(instance) || /^package\d+$/i.test(instance)) {
      pkgIndices.push(i);
    } else if (/^_(total)$/i.test(instance)) {
      totalIndices.push(i);
    } else if (/(_pp0|_core)$/i.test(instance)) {
      coreIndices.push(i);
    }
  }

  if (pkgIndices.length === 0 && coreIndices.length === 0 && totalIndices.length === 0) {
    return null;
  }

  return { pkgIndices, coreIndices, totalIndices };
}

function parseLocaleSafeNumber(raw: string): number {
  const trimmed = raw.trim();
  if (!trimmed) return Number.NaN;
  if (/^-?\d+(?:\.\d+)?$/.test(trimmed)) {
    return Number.parseFloat(trimmed);
  }
  if (/^-?\d+,\d+$/.test(trimmed)) {
    return Number.parseFloat(trimmed.replace(",", "."));
  }
  return Number.NaN;
}

/**
 * Parses one `typeperf` Energy Meter sample row from milliwatts into summed CPU Watts (0.1W precision).
 */
export function parseWindowsEnergyMeterSample(
  line: string,
  colMap: WindowsEnergyMeterColumnMap
): number | null {
  const trimmed = line.trim();
  if (!trimmed || /PDH-CSV|Exiting|completed/i.test(trimmed)) {
    return null;
  }

  const cols = parseTypeperfCsvRow(trimmed);
  if (cols.length < 2) return null;

  const usingTotalFallback =
    colMap.pkgIndices.length === 0 && colMap.coreIndices.length === 0;
  const indices =
    colMap.pkgIndices.length > 0
      ? colMap.pkgIndices
      : colMap.coreIndices.length > 0
      ? colMap.coreIndices
      : colMap.totalIndices;

  if (indices.length === 0) return null;

  let sumMw = 0;
  let validCount = 0;
  for (const idx of indices) {
    if (idx >= cols.length) continue;
    const val = parseLocaleSafeNumber(cols[idx]);
    if (Number.isFinite(val) && val >= 0 && val <= 5_000_000) {
      sumMw += val;
      validCount += 1;
    }
  }

  if (validCount === 0) return null;
  if (usingTotalFallback && sumMw <= 0) return null;

  return Math.round((sumMw / 1000) * 10) / 10;
}

/**
 * Combines GPU + CPU power telemetry, session Wh accumulators, and token/W efficiency metrics.
 */
export function computePowerTelemetry(input: {
  gpuPowerW: number | null;
  gpuPowerLimitW: number | null;
  cpuPowerW: number | null;
  cpuPowerSource: CpuPowerSource;
  genTokPerSec: number;
  sessionGpuEnergyWh: number;
  sessionCpuEnergyWh: number;
  sessionTotalEnergyWh: number;
}): PowerTelemetry {
  const hasAny = input.gpuPowerW !== null || input.cpuPowerW !== null;
  const totalMeasuredPowerW = hasAny
    ? Math.round(((input.gpuPowerW ?? 0) + (input.cpuPowerW ?? 0)) * 10) / 10
    : null;

  const tokPerWatt =
    totalMeasuredPowerW !== null && totalMeasuredPowerW > 0 && input.genTokPerSec > 0
      ? Math.round((input.genTokPerSec / totalMeasuredPowerW) * 1000) / 1000
      : null;

  const gpuTokPerWatt =
    input.gpuPowerW !== null && input.gpuPowerW > 0 && input.genTokPerSec > 0
      ? Math.round((input.gpuPowerW > 0 ? input.genTokPerSec / input.gpuPowerW : 0) * 1000) / 1000
      : null;

  return {
    gpuPowerW: input.gpuPowerW,
    gpuPowerLimitW: input.gpuPowerLimitW,
    cpuPowerW: input.cpuPowerW,
    cpuPowerSource: input.cpuPowerSource,
    totalMeasuredPowerW,
    sessionGpuEnergyWh: Math.round(input.sessionGpuEnergyWh * 1000) / 1000,
    sessionCpuEnergyWh: Math.round(input.sessionCpuEnergyWh * 1000) / 1000,
    sessionTotalEnergyWh: Math.round(input.sessionTotalEnergyWh * 1000) / 1000,
    tokPerWatt,
    gpuTokPerWatt,
  };
}

export class TelemetryCollector {
  private hostManager: LlamaServerManager;
  private history: TelemetrySample[] = [];
  private listeners = new Set<(sample: TelemetrySample) => void>();

  private timer: ReturnType<typeof setInterval> | null = null;
  private gpuProc: ReturnType<typeof Bun.spawn> | null = null;
  private gpuRestartTimer: ReturnType<typeof setTimeout> | null = null;
  private cpuPowerProc: ReturnType<typeof Bun.spawn> | null = null;
  private cpuPowerRestartTimer: ReturnType<typeof setTimeout> | null = null;
  private stopRequested = false;
  private gpuRestartDelayMs = 1000;
  private cpuPowerRestartDelayMs = 1000;
  private cpuPowerConsecutiveFailures = 0;
  private cpuPowerEverReceivedHeader = false;

  private latestGpus = new Map<number, GpuTelemetry>();
  private latestWindowsCpuPower: { watts: number; updatedAt: number } | null = null;
  private prevCpuTimes: CpuTimeSample[] = os.cpus().map((c) => ({ ...c.times }));
  private cpuModel: string = os.cpus()[0]?.model?.trim() || "Unknown CPU";
  private logicalCores: number = Math.max(1, os.cpus().length);
  private physicalCores: number =
    this.logicalCores >= 16
      ? Math.round(this.logicalCores * 0.67)
      : Math.max(1, Math.floor(this.logicalCores / 2));

  private prevLinuxRapl = new Map<string, { energyUj: number; maxRangeUj: number; at: number }>();
  private sessionGpuEnergyWh = 0;
  private sessionCpuEnergyWh = 0;
  private sessionTotalEnergyWh = 0;
  private lastSampleAt = Date.now();
  private sampleInFlight = false;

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

  getLatestGpuStats(): {
    vramMiB: number | null;
    powerW: number | null;
    cpuPowerW: number | null;
    totalPowerW: number | null;
  } {
    const gpus = [...this.latestGpus.values()];
    const primary = this.latestGpus.get(0);
    const hasGpuPower = gpus.some((g) => g.powerDrawW !== null);
    const gpuPowerW = hasGpuPower
      ? Math.round(gpus.reduce((sum, g) => sum + (g.powerDrawW ?? 0), 0) * 10) / 10
      : null;
    const cpuPwr = this.readCpuPowerW(Date.now());
    const totalPowerW =
      gpuPowerW !== null || cpuPwr.watts !== null
        ? Math.round(((gpuPowerW ?? 0) + (cpuPwr.watts ?? 0)) * 10) / 10
        : null;
    return {
      vramMiB: primary ? primary.memoryUsedMiB : null,
      powerW: gpuPowerW,
      cpuPowerW: cpuPwr.watts,
      totalPowerW,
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
    this.cpuPowerConsecutiveFailures = 0;
    this.startGpuStream();
    this.startCpuPowerStream();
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
    if (this.gpuRestartTimer) {
      clearTimeout(this.gpuRestartTimer);
      this.gpuRestartTimer = null;
    }
    if (this.cpuPowerRestartTimer) {
      clearTimeout(this.cpuPowerRestartTimer);
      this.cpuPowerRestartTimer = null;
    }
    if (this.gpuProc) {
      try {
        this.gpuProc.kill();
      } catch {
        // ignore
      }
      this.gpuProc = null;
    }
    if (this.cpuPowerProc) {
      try {
        this.cpuPowerProc.kill();
      } catch {
        // ignore
      }
      this.cpuPowerProc = null;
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
        { stdout: "pipe", stderr: "pipe", windowsHide: true }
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
          this.gpuRestartTimer = setTimeout(() => {
            this.gpuRestartTimer = null;
            this.startGpuStream();
          }, delay);
        }
      });
    } catch {
      // nvidia-smi unavailable
    }
  }

  private startCpuPowerStream(): void {
    if (process.platform !== "win32" || this.stopRequested || this.cpuPowerProc) return;
    try {
      const proc = Bun.spawn(["typeperf", "\\Energy Meter(*)\\Power", "-si", "1"], {
        stdout: "pipe",
        stderr: "pipe",
        windowsHide: true,
      });
      this.cpuPowerProc = proc;

      void (async () => {
        if (!proc.stdout || typeof proc.stdout === "number") return;
        const reader = proc.stdout.getReader();
        const decoder = new TextDecoder();
        let carry = "";
        let colMap: WindowsEnergyMeterColumnMap | null = null;
        try {
          while (!this.stopRequested) {
            const { done, value } = await reader.read();
            if (done) break;
            carry += decoder.decode(value, { stream: true });
            const lines = carry.split(/\r?\n/);
            carry = lines.pop() ?? "";
            for (const line of lines) {
              if (!line.trim()) continue;
              const headerMap = parseWindowsEnergyMeterHeader(line);
              if (headerMap) {
                colMap = headerMap;
                this.cpuPowerEverReceivedHeader = true;
                this.cpuPowerConsecutiveFailures = 0;
                this.cpuPowerRestartDelayMs = 1000;
                continue;
              }
              if (colMap) {
                const watts = parseWindowsEnergyMeterSample(line, colMap);
                if (watts !== null) {
                  this.latestWindowsCpuPower = { watts, updatedAt: Date.now() };
                }
              }
            }
          }
        } catch {
          // stream ended
        }
      })();

      void proc.exited.then(() => {
        if (this.cpuPowerProc === proc) {
          this.cpuPowerProc = null;
        }
        if (this.stopRequested) return;
        if (!this.cpuPowerEverReceivedHeader) {
          this.cpuPowerConsecutiveFailures += 1;
          if (this.cpuPowerConsecutiveFailures >= 3) {
            return;
          }
        }
        const delay = this.cpuPowerRestartDelayMs;
        this.cpuPowerRestartDelayMs = Math.min(15000, this.cpuPowerRestartDelayMs * 2);
        this.cpuPowerRestartTimer = setTimeout(() => {
          this.cpuPowerRestartTimer = null;
          this.startCpuPowerStream();
        }, delay);
      });
    } catch {
      // typeperf unavailable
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

  private readLinuxCpuPowerW(now: number): { watts: number | null; source: CpuPowerSource } {
    if (process.platform !== "linux") {
      return { watts: null, source: "unavailable" };
    }
    try {
      const roots = ["/sys/class/powercap", "/sys/class/powercap/intel-rapl"];
      const pkgDirs: string[] = [];
      for (const root of roots) {
        if (!fs.existsSync(root)) continue;
        for (const entry of fs.readdirSync(root, { withFileTypes: true })) {
          if (/^intel-rapl:\d+$/.test(entry.name)) {
            pkgDirs.push(path.join(root, entry.name));
          }
        }
      }
      const uniquePkgDirs = [...new Set(pkgDirs)];
      if (uniquePkgDirs.length === 0) {
        return { watts: null, source: "unavailable" };
      }

      let totalWatts = 0;
      let measuredCount = 0;
      const seenRealPaths = new Set<string>();

      for (const pkgDir of uniquePkgDirs) {
        let realPkgDir = pkgDir;
        try {
          realPkgDir = fs.realpathSync(pkgDir);
        } catch {
          // keep the original path when realpath is unavailable
        }
        if (seenRealPaths.has(realPkgDir)) continue;
        seenRealPaths.add(realPkgDir);
        const energyPath = path.join(pkgDir, "energy_uj");
        if (!fs.existsSync(energyPath)) continue;
        const uj = Number.parseFloat(fs.readFileSync(energyPath, "utf8").trim());
        if (!Number.isFinite(uj)) continue;

        let maxRangeUj = 0;
        const maxRangePath = path.join(pkgDir, "max_energy_range_uj");
        if (fs.existsSync(maxRangePath)) {
          const parsedMax = Number.parseFloat(fs.readFileSync(maxRangePath, "utf8").trim());
          if (Number.isFinite(parsedMax) && parsedMax > 0) maxRangeUj = parsedMax;
        }

        const prev = this.prevLinuxRapl.get(pkgDir);
        this.prevLinuxRapl.set(pkgDir, { energyUj: uj, maxRangeUj, at: now });

        if (!prev || now <= prev.at) continue;
        const dtSec = (now - prev.at) / 1000;
        if (dtSec <= 0) continue;

        let dUj: number | null = null;
        if (uj >= prev.energyUj) {
          dUj = uj - prev.energyUj;
        } else if (prev.maxRangeUj > prev.energyUj) {
          dUj = prev.maxRangeUj - prev.energyUj + uj;
        }

        if (dUj !== null) {
          totalWatts += dUj / 1e6 / dtSec;
          measuredCount += 1;
        }
      }

      if (measuredCount > 0) {
        return { watts: Math.round(totalWatts * 10) / 10, source: "rapl" };
      }
    } catch {
      // unprivileged read denied
    }
    return { watts: null, source: "unavailable" };
  }

  private readCpuPowerW(now: number): { watts: number | null; source: CpuPowerSource } {
    if (process.platform === "win32") {
      if (this.latestWindowsCpuPower && now - this.latestWindowsCpuPower.updatedAt <= 6000) {
        return { watts: this.latestWindowsCpuPower.watts, source: "windows-emi" };
      }
      return { watts: null, source: "unavailable" };
    }
    if (process.platform === "linux") {
      return this.readLinuxCpuPowerW(now);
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
    if (this.sampleInFlight) return;
    this.sampleInFlight = true;
    try {
      await this.collectSampleUnlocked();
    } finally {
      this.sampleInFlight = false;
    }
  }

  private async collectSampleUnlocked(): Promise<void> {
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

    // Power & efficiency (GPU + CPU combined)
    const gpuPowerW =
      gpus.length > 0 && gpus.some((g) => g.powerDrawW !== null)
        ? Math.round(gpus.reduce((sum, g) => sum + (g.powerDrawW ?? 0), 0) * 10) / 10
        : null;
    const gpuPowerLimitW =
      gpus.length > 0 && gpus.some((g) => g.powerLimitW !== null)
        ? Math.round(gpus.reduce((sum, g) => sum + (g.powerLimitW ?? 0), 0) * 10) / 10
        : null;

    const cpuPwr = this.readCpuPowerW(now);
    const totalPowerNowW =
      gpuPowerW !== null || cpuPwr.watts !== null ? (gpuPowerW ?? 0) + (cpuPwr.watts ?? 0) : null;

    if (gpuPowerW !== null) {
      this.sessionGpuEnergyWh += (gpuPowerW * dtSec) / 3600;
    }
    if (cpuPwr.watts !== null) {
      this.sessionCpuEnergyWh += (cpuPwr.watts * dtSec) / 3600;
    }
    if (totalPowerNowW !== null) {
      this.sessionTotalEnergyWh += (totalPowerNowW * dtSec) / 3600;
    }

    const power: PowerTelemetry = computePowerTelemetry({
      gpuPowerW,
      gpuPowerLimitW,
      cpuPowerW: cpuPwr.watts,
      cpuPowerSource: cpuPwr.source,
      genTokPerSec,
      sessionGpuEnergyWh: this.sessionGpuEnergyWh,
      sessionCpuEnergyWh: this.sessionCpuEnergyWh,
      sessionTotalEnergyWh: this.sessionTotalEnergyWh,
    });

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
