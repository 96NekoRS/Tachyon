import React, { useMemo, useState } from "react";
import {
  Activity,
  Cpu,
  Flame,
  Gauge,
  HardDrive,
  Layers,
  Zap,
} from "lucide-react";
import type { CudaEnvironmentInfo, RequestLogEntry, TelemetrySample, TokenTotals } from "@shared/types.ts";
import { formatBytes, formatDurationMs, formatInt } from "../lib/api.ts";
import { CoreHeatmap, Sparkline, TimeSeriesChart } from "./Charts.tsx";

export function MonitorView({
  samples,
  latest,
  recentRequests,
  totals,
  cuda,
}: {
  samples: TelemetrySample[];
  latest: TelemetrySample | null;
  recentRequests: RequestLogEntry[];
  totals: TokenTotals;
  cuda: CudaEnvironmentInfo | null;
}) {
  const [windowSec, setWindowSec] = useState<60 | 300>(60);

  const sliced = useMemo(() => {
    if (samples.length <= windowSec) return samples;
    return samples.slice(samples.length - windowSec);
  }, [samples, windowSec]);

  const timestamps = useMemo(() => sliced.map((s) => s.timestamp), [sliced]);

  const gpu = latest?.primaryGpu ?? null;
  const cpu = latest?.cpu ?? null;
  const ram = latest?.ram ?? null;
  const power = latest?.power ?? null;
  const llm = latest?.llm ?? null;
  const mtp = latest?.mtp ?? null;

  const vramPct =
    gpu && gpu.memoryTotalMiB > 0 ? (gpu.memoryUsedMiB / gpu.memoryTotalMiB) * 100 : 0;

  const hasCpuPower = useMemo(
    () =>
      (power?.cpuPowerW !== null && power?.cpuPowerW !== undefined) ||
      sliced.some((s) => s.power.cpuPowerW !== null),
    [power, sliced]
  );

  const sparklinePowerValues = useMemo(
    () => sliced.map((s) => s.power.totalMeasuredPowerW ?? s.power.gpuPowerW ?? 0),
    [sliced]
  );

  const sparklinePowerMax = useMemo(() => {
    const baseCap = (power?.gpuPowerLimitW ?? 250) + (hasCpuPower ? 180 : 0);
    return Math.max(baseCap, ...sparklinePowerValues, 10);
  }, [power, hasCpuPower, sparklinePowerValues]);

  const mtpPosEntries = useMemo(() => {
    if (!mtp) return [];
    return Object.entries(mtp.acceptedPerPosition)
      .map(([pos, count]) => ({ pos: Number(pos), count }))
      .sort((a, b) => a.pos - b.pos);
  }, [mtp]);

  const maxMtpPosCount = Math.max(1, ...mtpPosEntries.map((e) => e.count));

  return (
    <div className="space-y-5">
      {/* Header & window switch */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-lg font-semibold text-white">Live Performance Monitor</h1>
          <p className="text-xs text-slate-400">
            Real-time 1Hz hardware, VRAM, power, MTP decoding, and OpenAI token telemetry
          </p>
        </div>

        <div className="inline-flex rounded-lg border border-slate-800 bg-[#0e131d] p-0.5 text-xs">
          <button
            type="button"
            onClick={() => setWindowSec(60)}
            className={`rounded-md px-3 py-1 font-medium transition ${
              windowSec === 60 ? "bg-pink-600 text-white" : "text-slate-400 hover:text-slate-200"
            }`}
          >
            60s Window
          </button>
          <button
            type="button"
            onClick={() => setWindowSec(300)}
            className={`rounded-md px-3 py-1 font-medium transition ${
              windowSec === 300 ? "bg-pink-600 text-white" : "text-slate-400 hover:text-slate-200"
            }`}
          >
            5m Window
          </button>
        </div>
      </div>

      {/* 6 Hero KPI Cards */}
      <div className="grid grid-cols-1 gap-3.5 sm:grid-cols-2 xl:grid-cols-3">
        {/* 1. Tokens/sec */}
        <div className="rounded-xl border border-slate-800/80 bg-[#0e131d] p-4">
          <div className="flex items-center justify-between">
            <span className="flex items-center gap-1.5 text-xs font-medium text-slate-400">
              <Gauge className="h-3.5 w-3.5 text-pink-400" />
              Generation Throughput
            </span>
            <span className="font-mono text-[11px] text-slate-400 tabular-nums">
              Peak {llm ? llm.peakGenTokPerSec.toFixed(1) : "0.0"} tok/s
            </span>
          </div>
          <div className="mt-2 flex items-baseline gap-2 tabular-nums">
            <span className="font-mono text-2xl font-bold text-white">
              {llm ? llm.genTokPerSec.toFixed(1) : "0.0"}
            </span>
            <span className="text-xs text-slate-400">tok/s</span>
            <span className="ml-auto font-mono text-xs text-cyan-300">
              Prefill {llm ? llm.promptTokPerSec.toFixed(1) : "0.0"} tok/s
            </span>
          </div>
          <div className="mt-2">
            <Sparkline values={sliced.map((s) => s.llm.genTokPerSec)} color="#ec4899" />
          </div>
        </div>

        {/* 2. Total Tokens Served */}
        <div className="rounded-xl border border-slate-800/80 bg-[#0e131d] p-4">
          <div className="flex items-center justify-between">
            <span className="flex items-center gap-1.5 text-xs font-medium text-slate-400">
              <Layers className="h-3.5 w-3.5 text-emerald-400" />
              Total Tokens Served
            </span>
            <span className="font-mono text-[11px] text-slate-400 tabular-nums">
              {formatInt(totals.totalRequests)} reqs
            </span>
          </div>
          <div className="mt-2 flex items-baseline gap-2 tabular-nums">
            <span className="font-mono text-2xl font-bold text-white">
              {formatInt(llm?.lifetimeTotalTokens ?? totals.totalTokens)}
            </span>
            <span className="text-xs text-slate-400">lifetime</span>
            <span className="ml-auto font-mono text-xs text-emerald-400">
              +{formatInt(llm?.sessionTotalTokens ?? 0)} session
            </span>
          </div>
          <div className="mt-3 grid grid-cols-2 gap-2 border-t border-slate-800/80 pt-2 text-[11px] tabular-nums">
            <div className="text-slate-400">
              Prompt:{" "}
              <span className="font-mono text-slate-200">
                {formatInt(llm?.lifetimePromptTokens ?? totals.promptTokens)}
              </span>
            </div>
            <div className="text-right text-slate-400">
              Output:{" "}
              <span className="font-mono text-slate-200">
                {formatInt(llm?.lifetimeCompletionTokens ?? totals.completionTokens)}
              </span>
            </div>
          </div>
        </div>

        {/* 3. VRAM & GPU */}
        <div className="rounded-xl border border-slate-800/80 bg-[#0e131d] p-4">
          <div className="flex items-center justify-between">
            <span className="flex items-center gap-1.5 text-xs font-medium text-slate-400">
              <Activity className="h-3.5 w-3.5 text-cyan-400" />
              GPU & VRAM
            </span>
            <span className="font-mono text-[11px] text-slate-400 tabular-nums">
              {gpu?.temperatureC !== null && gpu?.temperatureC !== undefined
                ? `${gpu.temperatureC.toFixed(0)}°C`
                : "—"}{" "}
              · Util {gpu?.utilizationGpuPct ?? "—"}%
            </span>
          </div>
          <div className="mt-2 flex items-baseline gap-2 tabular-nums">
            <span className="font-mono text-2xl font-bold text-white">
              {gpu ? (gpu.memoryUsedMiB / 1024).toFixed(2) : "0.00"}
            </span>
            <span className="text-xs text-slate-400">
              / {gpu ? (gpu.memoryTotalMiB / 1024).toFixed(2) : "0.00"} GB
            </span>
            <span className="ml-auto font-mono text-xs text-cyan-300">
              {vramPct.toFixed(1)}%
            </span>
          </div>
          <div className="mt-2.5 h-2 w-full overflow-hidden rounded-full bg-slate-800">
            <div
              className="h-full rounded-full bg-cyan-400 transition-all"
              style={{ width: `${Math.min(100, vramPct)}%` }}
            />
          </div>
          <div className="mt-2 flex justify-between text-[11px] text-slate-400 tabular-nums">
            <span>Free: {gpu ? (gpu.memoryFreeMiB / 1024).toFixed(2) : "—"} GB</span>
            <span>Mem Bus: {gpu?.utilizationMemoryPct ?? "—"}%</span>
          </div>
        </div>

        {/* 4. RAM & CPU */}
        <div className="rounded-xl border border-slate-800/80 bg-[#0e131d] p-4">
          <div className="flex items-center justify-between">
            <span className="flex items-center gap-1.5 text-xs font-medium text-slate-400">
              <HardDrive className="h-3.5 w-3.5 text-violet-400" />
              System RAM & CPU
            </span>
            <span className="font-mono text-[11px] text-slate-400 tabular-nums">
              CPU {cpu ? cpu.usagePct.toFixed(1) : "0.0"}% ({cpu?.logicalCores ?? 0}T)
            </span>
          </div>
          <div className="mt-2 flex items-baseline gap-2 tabular-nums">
            <span className="font-mono text-2xl font-bold text-white">
              {ram ? (ram.usedBytes / 1024 ** 3).toFixed(1) : "0.0"}
            </span>
            <span className="text-xs text-slate-400">
              / {ram ? (ram.totalBytes / 1024 ** 3).toFixed(1) : "0.0"} GB
            </span>
            <span className="ml-auto font-mono text-xs text-violet-300">
              {ram ? ram.usagePct.toFixed(1) : "0.0"}%
            </span>
          </div>
          <div className="mt-2.5 h-2 w-full overflow-hidden rounded-full bg-slate-800">
            <div
              className="h-full rounded-full bg-violet-400 transition-all"
              style={{ width: `${Math.min(100, ram?.usagePct ?? 0)}%` }}
            />
          </div>
          <div className="mt-2 flex items-center justify-between gap-2 text-[11px] text-slate-400">
            <span className="truncate">{cpu?.model ?? "Detecting CPU..."}</span>
            {power?.cpuPowerW !== null && power?.cpuPowerW !== undefined && (
              <span className="shrink-0 font-mono text-violet-300 tabular-nums">
                {power.cpuPowerW.toFixed(1)} W
              </span>
            )}
          </div>
        </div>

        {/* 5. Power & Efficiency */}
        <div className="rounded-xl border border-slate-800/80 bg-[#0e131d] p-4">
          <div className="flex items-center justify-between">
            <span className="flex items-center gap-1.5 text-xs font-medium text-slate-400">
              <Flame className="h-3.5 w-3.5 text-amber-400" />
              {hasCpuPower ? "System Power (GPU + CPU)" : "Power Consumption"}
            </span>
            <span
              className="font-mono text-[11px] text-slate-400 tabular-nums"
              title={
                power
                  ? `Session energy — GPU: ${power.sessionGpuEnergyWh.toFixed(2)} Wh · CPU: ${(
                      power.sessionCpuEnergyWh ?? 0
                    ).toFixed(2)} Wh`
                  : undefined
              }
            >
              {power
                ? (power.sessionTotalEnergyWh ?? power.sessionGpuEnergyWh).toFixed(2)
                : "0.00"}{" "}
              Wh
            </span>
          </div>
          <div className="mt-2 flex items-baseline gap-2 tabular-nums">
            <span className="font-mono text-2xl font-bold text-white">
              {(() => {
                const totalW = power?.totalMeasuredPowerW ?? power?.gpuPowerW;
                return totalW !== null && totalW !== undefined ? totalW.toFixed(1) : "—";
              })()}
            </span>
            <span className="text-xs text-slate-400">W total</span>
            <span
              className="ml-auto font-mono text-xs text-amber-300"
              title={
                power?.gpuTokPerWatt !== null && power?.gpuTokPerWatt !== undefined
                  ? `Total (GPU+CPU): ${power.tokPerWatt?.toFixed(2) ?? "—"} tok/W · GPU-only: ${power.gpuTokPerWatt.toFixed(2)} tok/W`
                  : "Efficiency measured across total GPU + CPU power"
              }
            >
              {power?.tokPerWatt !== null && power?.tokPerWatt !== undefined
                ? `${power.tokPerWatt.toFixed(2)} tok/W`
                : "Idle"}
            </span>
          </div>
          <div className="mt-2">
            <Sparkline
              values={sparklinePowerValues}
              color="#f59e0b"
              max={sparklinePowerMax}
            />
          </div>
          <div className="mt-2 flex items-center justify-between border-t border-slate-800/80 pt-2 text-[11px] text-slate-400 tabular-nums">
            <span>
              GPU:{" "}
              <span className="font-mono text-amber-300">
                {power?.gpuPowerW !== null && power?.gpuPowerW !== undefined
                  ? `${power.gpuPowerW.toFixed(1)} W`
                  : "—"}
              </span>
              {power?.gpuPowerLimitW ? ` / ${power.gpuPowerLimitW.toFixed(0)}W` : ""}
            </span>
            <span>
              CPU:{" "}
              <span className="font-mono text-violet-300">
                {power?.cpuPowerW !== null && power?.cpuPowerW !== undefined
                  ? `${power.cpuPowerW.toFixed(1)} W`
                  : "N/A"}
              </span>
            </span>
          </div>
        </div>

        {/* 6. MTP Speculative Engine */}
        <div className="rounded-xl border border-slate-800/80 bg-[#0e131d] p-4">
          <div className="flex items-center justify-between">
            <span className="flex items-center gap-1.5 text-xs font-medium text-slate-400">
              <Zap className="h-3.5 w-3.5 text-yellow-400" />
              MTP Speculative Engine
            </span>
            <span
              className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                mtp?.enabled
                  ? "bg-amber-500/15 text-amber-300"
                  : "bg-slate-800 text-slate-400"
              }`}
            >
              {mtp?.enabled ? `Active (n=${mtp.draftNMax})` : "Off"}
            </span>
          </div>
          <div className="mt-2 flex items-baseline gap-2 tabular-nums">
            <span className="font-mono text-2xl font-bold text-white">
              {mtp?.acceptanceRatePct !== null && mtp?.acceptanceRatePct !== undefined
                ? `${mtp.acceptanceRatePct.toFixed(1)}%`
                : "—"}
            </span>
            <span className="text-xs text-slate-400">acceptance</span>
            <span className="ml-auto font-mono text-xs text-yellow-300">
              {mtp?.meanAcceptedLength !== null && mtp?.meanAcceptedLength !== undefined
                ? `${mtp.meanAcceptedLength.toFixed(2)} tok/step`
                : "—"}
            </span>
          </div>
          <div className="mt-3 flex justify-between border-t border-slate-800/80 pt-2 text-[11px] text-slate-400 tabular-nums">
            <span>Accepted: {formatInt(mtp?.acceptedTokensTotal ?? 0)}</span>
            <span>Drafted: {formatInt(mtp?.draftTokensTotal ?? 0)}</span>
          </div>
        </div>
      </div>

      {/* Prompt Token Cache & Context Compression Strip */}
      <div className="grid grid-cols-1 gap-3.5 md:grid-cols-3">
        <div className="rounded-xl border border-slate-800/80 bg-[#0e131d] p-4">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-slate-400">Prompt Token Cache</span>
            <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-emerald-300 tabular-nums">
              {llm?.cacheHitRatePct !== null && llm?.cacheHitRatePct !== undefined
                ? `${llm.cacheHitRatePct.toFixed(1)}% hit`
                : "Warming up"}
            </span>
          </div>
          <div className="mt-2 flex items-baseline gap-2 tabular-nums">
            <span className="font-mono text-xl font-bold text-white">
              {formatInt(llm?.sessionCachedTokens ?? 0)}
            </span>
            <span className="text-xs text-slate-400">cached tok (session)</span>
          </div>
          <div className="mt-2 flex justify-between text-[11px] text-slate-400 tabular-nums">
            <span>Lifetime: {formatInt(llm?.lifetimeCachedTokens ?? totals.cachedTokens)} tok</span>
            <span>Reuse: llama KV cache</span>
          </div>
        </div>

        <div className="rounded-xl border border-slate-800/80 bg-[#0e131d] p-4">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-slate-400">Active Context Fill</span>
            <span className="font-mono text-[11px] text-cyan-300 tabular-nums">
              {llm && llm.activeContextLimit > 0
                ? `${Math.min(100, (llm.lastPromptTokens / llm.activeContextLimit) * 100).toFixed(1)}%`
                : "—"}
            </span>
          </div>
          <div className="mt-2 flex items-baseline gap-2 tabular-nums">
            <span className="font-mono text-xl font-bold text-white">
              {formatInt(llm?.lastPromptTokens ?? 0)}
            </span>
            <span className="text-xs text-slate-400">
              / {llm?.activeContextLimit ? formatInt(llm.activeContextLimit) : "—"} tok
            </span>
          </div>
          <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
            <div
              className="h-full rounded-full bg-pink-500 transition-all"
              style={{
                width: `${
                  llm && llm.activeContextLimit > 0
                    ? Math.min(100, (llm.lastPromptTokens / llm.activeContextLimit) * 100)
                    : 0
                }%`,
              }}
            />
          </div>
          <div className="mt-1.5 text-[11px] text-slate-400 tabular-nums">
            Peak observed: {formatInt(llm?.maxContextTokensObserved ?? 0)} tok
          </div>
        </div>

        <div className="rounded-xl border border-slate-800/80 bg-[#0e131d] p-4">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-slate-400">Loss-Minimal Compression</span>
            <span className="rounded bg-amber-500/15 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-amber-300 tabular-nums">
              Auto Guard
            </span>
          </div>
          <div className="mt-2 flex items-baseline gap-2 tabular-nums">
            <span className="font-mono text-xl font-bold text-white">
              {formatInt(llm?.contextCompressions ?? totals.contextCompressions)}
            </span>
            <span className="text-xs text-slate-400">compactions</span>
          </div>
          <div className="mt-2 text-[11px] text-slate-400 tabular-nums">
            Tokens saved:{" "}
            <span className="font-mono text-emerald-300">
              {formatInt(llm?.compressedTokensSaved ?? totals.compressedTokensSaved)} tok
            </span>
          </div>
        </div>
      </div>

      {/* Synchronized Charts */}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        <TimeSeriesChart
          title="System & GPU Utilization"
          subtitle="Live 1Hz hardware percentage breakdown"
          timestamps={timestamps}
          yMaxFixed={100}
          yUnit="%"
          series={[
            {
              key: "gpu",
              label: "GPU Core %",
              color: "#ec4899",
              values: sliced.map((s) => s.primaryGpu?.utilizationGpuPct ?? 0),
            },
            {
              key: "vram",
              label: "VRAM %",
              color: "#22d3ee",
              values: sliced.map((s) =>
                s.primaryGpu && s.primaryGpu.memoryTotalMiB > 0
                  ? (s.primaryGpu.memoryUsedMiB / s.primaryGpu.memoryTotalMiB) * 100
                  : 0
              ),
            },
            {
              key: "cpu",
              label: "CPU %",
              color: "#a78bfa",
              values: sliced.map((s) => s.cpu.usagePct),
            },
            {
              key: "ram",
              label: "RAM %",
              color: "#34d399",
              values: sliced.map((s) => s.ram.usagePct),
            },
          ]}
        />

        <TimeSeriesChart
          title="Throughput & System Power"
          subtitle="Decode speed (tok/s) alongside real-time GPU, CPU, and total power draw (W)"
          timestamps={timestamps}
          series={[
            {
              key: "toks",
              label: "Gen tok/s",
              color: "#ec4899",
              unit: " tok/s",
              values: sliced.map((s) => s.llm.genTokPerSec),
            },
            {
              key: "prompt",
              label: "Prefill tok/s",
              color: "#22d3ee",
              unit: " tok/s",
              values: sliced.map((s) => s.llm.promptTokPerSec),
            },
            ...(hasCpuPower
              ? [
                  {
                    key: "totalPower",
                    label: "Total Power (W)",
                    color: "#f97316",
                    unit: " W",
                    values: sliced.map((s) => s.power.totalMeasuredPowerW ?? s.power.gpuPowerW ?? 0),
                  },
                  {
                    key: "gpuPower",
                    label: "GPU Power (W)",
                    color: "#f59e0b",
                    unit: " W",
                    values: sliced.map((s) => s.power.gpuPowerW ?? 0),
                  },
                  {
                    key: "cpuPower",
                    label: "CPU Power (W)",
                    color: "#a78bfa",
                    unit: " W",
                    values: sliced.map((s) => s.power.cpuPowerW ?? 0),
                  },
                ]
              : [
                  {
                    key: "power",
                    label: "GPU Power (W)",
                    color: "#f59e0b",
                    unit: " W",
                    values: sliced.map((s) => s.power.gpuPowerW ?? 0),
                  },
                ]),
          ]}
        />
      </div>

      {/* Hardware Detail + CPU Per-Core Heatmap + MTP Position Acceptance */}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-3">
        <div className="rounded-xl border border-slate-800/80 bg-[#0e131d] p-4 xl:col-span-2">
          <div className="mb-3 flex items-center justify-between">
            <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-100">
              <Cpu className="h-4 w-4 text-violet-400" />
              Per-Thread CPU Utilization ({cpu?.logicalCores ?? 0} logical threads)
            </h3>
            <span className="font-mono text-xs text-slate-400 tabular-nums">
              {power?.cpuPowerW !== null &&
              power?.cpuPowerW !== undefined &&
              power.cpuPowerSource !== "unavailable"
                ? `CPU Package: ${power.cpuPowerW.toFixed(1)} W (${
                    power.cpuPowerSource === "windows-emi" ? "RAPL/EMI" : "RAPL"
                  }) · ${(power.sessionCpuEnergyWh ?? 0).toFixed(2)} Wh`
                : "CPU Package Power: OS sensor unexposed"}
            </span>
          </div>
          <CoreHeatmap perCorePct={cpu?.perCorePct ?? []} />
        </div>

        <div className="rounded-xl border border-slate-800/80 bg-[#0e131d] p-4">
          <h3 className="mb-3 text-sm font-semibold text-slate-100">
            GPU Hardware & MTP Breakdown
          </h3>
          <div className="space-y-2 text-xs">
            <div className="flex justify-between">
              <span className="text-slate-400">Device</span>
              <span className="font-medium text-slate-200">{gpu?.name ?? "None"}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-400">CUDA UMD / Driver</span>
              <span className="font-mono text-slate-200">
                CUDA {cuda?.driverCudaVersion ?? "—"} · {gpu?.driverVersion ?? "—"}
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-400">Clocks (Core / Mem)</span>
              <span className="font-mono text-slate-200 tabular-nums">
                {gpu?.graphicsClockMHz ?? "—"} / {gpu?.memoryClockMHz ?? "—"} MHz
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-400">Fan Speed</span>
              <span className="font-mono text-slate-200">
                {gpu?.fanSpeedPct !== null && gpu?.fanSpeedPct !== undefined
                  ? `${gpu.fanSpeedPct}%`
                  : "—"}
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-400">Session Energy</span>
              <span className="font-mono text-slate-200 tabular-nums">
                {power
                  ? hasCpuPower
                    ? `GPU ${power.sessionGpuEnergyWh.toFixed(2)} Wh · CPU ${(
                        power.sessionCpuEnergyWh ?? 0
                      ).toFixed(2)} Wh`
                    : `GPU ${power.sessionGpuEnergyWh.toFixed(2)} Wh`
                  : "—"}
              </span>
            </div>
          </div>

          <div className="mt-4 border-t border-slate-800/80 pt-3">
            <div className="mb-2 text-xs font-medium text-slate-300">
              MTP Accepted Tokens by Draft Position
            </div>
            {mtpPosEntries.length === 0 ? (
              <p className="text-xs text-slate-500">
                Run generation with MTP enabled to view per-position acceptance distribution.
              </p>
            ) : (
              <div className="space-y-1.5">
                {mtpPosEntries.map((item) => (
                  <div key={item.pos} className="flex items-center gap-2 text-xs tabular-nums">
                    <span className="w-10 font-mono text-slate-400">Pos {item.pos}</span>
                    <div className="h-2 flex-1 overflow-hidden rounded-full bg-slate-800">
                      <div
                        className="h-full rounded-full bg-amber-400"
                        style={{ width: `${(item.count / maxMtpPosCount) * 100}%` }}
                      />
                    </div>
                    <span className="w-12 text-right font-mono text-slate-200">
                      {formatInt(item.count)}
                    </span>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Recent OpenAI Requests */}
      <div className="rounded-xl border border-slate-800/80 bg-[#0e131d] p-4">
        <div className="mb-3 flex items-center justify-between">
          <h3 className="text-sm font-semibold text-slate-100">Recent OpenAI API Requests</h3>
          <span className="text-xs text-slate-400">
            Persisted in SQLite · RAM free:{" "}
            {ram ? formatBytes(ram.freeBytes) : "—"}
          </span>
        </div>
        {recentRequests.length === 0 ? (
          <p className="py-6 text-center text-xs text-slate-500">
            No OpenAI API requests recorded yet. Send a chat completion via Playground or any OpenAI SDK.
          </p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs tabular-nums">
              <thead>
                <tr className="border-b border-slate-800 text-[11px] uppercase tracking-wider text-slate-400">
                  <th className="py-2 pr-3">Time</th>
                  <th className="py-2 pr-3">Endpoint</th>
                  <th className="py-2 pr-3">Model</th>
                  <th className="py-2 pr-3 text-right">Prompt</th>
                  <th className="py-2 pr-3 text-right">Cached</th>
                  <th className="py-2 pr-3 text-right">Output</th>
                  <th className="py-2 pr-3 text-right">Total</th>
                  <th className="py-2 pr-3 text-right">TTFT</th>
                  <th className="py-2 pr-3 text-right">Speed</th>
                  <th className="py-2 text-right">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {recentRequests.slice(0, 20).map((r) => (
                  <tr key={r.id} className="hover:bg-slate-800/30">
                    <td className="py-2 pr-3 font-mono text-slate-400">
                      {new Date(r.timestamp).toLocaleTimeString([], { hour12: false })}
                    </td>
                    <td className="py-2 pr-3 font-mono text-slate-300">{r.endpoint}</td>
                    <td className="max-w-[180px] truncate py-2 pr-3 text-slate-200">
                      <span>{r.model}</span>
                      {r.contextCompressed && (
                        <span
                          title={`Context compressed: saved ${formatInt(r.compressedTokensSaved)} tokens`}
                          className="ml-1.5 rounded bg-amber-500/15 px-1 py-0.5 font-mono text-[10px] text-amber-300"
                        >
                          -{formatInt(r.compressedTokensSaved)}
                        </span>
                      )}
                    </td>
                    <td className="py-2 pr-3 text-right font-mono text-slate-300">
                      {formatInt(r.promptTokens)}
                    </td>
                    <td className="py-2 pr-3 text-right font-mono text-emerald-300">
                      {r.cachedTokens > 0
                        ? `${formatInt(r.cachedTokens)}${
                            r.promptTokens > 0
                              ? ` (${Math.round((r.cachedTokens / r.promptTokens) * 100)}%)`
                              : ""
                          }`
                        : "—"}
                    </td>
                    <td className="py-2 pr-3 text-right font-mono text-slate-300">
                      {formatInt(r.completionTokens)}
                    </td>
                    <td className="py-2 pr-3 text-right font-mono font-semibold text-white">
                      {formatInt(r.totalTokens)}
                    </td>
                    <td className="py-2 pr-3 text-right font-mono text-slate-400">
                      {r.ttftMs !== null ? formatDurationMs(r.ttftMs) : "—"}
                    </td>
                    <td className="py-2 pr-3 text-right font-mono text-pink-400">
                      {r.tokensPerSec !== null ? `${r.tokensPerSec.toFixed(1)} t/s` : "—"}
                    </td>
                    <td className="py-2 text-right font-mono">
                      <span
                        className={`rounded px-1.5 py-0.5 text-[10px] ${
                          r.status < 400
                            ? "bg-emerald-500/15 text-emerald-300"
                            : "bg-rose-500/15 text-rose-300"
                        }`}
                      >
                        {r.status}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
