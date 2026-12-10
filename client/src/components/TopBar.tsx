import React, { useState } from "react";
import { Check, Copy, Play, Square, Zap } from "lucide-react";
import type { HostProcessState, TelemetrySample } from "@shared/types.ts";
import { api } from "../lib/api.ts";

export function TopBar({
  host,
  latest,
  onNavigateModels,
  onRefresh,
}: {
  host: HostProcessState | null;
  latest: TelemetrySample | null;
  onNavigateModels: () => void;
  onRefresh: () => void;
}) {
  const [copied, setCopied] = useState(false);
  const [copiedId, setCopiedId] = useState(false);
  const [busy, setBusy] = useState(false);

  const baseUrl = `${window.location.origin}/v1`;
  const state = host?.state ?? "stopped";
  const activeModelId =
    host?.activeConfig?.modelAlias?.trim() || host?.activeModel?.id || null;
  const activeName =
    activeModelId || host?.activeModel?.name || "No model loaded";
  const mtpOn = Boolean(host?.activeConfig?.mtpEnabled);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(baseUrl);
      setCopied(true);
      setTimeout(() => setCopied(false), 1600);
    } catch {
      // ignore clipboard blocked
    }
  };

  const handleCopyModelId = async () => {
    if (!activeModelId) return;
    try {
      await navigator.clipboard.writeText(activeModelId);
      setCopiedId(true);
      setTimeout(() => setCopiedId(false), 1600);
    } catch {
      // ignore clipboard blocked
    }
  };

  const handleStop = async () => {
    setBusy(true);
    try {
      await api.stopHost();
      onRefresh();
    } finally {
      setBusy(false);
    }
  };

  const statusPill =
    state === "running"
      ? "bg-emerald-500/15 text-emerald-300 ring-emerald-500/30"
      : state === "loading"
      ? "bg-amber-500/15 text-amber-300 ring-amber-500/30"
      : state === "error"
      ? "bg-rose-500/15 text-rose-300 ring-rose-500/30"
      : "bg-slate-800 text-slate-400 ring-slate-700";

  return (
    <header className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800/80 bg-[#0b0f17]/90 px-5 py-3 backdrop-blur">
      <div className="flex flex-wrap items-center gap-3">
        <span
          className={`inline-flex items-center gap-2 rounded-full px-2.5 py-1 text-xs font-medium ring-1 ${statusPill}`}
        >
          <span
            className={`h-2 w-2 rounded-full ${
              state === "running"
                ? "bg-emerald-400 animate-pulse"
                : state === "loading"
                ? "bg-amber-400 animate-ping"
                : state === "error"
                ? "bg-rose-400"
                : "bg-slate-500"
            }`}
          />
          <span className="capitalize">{state}</span>
        </span>

        <span className="max-w-xs truncate text-sm font-medium text-slate-100" title={activeName}>
          {activeName}
        </span>

        {host?.state === "running" && host.activeConfig?.engine === "qwen4-engine" && (
          <span className="rounded-md bg-cyan-500/15 px-2 py-0.5 text-[11px] font-semibold text-cyan-200 ring-1 ring-cyan-500/30">
            Qwen4 Engine
          </span>
        )}
        {host?.state === "running" && host.activeConfig?.engine !== "qwen4-engine" && (
          <span className="rounded-md bg-slate-800 px-2 py-0.5 text-[11px] font-semibold text-slate-300 ring-1 ring-slate-700">
            llama.cpp
          </span>
        )}

        {mtpOn && (
          <span className="inline-flex items-center gap-1 rounded-md bg-amber-500/15 px-2 py-0.5 text-[11px] font-semibold text-amber-300 ring-1 ring-amber-500/30">
            <Zap className="h-3 w-3" />
            MTP n={host?.activeConfig?.mtpDraftNMax}
          </span>
        )}
      </div>

      <div className="flex flex-wrap items-center gap-3">
        {latest && (
          <div className="hidden items-center gap-4 rounded-lg border border-slate-800 bg-[#0e1420] px-3 py-1.5 text-xs tabular-nums lg:flex">
            <div>
              <span className="text-slate-400">Speed </span>
              <span className="font-mono font-semibold text-pink-400">
                {latest.llm.genTokPerSec.toFixed(1)} tok/s
              </span>
            </div>
            <div className="h-3 w-px bg-slate-800" />
            <div>
              <span className="text-slate-400">VRAM </span>
              <span className="font-mono font-semibold text-cyan-300">
                {latest.primaryGpu
                  ? `${(latest.primaryGpu.memoryUsedMiB / 1024).toFixed(1)}/${(
                      latest.primaryGpu.memoryTotalMiB / 1024
                    ).toFixed(1)}G`
                  : "—"}
              </span>
            </div>
            <div className="h-3 w-px bg-slate-800" />
            <div
              title={
                latest.power.cpuPowerW !== null && latest.power.cpuPowerW !== undefined
                  ? `Total System Power: ${(latest.power.totalMeasuredPowerW ?? 0).toFixed(
                      1
                    )} W (GPU ${
                      latest.power.gpuPowerW !== null ? latest.power.gpuPowerW.toFixed(1) : "—"
                    } W + CPU ${latest.power.cpuPowerW.toFixed(1)} W)`
                  : "GPU Board Power Draw"
              }
            >
              <span className="text-slate-400">Power </span>
              <span className="font-mono font-semibold text-amber-300">
                {(() => {
                  const totalW = latest.power.totalMeasuredPowerW ?? latest.power.gpuPowerW;
                  return totalW !== null ? `${totalW.toFixed(0)} W` : "—";
                })()}
              </span>
              {latest.power.cpuPowerW !== null && latest.power.cpuPowerW !== undefined && (
                <span className="ml-1 hidden font-mono text-[11px] text-slate-400 xl:inline">
                  (G {latest.power.gpuPowerW !== null ? latest.power.gpuPowerW.toFixed(0) : "—"} · C{" "}
                  {latest.power.cpuPowerW.toFixed(0)})
                </span>
              )}
            </div>
          </div>
        )}

        {activeModelId && (
          <button
            type="button"
            onClick={handleCopyModelId}
            className="inline-flex items-center gap-1.5 rounded-lg border border-pink-500/40 bg-pink-500/10 px-2.5 py-1.5 text-xs text-pink-200 transition hover:bg-pink-500/20"
            title={`Copy Model ID (${activeModelId}) for harness`}
          >
            {copiedId ? (
              <Check className="h-3.5 w-3.5 text-emerald-400" />
            ) : (
              <Copy className="h-3.5 w-3.5" />
            )}
            <span className="max-w-[200px] truncate font-mono">
              {copiedId ? "Copied ID" : activeModelId}
            </span>
          </button>
        )}

        <button
          type="button"
          onClick={handleCopy}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700/80 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-300 transition hover:border-slate-600 hover:text-white"
          title="Copy OpenAI Base URL"
        >
          {copied ? <Check className="h-3.5 w-3.5 text-emerald-400" /> : <Copy className="h-3.5 w-3.5" />}
          <span className="font-mono">{baseUrl}</span>
        </button>

        {state === "running" || state === "loading" ? (
          <button
            type="button"
            disabled={busy}
            onClick={handleStop}
            className="inline-flex items-center gap-1.5 rounded-lg bg-rose-600/90 px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-rose-500 disabled:opacity-50"
          >
            <Square className="h-3.5 w-3.5" />
            Stop Host
          </button>
        ) : (
          <button
            type="button"
            onClick={onNavigateModels}
            className="inline-flex items-center gap-1.5 rounded-lg bg-pink-600 px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-pink-500"
          >
            <Play className="h-3.5 w-3.5" />
            Load Model
          </button>
        )}
      </div>
    </header>
  );
}
