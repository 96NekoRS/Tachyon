import React, { useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Download,
  FolderOpen,
  KeyRound,
  RefreshCw,
  Save,
  Trash2,
} from "lucide-react";
import type {
  AppSettings,
  ContextCompressionMode,
  CudaEnvironmentInfo,
  DownloadProgress,
  RuntimeStatus,
  ThinkingOutputMode,
} from "@shared/types.ts";
import { api, formatBytes } from "../lib/api.ts";

export function RuntimeView({
  cuda,
  runtime,
  settings,
  downloads,
  onRefreshAll,
}: {
  cuda: CudaEnvironmentInfo | null;
  runtime: RuntimeStatus | null;
  settings: AppSettings | null;
  downloads: Record<string, DownloadProgress>;
  onRefreshAll: () => Promise<void>;
}) {
  const [liveRuntime, setLiveRuntime] = useState<RuntimeStatus | null>(runtime);
  const [liveCuda, setLiveCuda] = useState<CudaEnvironmentInfo | null>(cuda);
  const [probing, setProbing] = useState(false);

  const [customPath, setCustomPath] = useState(settings?.customLlamaServerPath ?? "");
  const [customQwen4Path, setCustomQwen4Path] = useState(settings?.customQwen4ServerPath ?? "");
  const [apiKey, setApiKey] = useState(settings?.apiKey ?? "");
  const [thinkingOutputMode, setThinkingOutputMode] = useState<ThinkingOutputMode>(
    settings?.thinkingOutputMode ?? "both"
  );
  const [compressionMode, setCompressionMode] = useState<ContextCompressionMode>(
    settings?.contextCompressionMode ?? "hybrid"
  );
  const [triggerPct, setTriggerPct] = useState<number>(settings?.contextTriggerPct ?? 85);
  const [targetPct, setTargetPct] = useState<number>(settings?.contextTargetPct ?? 65);
  const [preserveRecentMessages, setPreserveRecentMessages] = useState<number>(
    settings?.contextPreserveRecentMessages ?? 8
  );
  const [newDir, setNewDir] = useState("");
  const [newNgramDir, setNewNgramDir] = useState("");
  const [saving, setSaving] = useState(false);
  const [installing, setInstalling] = useState(false);
  const [feedback, setFeedback] = useState<string | null>(null);
  const hydratedSettingsKey = useRef<string | null>(null);

  useEffect(() => {
    setLiveCuda(cuda);
  }, [cuda]);

  useEffect(() => {
    setLiveRuntime(runtime);
  }, [runtime]);

  useEffect(() => {
    if (!settings) return;
    const key = JSON.stringify({
      customLlamaServerPath: settings.customLlamaServerPath ?? "",
      customQwen4ServerPath: settings.customQwen4ServerPath ?? "",
      apiKey: settings.apiKey ?? "",
      thinkingOutputMode: settings.thinkingOutputMode ?? "both",
      contextCompressionMode: settings.contextCompressionMode ?? "hybrid",
      contextTriggerPct: settings.contextTriggerPct ?? 85,
      contextTargetPct: settings.contextTargetPct ?? 65,
      contextPreserveRecentMessages: settings.contextPreserveRecentMessages ?? 8,
    });
    if (hydratedSettingsKey.current === key) return;
    hydratedSettingsKey.current = key;
    setCustomPath(settings.customLlamaServerPath ?? "");
    setCustomQwen4Path(settings.customQwen4ServerPath ?? "");
    setApiKey(settings.apiKey ?? "");
    setThinkingOutputMode(settings.thinkingOutputMode ?? "both");
    setCompressionMode(settings.contextCompressionMode ?? "hybrid");
    setTriggerPct(settings.contextTriggerPct ?? 85);
    setTargetPct(settings.contextTargetPct ?? 65);
    setPreserveRecentMessages(settings.contextPreserveRecentMessages ?? 8);
  }, [settings]);

  const probeCuda = async () => {
    setProbing(true);
    try {
      const res = await api.getCudaRuntime();
      setLiveCuda(res.cuda);
      setLiveRuntime(res.runtime);
    } finally {
      setProbing(false);
    }
  };

  useEffect(() => {
    void probeCuda();
  }, []);

  const runtimeDownloads = Object.values(downloads).filter((d) => d.kind === "runtime");
  const runtimeDl =
    runtimeDownloads.find((d) =>
      d.status === "downloading" || d.status === "extracting" || d.status === "verifying"
    ) ?? runtimeDownloads[runtimeDownloads.length - 1];
  const runtimeIsCurrent = Boolean(liveRuntime?.binaryFound) && liveRuntime?.updateAvailable === false;
  const runtimeInProgress =
    runtimeDl?.status === "downloading" ||
    runtimeDl?.status === "extracting" ||
    runtimeDl?.status === "verifying";
  const runtimeBusy = installing || runtimeInProgress;

  useEffect(() => {
    if (!runtimeDl) return;
    if (
      runtimeDl.status === "downloading" ||
      runtimeDl.status === "extracting" ||
      runtimeDl.status === "verifying" ||
      runtimeDl.status === "completed" ||
      runtimeDl.status === "error" ||
      runtimeDl.status === "cancelled"
    ) {
      setInstalling(false);
    }
  }, [runtimeDl?.id, runtimeDl?.status]);

  const handleInstallRuntime = async () => {
    setFeedback(null);
    setInstalling(true);
    try {
      await api.installRuntime();
    } catch (err) {
      setInstalling(false);
      setFeedback((err as Error).message);
    }
  };

  const handleSaveSettings = async (patch: Partial<AppSettings>) => {
    setSaving(true);
    setFeedback(null);
    try {
      await api.updateSettings(patch);
      await onRefreshAll();
      await probeCuda();
      setFeedback("Settings saved.");
    } catch (err) {
      setFeedback((err as Error).message);
    } finally {
      setSaving(false);
    }
  };

  const addModelDir = async () => {
    const dir = newDir.trim();
    if (!dir || !settings) return;
    setNewDir("");
    await handleSaveSettings({ modelDirs: [...new Set([...settings.modelDirs, dir])] });
  };

  const removeModelDir = async (dir: string) => {
    if (!settings) return;
    await handleSaveSettings({
      modelDirs: settings.modelDirs.filter((d) => d !== dir),
    });
  };

  const addNgramDir = async () => {
    const dir = newNgramDir.trim();
    if (!dir || !settings) return;
    setNewNgramDir("");
    await handleSaveSettings({ ngramDirs: [...new Set([...(settings.ngramDirs ?? []), dir])] });
  };

  const removeNgramDir = async (dir: string) => {
    if (!settings) return;
    await handleSaveSettings({
      ngramDirs: (settings.ngramDirs ?? []).filter((d) => d !== dir),
    });
  };

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-lg font-semibold text-white">Runtime, CUDA 13 & Gateway Settings</h1>
          <p className="text-xs text-slate-400">
            Verify CUDA 13 readiness, llama.cpp and the Qwen4 engine binaries, and OpenAI API settings
          </p>
        </div>
        <button
          type="button"
          disabled={probing}
          onClick={probeCuda}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-200 hover:border-slate-600 disabled:opacity-50"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${probing ? "animate-spin" : ""}`} />
          Re-probe CUDA 13
        </button>
      </div>

      {/* CUDA 13 Hardware Checklist */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-800/80 bg-[#0e131d] p-4 space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="flex items-center gap-2 text-sm font-semibold text-white">
              <Cpu className="h-4 w-4 text-pink-400" />
              CUDA 13 Hardware Environment
            </h2>
            <span
              className={`rounded-full px-2.5 py-0.5 text-xs font-semibold ${
                liveCuda?.cuda13Ready
                  ? "bg-emerald-500/15 text-emerald-300 ring-1 ring-emerald-500/30"
                  : "bg-amber-500/15 text-amber-300 ring-1 ring-amber-500/30"
              }`}
            >
              {liveCuda?.cuda13Ready ? "CUDA 13 Ready" : "Needs Check"}
            </span>
          </div>

          <div className="space-y-2 text-xs">
            <div className="flex justify-between">
              <span className="text-slate-400">Driver / CUDA UMD Version</span>
              <span className="font-mono text-slate-100">
                {liveCuda?.driverVersion ?? "—"} / CUDA {liveCuda?.driverCudaVersion ?? "—"}
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-400">NVCC Compiler</span>
              <span className="font-mono text-slate-100">
                {liveCuda?.nvccAvailable ? `v${liveCuda.nvccVersion}` : "Not on PATH"}
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-400">CUDA 13 Toolkit Paths</span>
              <span className="max-w-[260px] truncate font-mono text-slate-300">
                {liveCuda?.toolkitPaths.length ? liveCuda.toolkitPaths.join(", ") : "None"}
              </span>
            </div>
          </div>

          {liveCuda?.gpus.map((g) => (
            <div
              key={g.index}
              className="rounded-lg border border-slate-800 bg-[#080a0f] p-3 text-xs"
            >
              <div className="flex items-center justify-between font-semibold text-slate-100">
                <span>
                  GPU {g.index}: {g.name}
                </span>
                <span className="font-mono text-pink-400">
                  {g.architecture} ({g.computeCapability})
                </span>
              </div>
              <div className="mt-1 flex justify-between font-mono text-[11px] text-slate-400">
                <span>
                  VRAM: {(g.memoryTotalMiB / 1024).toFixed(2)} GB total ·{" "}
                  {(g.memoryFreeMiB / 1024).toFixed(2)} GB free
                </span>
                <span>{g.powerLimitW ? `${g.powerLimitW} W Cap` : ""}</span>
              </div>
            </div>
          ))}

          <div className="space-y-1 border-t border-slate-800/80 pt-2 text-[11px]">
            {liveCuda?.diagnostics.map((d, i) => (
              <div key={i} className="flex items-start gap-1.5 text-slate-300">
                <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-emerald-400" />
                <span>{d}</span>
              </div>
            ))}
          </div>
        </div>

        {/* llama-server CUDA 13 Runtime Manager */}
        <div className="rounded-xl border border-slate-800/80 bg-[#0e131d] p-4 space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-white">llama.cpp CUDA 13 Backend</h2>
            <span
              className={`rounded-full px-2.5 py-0.5 text-xs font-semibold ${
                liveRuntime?.binaryFound
                  ? "bg-emerald-500/15 text-emerald-300"
                  : "bg-amber-500/15 text-amber-300"
              }`}
            >
              {liveRuntime?.binaryFound ? `Found (${liveRuntime.binarySource})` : "Not Installed"}
            </span>
          </div>

          <div className="space-y-2 text-xs">
            <div className="flex justify-between gap-2">
              <span className="text-slate-400">Active Binary</span>
              <span className="max-w-xs truncate font-mono text-slate-200">
                {liveRuntime?.binaryPath ?? "None"}
              </span>
            </div>
            <div className="flex justify-between gap-2">
              <span className="text-slate-400">Build Version</span>
              <span className="max-w-xs truncate font-mono text-slate-300">
                {liveRuntime?.versionString ?? "—"}
              </span>
            </div>
            <div className="flex justify-between gap-2">
              <span className="text-slate-400">CUDA 13 Runtime Libs</span>
              <span
                className={
                  liveRuntime?.cudaRuntimePresent ? "text-emerald-400" : "text-amber-400"
                }
              >
                {liveRuntime?.cudaRuntimePresent ? "Detected (CUDA 13)" : "Missing / System PATH"}
              </span>
            </div>
            {liveRuntime?.cudaDevicesDetected.length ? (
              <div className="rounded-lg border border-slate-800 bg-[#080a0f] p-2 font-mono text-[11px] text-cyan-300">
                {liveRuntime.cudaDevicesDetected.map((d, i) => (
                  <div key={i}>{d}</div>
                ))}
              </div>
            ) : null}
          </div>

          {/* Installer */}
          <div className="rounded-lg border border-slate-800 bg-[#080a0f] p-3 text-xs">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <div className="font-medium text-slate-100">
                  Official ggml-org/llama.cpp CUDA 13 Release
                </div>
                <div className="text-[11px] text-slate-400">
                  {runtimeIsCurrent
                    ? `${liveRuntime?.availableRelease?.tagName ?? liveRuntime?.versionString} is already installed`
                    : liveRuntime?.availableRelease
                      ? `${liveRuntime.availableRelease.tagName} · CUDA ${liveRuntime.availableRelease.cudaVersion} (${formatBytes(
                          liveRuntime.availableRelease.llamaSizeBytes +
                            (liveRuntime.availableRelease.cudartSizeBytes ?? 0)
                        )})`
                      : "Downloads llama-server + matching cudart CUDA 13 runtime into ./runtime/llama-cpp"}
                </div>
              </div>

              {runtimeIsCurrent && !runtimeBusy ? (
                <span className="rounded-full bg-emerald-500/15 px-3 py-1.5 text-xs font-semibold text-emerald-300">
                  Up to date
                </span>
              ) : runtimeBusy ? (
                <button
                  type="button"
                  onClick={() => {
                    if (!runtimeInProgress) return;
                    void api.cancelRuntimeInstall();
                  }}
                  disabled={!runtimeInProgress}
                  className="rounded-lg bg-rose-600 px-3 py-1.5 text-xs font-semibold text-white disabled:opacity-60"
                >
                  {runtimeInProgress ? "Cancel" : "Starting..."}
                </button>
              ) : (
                <button
                  type="button"
                  onClick={handleInstallRuntime}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-pink-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-pink-500"
                >
                  <Download className="h-3.5 w-3.5" />
                  {liveRuntime?.binaryFound ? "Update CUDA 13 Binary" : "Install CUDA 13 Runtime"}
                </button>
              )}
            </div>

            {installing && !runtimeInProgress && (
              <p className="mt-3 text-[11px] text-slate-300">Starting update...</p>
            )}
            {runtimeDl && (!installing || runtimeInProgress) && (
              <div className="mt-3 space-y-1">
                <div className="flex justify-between text-[11px] text-slate-300">
                  <span>{runtimeDl.message}</span>
                  <span className="font-mono">
                    {runtimeDl.percent !== null ? `${runtimeDl.percent}%` : ""}
                  </span>
                </div>
                <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                  <div
                    className={`h-full rounded-full transition-all ${
                      runtimeDl.status === "error" ? "bg-rose-500" : "bg-pink-500"
                    }`}
                    style={{ width: `${runtimeDl.percent ?? 20}%` }}
                  />
                </div>
                {runtimeDl.error && (
                  <p className="flex items-center gap-1 text-[11px] text-rose-400">
                    <AlertTriangle className="h-3 w-3" />
                    {runtimeDl.error}
                  </p>
                )}
              </div>
            )}
          </div>
        </div>
      </div>

      <div className="rounded-xl border border-slate-800/80 bg-[#0e131d] p-4 space-y-3">
        <div className="flex items-center justify-between">
          <div>
            <h2 className="text-sm font-semibold text-white">Qwen4 Engine</h2>
            <p className="mt-0.5 text-[11px] text-slate-400">
              Per-model switch on single-file Qwen4 GGUFs. Built binary is used when no override is set.
            </p>
          </div>
          <span
            className={`rounded-full px-2.5 py-0.5 text-xs font-semibold ${
              liveRuntime?.qwen4EngineFound
                ? "bg-cyan-500/15 text-cyan-200"
                : "bg-amber-500/15 text-amber-300"
            }`}
          >
            {liveRuntime?.qwen4EngineFound
              ? `Found (${liveRuntime.qwen4BinarySource ?? "bundled"})`
              : "Not Built"}
          </span>
        </div>
        <div className="flex justify-between gap-2 text-xs">
          <span className="text-slate-400">qwen4-server</span>
          <span className="max-w-xl truncate font-mono text-slate-200">
            {liveRuntime?.qwen4BinaryPath ?? "None — run qwen4-engine\\build.bat"}
          </span>
        </div>
      </div>

      {/* Model Directories & Gateway Settings */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-800/80 bg-[#0e131d] p-4 space-y-3">
          <h3 className="flex items-center gap-2 text-sm font-semibold text-white">
            <FolderOpen className="h-4 w-4 text-cyan-400" />
            Model Scan Directories
          </h3>
          <div className="space-y-1.5">
            {settings?.modelDirs.map((dir) => (
              <div
                key={dir}
                className="flex items-center justify-between rounded-lg border border-slate-800 bg-[#080a0f] px-3 py-2 text-xs"
              >
                <span className="truncate font-mono text-slate-200">{dir}</span>
                {settings.modelDirs.length > 1 && (
                  <button
                    type="button"
                    onClick={() => removeModelDir(dir)}
                    className="ml-2 text-slate-500 hover:text-rose-400"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                )}
              </div>
            ))}
          </div>
          <div className="flex gap-2">
            <input
              type="text"
              value={newDir}
              onChange={(e) => setNewDir(e.target.value)}
              placeholder="Add folder containing .gguf files..."
              className="flex-1 rounded-lg border border-slate-700 bg-[#080a0f] px-3 py-1.5 font-mono text-xs text-slate-100"
            />
            <button
              type="button"
              onClick={addModelDir}
              className="rounded-lg bg-slate-800 px-3 py-1.5 text-xs font-semibold text-white hover:bg-slate-700"
            >
              Add
            </button>
          </div>

          <div className="border-t border-slate-800/80 pt-3">
            <h4 className="mb-2 flex items-center gap-2 text-xs font-semibold text-slate-200">
              <FolderOpen className="h-3.5 w-3.5 text-emerald-400" />
              N-gram / PLE Folders (--ple)
            </h4>
            <div className="space-y-1.5">
              {(settings?.ngramDirs ?? []).map((dir) => (
                <div
                  key={dir}
                  className="flex items-center justify-between rounded-lg border border-slate-800 bg-[#080a0f] px-3 py-2 text-xs"
                >
                  <span className="truncate font-mono text-slate-200">{dir}</span>
                  <button
                    type="button"
                    onClick={() => removeNgramDir(dir)}
                    className="ml-2 text-slate-500 hover:text-rose-400"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              ))}
            </div>
            <div className="mt-2 flex gap-2">
              <input
                type="text"
                value={newNgramDir}
                onChange={(e) => setNewNgramDir(e.target.value)}
                placeholder="Add folder containing PLE / n-gram GGUFs..."
                className="flex-1 rounded-lg border border-slate-700 bg-[#080a0f] px-3 py-1.5 font-mono text-xs text-slate-100"
              />
              <button
                type="button"
                onClick={addNgramDir}
                className="rounded-lg bg-slate-800 px-3 py-1.5 text-xs font-semibold text-white hover:bg-slate-700"
              >
                Add
              </button>
            </div>
          </div>
        </div>

        <div className="rounded-xl border border-slate-800/80 bg-[#0e131d] p-4 space-y-3">
          <h3 className="flex items-center gap-2 text-sm font-semibold text-white">
            <KeyRound className="h-4 w-4 text-amber-400" />
            OpenAI API & Binary Overrides
          </h3>
          <div className="space-y-3 text-xs">
            <div>
              <label className="mb-1 block text-slate-400">
                Optional OpenAI Bearer API Key (leave empty for local unauthenticated access)
              </label>
              <input
                type="password"
                value={apiKey}
                onChange={(e) => setApiKey(e.target.value)}
                placeholder="sk-local-..."
                className="w-full rounded-lg border border-slate-700 bg-[#080a0f] px-3 py-2 font-mono text-slate-100"
              />
            </div>

            <div>
              <label className="mb-1 block text-slate-400">
                Custom llama-server Executable Path (optional override)
              </label>
              <input
                type="text"
                value={customPath}
                onChange={(e) => setCustomPath(e.target.value)}
                placeholder="Leave blank to use managed CUDA 13 runtime"
                className="w-full rounded-lg border border-slate-700 bg-[#080a0f] px-3 py-2 font-mono text-slate-100"
              />
            </div>

            <div>
              <label className="mb-1 block text-slate-400">
                Custom qwen4-server Executable Path (optional override)
              </label>
              <input
                type="text"
                value={customQwen4Path}
                onChange={(e) => setCustomQwen4Path(e.target.value)}
                placeholder="Leave blank to use qwen4-engine\build\qwen4-server"
                className="w-full rounded-lg border border-slate-700 bg-[#080a0f] px-3 py-2 font-mono text-slate-100"
              />
            </div>

            <div>
              <label className="mb-1 block text-slate-400">
                Thinking Token Output Format (/v1/chat/completions)
              </label>
              <select
                value={thinkingOutputMode}
                onChange={(e) => setThinkingOutputMode(e.target.value as ThinkingOutputMode)}
                className="w-full rounded-lg border border-slate-700 bg-[#080a0f] px-3 py-2 font-mono text-slate-100"
              >
                <option value="both">
                  both — Emit both delta.reasoning_content &amp; delta.reasoning (Recommended)
                </option>
                <option value="reasoning_content">
                  reasoning_content — Standard DeepSeek / llama.cpp field only
                </option>
                <option value="reasoning">
                  reasoning — OpenRouter / AI SDK delta.reasoning field only
                </option>
                <option value="inline_tags">
                  inline_tags — Embed &lt;think&gt;...&lt;/think&gt; directly inside content
                </option>
              </select>
              <p className="mt-1 text-[11px] text-slate-500">
                Takes effect immediately on the OpenAI gateway for harnesses like OpenCode, Cline, Roo Code, and Vercel AI SDK.
              </p>
            </div>

            <div className="rounded-lg border border-slate-800 bg-[#080a0f] p-3 space-y-2.5">
              <div className="flex items-center justify-between">
                <span className="font-medium text-slate-200">
                  Automatic Loss-Minimal Context Compression
                </span>
                <span className="text-[11px] text-slate-500">Prefix-cached compaction</span>
              </div>
              <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
                <div>
                  <label className="mb-1 block text-slate-400">Compression Mode</label>
                  <select
                    value={compressionMode}
                    onChange={(e) => setCompressionMode(e.target.value as ContextCompressionMode)}
                    className="w-full rounded-lg border border-slate-700 bg-[#0e131d] px-2.5 py-1.5 font-mono text-slate-100"
                  >
                    <option value="hybrid">hybrid (LLM summary + extractive)</option>
                    <option value="extractive">extractive (zero LLM latency)</option>
                    <option value="off">off</option>
                  </select>
                </div>
                <div>
                  <label className="mb-1 block text-slate-400">
                    Preserve Recent Messages (2–30)
                  </label>
                  <input
                    type="number"
                    min={2}
                    max={30}
                    value={preserveRecentMessages}
                    onChange={(e) =>
                      setPreserveRecentMessages(Math.max(2, Math.min(30, Number(e.target.value) || 8)))
                    }
                    className="w-full rounded-lg border border-slate-700 bg-[#0e131d] px-2.5 py-1.5 font-mono text-slate-100"
                  />
                </div>
                <div>
                  <label className="mb-1 block text-slate-400">
                    Trigger Threshold ({triggerPct}% of n_ctx)
                  </label>
                  <input
                    type="range"
                    min={50}
                    max={95}
                    value={triggerPct}
                    onChange={(e) => {
                      const next = Number(e.target.value);
                      setTriggerPct(next);
                      if (targetPct >= next - 5) {
                        setTargetPct(Math.max(35, next - 10));
                      }
                    }}
                    className="w-full accent-emerald-400"
                  />
                </div>
                <div>
                  <label className="mb-1 block text-slate-400">
                    Target After Compression ({targetPct}% of n_ctx)
                  </label>
                  <input
                    type="range"
                    min={35}
                    max={Math.min(85, triggerPct - 5)}
                    value={targetPct}
                    onChange={(e) => setTargetPct(Number(e.target.value))}
                    className="w-full accent-emerald-400"
                  />
                </div>
              </div>
            </div>

            <div className="flex items-center justify-between pt-1">
              <span className="text-emerald-400">{feedback ?? ""}</span>
              <button
                type="button"
                disabled={saving}
                onClick={() =>
                  handleSaveSettings({
                    apiKey,
                    customLlamaServerPath: customPath.trim() || null,
                    customQwen4ServerPath: customQwen4Path.trim() || null,
                    thinkingOutputMode,
                    contextCompressionMode: compressionMode,
                    contextTriggerPct: triggerPct,
                    contextTargetPct: targetPct,
                    contextPreserveRecentMessages: preserveRecentMessages,
                  })
                }
                className="inline-flex items-center gap-1.5 rounded-lg bg-pink-600 px-4 py-2 text-xs font-semibold text-white hover:bg-pink-500 disabled:opacity-50"
              >
                <Save className="h-3.5 w-3.5" />
                Save Overrides
              </button>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
