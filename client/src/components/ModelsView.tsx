import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  Copy,
  Cpu,
  Download,
  FolderPlus,
  Play,
  RefreshCw,
  RotateCcw,
  Save,
  Search,
  Sparkles,
  Square,
  Terminal,
  Trophy,
  Wand2,
  X,
  Zap,
} from "lucide-react";
import type {
  AppSettings,
  BenchmarkStatus,
  ContextCompressionMode,
  DownloadProgress,
  GgufModelInfo,
  HostLaunchConfig,
  HostProcessState,
  InferenceEngine,
  HuggingFaceFileItem,
  LazyMode,
  OptimizationGoal,
  OptimizationResult,
  PleNgramFileInfo,
  RuntimeStatus,
  ReasoningEffortLevel,
  ReasoningMode,
  ServerLogEntry,
  ThinkingOutputMode,
  VramBudgetMode,
} from "@shared/types.ts";
import { api, formatBytes } from "../lib/api.ts";
import { StackedVramBar } from "./Charts.tsx";

const HF_PRESETS = [
  { label: "Qwen3.5 / Qwen4 (Search Unsloth)", repo: "unsloth/Qwen3.5-27B-GGUF" },
  { label: "Qwen2.5-0.5B-Instruct (Fast Smoke Test)", repo: "Qwen/Qwen2.5-0.5B-Instruct-GGUF" },
  { label: "Bartowski GGUF Releases", repo: "bartowski" },
];

function withEngine(cfg: HostLaunchConfig): HostLaunchConfig {
  return {
    ...cfg,
    engine: cfg.engine === "qwen4-engine" ? "qwen4-engine" : "llama.cpp",
  };
}

function previewCommand(
  cfg: HostLaunchConfig | null,
  model?: GgufModelInfo | null
): string {
  if (!cfg) return "";
  if (cfg.engine === "qwen4-engine") {
    const parts = [
      "qwen4-server",
      "-m",
      `"${cfg.modelPath}"`,
      "--host 127.0.0.1",
      `--port ${cfg.port}`,
      `-c ${Math.max(512, Math.round(cfg.ctxSize))}`,
    ];
    if (cfg.modelAlias?.trim()) parts.push(`--alias "${cfg.modelAlias.trim()}"`);
    const pleTarget = cfg.pleNgramPath?.trim() || "";
    if (pleTarget) parts.push(`--ple "${pleTarget}"`);
    else parts.push("--no-ple");
    if (cfg.mtpEnabled) {
      const k = Math.max(1, Math.min(3, Math.round(cfg.mtpDraftNMax || 2)));
      parts.push(`--mtp ${k}`);
    } else {
      parts.push("--no-mtp");
    }
    parts.push(`--reasoning ${cfg.reasoningMode ?? "auto"}`);
    for (const extra of cfg.extraArgs ?? []) {
      if (extra.trim()) parts.push(extra.trim());
    }
    return parts.join(" ");
  }
  const parts = [
    "llama-server",
    "-m",
    `"${cfg.modelPath}"`,
    "--host 127.0.0.1",
    `--port ${cfg.port}`,
    `--alias "${cfg.modelAlias}"`,
    ...(cfg.mmprojPath ? [`--mmproj "${cfg.mmprojPath}"`] : []),
    "--metrics --slots",
    `-ngl ${cfg.gpuLayers}`,
    `-c ${cfg.ctxSize}`,
    `-b ${cfg.batchSize}`,
    `-ub ${cfg.ubatchSize}`,
    `-fa ${cfg.flashAttn}`,
    `-ctk ${cfg.cacheTypeK}`,
    `-ctv ${cfg.cacheTypeV}`,
    `-t ${cfg.threads}`,
    `-tb ${cfg.threadsBatch}`,
    `-np ${cfg.parallel}`,
    `--fit ${cfg.fitMode}`,
  ];
  if (cfg.fitMode === "on" && cfg.fitTargetMiB > 0) parts.push(`--fit-target ${cfg.fitTargetMiB}`);
  if (cfg.moeOffloadMode === "all") parts.push("--cpu-moe");
  if (cfg.moeOffloadMode === "partial" && cfg.nCpuMoe > 0) parts.push(`--n-cpu-moe ${cfg.nCpuMoe}`);

  const pleTarget = cfg.pleNgramPath?.trim() || "";
  const diskStreamPle = Boolean(pleTarget || cfg.pleOffloadToCpu) && cfg.lazyMode === "on";
  if (cfg.mlock && !diskStreamPle) parts.push("--mlock");
  if (cfg.noMmap && !diskStreamPle) parts.push("--no-mmap");
  if (pleTarget) parts.push(`--ple "${pleTarget}"`);
  if (cfg.pleOffloadToCpu || (pleTarget && cfg.pleOffloadToCpu !== false)) {
    parts.push("-ot per_layer_token_embd=CPU");
  }
  if (pleTarget || cfg.pleOffloadToCpu || cfg.lazyMode !== "auto") {
    parts.push(`--lazy-mode ${cfg.lazyMode}`);
  }

  if (cfg.jinja) parts.push("--jinja");
  parts.push(`--reasoning ${cfg.reasoningMode ?? "auto"}`);
  parts.push(`--reasoning-format ${cfg.reasoningFormat ?? "auto"}`);
  if (cfg.reasoningEffort && cfg.reasoningEffort !== "default") {
    parts.push(`--reasoning-effort ${cfg.reasoningEffort}`);
  }
  if (
    typeof cfg.reasoningBudget === "number" &&
    Number.isFinite(cfg.reasoningBudget) &&
    cfg.reasoningBudget >= 0
  ) {
    parts.push(`--reasoning-budget ${Math.round(cfg.reasoningBudget)}`);
  }
  if (cfg.reasoningPreserve === false) {
    parts.push("--no-reasoning-preserve");
  }
  parts.push(cfg.cachePrompt === false ? "--no-cache-prompt" : "--cache-prompt");
  if (typeof cfg.cacheRamMiB === "number" && Number.isFinite(cfg.cacheRamMiB)) {
    parts.push(`--cache-ram ${Math.round(cfg.cacheRamMiB)}`);
  }
  if (
    typeof cfg.ctxCheckpoints === "number" &&
    Number.isFinite(cfg.ctxCheckpoints) &&
    cfg.ctxCheckpoints >= 0
  ) {
    parts.push(`--ctx-checkpoints ${Math.round(cfg.ctxCheckpoints)}`);
  }
  if (
    typeof cfg.checkpointMinStep === "number" &&
    Number.isFinite(cfg.checkpointMinStep) &&
    cfg.checkpointMinStep >= 0
  ) {
    parts.push(`--checkpoint-min-step ${Math.round(cfg.checkpointMinStep)}`);
  }
  if (
    cfg.cachePrompt !== false &&
    typeof cfg.cacheReuse === "number" &&
    cfg.cacheReuse > 0 &&
    !(model && model.recurrentLayerCount > 0)
  ) {
    parts.push(`--cache-reuse ${Math.round(cfg.cacheReuse)}`);
  }
  if (cfg.mtpEnabled) {
    parts.push("--spec-type draft-mtp");
    parts.push(`--spec-draft-n-max ${cfg.mtpDraftNMax}`);
    if (cfg.mtpDraftNMin > 0) parts.push(`--spec-draft-n-min ${cfg.mtpDraftNMin}`);
    if (cfg.mtpDraftPMin !== null) parts.push(`--spec-draft-p-min ${cfg.mtpDraftPMin}`);
    parts.push(`--spec-draft-sampling ${cfg.mtpSampling}`);
    parts.push(
      cfg.mtpBackendSampling ? "--spec-draft-backend-sampling" : "--no-spec-draft-backend-sampling"
    );
    if (cfg.mtpSidecarPath) {
      parts.push(`--spec-draft-model "${cfg.mtpSidecarPath}"`);
      parts.push(`--spec-draft-ngl ${cfg.mtpDraftGpuLayers}`);
    }
  }
  for (const extra of cfg.extraArgs ?? []) {
    if (extra.trim()) parts.push(extra.trim());
  }
  return parts.join(" ");
}

function configsEqual(a: HostLaunchConfig | null, b: HostLaunchConfig | null | undefined): boolean {
  if (!a || !b) return false;
  return JSON.stringify({ ...a, port: 0 }) === JSON.stringify({ ...b, port: 0 });
}

function isPathInsideModelNgram(modelDir: string, filePath: string | null | undefined): boolean {
  if (!filePath || !modelDir) return false;
  const normModel = modelDir.replace(/\\/g, "/").toLowerCase().replace(/\/+$/, "");
  const normFile = filePath.replace(/\\/g, "/").toLowerCase();
  if (normFile !== normModel && !normFile.startsWith(`${normModel}/`)) return false;
  return /^\/(ngrams?|engrams?|ple)\//i.test(normFile.slice(normModel.length));
}

function splitExtraArgs(input: string): string[] {
  const out: string[] = [];
  const re = /"([^"]*)"|'([^']*)'|(\S+)/g;
  for (const match of input.matchAll(re)) {
    const token = match[1] ?? match[2] ?? match[3] ?? "";
    if (token) out.push(token);
  }
  return out;
}

function formatExtraArgs(args: string[]): string {
  return args
    .map((arg) => (/\s/.test(arg) ? `"${arg.replace(/"/g, '\\"')}"` : arg))
    .join(" ");
}

export function ModelsView({
  models,
  ngramFiles,
  host,
  settings,
  runtime,
  benchmark,
  downloads,
  logs,
  onRefreshModels,
  onRefreshAll,
}: {
  models: GgufModelInfo[];
  ngramFiles: PleNgramFileInfo[];
  host: HostProcessState | null;
  settings: AppSettings | null;
  runtime: RuntimeStatus | null;
  benchmark: BenchmarkStatus | null;
  downloads: Record<string, DownloadProgress>;
  logs: ServerLogEntry[];
  onRefreshModels: () => Promise<void>;
  onRefreshAll: () => Promise<void>;
}) {
  const [search, setSearch] = useState("");
  const [selectedPath, setSelectedPath] = useState<string | null>(
    host?.activeModel?.path ?? settings?.lastModelPath ?? models[0]?.path ?? null
  );
  const [goal, setGoal] = useState<OptimizationGoal>("balanced");
  const [vramMode, setVramMode] = useState<VramBudgetMode>(
    settings?.autoOptimizeVramMode ?? "free"
  );
  const [headroomMiB, setHeadroomMiB] = useState<number>(
    settings?.autoOptimizeHeadroomMiB ?? 1024
  );

  const [optResult, setOptResult] = useState<OptimizationResult | null>(null);
  const [config, setConfig] = useState<HostLaunchConfig | null>(null);
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [saveNotice, setSaveNotice] = useState<string | null>(null);
  const [copiedKey, setCopiedKey] = useState<string | null>(null);
  const [showLogs, setShowLogs] = useState(false);
  const pleRequestSeq = useRef(0);
  const [extraArgsDraft, setExtraArgsDraft] = useState<string | null>(null);

  const copyText = async (key: string, value: string) => {
    try {
      await navigator.clipboard.writeText(value);
      setCopiedKey(key);
      setTimeout(() => setCopiedKey((curr) => (curr === key ? null : curr)), 1600);
    } catch {
      // ignore clipboard blocked
    }
  };

  // Add directory modal
  const [addDirOpen, setAddDirOpen] = useState(false);
  const [newDirInput, setNewDirInput] = useState("");
  const [ngramDirOpen, setNgramDirOpen] = useState(false);
  const [newNgramDirInput, setNewNgramDirInput] = useState("");

  // HF download modal
  const [hfOpen, setHfOpen] = useState(false);
  const [hfRepo, setHfRepo] = useState("Qwen/Qwen2.5-0.5B-Instruct-GGUF");
  const [hfFiles, setHfFiles] = useState<HuggingFaceFileItem[]>([]);
  const [hfSelected, setHfSelected] = useState<Record<string, boolean>>({});
  const [hfLoading, setHfLoading] = useState(false);
  const [hfError, setHfError] = useState<string | null>(null);

  const filteredModels = useMemo(() => {
    const q = search.trim().toLowerCase();
    if (!q) return models;
    return models.filter(
      (m) =>
        m.name.toLowerCase().includes(q) ||
        m.architecture.toLowerCase().includes(q) ||
        m.quantType.toLowerCase().includes(q)
    );
  }, [models, search]);

  const selectedModel = useMemo(
    () => models.find((m) => m.path === selectedPath) ?? models[0] ?? null,
    [models, selectedPath]
  );

  const orderedNgramFiles = useMemo(() => {
    if (!selectedModel) return ngramFiles;
    return [...ngramFiles].sort((a, b) => {
      const aLocal = isPathInsideModelNgram(selectedModel.directory, a.path) ? 1 : 0;
      const bLocal = isPathInsideModelNgram(selectedModel.directory, b.path) ? 1 : 0;
      return bLocal - aLocal;
    });
  }, [ngramFiles, selectedModel?.directory]);

  useEffect(() => {
    if (!selectedModel) {
      setConfig(null);
      setOptResult(null);
      return;
    }
    const modelPath = selectedModel.path;
    if (selectedPath !== modelPath) {
      setSelectedPath(modelPath);
    }

    let cancelled = false;
    setExtraArgsDraft(null);
    // Populate with active config, saved profile, or run analytical optimizer automatically
    const initialCfg =
      host?.activeConfig && host.activeConfig.modelPath === modelPath
        ? host.activeConfig
        : selectedModel.savedConfig ?? null;
    if (initialCfg) {
      setConfig(withEngine(initialCfg));
    }

    void api
      .optimizeModel({
        modelPath,
        engine: initialCfg?.engine === "qwen4-engine" ? "qwen4-engine" : "llama.cpp",
        goal,
        vramBudgetMode: vramMode,
        headroomMiB,
        ...(initialCfg
          ? {
              pleNgramPath: initialCfg.pleNgramPath,
              pleOffloadToCpu: initialCfg.pleOffloadToCpu,
              lazyMode: initialCfg.lazyMode,
            }
          : {}),
      })
      .then((res) => {
        if (cancelled) return;
        setOptResult(res);
        if (!initialCfg) {
          setConfig(res.config);
        }
      })
      .catch(() => {
        // ignore
      });

    return () => {
      cancelled = true;
    };
  }, [selectedModel?.path]);

  const runOptimize = async (nextGoal = goal, nextVramMode = vramMode, nextHeadroom = headroomMiB) => {
    if (!selectedModel) return;
    setBusyAction("optimize");
    setErrorMsg(null);
    try {
      const res = await api.optimizeModel({
        modelPath: selectedModel.path,
        engine: config?.engine === "qwen4-engine" ? "qwen4-engine" : "llama.cpp",
        goal: nextGoal,
        vramBudgetMode: nextVramMode,
        headroomMiB: nextHeadroom,
        pleNgramPath: config?.pleNgramPath,
        pleOffloadToCpu: config?.pleOffloadToCpu,
        lazyMode: config?.lazyMode,
      });
      setOptResult(res);
      setConfig(withEngine(res.config));
    } catch (err) {
      setErrorMsg((err as Error).message);
    } finally {
      setBusyAction(null);
    }
  };

  const handleEngineChange = async (engine: InferenceEngine) => {
    if (!selectedModel || !config || (config.engine ?? "llama.cpp") === engine) return;
    if (engine === "qwen4-engine" && !(selectedModel.isQwen4 && selectedModel.shardCount <= 1)) {
      return;
    }
    setBusyAction("optimize");
    setErrorMsg(null);
    const previous = config;
    setConfig({ ...config, engine });
    try {
      const res = await api.optimizeModel({
        modelPath: selectedModel.path,
        engine,
        goal,
        vramBudgetMode: vramMode,
        headroomMiB,
        pleNgramPath: previous.pleNgramPath,
        pleOffloadToCpu: previous.pleOffloadToCpu,
        lazyMode: previous.lazyMode,
      });
      setOptResult(res);
      setConfig({
        ...withEngine(res.config),
        engine,
        modelAlias: previous.modelAlias?.trim() ? previous.modelAlias : res.config.modelAlias,
        extraArgs: previous.extraArgs,
      });
    } catch (err) {
      setConfig(previous);
      setErrorMsg((err as Error).message);
    } finally {
      setBusyAction(null);
    }
  };

  const handleLaunch = async () => {
    if (!config) return;
    setBusyAction("launch");
    setErrorMsg(null);
    setShowLogs(true);
    try {
      const started = await api.startHost(config);
      const active = started.state.activeConfig;
      if (active) {
        setConfig((current) =>
          current && current.modelPath === active.modelPath ? active : current
        );
      }
      await onRefreshAll();
    } catch (err) {
      setErrorMsg((err as Error).message);
    } finally {
      setBusyAction(null);
    }
  };

  const handleStop = async () => {
    setBusyAction("stop");
    try {
      await api.stopHost();
      await onRefreshAll();
    } finally {
      setBusyAction(null);
    }
  };

  const handleSaveProfile = async () => {
    if (!selectedModel || !config) return;
    setBusyAction("save");
    setErrorMsg(null);
    try {
      await api.saveModelProfile(selectedModel.path, config);
      if (
        settings &&
        (settings.autoOptimizeVramMode !== vramMode ||
          settings.autoOptimizeHeadroomMiB !== headroomMiB)
      ) {
        await api.updateSettings({
          autoOptimizeVramMode: vramMode,
          autoOptimizeHeadroomMiB: headroomMiB,
        });
      }
      await onRefreshModels();
      setSaveNotice("Settings saved");
      setTimeout(() => setSaveNotice(null), 2500);
    } catch (err) {
      setErrorMsg((err as Error).message);
    } finally {
      setBusyAction(null);
    }
  };

  const handleResetProfile = async () => {
    if (!selectedModel) return;
    setBusyAction("reset");
    setErrorMsg(null);
    try {
      await api.deleteModelProfile(selectedModel.path);
      await onRefreshModels();
      const res = await api.optimizeModel({
        modelPath: selectedModel.path,
        goal,
        vramBudgetMode: vramMode,
        headroomMiB,
      });
      setOptResult(res);
      setConfig(res.config);
      setSaveNotice("Saved settings cleared");
      setTimeout(() => setSaveNotice(null), 2500);
    } catch (err) {
      setErrorMsg((err as Error).message);
    } finally {
      setBusyAction(null);
    }
  };

  const handleStartBenchmark = async () => {
    if (!selectedModel) return;
    setErrorMsg(null);
    try {
      await api.startBenchmark({
        modelPath: selectedModel.path,
        engine: config?.engine === "qwen4-engine" ? "qwen4-engine" : "llama.cpp",
        goal,
        vramBudgetMode: vramMode,
        headroomMiB,
      });
    } catch (err) {
      setErrorMsg((err as Error).message);
    }
  };

  const handleRescan = async () => {
    setBusyAction("scan");
    try {
      await api.scanModels();
      await onRefreshModels();
    } finally {
      setBusyAction(null);
    }
  };

  const updatePleSettings = async (patch: {
    pleNgramPath?: string | null;
    pleOffloadToCpu?: boolean;
    lazyMode?: LazyMode;
  }) => {
    if (!config || !selectedModel) return;
    const nextLazy = patch.lazyMode ?? config.lazyMode;
    const nextCfg: HostLaunchConfig = {
      ...config,
      ...patch,
      mlock: nextLazy === "on" ? false : config.mlock,
      noMmap: nextLazy === "on" ? false : config.noMmap,
    };
    setConfig(nextCfg);
    const seq = ++pleRequestSeq.current;
    try {
      const res = await api.optimizeModel({
        modelPath: selectedModel.path,
        engine: nextCfg.engine === "qwen4-engine" ? "qwen4-engine" : "llama.cpp",
        goal,
        vramBudgetMode: vramMode,
        headroomMiB,
        pleNgramPath: nextCfg.pleNgramPath,
        pleOffloadToCpu: nextCfg.pleOffloadToCpu,
        lazyMode: nextCfg.lazyMode,
      });
      if (seq !== pleRequestSeq.current) return;
      setOptResult(res);
    } catch {
      // ignore preview error
    }
  };

  const handleAddDirectory = async (e: React.FormEvent) => {
    e.preventDefault();
    const dir = newDirInput.trim();
    if (!dir || !settings) return;
    const nextDirs = [...new Set([...settings.modelDirs, dir])];
    await api.updateSettings({ modelDirs: nextDirs });
    setNewDirInput("");
    setAddDirOpen(false);
    await onRefreshAll();
  };

  const handleAddNgramDirectory = async (e: React.FormEvent) => {
    e.preventDefault();
    const dir = newNgramDirInput.trim();
    if (!dir || !settings) return;
    const nextDirs = [...new Set([...(settings.ngramDirs ?? []), dir])];
    await api.updateSettings({ ngramDirs: nextDirs });
    setNewNgramDirInput("");
    await onRefreshAll();
  };

  const handleRemoveNgramDirectory = async (dir: string) => {
    if (!settings) return;
    await api.updateSettings({
      ngramDirs: (settings.ngramDirs ?? []).filter((d) => d !== dir),
    });
    await onRefreshAll();
  };

  const handleFetchHf = async () => {
    setHfLoading(true);
    setHfError(null);
    try {
      const res = await api.listHfFiles(hfRepo);
      setHfFiles(res.files);
      setHfSelected({});
    } catch (err) {
      setHfError((err as Error).message);
    } finally {
      setHfLoading(false);
    }
  };

  const handleDownloadHf = async () => {
    const chosen = Object.entries(hfSelected)
      .filter(([, checked]) => checked)
      .map(([p]) => p);
    if (chosen.length === 0) return;
    try {
      await api.downloadHfFiles({ repoId: hfRepo, filePaths: chosen });
      setHfOpen(false);
    } catch (err) {
      setHfError((err as Error).message);
    }
  };

  const activeDownloads = Object.values(downloads).filter(
    (d) => d.kind === "model" && (d.status === "downloading" || d.status === "extracting")
  );

  const isThisModelRunning =
    host?.state === "running" && host.activeModel?.path === selectedModel?.path;
  const isHostBusy = host?.state === "loading";
  const hasSavedProfile = Boolean(selectedModel?.savedConfig);
  const isDirty = Boolean(
    config && (!hasSavedProfile || !configsEqual(config, selectedModel?.savedConfig))
  );
  const effectiveModelId = config?.modelAlias?.trim() || selectedModel?.id || "";
  const baseUrl = `${window.location.origin}/v1`;
  const selectedEngine: InferenceEngine =
    config?.engine === "qwen4-engine" ? "qwen4-engine" : "llama.cpp";
  const qwen4Eligible = Boolean(selectedModel?.isQwen4 && selectedModel.shardCount <= 1);
  const qwen4BinaryMissing =
    selectedEngine === "qwen4-engine" && runtime !== null && runtime.qwen4EngineFound === false;

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-lg font-semibold text-white">Models, Auto-Optimizer & Qwen4 MTP</h1>
          <p className="text-xs text-slate-400">
            Inspect GGUF architectures, compute optimal VRAM/MTP configs, or run empirical benchmarks
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => setAddDirOpen(true)}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-200 hover:border-slate-600"
          >
            <FolderPlus className="h-3.5 w-3.5" />
            Add Folder
          </button>
          <button
            type="button"
            onClick={() => setNgramDirOpen(true)}
            className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-500/40 bg-emerald-500/10 px-3 py-1.5 text-xs font-medium text-emerald-300 hover:bg-emerald-500/20"
          >
            <FolderPlus className="h-3.5 w-3.5" />
            N-gram Folder ({settings?.ngramDirs?.length ?? 0})
          </button>
          <button
            type="button"
            onClick={() => setHfOpen(true)}
            className="inline-flex items-center gap-1.5 rounded-lg border border-pink-500/40 bg-pink-500/15 px-3 py-1.5 text-xs font-medium text-pink-300 hover:bg-pink-500/25"
          >
            <Download className="h-3.5 w-3.5" />
            Download GGUF
          </button>
          <button
            type="button"
            disabled={busyAction === "scan"}
            onClick={handleRescan}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-200 hover:border-slate-600 disabled:opacity-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${busyAction === "scan" ? "animate-spin" : ""}`} />
            Rescan
          </button>
        </div>
      </div>

      {/* Active model downloads */}
      {activeDownloads.map((dl) => (
        <div
          key={dl.id}
          className="flex items-center justify-between gap-4 rounded-xl border border-pink-500/30 bg-pink-500/10 p-3 text-xs"
        >
          <div className="min-w-0 flex-1">
            <div className="flex items-center justify-between">
              <span className="truncate font-medium text-pink-200">{dl.message}</span>
              <span className="font-mono text-pink-300">
                {dl.percent !== null ? `${dl.percent}%` : ""} ({formatBytes(dl.speedBytesPerSec)}/s)
              </span>
            </div>
            <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
              <div
                className="h-full rounded-full bg-pink-500 transition-all"
                style={{ width: `${dl.percent ?? 15}%` }}
              />
            </div>
          </div>
          <button
            type="button"
            onClick={() => api.cancelHfDownload(dl.id)}
            className="rounded border border-slate-700 px-2 py-1 text-slate-300 hover:bg-slate-800"
          >
            Cancel
          </button>
        </div>
      ))}

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        {/* Left: Model Inventory */}
        <div className="space-y-3 rounded-xl border border-slate-800/80 bg-[#0e131d] p-3.5 lg:col-span-4">
          <div className="relative">
            <Search className="pointer-events-none absolute top-2.5 left-3 h-3.5 w-3.5 text-slate-500" />
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Filter local GGUFs..."
              className="w-full rounded-lg border border-slate-800 bg-[#080a0f] py-2 pr-3 pl-8 text-xs text-slate-200 placeholder-slate-500 focus:border-pink-500/60 focus:outline-none"
            />
          </div>

          <div className="max-h-[580px] space-y-2 overflow-y-auto pr-1">
            {filteredModels.length === 0 ? (
              <div className="rounded-lg border border-dashed border-slate-800 p-6 text-center text-xs text-slate-400">
                <p>No GGUF files found in configured directories:</p>
                <p className="mt-1 font-mono text-[11px] text-slate-500">
                  {settings?.modelDirs.join(", ")}
                </p>
                <button
                  type="button"
                  onClick={() => setHfOpen(true)}
                  className="mt-3 inline-flex items-center gap-1.5 rounded-lg bg-pink-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-pink-500"
                >
                  <Download className="h-3.5 w-3.5" />
                  Download a GGUF Model
                </button>
              </div>
            ) : (
              filteredModels.map((m) => {
                const selected = selectedModel?.path === m.path;
                const running = host?.state === "running" && host.activeModel?.path === m.path;
                const hasMtp = m.mtpEmbedded || m.sidecarMtpPaths.length > 0;
                const cardModelId = m.savedConfig?.modelAlias?.trim() || m.id;
                const cardCopyKey = `card:${m.path}`;
                return (
                  <div
                    key={m.path}
                    role="button"
                    tabIndex={0}
                    onClick={() => setSelectedPath(m.path)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" || e.key === " ") {
                        e.preventDefault();
                        setSelectedPath(m.path);
                      }
                    }}
                    className={`w-full cursor-pointer rounded-lg border p-3 text-left transition ${
                      selected
                        ? "border-pink-500/60 bg-pink-500/10"
                        : "border-slate-800/80 bg-[#0a0f18] hover:border-slate-700"
                    }`}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <span className="truncate text-xs font-semibold text-slate-100" title={m.name}>
                        {m.name}
                      </span>
                      <div className="flex shrink-0 items-center gap-1">
                        {m.savedConfig?.engine === "qwen4-engine" && (
                          <span className="rounded bg-cyan-500/15 px-1.5 py-0.5 text-[10px] font-medium text-cyan-200 ring-1 ring-cyan-500/30">
                            Qwen4 Engine
                          </span>
                        )}
                        {m.savedConfig && (
                          <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 text-[10px] font-medium text-emerald-300 ring-1 ring-emerald-500/25">
                            Saved
                          </span>
                        )}
                        {running && (
                          <span className="rounded bg-emerald-500/20 px-1.5 py-0.5 text-[10px] font-semibold text-emerald-300">
                            LIVE
                          </span>
                        )}
                      </div>
                    </div>

                    <div className="mt-1 flex items-center justify-between gap-1.5">
                      <span
                        className="truncate font-mono text-[10px] text-slate-400"
                        title={`OpenAI Model ID: ${cardModelId}`}
                      >
                        id: {cardModelId}
                      </span>
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          void copyText(cardCopyKey, cardModelId);
                        }}
                        title={`Copy Model ID (${cardModelId})`}
                        className="inline-flex shrink-0 items-center gap-1 rounded border border-slate-700/80 bg-slate-900/90 px-1.5 py-0.5 font-mono text-[10px] text-slate-300 hover:border-pink-500/50 hover:text-white"
                      >
                        {copiedKey === cardCopyKey ? (
                          <Check className="h-2.5 w-2.5 text-emerald-400" />
                        ) : (
                          <Copy className="h-2.5 w-2.5" />
                        )}
                        <span>{copiedKey === cardCopyKey ? "Copied" : "ID"}</span>
                      </button>
                    </div>

                    <div className="mt-1.5 flex flex-wrap items-center gap-1.5 text-[10px]">
                      <span
                        className={`rounded px-1.5 py-0.5 font-mono font-semibold ${
                          m.isQwen4
                            ? "bg-pink-500/20 text-pink-300"
                            : "bg-slate-800 text-slate-300"
                        }`}
                      >
                        {m.architecture}
                      </span>
                      <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-cyan-300">
                        {m.quantType}
                      </span>
                      <span className="font-mono text-slate-400">
                        {formatBytes(m.fileSizeBytes)}
                      </span>
                      {hasMtp && (
                        <span className="inline-flex items-center gap-0.5 rounded bg-amber-500/15 px-1.5 py-0.5 font-semibold text-amber-300">
                          <Zap className="h-2.5 w-2.5" />
                          MTP
                        </span>
                      )}
                      {m.usesPleNgram && (
                        <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 font-semibold text-emerald-300">
                          PLE N-gram
                        </span>
                      )}
                      {m.isMoe && (
                        <span className="rounded bg-violet-500/15 px-1.5 py-0.5 text-violet-300">
                          MoE {m.expertUsedCount}/{m.expertCount}
                        </span>
                      )}
                    </div>
                  </div>
                );
              })
            )}
          </div>
        </div>

        {/* Right: Inspector + Auto-Optimizer + Config */}
        <div className="space-y-4 lg:col-span-8">
          {!selectedModel || !config ? (
            <div className="flex h-64 items-center justify-center rounded-xl border border-slate-800/80 bg-[#0e131d] text-sm text-slate-400">
              Select or download a GGUF model to inspect architecture & optimize launch settings.
            </div>
          ) : (
            <>
              {/* Model Architecture Summary */}
              <div className="rounded-xl border border-slate-800/80 bg-[#0e131d] p-4">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div>
                    <div className="flex flex-wrap items-center gap-2">
                      <h2 className="text-base font-semibold text-white">{selectedModel.name}</h2>
                      {selectedModel.isQwen4 && (
                        <span className="rounded-full bg-pink-500/20 px-2 py-0.5 text-[11px] font-semibold text-pink-300 ring-1 ring-pink-500/30">
                          Qwen4 Architecture
                        </span>
                      )}
                      {(selectedModel.mtpEmbedded || selectedModel.sidecarMtpPaths.length > 0) && (
                        <span className="inline-flex items-center gap-1 rounded-full bg-amber-500/15 px-2 py-0.5 text-[11px] font-semibold text-amber-300 ring-1 ring-amber-500/30">
                          <Zap className="h-3 w-3" />
                          {selectedModel.mtpEmbedded
                            ? `Embedded MTP (${selectedModel.nextnPredictLayers} NextN layer · ${formatBytes(
                                selectedModel.mtpSizeBytes
                              )})`
                            : `Sidecar MTP Available (${selectedModel.sidecarMtpPaths.length})`}
                        </span>
                      )}
                      {(selectedModel.usesPleNgram || config.pleNgramPath) && (
                        <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/15 px-2 py-0.5 text-[11px] font-semibold text-emerald-300 ring-1 ring-emerald-500/30">
                          PLE N-gram
                          {selectedModel.pleNgramSize > 0 ? ` (${selectedModel.pleNgramSize}-gram)` : ""}
                        </span>
                      )}
                    </div>
                    <p className="mt-1 truncate font-mono text-[11px] text-slate-500">
                      {selectedModel.path}
                    </p>
                    <div className="mt-1 flex flex-wrap items-center gap-2 text-[11px]">
                      {saveNotice ? (
                        <span className="font-medium text-emerald-400">{saveNotice}</span>
                      ) : isDirty ? (
                        <span className="text-amber-300">
                          {hasSavedProfile
                            ? "Unsaved changes (differs from saved profile)"
                            : "Not saved yet"}
                        </span>
                      ) : hasSavedProfile ? (
                        <span className="text-emerald-400">
                          Saved profile
                          {selectedModel.savedProfileUpdatedAt
                            ? ` · ${new Date(selectedModel.savedProfileUpdatedAt).toLocaleString()}`
                            : ""}
                        </span>
                      ) : null}
                    </div>
                  </div>

                  <div className="flex flex-wrap items-center gap-2">
                    {hasSavedProfile && (
                      <button
                        type="button"
                        disabled={busyAction !== null}
                        onClick={handleResetProfile}
                        title="Clear saved settings and restore analytical defaults"
                        className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs font-medium text-slate-300 hover:border-slate-600 hover:text-white disabled:opacity-50"
                      >
                        <RotateCcw className="h-3.5 w-3.5" />
                        Reset Saved
                      </button>
                    )}
                    <button
                      type="button"
                      disabled={busyAction !== null || (hasSavedProfile && !isDirty)}
                      onClick={handleSaveProfile}
                      className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-2 text-xs font-semibold transition disabled:opacity-50 ${
                        isDirty || !hasSavedProfile
                          ? "border border-emerald-500/50 bg-emerald-500/15 text-emerald-200 hover:bg-emerald-500/25"
                          : "border border-slate-700 bg-slate-900 text-slate-400"
                      }`}
                    >
                      <Save className="h-3.5 w-3.5" />
                      {busyAction === "save"
                        ? "Saving..."
                        : isDirty || !hasSavedProfile
                        ? "Save Settings"
                        : "Saved"}
                    </button>
                    {isThisModelRunning || isHostBusy ? (
                      <button
                        type="button"
                        disabled={busyAction === "stop"}
                        onClick={handleStop}
                        className="inline-flex items-center gap-1.5 rounded-lg bg-rose-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-rose-500 disabled:opacity-50"
                      >
                        <Square className="h-3.5 w-3.5" />
                        Stop
                      </button>
                    ) : null}
                    <button
                      type="button"
                      disabled={busyAction === "launch" || qwen4BinaryMissing}
                      title={
                        qwen4BinaryMissing
                          ? "qwen4-server was not found. Build qwen4-engine or set its path under Runtime."
                          : undefined
                      }
                      onClick={handleLaunch}
                      className="inline-flex items-center gap-1.5 rounded-lg bg-pink-600 px-4 py-2 text-xs font-semibold text-white shadow-sm hover:bg-pink-500 disabled:opacity-50"
                    >
                      <Play className="h-3.5 w-3.5" />
                      {isThisModelRunning ? "Apply & Restart" : "Launch Model"}
                    </button>
                  </div>
                </div>

                {/* Harness Setup Bar */}
                <div className="mt-3 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-800/90 bg-[#080c14] px-3 py-2 text-xs">
                  <div className="flex flex-wrap items-center gap-3 min-w-0">
                    <div className="flex items-center gap-1.5 min-w-0">
                      <span className="text-[11px] font-medium text-slate-400">Model ID:</span>
                      <code className="max-w-[260px] truncate rounded bg-slate-900 px-1.5 py-0.5 font-mono text-[11px] text-pink-300">
                        {effectiveModelId}
                      </code>
                      <button
                        type="button"
                        onClick={() => void copyText("selected-id", effectiveModelId)}
                        className="inline-flex items-center gap-1 rounded border border-slate-700 bg-slate-900 px-2 py-0.5 text-[11px] text-slate-200 hover:border-pink-500/50 hover:text-white"
                      >
                        {copiedKey === "selected-id" ? (
                          <Check className="h-3 w-3 text-emerald-400" />
                        ) : (
                          <Copy className="h-3 w-3" />
                        )}
                        {copiedKey === "selected-id" ? "Copied ID" : "Copy ID"}
                      </button>
                    </div>

                    <div className="flex items-center gap-1.5 min-w-0">
                      <span className="text-[11px] font-medium text-slate-400">Endpoint:</span>
                      <code className="truncate rounded bg-slate-900 px-1.5 py-0.5 font-mono text-[11px] text-cyan-300">
                        {baseUrl}
                      </code>
                      <button
                        type="button"
                        onClick={() => void copyText("selected-url", baseUrl)}
                        className="inline-flex items-center gap-1 rounded border border-slate-700 bg-slate-900 px-2 py-0.5 text-[11px] text-slate-200 hover:border-cyan-500/50 hover:text-white"
                      >
                        {copiedKey === "selected-url" ? (
                          <Check className="h-3 w-3 text-emerald-400" />
                        ) : (
                          <Copy className="h-3 w-3" />
                        )}
                        {copiedKey === "selected-url" ? "Copied" : "Copy URL"}
                      </button>
                    </div>
                  </div>

                  <div className="flex flex-wrap items-center gap-2">
                    <label
                      className="inline-flex items-center gap-1.5 rounded border border-slate-700 bg-slate-900 px-2 py-1 text-[11px] text-slate-300"
                      title="Automatic minimal-loss context compression when approaching context limit"
                    >
                      <span className="text-slate-400">Compress:</span>
                      <select
                        value={settings?.contextCompressionMode ?? "hybrid"}
                        onChange={async (e) => {
                          const contextCompressionMode = e.target.value as ContextCompressionMode;
                          try {
                            await api.updateSettings({ contextCompressionMode });
                            await onRefreshAll();
                          } catch (err) {
                            setErrorMsg((err as Error).message);
                          }
                        }}
                        className="bg-transparent font-mono text-[11px] text-emerald-300 focus:outline-none"
                      >
                        <option value="hybrid" className="bg-[#0e131d] text-slate-100">
                          hybrid (LLM + extractive)
                        </option>
                        <option value="extractive" className="bg-[#0e131d] text-slate-100">
                          extractive (zero-latency)
                        </option>
                        <option value="off" className="bg-[#0e131d] text-slate-100">
                          off
                        </option>
                      </select>
                    </label>

                    <label
                      className="inline-flex items-center gap-1.5 rounded border border-slate-700 bg-slate-900 px-2 py-1 text-[11px] text-slate-300"
                      title="OpenAI API thinking output mode (applies live on gateway without restart)"
                    >
                      <span className="text-slate-400">Thinking Out:</span>
                      <select
                        value={settings?.thinkingOutputMode ?? "both"}
                        onChange={async (e) => {
                          const thinkingOutputMode = e.target.value as ThinkingOutputMode;
                          try {
                            await api.updateSettings({ thinkingOutputMode });
                            await onRefreshAll();
                          } catch (err) {
                            setErrorMsg((err as Error).message);
                          }
                        }}
                        className="bg-transparent font-mono text-[11px] text-amber-300 focus:outline-none"
                      >
                        <option value="both" className="bg-[#0e131d] text-slate-100">
                          both (reasoning + reasoning_content)
                        </option>
                        <option value="reasoning_content" className="bg-[#0e131d] text-slate-100">
                          reasoning_content only
                        </option>
                        <option value="reasoning" className="bg-[#0e131d] text-slate-100">
                          reasoning only
                        </option>
                        <option value="inline_tags" className="bg-[#0e131d] text-slate-100">
                          inline &lt;think&gt; tags
                        </option>
                      </select>
                    </label>

                    <button
                      type="button"
                      onClick={() =>
                        void copyText(
                          "harness-json",
                          JSON.stringify(
                            {
                              baseURL: baseUrl,
                              model: effectiveModelId,
                              apiKey: settings?.apiKey || "not-needed",
                            },
                            null,
                            2
                          )
                        )
                      }
                      className="inline-flex items-center gap-1 rounded border border-pink-500/40 bg-pink-500/10 px-2.5 py-1 text-[11px] font-medium text-pink-200 hover:bg-pink-500/20"
                    >
                      {copiedKey === "harness-json" ? (
                        <Check className="h-3 w-3 text-emerald-400" />
                      ) : (
                        <Copy className="h-3 w-3" />
                      )}
                      {copiedKey === "harness-json" ? "Copied JSON" : "Copy Harness JSON"}
                    </button>
                  </div>
                </div>

                <div className="mt-3 grid grid-cols-2 gap-2.5 border-t border-slate-800/80 pt-3 text-xs sm:grid-cols-4">
                  <div>
                    <span className="text-slate-400">Size / Shards</span>
                    <div className="font-mono font-medium text-slate-100">
                      {formatBytes(selectedModel.fileSizeBytes)} ({selectedModel.shardCount} file
                      {selectedModel.shardCount > 1 ? "s" : ""})
                    </div>
                  </div>
                  <div>
                    <span className="text-slate-400">Layers (Full / Rec)</span>
                    <div className="font-mono font-medium text-slate-100">
                      {selectedModel.blockCount} ({selectedModel.fullAttentionLayerCount} /{" "}
                      {selectedModel.recurrentLayerCount})
                    </div>
                  </div>
                  <div>
                    <span className="text-slate-400">Max Context</span>
                    <div className="font-mono font-medium text-slate-100">
                      {selectedModel.contextLength.toLocaleString()} tok
                    </div>
                  </div>
                  <div>
                    <span className="text-slate-400">Heads (Q / KV)</span>
                    <div className="font-mono font-medium text-slate-100">
                      {selectedModel.headCount} / {selectedModel.headCountKv}
                    </div>
                  </div>
                </div>

                <div className="mt-3 rounded-lg border border-slate-800 bg-[#080c14] p-3">
                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <div>
                      <div className="text-xs font-semibold text-white">Inference engine</div>
                      <p className="mt-0.5 max-w-xl text-[11px] text-slate-400">
                        Chosen per model and saved with this profile. Other models keep their own engine.
                      </p>
                    </div>
                    <div className="inline-flex rounded-lg border border-slate-700 bg-slate-950 p-0.5">
                      <button
                        type="button"
                        disabled={busyAction === "optimize" || !config}
                        onClick={() => void handleEngineChange("llama.cpp")}
                        className={`rounded-md px-3 py-1.5 text-[11px] font-semibold ${
                          selectedEngine === "llama.cpp"
                            ? "bg-slate-100 text-slate-950"
                            : "text-slate-300 hover:text-white"
                        } disabled:opacity-50`}
                      >
                        llama.cpp
                      </button>
                      <button
                        type="button"
                        disabled={busyAction === "optimize" || !config || !qwen4Eligible}
                        title={
                          qwen4Eligible
                            ? "Custom CUDA engine (qwen4-server)"
                            : "Qwen4 Engine runs single-file Qwen4 GGUF models only"
                        }
                        onClick={() => void handleEngineChange("qwen4-engine")}
                        className={`rounded-md px-3 py-1.5 text-[11px] font-semibold ${
                          selectedEngine === "qwen4-engine"
                            ? "bg-cyan-400 text-slate-950"
                            : "text-slate-300 hover:text-white"
                        } disabled:cursor-not-allowed disabled:opacity-40`}
                      >
                        Qwen4 Engine
                      </button>
                    </div>
                  </div>
                  {selectedEngine === "qwen4-engine" ? (
                    <p className="mt-2 text-[11px] text-cyan-200/90">
                      qwen4-server uses context size, the PLE file, MTP depth (k = 1–3), and reasoning mode.
                      GPU layers, KV cache, flash attention, and MoE offload stay saved for when you switch back.
                      {qwen4BinaryMissing
                        ? " qwen4-server was not found. Build qwen4-engine or set its path under Runtime."
                        : runtime?.qwen4BinaryPath
                        ? ` Binary: ${runtime.qwen4BinaryPath}`
                        : ""}
                    </p>
                  ) : selectedModel.isQwen4 && !qwen4Eligible ? (
                    <p className="mt-2 text-[11px] text-amber-200/90">
                      This Qwen4 model is sharded. Qwen4 Engine needs one GGUF file, so it stays on llama.cpp.
                    </p>
                  ) : (
                    <p className="mt-2 text-[11px] text-slate-500">
                      llama-server with the CUDA 13 runtime. Qwen4 Engine is available on single-file Qwen4 models.
                    </p>
                  )}
                </div>

                {errorMsg && (
                  <div className="mt-3 flex items-center gap-2 rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">
                    <AlertTriangle className="h-4 w-4 shrink-0 text-rose-400" />
                    <span>{errorMsg}</span>
                  </div>
                )}
              </div>

              {/* Automatic Optimal Settings Finder */}
              <div className="rounded-xl border border-slate-800/80 bg-[#0e131d] p-4 space-y-3.5">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div className="flex items-center gap-2">
                    <Sparkles className="h-4 w-4 text-pink-400" />
                    <h3 className="text-sm font-semibold text-white">Automatic Optimal Settings</h3>
                  </div>

                  <div className="flex flex-wrap items-center gap-2">
                    <button
                      type="button"
                      disabled={busyAction === "optimize"}
                      onClick={() => runOptimize()}
                      className="inline-flex items-center gap-1.5 rounded-lg bg-slate-800 px-3 py-1.5 text-xs font-semibold text-pink-300 ring-1 ring-pink-500/30 hover:bg-slate-700"
                    >
                      <Wand2 className="h-3.5 w-3.5" />
                      Auto-Optimize
                    </button>

                    {benchmark?.running ? (
                      <button
                        type="button"
                        onClick={() => api.cancelBenchmark()}
                        className="inline-flex items-center gap-1.5 rounded-lg bg-amber-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-amber-500"
                      >
                        Cancel Benchmark ({benchmark.currentIndex}/{benchmark.totalCandidates})
                      </button>
                    ) : (
                      <button
                        type="button"
                        onClick={handleStartBenchmark}
                        className="inline-flex items-center gap-1.5 rounded-lg border border-cyan-500/40 bg-cyan-500/15 px-3 py-1.5 text-xs font-semibold text-cyan-200 hover:bg-cyan-500/25"
                      >
                        <Trophy className="h-3.5 w-3.5" />
                        Benchmark Auto-Tune
                      </button>
                    )}
                  </div>
                </div>

                <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                  <div>
                    <label className="mb-1 block text-[11px] text-slate-400">Optimization Goal</label>
                    <select
                      value={goal}
                      onChange={(e) => {
                        const g = e.target.value as OptimizationGoal;
                        setGoal(g);
                        void runOptimize(g, vramMode, headroomMiB);
                      }}
                      className="w-full rounded-lg border border-slate-700 bg-[#080a0f] px-2.5 py-1.5 text-xs text-slate-100"
                    >
                      <option value="balanced">Balanced (Speed + Context)</option>
                      <option value="max_speed">Max Decode Speed (tok/s)</option>
                      <option value="max_context">Max Context Window</option>
                      <option value="low_power">Low Power / Efficiency (tok/W)</option>
                    </select>
                  </div>

                  <div>
                    <label className="mb-1 block text-[11px] text-slate-400">VRAM Budget Mode</label>
                    <select
                      value={vramMode}
                      onChange={(e) => {
                        const m = e.target.value as VramBudgetMode;
                        setVramMode(m);
                        void runOptimize(goal, m, headroomMiB);
                      }}
                      className="w-full rounded-lg border border-slate-700 bg-[#080a0f] px-2.5 py-1.5 text-xs text-slate-100"
                    >
                      <option value="free">Respect Currently Free VRAM</option>
                      <option value="total">Assume Dedicated Total VRAM</option>
                    </select>
                  </div>

                  <div>
                    <label className="mb-1 block text-[11px] text-slate-400">
                      Safety Headroom ({headroomMiB} MiB)
                    </label>
                    <input
                      type="range"
                      min={512}
                      max={3072}
                      step={256}
                      value={headroomMiB}
                      onChange={(e) => {
                        const h = Number(e.target.value);
                        setHeadroomMiB(h);
                        void runOptimize(goal, vramMode, h);
                      }}
                      className="mt-1.5 w-full accent-pink-500"
                    />
                  </div>
                </div>

                {optResult && (
                  <div className="space-y-3 rounded-lg border border-slate-800 bg-[#0a0e17] p-3">
                    <StackedVramBar vram={optResult.vram} />

                    <div className="flex flex-wrap items-center gap-4 text-xs text-slate-300 tabular-nums">
                      <span>
                        GPU Residency:{" "}
                        <strong className="font-mono text-white">{optResult.gpuOffloadPct}%</strong>
                      </span>
                      <span>
                        Est. Speed:{" "}
                        <strong className="font-mono text-pink-400">
                          ~{optResult.estimatedTokPerSec} tok/s
                        </strong>
                      </span>
                      <span>
                        Est. RAM:{" "}
                        <strong className="font-mono text-violet-300">
                          {(optResult.estimatedRamMiB / 1024).toFixed(2)} GB
                        </strong>
                      </span>
                    </div>

                    {optResult.notes.length > 0 && (
                      <ul className="space-y-1 text-[11px] text-slate-300">
                        {optResult.notes.map((n, i) => (
                          <li key={i} className="flex items-start gap-1.5">
                            <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-emerald-400" />
                            <span>{n}</span>
                          </li>
                        ))}
                      </ul>
                    )}

                    {optResult.warnings.length > 0 && (
                      <ul className="space-y-1 text-[11px] text-amber-200">
                        {optResult.warnings.map((w, i) => (
                          <li key={i} className="flex items-start gap-1.5">
                            <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-400" />
                            <span>{w}</span>
                          </li>
                        ))}
                      </ul>
                    )}
                  </div>
                )}

                {/* Live / Saved Benchmark Results */}
                {benchmark &&
                  benchmark.modelPath === selectedModel.path &&
                  benchmark.candidates.length > 0 && (
                    <div className="rounded-lg border border-cyan-500/30 bg-[#09111b] p-3">
                      <div className="mb-2 flex items-center justify-between text-xs">
                        <span className="font-semibold text-cyan-200">{benchmark.message}</span>
                        {benchmark.winnerId && (
                          <button
                            type="button"
                            onClick={() => {
                              const win = benchmark.candidates.find(
                                (c) => c.id === benchmark.winnerId
                              );
                              if (win) setConfig(win.config);
                            }}
                            className="rounded bg-cyan-500/20 px-2 py-0.5 text-[11px] font-semibold text-cyan-200 hover:bg-cyan-500/30"
                          >
                            Apply Winner
                          </button>
                        )}
                      </div>
                      <div className="overflow-x-auto">
                        <table className="w-full text-left text-[11px] tabular-nums">
                          <thead>
                            <tr className="border-b border-slate-800 text-slate-400">
                              <th className="py-1.5 pr-2">Candidate</th>
                              <th className="py-1.5 pr-2">Status</th>
                              <th className="py-1.5 pr-2 text-right">Gen tok/s</th>
                              <th className="py-1.5 pr-2 text-right">TTFT</th>
                              <th className="py-1.5 pr-2 text-right">MTP Acc</th>
                              <th className="py-1.5 pr-2 text-right">Power</th>
                              <th className="py-1.5 text-right">Score</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-slate-800/50">
                            {benchmark.candidates.map((c) => {
                              const isWinner = benchmark.winnerId === c.id;
                              return (
                                <tr
                                  key={c.id}
                                  className={isWinner ? "bg-emerald-500/10" : ""}
                                >
                                  <td className="py-1.5 pr-2 font-medium text-slate-200">
                                    {isWinner && "★ "}
                                    {c.label}
                                  </td>
                                  <td className="py-1.5 pr-2 capitalize text-slate-400">
                                    {c.status}
                                  </td>
                                  <td className="py-1.5 pr-2 text-right font-mono text-pink-300">
                                    {c.generationTokPerSec !== null
                                      ? c.generationTokPerSec.toFixed(1)
                                      : "—"}
                                  </td>
                                  <td className="py-1.5 pr-2 text-right font-mono text-slate-300">
                                    {c.ttftMs !== null ? `${c.ttftMs} ms` : "—"}
                                  </td>
                                  <td className="py-1.5 pr-2 text-right font-mono text-amber-300">
                                    {c.mtpAcceptanceRatePct !== null
                                      ? `${c.mtpAcceptanceRatePct.toFixed(1)}%`
                                      : "—"}
                                  </td>
                                  <td
                                    className="py-1.5 pr-2 text-right font-mono text-slate-300"
                                    title={
                                      c.avgCpuPowerW !== null && c.avgCpuPowerW !== undefined
                                        ? `GPU ${c.avgGpuPowerW ?? "—"} W + CPU ${c.avgCpuPowerW} W${
                                            c.tokPerWatt ? ` · ${c.tokPerWatt.toFixed(2)} tok/W` : ""
                                          }`
                                        : c.tokPerWatt
                                        ? `${c.tokPerWatt.toFixed(2)} tok/W`
                                        : undefined
                                    }
                                  >
                                    {(() => {
                                      const totalW = c.avgTotalPowerW ?? c.avgGpuPowerW;
                                      if (totalW === null || totalW === undefined) return "—";
                                      return (
                                        <>
                                          <span>{totalW} W</span>
                                          {c.avgCpuPowerW !== null && c.avgCpuPowerW !== undefined && (
                                            <span className="ml-1 text-[10px] text-slate-500">
                                              ({c.avgGpuPowerW ?? 0}+{c.avgCpuPowerW})
                                            </span>
                                          )}
                                        </>
                                      );
                                    })()}
                                  </td>
                                  <td className="py-1.5 text-right font-mono font-semibold text-white">
                                    {c.score !== null ? c.score.toFixed(1) : "—"}
                                  </td>
                                </tr>
                              );
                            })}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  )}
              </div>

              {/* Categorized Launch Configuration Editor */}
              <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
                {/* GPU & Memory */}
                <div className="space-y-3 rounded-xl border border-slate-800/80 bg-[#0e131d] p-4">
                  <h4 className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-300">
                    <Cpu className="h-3.5 w-3.5 text-cyan-400" />
                    GPU Offload, Context & KV Cache
                  </h4>

                  <div className="grid grid-cols-2 gap-3 text-xs">
                    <div>
                      <label className="mb-1 block text-slate-400">GPU Layers (-ngl)</label>
                      <input
                        type="text"
                        value={String(config.gpuLayers)}
                        onChange={(e) => {
                          const v = e.target.value.trim();
                          setConfig({
                            ...config,
                            gpuLayers:
                              v === "all" || v === "auto"
                                ? v
                                : Math.max(0, Number.parseInt(v || "0", 10) || 0),
                          });
                        }}
                        className="w-full rounded-lg border border-slate-700 bg-[#080a0f] px-2.5 py-1.5 font-mono text-slate-100"
                      />
                    </div>

                    <div>
                      <label className="mb-1 block text-slate-400">Context Size (-c)</label>
                      <input
                        type="number"
                        step={1024}
                        min={512}
                        max={selectedModel.contextLength}
                        value={config.ctxSize}
                        onChange={(e) =>
                          setConfig({ ...config, ctxSize: Number(e.target.value) || 4096 })
                        }
                        className="w-full rounded-lg border border-slate-700 bg-[#080a0f] px-2.5 py-1.5 font-mono text-slate-100"
                      />
                    </div>

                    <div>
                      <label className="mb-1 block text-slate-400">KV Cache K (-ctk)</label>
                      <select
                        value={config.cacheTypeK}
                        onChange={(e) =>
                          setConfig({ ...config, cacheTypeK: e.target.value as HostLaunchConfig["cacheTypeK"] })
                        }
                        className="w-full rounded-lg border border-slate-700 bg-[#080a0f] px-2.5 py-1.5 font-mono text-slate-100"
                      >
                        <option value="f16">f16</option>
                        <option value="bf16">bf16</option>
                        <option value="q8_0">q8_0</option>
                        <option value="q4_0">q4_0</option>
                      </select>
                    </div>

                    <div>
                      <label className="mb-1 block text-slate-400">KV Cache V (-ctv)</label>
                      <select
                        value={config.cacheTypeV}
                        onChange={(e) =>
                          setConfig({ ...config, cacheTypeV: e.target.value as HostLaunchConfig["cacheTypeV"] })
                        }
                        className="w-full rounded-lg border border-slate-700 bg-[#080a0f] px-2.5 py-1.5 font-mono text-slate-100"
                      >
                        <option value="f16">f16</option>
                        <option value="bf16">bf16</option>
                        <option value="q8_0">q8_0</option>
                        <option value="q4_0">q4_0</option>
                      </select>
                    </div>

                    <div>
                      <label className="mb-1 block text-slate-400">Flash Attention (-fa)</label>
                      <select
                        value={config.flashAttn}
                        onChange={(e) =>
                          setConfig({
                            ...config,
                            flashAttn: e.target.value as HostLaunchConfig["flashAttn"],
                          })
                        }
                        className="w-full rounded-lg border border-slate-700 bg-[#080a0f] px-2.5 py-1.5 font-mono text-slate-100"
                      >
                        <option value="on">on</option>
                        <option value="auto">auto</option>
                        <option value="off">off</option>
                      </select>
                    </div>

                    <div>
                      <label className="mb-1 block text-slate-400">MoE CPU Offload</label>
                      <select
                        value={config.moeOffloadMode}
                        onChange={(e) =>
                          setConfig({
                            ...config,
                            moeOffloadMode: e.target.value as HostLaunchConfig["moeOffloadMode"],
                          })
                        }
                        className="w-full rounded-lg border border-slate-700 bg-[#080a0f] px-2.5 py-1.5 text-slate-100"
                      >
                        <option value="none">None (All GPU)</option>
                        <option value="partial">Partial (--n-cpu-moe)</option>
                        <option value="all">All Experts (--cpu-moe)</option>
                      </select>
                    </div>

                    {config.moeOffloadMode === "partial" && (
                      <div>
                        <label className="mb-1 block text-slate-400">CPU MoE Layers</label>
                        <input
                          type="number"
                          min={1}
                          max={selectedModel.blockCount}
                          value={config.nCpuMoe}
                          onChange={(e) =>
                            setConfig({ ...config, nCpuMoe: Number(e.target.value) || 1 })
                          }
                          className="w-full rounded-lg border border-slate-700 bg-[#080a0f] px-2.5 py-1.5 font-mono text-slate-100"
                        />
                      </div>
                    )}

                    <div>
                      <label className="mb-1 block text-slate-400">Batch / uBatch</label>
                      <div className="flex gap-1.5">
                        <input
                          type="number"
                          value={config.batchSize}
                          onChange={(e) =>
                            setConfig({ ...config, batchSize: Number(e.target.value) || 2048 })
                          }
                          className="w-1/2 rounded-lg border border-slate-700 bg-[#080a0f] px-2 py-1.5 font-mono text-slate-100"
                        />
                        <input
                          type="number"
                          value={config.ubatchSize}
                          onChange={(e) =>
                            setConfig({ ...config, ubatchSize: Number(e.target.value) || 512 })
                          }
                          className="w-1/2 rounded-lg border border-slate-700 bg-[#080a0f] px-2 py-1.5 font-mono text-slate-100"
                        />
                      </div>
                    </div>

                    <div>
                      <label className="mb-1 block text-slate-400">Threads / Batch (-t / -tb)</label>
                      <div className="flex gap-1.5">
                        <input
                          type="number"
                          min={1}
                          max={256}
                          value={config.threads}
                          onChange={(e) =>
                            setConfig({ ...config, threads: Math.max(1, Number(e.target.value) || 1) })
                          }
                          className="w-1/2 rounded-lg border border-slate-700 bg-[#080a0f] px-2 py-1.5 font-mono text-slate-100"
                        />
                        <input
                          type="number"
                          min={1}
                          max={256}
                          value={config.threadsBatch}
                          onChange={(e) =>
                            setConfig({
                              ...config,
                              threadsBatch: Math.max(1, Number(e.target.value) || 1),
                            })
                          }
                          className="w-1/2 rounded-lg border border-slate-700 bg-[#080a0f] px-2 py-1.5 font-mono text-slate-100"
                        />
                      </div>
                    </div>

                    <div>
                      <label className="mb-1 block text-slate-400">Parallel Slots (-np)</label>
                      <input
                        type="number"
                        min={1}
                        max={64}
                        value={config.parallel}
                        onChange={(e) =>
                          setConfig({ ...config, parallel: Math.max(1, Number(e.target.value) || 1) })
                        }
                        className="w-full rounded-lg border border-slate-700 bg-[#080a0f] px-2.5 py-1.5 font-mono text-slate-100"
                      />
                    </div>

                    <div>
                      <label className="mb-1 block text-slate-400">Auto-Fit (--fit)</label>
                      <div className="flex gap-1.5">
                        <select
                          value={config.fitMode}
                          onChange={(e) =>
                            setConfig({
                              ...config,
                              fitMode: e.target.value as HostLaunchConfig["fitMode"],
                            })
                          }
                          className="w-1/2 rounded-lg border border-slate-700 bg-[#080a0f] px-2 py-1.5 font-mono text-slate-100"
                        >
                          <option value="off">off</option>
                          <option value="on">on</option>
                        </select>
                        <input
                          type="number"
                          min={0}
                          step={256}
                          disabled={config.fitMode !== "on"}
                          title="Fit target margin (MiB)"
                          value={config.fitTargetMiB}
                          onChange={(e) =>
                            setConfig({
                              ...config,
                              fitTargetMiB: Math.max(0, Number(e.target.value) || 0),
                            })
                          }
                          className="w-1/2 rounded-lg border border-slate-700 bg-[#080a0f] px-2 py-1.5 font-mono text-slate-100 disabled:opacity-40"
                        />
                      </div>
                    </div>

                    <div>
                      <label className="mb-1 block text-slate-400">
                        Prompt Cache RAM (--cache-ram MiB)
                      </label>
                      <input
                        type="number"
                        min={-1}
                        step={512}
                        value={config.cacheRamMiB ?? 8192}
                        onChange={(e) => {
                          const v = Number.parseInt(e.target.value, 10);
                          setConfig({
                            ...config,
                            cacheRamMiB: Number.isFinite(v) ? Math.max(-1, v) : 8192,
                          });
                        }}
                        className="w-full rounded-lg border border-slate-700 bg-[#080a0f] px-2.5 py-1.5 font-mono text-slate-100"
                      />
                    </div>

                    <div>
                      <label className="mb-1 block text-slate-400">
                        Checkpoints / Min Step
                      </label>
                      <div className="flex gap-1.5">
                        <input
                          type="number"
                          min={0}
                          max={256}
                          title="--ctx-checkpoints"
                          value={config.ctxCheckpoints ?? 64}
                          onChange={(e) =>
                            setConfig({
                              ...config,
                              ctxCheckpoints: Math.max(0, Number(e.target.value) || 0),
                            })
                          }
                          className="w-1/2 rounded-lg border border-slate-700 bg-[#080a0f] px-2 py-1.5 font-mono text-slate-100"
                        />
                        <input
                          type="number"
                          min={0}
                          step={512}
                          title="--checkpoint-min-step"
                          value={config.checkpointMinStep ?? 2048}
                          onChange={(e) =>
                            setConfig({
                              ...config,
                              checkpointMinStep: Math.max(0, Number(e.target.value) || 0),
                            })
                          }
                          className="w-1/2 rounded-lg border border-slate-700 bg-[#080a0f] px-2 py-1.5 font-mono text-slate-100"
                        />
                      </div>
                    </div>

                    <div>
                      <label className="mb-1 block text-slate-400">
                        KV Reuse Chunk (--cache-reuse)
                      </label>
                      <input
                        type="number"
                        min={0}
                        step={64}
                        disabled={selectedModel.recurrentLayerCount > 0}
                        title={
                          selectedModel.recurrentLayerCount > 0
                            ? "Disabled on hybrid recurrent models (requires prefix checkpoints instead)"
                            : "Minimum chunk size for KV shifting reuse"
                        }
                        value={selectedModel.recurrentLayerCount > 0 ? 0 : config.cacheReuse ?? 0}
                        onChange={(e) =>
                          setConfig({
                            ...config,
                            cacheReuse: Math.max(0, Number(e.target.value) || 0),
                          })
                        }
                        className="w-full rounded-lg border border-slate-700 bg-[#080a0f] px-2.5 py-1.5 font-mono text-slate-100 disabled:opacity-40"
                      />
                    </div>

                    <div className="flex items-end pb-1">
                      <label className="inline-flex cursor-pointer items-center gap-2 text-slate-300">
                        <input
                          type="checkbox"
                          checked={config.cachePrompt ?? true}
                          onChange={(e) =>
                            setConfig({ ...config, cachePrompt: e.target.checked })
                          }
                          className="h-3.5 w-3.5 rounded accent-emerald-400"
                        />
                        <span>Prompt Cache (--cache-prompt)</span>
                      </label>
                    </div>

                    <div className="col-span-2 flex flex-wrap gap-4 pt-1">
                      <label className="inline-flex cursor-pointer items-center gap-2 text-slate-300">
                        <input
                          type="checkbox"
                          disabled={config.lazyMode === "on" && (Boolean(config.pleNgramPath) || config.pleOffloadToCpu)}
                          checked={config.mlock}
                          onChange={(e) => setConfig({ ...config, mlock: e.target.checked })}
                          className="h-3.5 w-3.5 rounded accent-cyan-400 disabled:opacity-40"
                        />
                        <span>Lock RAM (--mlock)</span>
                      </label>
                      <label className="inline-flex cursor-pointer items-center gap-2 text-slate-300">
                        <input
                          type="checkbox"
                          disabled={config.lazyMode === "on" && (Boolean(config.pleNgramPath) || config.pleOffloadToCpu)}
                          checked={config.noMmap}
                          onChange={(e) => setConfig({ ...config, noMmap: e.target.checked })}
                          className="h-3.5 w-3.5 rounded accent-cyan-400 disabled:opacity-40"
                        />
                        <span>Disable mmap (--no-mmap)</span>
                      </label>
                    </div>
                  </div>
                </div>

                {/* Qwen4 & MTP Speculative Decoding */}
                <div className="space-y-3 rounded-xl border border-slate-800/80 bg-[#0e131d] p-4">
                  <div className="flex items-center justify-between">
                    <h4 className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-300">
                      <Zap className="h-3.5 w-3.5 text-amber-400" />
                      Qwen4 & MTP Speculative Decoding
                    </h4>
                    <label className="inline-flex cursor-pointer items-center gap-2 text-xs">
                      <input
                        type="checkbox"
                        checked={config.mtpEnabled}
                        onChange={(e) => setConfig({ ...config, mtpEnabled: e.target.checked })}
                        className="h-4 w-4 rounded accent-amber-400"
                      />
                      <span className="font-medium text-amber-300">Enable MTP</span>
                    </label>
                  </div>

                  <div className="grid grid-cols-2 gap-3 text-xs">
                    <div>
                      <label className="mb-1 block text-slate-400">
                        {selectedEngine === "qwen4-engine" ? "MTP depth (--mtp, 1–3)" : "Draft N Max (--spec-draft-n-max)"}
                      </label>
                      <input
                        type="number"
                        min={1}
                        max={selectedEngine === "qwen4-engine" ? 3 : 8}
                        disabled={!config.mtpEnabled}
                        value={config.mtpDraftNMax}
                        onChange={(e) =>
                          setConfig({
                            ...config,
                            mtpDraftNMax:
                              selectedEngine === "qwen4-engine"
                                ? Math.max(1, Math.min(3, Number(e.target.value) || 2))
                                : Number(e.target.value) || 2,
                          })
                        }
                        className="w-full rounded-lg border border-slate-700 bg-[#080a0f] px-2.5 py-1.5 font-mono text-slate-100 disabled:opacity-40"
                      />
                    </div>

                    <div>
                      <label className="mb-1 block text-slate-400">Draft Sampling</label>
                      <select
                        disabled={!config.mtpEnabled}
                        value={config.mtpSampling}
                        onChange={(e) =>
                          setConfig({
                            ...config,
                            mtpSampling: e.target.value as HostLaunchConfig["mtpSampling"],
                          })
                        }
                        className="w-full rounded-lg border border-slate-700 bg-[#080a0f] px-2.5 py-1.5 text-slate-100 disabled:opacity-40"
                      >
                        <option value="probabilistic">probabilistic</option>
                        <option value="greedy">greedy</option>
                      </select>
                    </div>

                    <div>
                      <label className="mb-1 block text-slate-400">Thinking Mode (--reasoning)</label>
                      <select
                        value={config.reasoningMode ?? "auto"}
                        onChange={(e) =>
                          setConfig({
                            ...config,
                            reasoningMode: e.target.value as ReasoningMode,
                          })
                        }
                        className="w-full rounded-lg border border-slate-700 bg-[#080a0f] px-2.5 py-1.5 font-mono text-slate-100"
                      >
                        <option value="on">on (always emit thinking)</option>
                        <option value="auto">auto (template default)</option>
                        <option value="off">off (disable thinking)</option>
                      </select>
                    </div>

                    <div>
                      <label className="mb-1 block text-slate-400">
                        Reasoning Format (--reasoning-format)
                      </label>
                      <select
                        value={config.reasoningFormat}
                        onChange={(e) =>
                          setConfig({
                            ...config,
                            reasoningFormat: e.target.value as HostLaunchConfig["reasoningFormat"],
                          })
                        }
                        className="w-full rounded-lg border border-slate-700 bg-[#080a0f] px-2.5 py-1.5 font-mono text-slate-100"
                      >
                        <option value="auto">auto (Qwen4/Thinking)</option>
                        <option value="deepseek">deepseek (split reasoning_content)</option>
                        <option value="deepseek-legacy">deepseek-legacy (content + reasoning)</option>
                        <option value="none">none (raw &lt;think&gt; in content)</option>
                      </select>
                    </div>

                    <div>
                      <label className="mb-1 block text-slate-400">
                        Reasoning Effort (--reasoning-effort)
                      </label>
                      <select
                        value={config.reasoningEffort ?? "default"}
                        onChange={(e) =>
                          setConfig({
                            ...config,
                            reasoningEffort: e.target.value as ReasoningEffortLevel,
                          })
                        }
                        className="w-full rounded-lg border border-slate-700 bg-[#080a0f] px-2.5 py-1.5 font-mono text-slate-100"
                      >
                        <option value="default">default (template)</option>
                        <option value="low">low</option>
                        <option value="medium">medium</option>
                        <option value="high">high</option>
                        <option value="xhigh">xhigh</option>
                        <option value="minimal">minimal</option>
                        <option value="max">max</option>
                      </select>
                    </div>

                    <div>
                      <label className="mb-1 block text-slate-400">
                        Reasoning Budget (-1 = unlimited)
                      </label>
                      <input
                        type="number"
                        min={-1}
                        step={256}
                        value={config.reasoningBudget ?? -1}
                        onChange={(e) => {
                          const v = Number.parseInt(e.target.value, 10);
                          setConfig({
                            ...config,
                            reasoningBudget: Number.isFinite(v) ? Math.max(-1, v) : -1,
                          });
                        }}
                        className="w-full rounded-lg border border-slate-700 bg-[#080a0f] px-2.5 py-1.5 font-mono text-slate-100"
                      />
                    </div>

                    <div className="col-span-2">
                      <label className="mb-1 block text-slate-400">OpenAI Model Alias</label>
                      <input
                        type="text"
                        value={config.modelAlias}
                        onChange={(e) => setConfig({ ...config, modelAlias: e.target.value })}
                        className="w-full rounded-lg border border-slate-700 bg-[#080a0f] px-2.5 py-1.5 font-mono text-slate-100"
                      />
                    </div>

                    <div className="col-span-2">
                      <label className="mb-1 block text-slate-400">
                        Sidecar MTP GGUF (leave empty for embedded Qwen4 NextN weights)
                      </label>
                      <input
                        type="text"
                        placeholder={
                          selectedModel.mtpEmbedded
                            ? "Using embedded NextN layers inside model GGUF"
                            : "Optional path to mtp-*.gguf"
                        }
                        value={config.mtpSidecarPath ?? ""}
                        onChange={(e) =>
                          setConfig({
                            ...config,
                            mtpSidecarPath: e.target.value.trim() || null,
                          })
                        }
                        className="w-full rounded-lg border border-slate-700 bg-[#080a0f] px-2.5 py-1.5 font-mono text-slate-100 placeholder-slate-500"
                      />
                    </div>

                    <div className="col-span-2 flex flex-wrap gap-4 pt-1">
                      <label className="inline-flex cursor-pointer items-center gap-2 text-slate-300">
                        <input
                          type="checkbox"
                          checked={config.jinja}
                          onChange={(e) => setConfig({ ...config, jinja: e.target.checked })}
                          className="h-3.5 w-3.5 rounded accent-amber-400"
                        />
                        <span>Jinja Templates (--jinja)</span>
                      </label>
                      <label className="inline-flex cursor-pointer items-center gap-2 text-slate-300">
                        <input
                          type="checkbox"
                          checked={config.reasoningPreserve ?? true}
                          onChange={(e) =>
                            setConfig({ ...config, reasoningPreserve: e.target.checked })
                          }
                          className="h-3.5 w-3.5 rounded accent-amber-400"
                        />
                        <span>Preserve Reasoning (--reasoning-preserve)</span>
                      </label>
                      <label className="inline-flex cursor-pointer items-center gap-2 text-slate-300">
                        <input
                          type="checkbox"
                          disabled={!config.mtpEnabled}
                          checked={config.mtpBackendSampling}
                          onChange={(e) =>
                            setConfig({ ...config, mtpBackendSampling: e.target.checked })
                          }
                          className="h-3.5 w-3.5 rounded accent-amber-400 disabled:opacity-40"
                        />
                        <span className={!config.mtpEnabled ? "opacity-40" : ""}>
                          Backend MTP Sampling
                        </span>
                      </label>
                    </div>

                    <div className="col-span-2">
                      <label className="mb-1 block text-slate-400">
                        Extra CLI Args (space-separated)
                      </label>
                      <input
                        type="text"
                        placeholder="e.g. --no-warmup --seed 42"
                        value={extraArgsDraft ?? formatExtraArgs(config.extraArgs ?? [])}
                        onChange={(e) => {
                          setExtraArgsDraft(e.target.value);
                          setConfig({
                            ...config,
                            extraArgs: splitExtraArgs(e.target.value),
                          });
                        }}
                        className="w-full rounded-lg border border-slate-700 bg-[#080a0f] px-2.5 py-1.5 font-mono text-slate-100 placeholder-slate-500"
                      />
                    </div>
                  </div>
                </div>
              </div>

              {/* Per-Layer N-gram / PLE (--ple) Configuration */}
              <div className="rounded-xl border border-slate-800/80 bg-[#0e131d] p-4 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <div className="flex flex-wrap items-center gap-2">
                      <h4 className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-300">
                        <span className="h-2 w-2 rounded-full bg-emerald-400" />
                        Per-Layer N-gram Embedding (--ple) & Disk Streaming
                      </h4>
                      {isPathInsideModelNgram(selectedModel.directory, config.pleNgramPath) && (
                        <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 text-[10px] font-semibold text-emerald-300 ring-1 ring-emerald-500/30">
                          Auto-detected in ./ngram/
                        </span>
                      )}
                    </div>
                    <p className="mt-0.5 text-[11px] text-slate-400">
                      Load an external n-gram/engram GGUF via <code className="text-emerald-300">--ple</code> and keep it out of VRAM &amp; resident RAM with{" "}
                      <code className="text-emerald-300">-ot per_layer_token_embd=CPU</code> +{" "}
                      <code className="text-emerald-300">--lazy-mode on</code>.
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={() => setNgramDirOpen(true)}
                    className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1 text-[11px] text-slate-200 hover:border-emerald-500/40"
                  >
                    Manage N-gram Folders
                  </button>
                </div>

                <div className="grid grid-cols-1 gap-3 text-xs md:grid-cols-12">
                  <div className="md:col-span-6">
                    <label className="mb-1 block text-slate-400">
                      Select N-gram GGUF from N-gram Folders
                    </label>
                    <select
                      value={config.pleNgramPath ?? ""}
                      onChange={(e) => {
                        const val = e.target.value || null;
                        void updatePleSettings({
                          pleNgramPath: val,
                          pleOffloadToCpu: val ? true : config.pleOffloadToCpu,
                          lazyMode: val ? "on" : config.lazyMode,
                        });
                      }}
                      className="w-full rounded-lg border border-slate-700 bg-[#080a0f] px-2.5 py-1.5 font-mono text-slate-100"
                    >
                      <option value="">None (use embedded PLE if present)</option>
                      {orderedNgramFiles.map((f) => {
                        const isLocal = isPathInsideModelNgram(selectedModel.directory, f.path);
                        return (
                          <option key={f.path} value={f.path}>
                            {isLocal ? "[./ngram] " : ""}
                            {f.name} ({f.quantType} · {formatBytes(f.fileSizeBytes)})
                          </option>
                        );
                      })}
                    </select>
                  </div>

                  <div className="md:col-span-3">
                    <label className="mb-1 block text-slate-400">
                      Disk Streaming (--lazy-mode)
                    </label>
                    <select
                      value={config.lazyMode}
                      onChange={(e) =>
                        void updatePleSettings({ lazyMode: e.target.value as LazyMode })
                      }
                      className="w-full rounded-lg border border-slate-700 bg-[#080a0f] px-2.5 py-1.5 font-mono text-slate-100"
                    >
                      <option value="on">on (disk-stream, 0 RAM/VRAM)</option>
                      <option value="auto">auto (&gt;4 GiB tensors)</option>
                      <option value="off">off (load resident)</option>
                    </select>
                  </div>

                  <div className="flex items-end pb-1 md:col-span-3">
                    <label className="inline-flex cursor-pointer items-center gap-2 text-slate-200">
                      <input
                        type="checkbox"
                        checked={config.pleOffloadToCpu}
                        onChange={(e) =>
                          void updatePleSettings({ pleOffloadToCpu: e.target.checked })
                        }
                        className="h-4 w-4 rounded accent-emerald-400"
                      />
                      <span>Keep off VRAM (-ot CPU)</span>
                    </label>
                  </div>

                  <div className="md:col-span-12">
                    <label className="mb-1 block text-slate-400">
                      Custom --ple File or Folder Path
                    </label>
                    <input
                      type="text"
                      placeholder="Optional path to external n-gram/engram GGUF or folder..."
                      value={config.pleNgramPath ?? ""}
                      onChange={(e) =>
                        void updatePleSettings({
                          pleNgramPath: e.target.value.trim() || null,
                          pleOffloadToCpu: e.target.value.trim() ? true : config.pleOffloadToCpu,
                          lazyMode: e.target.value.trim() ? "on" : config.lazyMode,
                        })
                      }
                      className="w-full rounded-lg border border-slate-700 bg-[#080a0f] px-2.5 py-1.5 font-mono text-slate-100 placeholder-slate-500"
                    />
                  </div>
                </div>
              </div>

              {/* Command Preview & Live Logs */}
              <div className="rounded-xl border border-slate-800/80 bg-[#0e131d] p-4">
                <div className="mb-2 flex items-center justify-between">
                  <span className="text-xs font-semibold text-slate-300">
                    {selectedEngine === "qwen4-engine"
                      ? "Generated qwen4-server arguments"
                      : "Generated llama-server CLI arguments"}
                  </span>
                  <button
                    type="button"
                    onClick={() => setShowLogs((v) => !v)}
                    className="inline-flex items-center gap-1.5 text-xs text-cyan-400 hover:text-cyan-300"
                  >
                    <Terminal className="h-3.5 w-3.5" />
                    {showLogs ? "Hide Server Logs" : `Show Server Logs (${logs.length})`}
                  </button>
                </div>
                <pre className="overflow-x-auto rounded-lg border border-slate-800 bg-[#080a0f] p-2.5 font-mono text-[11px] text-slate-300">
                  {previewCommand(config, selectedModel)}
                </pre>

                {showLogs && (
                  <div className="mt-3 max-h-56 overflow-y-auto rounded-lg border border-slate-800 bg-[#05070b] p-2.5 font-mono text-[11px]">
                    {logs.length === 0 ? (
                      <div className="text-slate-500">No server output yet.</div>
                    ) : (
                      logs.slice(-150).map((l) => (
                        <div
                          key={l.id}
                          className={
                            l.stream === "system"
                              ? "text-cyan-300"
                              : l.stream === "stderr"
                              ? "text-slate-300"
                              : "text-slate-200"
                          }
                        >
                          <span className="mr-2 text-slate-600">
                            {new Date(l.timestamp).toLocaleTimeString([], { hour12: false })}
                          </span>
                          {l.line}
                        </div>
                      ))
                    )}
                  </div>
                )}
              </div>
            </>
          )}
        </div>
      </div>

      {/* Add Folder Modal */}
      {addDirOpen && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-sm">
          <form
            onSubmit={handleAddDirectory}
            className="w-full max-w-md rounded-xl border border-slate-700 bg-[#0e131d] p-5 shadow-2xl"
          >
            <div className="mb-3 flex items-center justify-between">
              <h3 className="text-sm font-semibold text-white">Add GGUF Model Directory</h3>
              <button type="button" onClick={() => setAddDirOpen(false)}>
                <X className="h-4 w-4 text-slate-400" />
              </button>
            </div>
            <input
              type="text"
              value={newDirInput}
              onChange={(e) => setNewDirInput(e.target.value)}
              placeholder="e.g. C:\Users\you\.lmstudio\models"
              className="w-full rounded-lg border border-slate-700 bg-[#080a0f] px-3 py-2 font-mono text-xs text-slate-100"
            />
            <div className="mt-4 flex justify-end gap-2">
              <button
                type="button"
                onClick={() => setAddDirOpen(false)}
                className="rounded-lg border border-slate-700 px-3 py-1.5 text-xs text-slate-300"
              >
                Cancel
              </button>
              <button
                type="submit"
                className="rounded-lg bg-pink-600 px-4 py-1.5 text-xs font-semibold text-white hover:bg-pink-500"
              >
                Add & Scan
              </button>
            </div>
          </form>
        </div>
      )}

      {/* N-gram Folders Modal */}
      {ngramDirOpen && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-sm">
          <div className="w-full max-w-lg rounded-xl border border-slate-700 bg-[#0e131d] p-5 shadow-2xl">
            <div className="mb-3 flex items-center justify-between">
              <h3 className="text-sm font-semibold text-white">N-gram / PLE Folders (--ple)</h3>
              <button type="button" onClick={() => setNgramDirOpen(false)}>
                <X className="h-4 w-4 text-slate-400" />
              </button>
            </div>
            <p className="mb-3 text-xs text-slate-400">
              GGUF files inside configured N-gram folders are paired automatically as external{" "}
              <code className="text-emerald-300">--ple</code> tables and kept off VRAM &amp; RAM via{" "}
              <code className="text-emerald-300">--lazy-mode on</code>.
            </p>
            <div className="mb-3 max-h-40 space-y-1.5 overflow-y-auto">
              {(settings?.ngramDirs ?? []).length === 0 ? (
                <div className="rounded border border-dashed border-slate-800 p-3 text-center text-xs text-slate-500">
                  No N-gram folders configured.
                </div>
              ) : (
                (settings?.ngramDirs ?? []).map((dir) => (
                  <div
                    key={dir}
                    className="flex items-center justify-between rounded-lg border border-slate-800 bg-[#080a0f] px-3 py-2 text-xs"
                  >
                    <span className="truncate font-mono text-slate-200">{dir}</span>
                    <button
                      type="button"
                      onClick={() => handleRemoveNgramDirectory(dir)}
                      className="ml-2 text-slate-400 hover:text-rose-400"
                    >
                      <X className="h-3.5 w-3.5" />
                    </button>
                  </div>
                ))
              )}
            </div>
            <form onSubmit={handleAddNgramDirectory} className="flex gap-2">
              <input
                type="text"
                value={newNgramDirInput}
                onChange={(e) => setNewNgramDirInput(e.target.value)}
                placeholder="e.g. C:\models\ngram"
                className="flex-1 rounded-lg border border-slate-700 bg-[#080a0f] px-3 py-2 font-mono text-xs text-slate-100"
              />
              <button
                type="submit"
                className="rounded-lg bg-emerald-600 px-4 py-2 text-xs font-semibold text-white hover:bg-emerald-500"
              >
                Add &amp; Scan
              </button>
            </form>
            <div className="mt-4 flex justify-end">
              <button
                type="button"
                onClick={() => setNgramDirOpen(false)}
                className="rounded-lg border border-slate-700 px-3 py-1.5 text-xs text-slate-300"
              >
                Done
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Download HuggingFace GGUF Modal */}
      {hfOpen && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-sm">
          <div className="w-full max-w-2xl rounded-xl border border-slate-700 bg-[#0e131d] p-5 shadow-2xl">
            <div className="mb-3 flex items-center justify-between">
              <h3 className="text-sm font-semibold text-white">Download GGUF from HuggingFace</h3>
              <button type="button" onClick={() => setHfOpen(false)}>
                <X className="h-4 w-4 text-slate-400" />
              </button>
            </div>

            <div className="mb-2 flex flex-wrap gap-1.5">
              {HF_PRESETS.map((p) => (
                <button
                  key={p.repo}
                  type="button"
                  onClick={() => setHfRepo(p.repo)}
                  className="rounded border border-slate-700 bg-slate-900 px-2 py-1 text-[11px] text-slate-300 hover:border-pink-500/40"
                >
                  {p.label}
                </button>
              ))}
            </div>

            <div className="flex gap-2">
              <input
                type="text"
                value={hfRepo}
                onChange={(e) => setHfRepo(e.target.value)}
                placeholder="owner/model-gguf"
                className="flex-1 rounded-lg border border-slate-700 bg-[#080a0f] px-3 py-2 font-mono text-xs text-slate-100"
              />
              <button
                type="button"
                disabled={hfLoading}
                onClick={handleFetchHf}
                className="rounded-lg bg-slate-800 px-4 py-2 text-xs font-semibold text-white hover:bg-slate-700 disabled:opacity-50"
              >
                {hfLoading ? "Listing..." : "List Files"}
              </button>
            </div>

            {hfError && <p className="mt-2 text-xs text-rose-400">{hfError}</p>}

            <div className="mt-3 max-h-64 space-y-1.5 overflow-y-auto rounded-lg border border-slate-800 bg-[#080a0f] p-2">
              {hfFiles.length === 0 ? (
                <p className="py-6 text-center text-xs text-slate-500">
                  Enter a HuggingFace repo (e.g. unsloth/Qwen4-...) and click List Files.
                </p>
              ) : (
                hfFiles
                  .filter((f) => f.isPrimarySplit)
                  .map((f) => (
                    <label
                      key={f.path}
                      className="flex cursor-pointer items-center justify-between rounded px-2 py-1.5 text-xs hover:bg-slate-900"
                    >
                      <span className="flex items-center gap-2 truncate">
                        <input
                          type="checkbox"
                          checked={Boolean(hfSelected[f.path])}
                          onChange={(e) =>
                            setHfSelected((prev) => ({ ...prev, [f.path]: e.target.checked }))
                          }
                          className="accent-pink-500"
                        />
                        <span className="truncate font-mono text-slate-200">{f.path}</span>
                        {f.isMtpSidecar && (
                          <span className="rounded bg-amber-500/20 px-1.5 py-0.5 text-[10px] text-amber-300">
                            MTP Sidecar
                          </span>
                        )}
                        {f.isPleNgram && (
                          <span className="rounded bg-emerald-500/20 px-1.5 py-0.5 text-[10px] text-emerald-300">
                            PLE N-gram
                          </span>
                        )}
                      </span>
                      <span className="ml-3 shrink-0 font-mono text-slate-400">
                        {formatBytes(f.size)}
                      </span>
                    </label>
                  ))
              )}
            </div>

            <div className="mt-4 flex justify-end gap-2">
              <button
                type="button"
                onClick={() => setHfOpen(false)}
                className="rounded-lg border border-slate-700 px-3 py-1.5 text-xs text-slate-300"
              >
                Close
              </button>
              <button
                type="button"
                onClick={handleDownloadHf}
                disabled={!Object.values(hfSelected).some(Boolean)}
                className="rounded-lg bg-pink-600 px-4 py-1.5 text-xs font-semibold text-white hover:bg-pink-500 disabled:opacity-40"
              >
                Download Selected
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
