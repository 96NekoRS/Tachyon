import fs from "node:fs";
import path from "node:path";
import type {
  AppSettings,
  DownloadProgress,
  GgufModelInfo,
  HostLaunchConfig,
  HostStatusResponse,
  InferenceEngine,
  OptimizationRequest,
  PleNgramFileInfo,
  TelemetryHistoryResponse,
} from "../../../shared/types.ts";
import {
  deleteModelProfile,
  getRecentRequests,
  getSettings,
  getTokenTotals,
  saveModelProfile,
  updateSettings,
} from "../db/database.ts";
import {
  findLocalMmprojFiles,
  findLocalNgramFiles,
  getSingleModelInfo,
  hydrateModelProfiles,
  isCompatiblePlePath,
} from "../gguf/scanner.ts";
import { computeOptimalSettings } from "../optimizer/analytical.ts";
import type { BenchmarkAutoTuner, TrialRunner } from "../optimizer/benchmark.ts";
import { detectCudaEnvironment, getHardwareSnapshot } from "../runtime/cuda.ts";
import {
  cancelRuntimeDownload,
  findLlamaServerBinary,
  findQwen4ServerBinary,
  getRuntimeStatus,
  installLatestCuda13Runtime,
  isRuntimeInstallActive,
} from "../runtime/downloader.ts";
import {
  cancelModelDownload,
  downloadHuggingFaceFiles,
  listHuggingFaceGgufFiles,
} from "../runtime/hf-downloader.ts";
import {
  modelSupportsQwen4Engine,
  resolveInferenceEngine,
  type LlamaServerManager,
} from "../runtime/process.ts";
import type { TelemetryCollector } from "../telemetry/collector.ts";

export interface ApiRouterDeps {
  hostManager: LlamaServerManager;
  telemetry: TelemetryCollector;
  benchmarkTuner: BenchmarkAutoTuner;
  getCachedModels: () => GgufModelInfo[];
  getCachedNgramFiles: () => PleNgramFileInfo[];
  refreshModels: (dirs?: string[], ngramDirs?: string[]) => GgufModelInfo[];
  activeDownloads: Map<string, DownloadProgress>;
  broadcastDownload: (progress: DownloadProgress) => void;
  trialRunner?: TrialRunner;
}

function json(data: unknown, status = 200): Response {
  return new Response(JSON.stringify(data), {
    status,
    headers: {
      "Content-Type": "application/json",
      "Access-Control-Allow-Origin": "*",
      "Access-Control-Allow-Methods": "GET, POST, PUT, DELETE, OPTIONS",
      "Access-Control-Allow-Headers": "Content-Type, Authorization",
    },
  });
}

function apiError(status: number, error: string): Response {
  return json({ error }, status);
}

async function readJson<T>(req: Request): Promise<T> {
  return (await req.json()) as T;
}

function clearIncompatiblePle(cfg: HostLaunchConfig): HostLaunchConfig {
  return {
    ...cfg,
    pleNgramPath: null,
    pleOffloadToCpu: false,
    lazyMode: cfg.lazyMode === "on" ? "auto" : cfg.lazyMode,
  };
}

function normalizeEngine(engine: unknown): InferenceEngine {
  return engine === "qwen4-engine" ? "qwen4-engine" : "llama.cpp";
}

function resolveEngineBinary(
  engine: InferenceEngine,
  model: GgufModelInfo | null,
  settings: AppSettings
): { binaryPath: string } | { error: string } {
  if (engine === "qwen4-engine" && !modelSupportsQwen4Engine(model)) {
    return {
      error:
        "Qwen4 Engine only runs single-file Qwen4 GGUF models. Switch this model to llama.cpp.",
    };
  }
  if (engine === "qwen4-engine") {
    const { binaryPath } = findQwen4ServerBinary(settings.customQwen4ServerPath);
    if (!binaryPath) {
      return {
        error:
          "qwen4-server binary not found. Build qwen4-engine (qwen4-engine\\build.bat) or set a custom path in Runtime settings.",
      };
    }
    return { binaryPath };
  }
  const { binaryPath } = findLlamaServerBinary(settings.customLlamaServerPath);
  if (!binaryPath) {
    return {
      error:
        "llama-server binary not found. Install the CUDA 13 runtime or set a custom binary path.",
    };
  }
  return { binaryPath };
}

function applyLaunchPleSafeguard(
  cfg: HostLaunchConfig,
  modelInfo: GgufModelInfo | null,
  explicitPleProvided: boolean
): HostLaunchConfig {
  const requested = cfg.pleNgramPath?.trim() || "";
  const base =
    requested && modelInfo && !isCompatiblePlePath(modelInfo, requested)
      ? clearIncompatiblePle(cfg)
      : cfg;
  if (
    resolveInferenceEngine(base) === "qwen4-engine" &&
    explicitPleProvided &&
    !(base.pleNgramPath && base.pleNgramPath.trim())
  ) {
    return base;
  }
  if (base.pleNgramPath && base.pleNgramPath.trim()) {
    return base;
  }
  const localFiles = findLocalNgramFiles(path.dirname(base.modelPath)).filter((file) =>
    modelInfo ? isCompatiblePlePath(modelInfo, file) : true
  );
  const ranked = modelInfo?.pleNgramPaths.find((file) => isCompatiblePlePath(modelInfo, file)) ?? null;
  const fallbackPle =
    localFiles[0] ??
    (modelInfo?.usesPleNgram && !modelInfo.pleEmbedded ? ranked : null);
  const requiresExternalPle = Boolean(modelInfo?.usesPleNgram && !modelInfo.pleEmbedded);
  if (fallbackPle && (requiresExternalPle || !explicitPleProvided)) {
    return {
      ...base,
      pleNgramPath: fallbackPle,
      pleOffloadToCpu: true,
      lazyMode: "on",
      mlock: false,
      noMmap: false,
    };
  }
  return base;
}

function applyLaunchMmprojSafeguard(
  cfg: HostLaunchConfig,
  modelInfo: GgufModelInfo | null
): HostLaunchConfig {
  if (cfg.mmprojPath && cfg.mmprojPath.trim()) return cfg;
  const local = findLocalMmprojFiles(path.dirname(cfg.modelPath));
  const fallback = local[0] ?? modelInfo?.mmprojPaths?.[0] ?? null;
  if (!fallback) return cfg;
  return { ...cfg, mmprojPath: fallback };
}

export function createApiHandler(deps: ApiRouterDeps) {
  return async function handleApiRequest(req: Request, url: URL): Promise<Response | null> {
    if (!url.pathname.startsWith("/api/")) return null;

    if (req.method === "OPTIONS") {
      return new Response(null, {
        status: 204,
        headers: {
          "Access-Control-Allow-Origin": "*",
          "Access-Control-Allow-Methods": "GET, POST, PUT, DELETE, OPTIONS",
          "Access-Control-Allow-Headers": "Content-Type, Authorization",
        },
      });
    }

    try {
      // GET /api/status
      if (req.method === "GET" && url.pathname === "/api/status") {
        const settings = getSettings();
        const [cuda, runtime] = await Promise.all([
          detectCudaEnvironment(),
          getRuntimeStatus(settings.customLlamaServerPath, false, settings.customQwen4ServerPath),
        ]);
        const resp: HostStatusResponse = {
          host: deps.hostManager.getState(),
          runtime,
          cuda,
          settings,
          totals: getTokenTotals(),
          benchmark: deps.benchmarkTuner.getStatus(),
          downloads: [...deps.activeDownloads.values()],
        };
        return json(resp);
      }

      // GET /api/telemetry/history
      if (req.method === "GET" && url.pathname === "/api/telemetry/history") {
        const resp: TelemetryHistoryResponse = {
          samples: deps.telemetry.getHistory(),
          recentRequests: getRecentRequests(50),
          totals: getTokenTotals(),
        };
        return json(resp);
      }

      // GET /api/models
      if (req.method === "GET" && url.pathname === "/api/models") {
        const models = hydrateModelProfiles(deps.getCachedModels());
        return json({
          models,
          ngramFiles: deps.getCachedNgramFiles(),
          ngramDirs: getSettings().ngramDirs,
        });
      }

      // PUT|POST /api/models/profile
      if (
        (req.method === "PUT" || req.method === "POST") &&
        url.pathname === "/api/models/profile"
      ) {
        const body = await readJson<{ modelPath?: string; config?: HostLaunchConfig }>(req);
        if (!body?.config) {
          return apiError(400, "config is required.");
        }
        const rawTarget = body.modelPath || body.config.modelPath;
        if (!rawTarget) {
          return apiError(400, "modelPath is required.");
        }
        const targetPath = path.resolve(rawTarget);
        const configToSave: HostLaunchConfig = {
          ...body.config,
          modelPath: targetPath,
          engine: normalizeEngine(body.config.engine),
        };
        const saved = saveModelProfile(targetPath, configToSave);
        const models = hydrateModelProfiles(deps.getCachedModels());
        return json({
          saved: true,
          modelPath: targetPath,
          config: saved.config,
          updatedAt: saved.updatedAt,
          models,
        });
      }

      // DELETE /api/models/profile
      if (req.method === "DELETE" && url.pathname === "/api/models/profile") {
        let modelPath = url.searchParams.get("modelPath") || "";
        if (!modelPath) {
          try {
            const body = await readJson<{ modelPath?: string }>(req);
            modelPath = body?.modelPath || "";
          } catch {
            // no JSON body
          }
        }
        if (!modelPath) {
          return apiError(400, "modelPath is required.");
        }
        const targetPath = path.resolve(modelPath);
        const deleted = deleteModelProfile(targetPath);
        const models = hydrateModelProfiles(deps.getCachedModels());
        return json({
          deleted,
          modelPath: targetPath,
          models,
        });
      }

      // POST /api/models/scan
      if (req.method === "POST" && url.pathname === "/api/models/scan") {
        let body: { modelDirs?: string[]; ngramDirs?: string[] } = {};
        try {
          body = await readJson<{ modelDirs?: string[]; ngramDirs?: string[] }>(req);
        } catch {
          // empty body ok
        }
        const patch: Partial<AppSettings> = {};
        if (Array.isArray(body.modelDirs) && body.modelDirs.length > 0) {
          patch.modelDirs = body.modelDirs;
        }
        if (Array.isArray(body.ngramDirs)) {
          patch.ngramDirs = body.ngramDirs;
        }
        if (Object.keys(patch).length > 0) {
          updateSettings(patch);
        }
        const settings = getSettings();
        const models = deps.refreshModels(settings.modelDirs, settings.ngramDirs);
        return json({
          models,
          ngramFiles: deps.getCachedNgramFiles(),
          modelDirs: settings.modelDirs,
          ngramDirs: settings.ngramDirs,
        });
      }

      // POST /api/optimize
      if (req.method === "POST" && url.pathname === "/api/optimize") {
        const body = await readJson<OptimizationRequest>(req);
        if (!body.modelPath) return apiError(400, "modelPath is required.");
        const settings = getSettings();
        const model =
          deps.getCachedModels().find((m) => m.path === path.resolve(body.modelPath)) ??
          getSingleModelInfo(body.modelPath, settings.modelDirs, settings.ngramDirs);
        if (!model) {
          return apiError(404, `GGUF model not found: ${body.modelPath}`);
        }
        const hw = await getHardwareSnapshot();
        const result = computeOptimalSettings(model, hw, {
          ...body,
          internalPort: settings.internalPort,
        });
        return json(result);
      }

      // POST /api/benchmark/start
      if (req.method === "POST" && url.pathname === "/api/benchmark/start") {
        const body = await readJson<{
          modelPath: string;
          goal?: OptimizationRequest["goal"];
          vramBudgetMode?: OptimizationRequest["vramBudgetMode"];
          headroomMiB?: number;
          engine?: InferenceEngine;
          wait?: boolean;
        }>(req);

        if (!body.modelPath) return apiError(400, "modelPath is required.");
        const settings = getSettings();
        const model =
          deps.getCachedModels().find((m) => m.path === path.resolve(body.modelPath)) ??
          getSingleModelInfo(body.modelPath, settings.modelDirs, settings.ngramDirs);
        if (!model) return apiError(404, `GGUF model not found: ${body.modelPath}`);

        const requestedEngine = normalizeEngine(
          body.engine ?? model.savedConfig?.engine
        );
        const located = resolveEngineBinary(requestedEngine, model, settings);
        if (!deps.trialRunner && "error" in located) {
          return apiError(400, located.error);
        }

        const runPromise = deps.benchmarkTuner.run({
          model,
          goal: body.goal ?? "balanced",
          vramBudgetMode: body.vramBudgetMode ?? settings.autoOptimizeVramMode,
          headroomMiB: body.headroomMiB ?? settings.autoOptimizeHeadroomMiB,
          internalPort: settings.internalPort,
          hostManager: deps.hostManager,
          binaryPath: "binaryPath" in located ? located.binaryPath : null,
          engine: requestedEngine,
          sampleGpuStats: () => deps.telemetry.getLatestGpuStats(),
          trialRunner: deps.trialRunner,
        });

        if (body.wait) {
          const result = await runPromise;
          return json(result);
        }

        void runPromise.catch((err) => {
          console.error("[benchmark] failed:", err);
        });
        await Bun.sleep(20);
        return json({ started: true, status: deps.benchmarkTuner.getStatus() }, 202);
      }

      // POST /api/benchmark/cancel
      if (req.method === "POST" && url.pathname === "/api/benchmark/cancel") {
        const cancelled = deps.benchmarkTuner.cancel();
        return json({ cancelled, status: deps.benchmarkTuner.getStatus() });
      }

      // GET /api/benchmark/status
      if (req.method === "GET" && url.pathname === "/api/benchmark/status") {
        return json(deps.benchmarkTuner.getStatus());
      }

      // POST /api/host/start
      if (req.method === "POST" && url.pathname === "/api/host/start") {
        const body = await readJson<{ config: HostLaunchConfig }>(req);
        if (!body?.config?.modelPath) {
          return apiError(400, "config.modelPath is required.");
        }
        if (!fs.existsSync(body.config.modelPath)) {
          return apiError(404, `Model file does not exist: ${body.config.modelPath}`);
        }

        const settings = getSettings();
        const requestedEngine = normalizeEngine(body.config.engine);
        const rawConfig: HostLaunchConfig = {
          ...body.config,
          port: settings.internalPort,
          engine: requestedEngine,
        };
        const modelInfo =
          deps.getCachedModels().find((m) => m.path === path.resolve(rawConfig.modelPath)) ??
          getSingleModelInfo(rawConfig.modelPath, settings.modelDirs, settings.ngramDirs);
        const located = resolveEngineBinary(requestedEngine, modelInfo, settings);
        if ("error" in located) {
          return apiError(400, located.error);
        }

        const explicitPleProvided = Object.prototype.hasOwnProperty.call(
          body.config,
          "pleNgramPath"
        );
        const launchConfig = applyLaunchMmprojSafeguard(
          applyLaunchPleSafeguard(rawConfig, modelInfo, explicitPleProvided),
          modelInfo
        );

        saveModelProfile(launchConfig.modelPath, launchConfig);
        updateSettings({ lastModelPath: path.resolve(launchConfig.modelPath) });

        const state = await deps.hostManager.start(located.binaryPath, launchConfig, modelInfo);
        return json({ state }, state.state === "running" ? 200 : 500);
      }

      // POST /api/host/stop
      if (req.method === "POST" && url.pathname === "/api/host/stop") {
        const state = await deps.hostManager.stop();
        return json({ state });
      }

      // POST /api/host/restart
      if (req.method === "POST" && url.pathname === "/api/host/restart") {
        const current = deps.hostManager.getState();
        const cfg = current.activeConfig;
        if (!cfg) {
          return apiError(400, "No active configuration to restart.");
        }
        const settings = getSettings();
        const requestedEngine = resolveInferenceEngine(cfg);
        const located = resolveEngineBinary(requestedEngine, current.activeModel, settings);
        if ("error" in located) {
          return apiError(400, located.error);
        }
        const launchCfg = applyLaunchMmprojSafeguard(
          applyLaunchPleSafeguard(
            { ...cfg, engine: requestedEngine },
            current.activeModel,
            Boolean(cfg.pleNgramPath)
          ),
          current.activeModel
        );
        const state = await deps.hostManager.start(
          located.binaryPath,
          launchCfg,
          current.activeModel
        );
        return json({ state }, state.state === "running" ? 200 : 500);
      }

      // GET /api/host/logs
      if (req.method === "GET" && url.pathname === "/api/host/logs") {
        return json({ logs: deps.hostManager.getLogs(400) });
      }

      // GET /api/runtime/cuda
      if (req.method === "GET" && url.pathname === "/api/runtime/cuda") {
        const settings = getSettings();
        const [cuda, runtime] = await Promise.all([
          detectCudaEnvironment(),
          getRuntimeStatus(settings.customLlamaServerPath, true, settings.customQwen4ServerPath),
        ]);
        return json({ cuda, runtime });
      }

      // POST /api/runtime/install
      if (req.method === "POST" && url.pathname === "/api/runtime/install") {
        if (isRuntimeInstallActive()) {
          return apiError(409, "A runtime installation is already in progress.");
        }
        await deps.hostManager.stop();
        void installLatestCuda13Runtime((p) => {
          deps.broadcastDownload(p);
        }).catch((err) => {
          console.error("[runtime-install] error:", err);
        });
        return json({ started: true }, 202);
      }

      // POST /api/runtime/cancel
      if (req.method === "POST" && url.pathname === "/api/runtime/cancel") {
        return json({ cancelled: cancelRuntimeDownload() });
      }

      // GET /api/hf/files?repo=owner/model
      if (req.method === "GET" && url.pathname === "/api/hf/files") {
        const repo = url.searchParams.get("repo") || "";
        if (!repo) return apiError(400, "Query parameter 'repo' is required.");
        const result = await listHuggingFaceGgufFiles(repo);
        return json(result);
      }

      // POST /api/hf/download
      if (req.method === "POST" && url.pathname === "/api/hf/download") {
        const body = await readJson<{ repoId: string; filePaths: string[]; targetDir?: string }>(req);
        if (!body.repoId || !Array.isArray(body.filePaths) || body.filePaths.length === 0) {
          return apiError(400, "repoId and non-empty filePaths are required.");
        }
        const settings = getSettings();
        const modelsDir = body.targetDir || settings.modelDirs[0];
        void downloadHuggingFaceFiles(
          { repoId: body.repoId, filePaths: body.filePaths, modelsDir },
          (p) => {
            deps.broadcastDownload(p);
            if (p.status === "completed") {
              deps.refreshModels(settings.modelDirs, settings.ngramDirs);
            }
          }
        ).catch((err) => {
          console.error("[hf-download] error:", err);
        });
        return json({ started: true }, 202);
      }

      // POST /api/hf/cancel
      if (req.method === "POST" && url.pathname === "/api/hf/cancel") {
        const body = await readJson<{ id: string }>(req);
        return json({ cancelled: cancelModelDownload(body.id) });
      }

      // GET /api/settings
      if (req.method === "GET" && url.pathname === "/api/settings") {
        return json({ settings: getSettings() });
      }

      // PUT /api/settings
      if (req.method === "PUT" && url.pathname === "/api/settings") {
        const patch = await readJson<Partial<AppSettings>>(req);
        const updated = updateSettings(patch);
        const models = deps.refreshModels(updated.modelDirs, updated.ngramDirs);
        return json({
          settings: updated,
          models,
          ngramFiles: deps.getCachedNgramFiles(),
        });
      }

      return apiError(404, `Unknown API endpoint: ${req.method} ${url.pathname}`);
    } catch (err) {
      return apiError(500, (err as Error).message || "Internal server error");
    }
  };
}
