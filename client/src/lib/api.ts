import type {
  AppSettings,
  BenchmarkStatus,
  CudaEnvironmentInfo,
  GgufModelInfo,
  HostLaunchConfig,
  HostProcessState,
  HostStatusResponse,
  HuggingFaceFileItem,
  OptimizationRequest,
  OptimizationResult,
  PleNgramFileInfo,
  RuntimeStatus,
  ServerLogEntry,
  TelemetryHistoryResponse,
} from "@shared/types.ts";

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
  });
  const text = await res.text();
  let parsed: unknown = null;
  try {
    parsed = text ? JSON.parse(text) : null;
  } catch {
    throw new Error(text || `HTTP ${res.status}`);
  }
  if (!res.ok) {
    const errObj = parsed as { error?: string | { message?: string } } | null;
    const msg =
      typeof errObj?.error === "string"
        ? errObj.error
        : errObj?.error?.message || `HTTP ${res.status}`;
    throw new Error(msg);
  }
  return parsed as T;
}

export const api = {
  getStatus: () => requestJson<HostStatusResponse>("/api/status"),
  getTelemetryHistory: () => requestJson<TelemetryHistoryResponse>("/api/telemetry/history"),
  getModels: () =>
    requestJson<{
      models: GgufModelInfo[];
      ngramFiles: PleNgramFileInfo[];
      ngramDirs: string[];
    }>("/api/models"),
  saveModelProfile: (modelPath: string, config: HostLaunchConfig) =>
    requestJson<{
      saved: boolean;
      modelPath: string;
      config: HostLaunchConfig;
      updatedAt: number;
      models: GgufModelInfo[];
    }>("/api/models/profile", {
      method: "PUT",
      body: JSON.stringify({ modelPath, config }),
    }),
  deleteModelProfile: (modelPath: string) =>
    requestJson<{
      deleted: boolean;
      modelPath: string;
      models: GgufModelInfo[];
    }>(`/api/models/profile?modelPath=${encodeURIComponent(modelPath)}`, {
      method: "DELETE",
    }),
  scanModels: (payload?: { modelDirs?: string[]; ngramDirs?: string[] }) =>
    requestJson<{
      models: GgufModelInfo[];
      ngramFiles: PleNgramFileInfo[];
      modelDirs: string[];
      ngramDirs: string[];
    }>("/api/models/scan", {
      method: "POST",
      body: JSON.stringify(payload ?? {}),
    }),
  optimizeModel: (payload: OptimizationRequest) =>
    requestJson<OptimizationResult>("/api/optimize", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  startBenchmark: (payload: {
    modelPath: string;
    engine?: OptimizationRequest["engine"];
    goal: OptimizationRequest["goal"];
    vramBudgetMode: OptimizationRequest["vramBudgetMode"];
    headroomMiB?: number;
  }) =>
    requestJson<{ started: boolean; status: BenchmarkStatus }>("/api/benchmark/start", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  cancelBenchmark: () =>
    requestJson<{ cancelled: boolean; status: BenchmarkStatus }>("/api/benchmark/cancel", {
      method: "POST",
    }),
  startHost: (config: HostLaunchConfig) =>
    requestJson<{ state: HostProcessState }>("/api/host/start", {
      method: "POST",
      body: JSON.stringify({ config }),
    }),
  stopHost: () =>
    requestJson<{ state: HostProcessState }>("/api/host/stop", {
      method: "POST",
    }),
  restartHost: () =>
    requestJson<{ state: HostProcessState }>("/api/host/restart", {
      method: "POST",
    }),
  getLogs: () => requestJson<{ logs: ServerLogEntry[] }>("/api/host/logs"),
  getCudaRuntime: () =>
    requestJson<{ cuda: CudaEnvironmentInfo; runtime: RuntimeStatus }>("/api/runtime/cuda"),
  installRuntime: () =>
    requestJson<{ started: boolean }>("/api/runtime/install", { method: "POST" }),
  cancelRuntimeInstall: () =>
    requestJson<{ cancelled: boolean }>("/api/runtime/cancel", { method: "POST" }),
  listHfFiles: (repo: string) =>
    requestJson<{ repoId: string; files: HuggingFaceFileItem[] }>(
      `/api/hf/files?repo=${encodeURIComponent(repo)}`
    ),
  downloadHfFiles: (payload: { repoId: string; filePaths: string[]; targetDir?: string }) =>
    requestJson<{ started: boolean }>("/api/hf/download", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  cancelHfDownload: (id: string) =>
    requestJson<{ cancelled: boolean }>("/api/hf/cancel", {
      method: "POST",
      body: JSON.stringify({ id }),
    }),
  updateSettings: (patch: Partial<AppSettings>) =>
    requestJson<{
      settings: AppSettings;
      models: GgufModelInfo[];
      ngramFiles: PleNgramFileInfo[];
    }>("/api/settings", {
      method: "PUT",
      body: JSON.stringify(patch),
    }),
};

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
  const units = ["B", "KB", "MB", "GB", "TB"];
  const idx = Math.min(units.length - 1, Math.floor(Math.log(bytes) / Math.log(1024)));
  const val = bytes / 1024 ** idx;
  return `${val >= 100 ? val.toFixed(0) : val >= 10 ? val.toFixed(1) : val.toFixed(2)} ${units[idx]}`;
}

export function formatMiBAsGB(mib: number): string {
  if (!Number.isFinite(mib)) return "0.0 GB";
  return `${(mib / 1024).toFixed(2)} GB`;
}

export function formatInt(n: number): string {
  return new Intl.NumberFormat("en-US").format(Math.round(n || 0));
}

export function formatDurationMs(ms: number): string {
  if (!Number.isFinite(ms)) return "—";
  if (ms < 1000) return `${Math.round(ms)} ms`;
  return `${(ms / 1000).toFixed(2)} s`;
}
