export interface GpuTelemetry {
  index: number;
  name: string;
  driverVersion: string;
  memoryUsedMiB: number;
  memoryTotalMiB: number;
  memoryFreeMiB: number;
  utilizationGpuPct: number | null;
  utilizationMemoryPct: number | null;
  powerDrawW: number | null;
  powerLimitW: number | null;
  temperatureC: number | null;
  graphicsClockMHz: number | null;
  memoryClockMHz: number | null;
  fanSpeedPct: number | null;
}

export interface CpuTelemetry {
  usagePct: number;
  perCorePct: number[];
  model: string;
  physicalCores: number;
  logicalCores: number;
}

export interface RamTelemetry {
  usedBytes: number;
  totalBytes: number;
  freeBytes: number;
  usagePct: number;
}

export type CpuPowerSource = "rapl" | "windows-emi" | "unavailable";

export interface PowerTelemetry {
  gpuPowerW: number | null;
  gpuPowerLimitW: number | null;
  cpuPowerW: number | null;
  cpuPowerSource: CpuPowerSource;
  totalMeasuredPowerW: number | null;
  sessionGpuEnergyWh: number;
  sessionCpuEnergyWh: number;
  sessionTotalEnergyWh: number;
  tokPerWatt: number | null;
  gpuTokPerWatt: number | null;
}

export interface LlmThroughputTelemetry {
  state: HostRunState;
  activeModelId: string | null;
  genTokPerSec: number;
  promptTokPerSec: number;
  peakGenTokPerSec: number;
  activeRequests: number;
  deferredRequests: number;
  sessionPromptTokens: number;
  sessionCompletionTokens: number;
  sessionTotalTokens: number;
  lifetimePromptTokens: number;
  lifetimeCompletionTokens: number;
  lifetimeTotalTokens: number;
  totalRequests: number;
  sessionCachedTokens: number;
  lifetimeCachedTokens: number;
  cacheHitRatePct: number | null;
  maxContextTokensObserved: number;
  activeContextLimit: number;
  lastPromptTokens: number;
  contextCompressions: number;
  compressedTokensSaved: number;
}

export interface MtpTelemetry {
  enabled: boolean;
  draftNMax: number;
  draftTokensTotal: number;
  acceptedTokensTotal: number;
  draftStepsTotal: number;
  acceptanceRatePct: number | null;
  meanAcceptedLength: number | null;
  acceptedPerPosition: Record<number, number>;
}

export interface TelemetrySample {
  timestamp: number;
  gpus: GpuTelemetry[];
  primaryGpu: GpuTelemetry | null;
  cpu: CpuTelemetry;
  ram: RamTelemetry;
  power: PowerTelemetry;
  llm: LlmThroughputTelemetry;
  mtp: MtpTelemetry;
}

export interface RequestLogEntry {
  id: number;
  timestamp: number;
  endpoint: string;
  model: string;
  promptTokens: number;
  completionTokens: number;
  totalTokens: number;
  cachedTokens: number;
  contextCompressed: boolean;
  compressedTokensSaved: number;
  durationMs: number;
  ttftMs: number | null;
  tokensPerSec: number | null;
  stream: boolean;
  status: number;
}

export interface TokenTotals {
  promptTokens: number;
  completionTokens: number;
  totalTokens: number;
  cachedTokens: number;
  totalRequests: number;
  contextCompressions: number;
  compressedTokensSaved: number;
  updatedAt: number;
}

export interface TelemetryHistoryResponse {
  samples: TelemetrySample[];
  recentRequests: RequestLogEntry[];
  totals: TokenTotals;
}

export interface CudaGpuDeviceInfo {
  index: number;
  name: string;
  architecture: string;
  computeCapability: string;
  driverVersion: string;
  memoryTotalMiB: number;
  memoryFreeMiB: number;
  powerLimitW: number | null;
}

export interface CudaEnvironmentInfo {
  platform: string;
  arch: string;
  nvidiaSmiAvailable: boolean;
  driverVersion: string | null;
  driverCudaVersion: string | null;
  cuda13Ready: boolean;
  nvccAvailable: boolean;
  nvccVersion: string | null;
  toolkitPaths: string[];
  gpus: CudaGpuDeviceInfo[];
  diagnostics: string[];
}

export interface LlamaReleaseAssetInfo {
  tagName: string;
  publishedAt: string;
  htmlUrl: string;
  llamaAssetName: string;
  llamaDownloadUrl: string;
  llamaSizeBytes: number;
  cudartAssetName: string | null;
  cudartDownloadUrl: string | null;
  cudartSizeBytes: number | null;
  cudaVersion: string;
}

export interface RuntimeStatus {
  binaryFound: boolean;
  binaryPath: string | null;
  binarySource: "custom" | "managed" | "env" | "path" | "missing";
  qwen4EngineFound?: boolean;
  qwen4BinaryPath?: string | null;
  qwen4BinarySource?: "custom" | "bundled" | "env" | "path" | "missing";
  versionString: string | null;
  cudaDevicesDetected: string[];
  cudaRuntimePresent: boolean;
  availableRelease: LlamaReleaseAssetInfo | null;
  /** True when no binary is installed or the latest CUDA 13 release is newer. */
  updateAvailable: boolean;
}

export interface DownloadProgress {
  id: string;
  kind: "runtime" | "model";
  status: "idle" | "downloading" | "extracting" | "verifying" | "completed" | "error" | "cancelled";
  label: string;
  bytesDownloaded: number;
  totalBytes: number | null;
  percent: number | null;
  speedBytesPerSec: number;
  message: string;
  error?: string;
}

export type LazyMode = "on" | "auto" | "off";

export interface PleNgramFileInfo {
  path: string;
  name: string;
  directory: string;
  quantType: string;
  fileSizeBytes: number;
  architecture: string;
  hasPerLayerEmbdTensor: boolean;
  modifiedAt: number;
}

export interface GgufModelInfo {
  id: string;
  name: string;
  path: string;
  directory: string;
  architecture: string;
  isQwen4: boolean;
  quantType: string;
  fileSizeBytes: number;
  shardCount: number;
  blockCount: number;
  contextLength: number;
  embeddingLength: number;
  headCount: number;
  headCountKv: number;
  headDimK: number;
  headDimV: number;
  recurrentLayerCount: number;
  fullAttentionLayerCount: number;
  isMoe: boolean;
  expertCount: number;
  expertUsedCount: number;
  mtpEmbedded: boolean;
  nextnPredictLayers: number;
  mtpTensorCount: number;
  mtpSizeBytes: number;
  perLayerAvgBytes: number;
  moeExpertLayerBytes: number;
  nonLayerBytes: number;
  isSidecarMtpFile: boolean;
  sidecarMtpPaths: string[];
  usesPleNgram: boolean;
  pleEmbedded: boolean;
  pleNgramSize: number;
  pleSizeBytes: number;
  isPleNgramFile: boolean;
  pleNgramPaths: string[];
  isMmprojFile: boolean;
  mmprojPaths: string[];
  modifiedAt: number;
  savedConfig?: HostLaunchConfig | null;
  savedProfileUpdatedAt?: number | null;
  lastBenchmark?: BenchmarkCandidateResult[] | null;
}

export type InferenceEngine = "llama.cpp" | "qwen4-engine";
export type KvCacheType = "f16" | "bf16" | "q8_0" | "q4_0";
export type FlashAttnMode = "on" | "off" | "auto";
export type MoeOffloadMode = "none" | "all" | "partial";
export type MtpSamplingMode = "probabilistic" | "greedy";
export type ReasoningMode = "auto" | "on" | "off";
export type ReasoningFormatMode = "auto" | "deepseek" | "deepseek-legacy" | "none";
export type ReasoningEffortLevel =
  | "default"
  | "minimal"
  | "low"
  | "medium"
  | "high"
  | "xhigh"
  | "max";
export type ThinkingOutputMode =
  | "both"
  | "reasoning_content"
  | "reasoning"
  | "inline_tags";
export type ContextCompressionMode = "hybrid" | "extractive" | "off";

export interface HostLaunchConfig {
  engine?: InferenceEngine;
  modelPath: string;
  modelAlias: string;
  port: number;
  gpuLayers: "all" | "auto" | number;
  moeOffloadMode: MoeOffloadMode;
  nCpuMoe: number;
  ctxSize: number;
  batchSize: number;
  ubatchSize: number;
  flashAttn: FlashAttnMode;
  cacheTypeK: KvCacheType;
  cacheTypeV: KvCacheType;
  threads: number;
  threadsBatch: number;
  parallel: number;
  mlock: boolean;
  noMmap: boolean;
  fitMode: "on" | "off";
  fitTargetMiB: number;
  mtpEnabled: boolean;
  mtpDraftNMax: number;
  mtpDraftNMin: number;
  mtpDraftPMin: number | null;
  mtpSampling: MtpSamplingMode;
  mtpBackendSampling: boolean;
  mtpSidecarPath: string | null;
  mtpDraftGpuLayers: "all" | "auto" | number;
  jinja: boolean;
  reasoningMode: ReasoningMode;
  reasoningFormat: ReasoningFormatMode;
  reasoningEffort: ReasoningEffortLevel;
  reasoningBudget: number;
  reasoningPreserve: boolean;
  cachePrompt: boolean;
  cacheRamMiB: number;
  cacheReuse: number;
  ctxCheckpoints: number;
  checkpointMinStep: number;
  pleNgramPath: string | null;
  pleOffloadToCpu: boolean;
  lazyMode: LazyMode;
  mmprojPath: string | null;
  extraArgs: string[];
}

export type OptimizationGoal = "balanced" | "max_speed" | "max_context" | "low_power";
export type VramBudgetMode = "free" | "total";

export interface VramBreakdown {
  weightsMiB: number;
  kvCacheMiB: number;
  mtpHeadMiB: number;
  computeBufferMiB: number;
  headroomMiB: number;
  pleDiskStreamedMiB: number;
  totalEstimatedMiB: number;
  budgetMiB: number;
  availableVramMiB: number;
  utilizationPct: number;
  fitsInVram: boolean;
}

export interface OptimizationRequest {
  modelPath: string;
  engine?: InferenceEngine;
  goal: OptimizationGoal;
  vramBudgetMode: VramBudgetMode;
  headroomMiB?: number;
  enableMtpIfSupported?: boolean;
  preferredContext?: number;
  pleNgramPath?: string | null;
  pleOffloadToCpu?: boolean;
  lazyMode?: LazyMode;
}

export interface OptimizationResult {
  config: HostLaunchConfig;
  vram: VramBreakdown;
  estimatedRamMiB: number;
  estimatedTokPerSec: number;
  gpuOffloadPct: number;
  notes: string[];
  warnings: string[];
}

export interface BenchmarkCandidateResult {
  id: string;
  label: string;
  config: HostLaunchConfig;
  status: "pending" | "running" | "passed" | "failed" | "skipped";
  generationTokPerSec: number | null;
  promptTokPerSec: number | null;
  ttftMs: number | null;
  peakVramMiB: number | null;
  avgGpuPowerW: number | null;
  avgCpuPowerW?: number | null;
  avgTotalPowerW?: number | null;
  tokPerWatt: number | null;
  mtpAcceptanceRatePct: number | null;
  mtpMeanAcceptedLen: number | null;
  score: number | null;
  error?: string;
}

export interface BenchmarkStatus {
  running: boolean;
  modelPath: string | null;
  engine?: InferenceEngine;
  goal: OptimizationGoal;
  currentIndex: number;
  totalCandidates: number;
  message: string;
  winnerId: string | null;
  candidates: BenchmarkCandidateResult[];
}

export type HostRunState = "stopped" | "loading" | "running" | "error";

export interface HostProcessState {
  state: HostRunState;
  pid: number | null;
  startedAt: number | null;
  readyAt: number | null;
  activeConfig: HostLaunchConfig | null;
  activeModel: GgufModelInfo | null;
  commandLine: string[];
  error: string | null;
  exitCode: number | null;
  chatTemplateCaps?: {
    supportsReasoningEffort?: boolean;
    supportsPreserveReasoning?: boolean;
    reasoningEffortLevels?: string[];
    reasoningEffortRejected?: string[];
  } | null;
  slotNCtx?: number | null;
}

export interface ServerLogEntry {
  id: number;
  timestamp: number;
  stream: "stdout" | "stderr" | "system";
  line: string;
}

export interface AppSettings {
  modelDirs: string[];
  ngramDirs: string[];
  customLlamaServerPath: string | null;
  customQwen4ServerPath?: string | null;
  hostPort: number;
  internalPort: number;
  apiKey: string;
  lastModelPath: string | null;
  autoOptimizeVramMode: VramBudgetMode;
  autoOptimizeHeadroomMiB: number;
  thinkingOutputMode: ThinkingOutputMode;
  contextCompressionMode: ContextCompressionMode;
  contextTriggerPct: number;
  contextTargetPct: number;
  contextPreserveRecentMessages: number;
}

export interface HostStatusResponse {
  host: HostProcessState;
  runtime: RuntimeStatus;
  cuda: CudaEnvironmentInfo;
  settings: AppSettings;
  totals: TokenTotals;
  benchmark: BenchmarkStatus;
  downloads: DownloadProgress[];
}

export interface HuggingFaceFileItem {
  path: string;
  size: number;
  isMtpSidecar: boolean;
  isPleNgram?: boolean;
  isPrimarySplit: boolean;
  shardGroup?: string;
}

export type WsServerEvent =
  | { type: "telemetry"; data: TelemetrySample }
  | { type: "host_state"; data: HostProcessState }
  | { type: "log"; data: ServerLogEntry }
  | { type: "download"; data: DownloadProgress }
  | { type: "benchmark"; data: BenchmarkStatus };
