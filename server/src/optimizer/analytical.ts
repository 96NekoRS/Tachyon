import fs from "node:fs";
import path from "node:path";
import type {
  GgufModelInfo,
  HostLaunchConfig,
  InferenceEngine,
  KvCacheType,
  LazyMode,
  OptimizationGoal,
  OptimizationRequest,
  OptimizationResult,
  VramBreakdown,
  VramBudgetMode,
} from "../../../shared/types.ts";
import type { HardwareSnapshot } from "../runtime/cuda.ts";
import { isLocalModelNgram } from "../gguf/scanner.ts";
import { modelSupportsQwen4Engine } from "../runtime/process.ts";

const MIB = 1024 * 1024;

function measurePlePathBytes(plePath: string | null | undefined): number {
  if (!plePath) return 0;
  try {
    const stat = fs.statSync(plePath);
    if (stat.isFile()) return stat.size;
    if (stat.isDirectory()) {
      let sum = 0;
      for (const entry of fs.readdirSync(plePath, { withFileTypes: true })) {
        if (entry.isFile() && /\.(gguf|gguf_file)$/i.test(entry.name)) {
          sum += fs.statSync(path.join(plePath, entry.name)).size;
        }
      }
      return sum;
    }
  } catch {
    // missing or inaccessible
  }
  return 0;
}

function kvBytesPerElement(t: KvCacheType): number {
  switch (t) {
    case "f16":
    case "bf16":
      return 2.0;
    case "q8_0":
      return 1.0625; // 34 bytes per 32 elements
    case "q4_0":
      return 0.5625; // 18 bytes per 32 elements
  }
}

export function estimateKvBytesPerToken(
  model: GgufModelInfo,
  cacheTypeK: KvCacheType,
  cacheTypeV: KvCacheType
): number {
  // For hybrid models (e.g. Qwen4), only full attention layers allocate growing KV cache
  const attnLayers = Math.max(1, model.fullAttentionLayerCount);
  const perLayerPerTok =
    model.headCountKv *
    (model.headDimK * kvBytesPerElement(cacheTypeK) +
      model.headDimV * kvBytesPerElement(cacheTypeV));
  return attnLayers * perLayerPerTok;
}

export function estimateComputeBufferMiB(
  model: GgufModelInfo,
  ubatchSize: number,
  flashAttn: "on" | "off" | "auto"
): number {
  // Empirically calibrated scratch + activation + recurrent state buffer
  const hiddenFactor = (model.embeddingLength / 4096) * (ubatchSize / 512);
  const baseScratch = flashAttn === "off" ? 560 : 340;
  const recurrentStateMiB = model.recurrentLayerCount > 0 ? model.recurrentLayerCount * 8 : 0;
  const moeScratchMiB = model.isMoe ? 180 : 0;
  return Math.round(Math.max(256, baseScratch * Math.max(0.75, hiddenFactor) + recurrentStateMiB + moeScratchMiB));
}

function estimateMtpSizeBytes(model: GgufModelInfo, sidecarPath: string | null): number {
  if (model.mtpEmbedded) {
    if (model.mtpSizeBytes > 0) return model.mtpSizeBytes;
    return Math.round(Math.max(128 * MIB, model.perLayerAvgBytes * 1.15));
  }
  if (sidecarPath) {
    try {
      return fs.statSync(sidecarPath).size;
    } catch {
      return 384 * MIB;
    }
  }
  return 0;
}

function estimateBandwidthGBs(gpuName: string): number {
  const upper = gpuName.toUpperCase();
  if (/5090/.test(upper)) return 1792;
  if (/5080/.test(upper)) return 960;
  if (/5070\s*TI/.test(upper)) return 896;
  if (/5070/.test(upper)) return 672;
  if (/4090/.test(upper)) return 1008;
  if (/4080/.test(upper)) return 736;
  if (/4070/.test(upper)) return 504;
  if (/3090/.test(upper)) return 936;
  if (/H100|H200/.test(upper)) return 3350;
  if (/A100/.test(upper)) return 1935;
  return 600;
}

interface CandidateEval {
  ctxSize: number;
  cacheTypeK: KvCacheType;
  cacheTypeV: KvCacheType;
  flashAttn: "on" | "off" | "auto";
  batchSize: number;
  ubatchSize: number;
  parallel: number;
  gpuLayers: "all" | number;
  moeOffloadMode: "none" | "partial" | "all";
  nCpuMoe: number;
  mtpEnabled: boolean;
  mtpDraftNMax: number;
  vram: VramBreakdown;
  estimatedRamMiB: number;
  gpuOffloadPct: number;
}

export function computeOptimalSettings(
  model: GgufModelInfo,
  hardware: HardwareSnapshot,
  request: OptimizationRequest & { internalPort?: number }
): OptimizationResult {
  const goal: OptimizationGoal = request.goal ?? "balanced";
  const vramBudgetMode: VramBudgetMode = request.vramBudgetMode ?? "free";
  const headroomMiB = Math.max(256, request.headroomMiB ?? 1024);
  const internalPort = request.internalPort ?? 8081;

  const totalGpuVramMiB = hardware.cuda.gpus.reduce((sum, g) => sum + g.memoryTotalMiB, 0);
  const totalFreeVramMiB = hardware.cuda.gpus.reduce((sum, g) => sum + g.memoryFreeMiB, 0);

  const rawVramMiB =
    hardware.cuda.gpus.length > 0
      ? vramBudgetMode === "free"
        ? Math.max(0, totalFreeVramMiB)
        : Math.max(0, totalGpuVramMiB)
      : 0;

  // If "free" VRAM is extremely depleted by another app, still compute valid fallback budget
  const budgetMiB = Math.max(0, rawVramMiB - headroomMiB);
  const totalRamMiB = Math.round(hardware.totalRamBytes / MIB);
  const freeRamMiB = Math.round(hardware.freeRamBytes / MIB);

  const sidecarPath = !model.mtpEmbedded && model.sidecarMtpPaths.length > 0 ? model.sidecarMtpPaths[0] : null;
  const mtpSupported = model.mtpEmbedded || sidecarPath !== null;
  const wantMtp = mtpSupported && request.enableMtpIfSupported !== false;
  const mtpRawBytes = mtpSupported ? estimateMtpSizeBytes(model, sidecarPath) : 0;

  // PLE / N-gram accounting: isolate embedded/external per-layer n-gram table so disk-streamed
  // tables take 0 MiB VRAM and 0 MiB resident RAM (--ple + -ot per_layer_token_embd=CPU + --lazy-mode on).
  const firstPle = model.pleNgramPaths[0] ?? null;
  const shouldAutoPickPle = Boolean(
    firstPle && (model.usesPleNgram || isLocalModelNgram(model.directory, firstPle))
  );
  const selectedPlePath =
    request.pleNgramPath !== undefined
      ? request.pleNgramPath
      : shouldAutoPickPle
      ? firstPle
      : null;
  const externalPleBytes = measurePlePathBytes(selectedPlePath);
  const hasAnyPle = model.usesPleNgram || model.pleEmbedded || Boolean(selectedPlePath);
  const pleOffloadToCpu = request.pleOffloadToCpu ?? hasAnyPle;
  const lazyMode: LazyMode = request.lazyMode ?? (hasAnyPle ? "on" : "auto");
  const effectivePleBytes = selectedPlePath
    ? externalPleBytes > 0
      ? externalPleBytes
      : model.pleSizeBytes
    : model.pleSizeBytes;
  const pleTableMiB = Math.round(effectivePleBytes / MIB);
  const pleDiskStreamed =
    hasAnyPle &&
    (lazyMode === "on" || (lazyMode === "auto" && effectivePleBytes > 4 * 1024 * MIB));
  const pleDiskStreamedMiB = pleDiskStreamed ? pleTableMiB : 0;
  const pleRamMiB = hasAnyPle && pleOffloadToCpu && !pleDiskStreamed ? pleTableMiB : 0;

  const baseTrunkBytes = Math.max(
    0,
    model.fileSizeBytes -
      (model.mtpEmbedded ? model.mtpSizeBytes : 0) -
      (model.pleEmbedded ? model.pleSizeBytes : 0)
  );
  const trunkBytes =
    hasAnyPle && !pleOffloadToCpu && !pleDiskStreamed
      ? baseTrunkBytes + effectivePleBytes
      : baseTrunkBytes;
  const trunkMiB = Math.round(trunkBytes / MIB);
  const mtpWeightMiB = Math.round(mtpRawBytes / MIB);
  const mtpDraftOverheadMiB = wantMtp ? mtpWeightMiB + 96 : 0;

  const trunkLayers = Math.max(1, model.blockCount - model.nextnPredictLayers);
  const perLayerMiB = Math.max(
    1,
    model.perLayerAvgBytes > 0 ? model.perLayerAvgBytes / MIB : trunkMiB / trunkLayers
  );
  const moeExpertLayerMiB = model.moeExpertLayerBytes > 0 ? model.moeExpertLayerBytes / MIB : 0;

  // Determine candidate context sizes & KV quantization schedules by goal
  const maxAllowedCtx = Math.min(model.contextLength, goal === "max_context" ? 131072 : 32768);
  const preferredCtx = request.preferredContext
    ? Math.min(model.contextLength, Math.max(512, request.preferredContext))
    : null;

  const ctxLadder = preferredCtx
    ? [preferredCtx, 32768, 16384, 8192, 4096, 2048].filter((c) => c <= model.contextLength)
    : goal === "max_context"
    ? [131072, 65536, 32768, 16384, 8192, 4096].filter((c) => c <= maxAllowedCtx)
    : goal === "max_speed"
    ? [16384, 8192, 4096, 2048].filter((c) => c <= maxAllowedCtx)
    : [32768, 16384, 8192, 4096, 2048].filter((c) => c <= maxAllowedCtx);

  if (ctxLadder.length === 0) ctxLadder.push(Math.min(model.contextLength, 4096));

  const kvPairs: Array<[KvCacheType, KvCacheType]> =
    goal === "max_context"
      ? [
          ["q8_0", "q8_0"],
          ["q4_0", "q4_0"],
          ["f16", "f16"],
        ]
      : goal === "max_speed"
      ? [
          ["f16", "f16"],
          ["q8_0", "q8_0"],
        ]
      : trunkMiB > budgetMiB * 0.55
      ? [
          ["q8_0", "q8_0"],
          ["f16", "f16"],
          ["q4_0", "q4_0"],
        ]
      : [
          ["f16", "f16"],
          ["q8_0", "q8_0"],
        ];

  const batchSize = goal === "low_power" ? 512 : goal === "max_context" ? 1024 : 2048;
  const ubatchSize = goal === "low_power" || goal === "max_context" ? 256 : 512;
  const flashAttn: "on" | "off" | "auto" = "on";
  const parallel = 1;
  const mtpDraftNMax = goal === "max_speed" ? 3 : 2;

  function evaluateConfig(
    ctxSize: number,
    cacheTypeK: KvCacheType,
    cacheTypeV: KvCacheType,
    useMtp: boolean
  ): CandidateEval {
    const mtpMiB = useMtp ? mtpDraftOverheadMiB : 0;
    const computeMiB = estimateComputeBufferMiB(model, ubatchSize, flashAttn);
    const kvPerTok = estimateKvBytesPerToken(model, cacheTypeK, cacheTypeV);
    const kvMiB = Math.round((kvPerTok * ctxSize * parallel) / MIB);
    const nonWeightVramMiB = kvMiB + mtpMiB + computeMiB;
    const weightBudgetMiB = Math.max(0, budgetMiB - nonWeightVramMiB);

    let weightsVramMiB = trunkMiB;
    let estimatedRamMiB = 512 + pleRamMiB; // runtime base overhead + resident PLE (0 if disk-streamed)
    let gpuLayers: "all" | number = "all";
    let moeOffloadMode: "none" | "partial" | "all" = "none";
    let nCpuMoe = 0;
    let gpuOffloadPct = 100;

    if (budgetMiB <= 0) {
      gpuLayers = 0;
      weightsVramMiB = 0;
      estimatedRamMiB += trunkMiB + mtpMiB + kvMiB;
      gpuOffloadPct = 0;
    } else if (trunkMiB > weightBudgetMiB) {
      const deficitMiB = trunkMiB - weightBudgetMiB;
      if (model.isMoe && moeExpertLayerMiB > 0) {
        const layersNeededOnCpu = Math.min(
          trunkLayers,
          Math.max(1, Math.ceil(deficitMiB / moeExpertLayerMiB))
        );
        if (layersNeededOnCpu >= trunkLayers) {
          moeOffloadMode = "all";
          nCpuMoe = trunkLayers;
          const offloadedMiB = Math.round(trunkLayers * moeExpertLayerMiB);
          weightsVramMiB = Math.max(0, trunkMiB - offloadedMiB);
          estimatedRamMiB += offloadedMiB;
          if (weightsVramMiB > weightBudgetMiB) {
            const extraDeficit = weightsVramMiB - weightBudgetMiB;
            const remainingPerLayer = Math.max(1, perLayerMiB - moeExpertLayerMiB);
            const cpuDenseLayers = Math.min(
              trunkLayers,
              Math.ceil(extraDeficit / remainingPerLayer)
            );
            gpuLayers = Math.max(0, trunkLayers - cpuDenseLayers);
            const spillMiB = Math.round(cpuDenseLayers * remainingPerLayer);
            weightsVramMiB = Math.max(0, weightsVramMiB - spillMiB);
            estimatedRamMiB += spillMiB;
          }
        } else {
          moeOffloadMode = "partial";
          nCpuMoe = layersNeededOnCpu;
          const offloadedMiB = Math.round(layersNeededOnCpu * moeExpertLayerMiB);
          weightsVramMiB = Math.max(0, trunkMiB - offloadedMiB);
          estimatedRamMiB += offloadedMiB;
        }
        gpuOffloadPct = Math.max(0, Math.min(100, Math.round((weightsVramMiB / Math.max(1, trunkMiB)) * 100)));
      } else {
        const layersFitting = Math.max(0, Math.floor(weightBudgetMiB / perLayerMiB));
        gpuLayers = Math.min(trunkLayers, layersFitting);
        weightsVramMiB = Math.round(gpuLayers * perLayerMiB + model.nonLayerBytes / MIB);
        if (weightsVramMiB > weightBudgetMiB) {
          gpuLayers = Math.max(0, gpuLayers - 1);
          weightsVramMiB = Math.max(0, Math.round(gpuLayers * perLayerMiB));
        }
        const cpuSpillMiB = Math.max(0, trunkMiB - weightsVramMiB);
        estimatedRamMiB += cpuSpillMiB;
        gpuOffloadPct = Math.max(0, Math.min(100, Math.round((gpuLayers / trunkLayers) * 100)));
      }
    }

    const totalEstimatedMiB = weightsVramMiB + kvMiB + mtpMiB + computeMiB + headroomMiB;
    const fitsInVram = totalEstimatedMiB <= rawVramMiB && gpuOffloadPct === 100 && moeOffloadMode === "none";

    return {
      ctxSize,
      cacheTypeK,
      cacheTypeV,
      flashAttn,
      batchSize,
      ubatchSize,
      parallel,
      gpuLayers,
      moeOffloadMode,
      nCpuMoe,
      mtpEnabled: useMtp,
      mtpDraftNMax,
      vram: {
        weightsMiB: weightsVramMiB,
        kvCacheMiB: kvMiB,
        mtpHeadMiB: mtpMiB,
        computeBufferMiB: computeMiB,
        headroomMiB,
        pleDiskStreamedMiB,
        totalEstimatedMiB,
        budgetMiB,
        availableVramMiB: rawVramMiB,
        utilizationPct: rawVramMiB > 0 ? Math.round((totalEstimatedMiB / rawVramMiB) * 1000) / 10 : 0,
        fitsInVram,
      },
      estimatedRamMiB,
      gpuOffloadPct,
    };
  }

  // Search for best candidate: prefer 100% GPU residency with largest context in ladder
  let chosen: CandidateEval | null = null;
  const mtpAttempts = wantMtp ? [true, false] : [false];

  for (const useMtp of mtpAttempts) {
    for (const ctxSize of ctxLadder) {
      for (const [ctk, ctv] of kvPairs) {
        const cand = evaluateConfig(ctxSize, ctk, ctv, useMtp);
        if (cand.vram.fitsInVram) {
          chosen = cand;
          break;
        }
      }
      if (chosen) break;
    }
    if (chosen) break;
  }

  // Fallback when full GPU residency isn't possible (e.g. large MoE or tight free VRAM):
  // pick reasonable context (8192 or 4096) with q8_0 KV and MoE/layer split
  if (!chosen) {
    const fallbackCtx = Math.min(model.contextLength, preferredCtx ?? (goal === "max_context" ? 16384 : 8192));
    const [ctk, ctv] = kvPairs[0];
    chosen = evaluateConfig(fallbackCtx, ctk, ctv, wantMtp);
  }

  const optimalThreads =
    goal === "low_power"
      ? Math.max(2, Math.floor(hardware.physicalCores / 2))
      : Math.max(4, Math.min(hardware.physicalCores, 12));

  const isReasoningModel =
    model.isQwen4 ||
    /deepseek|qwen3|qwen4|qwq|r1|think|reason|gemma-?4|gpt-oss/i.test(model.name);

  const isHybridRecurrent = model.recurrentLayerCount > 0;
  const cachePrompt = true;
  const cacheRamMiB = Math.min(8192, Math.max(2048, Math.round((freeRamMiB * 0.25) / 512) * 512));
  // KV shifting (--cache-reuse) is unsupported by hybrid recurrent state layers (llama_memory_can_shift=false)
  const cacheReuse = isHybridRecurrent ? 0 : 256;
  const ctxCheckpoints = isHybridRecurrent ? 64 : 32;
  const checkpointMinStep = isHybridRecurrent ? 2048 : 8192;

  const engine: InferenceEngine =
    request.engine === "qwen4-engine" && modelSupportsQwen4Engine(model)
      ? "qwen4-engine"
      : "llama.cpp";
  const isQwen4Engine = engine === "qwen4-engine";
  const engineMtpDraftNMax = isQwen4Engine
    ? Math.min(3, Math.max(1, chosen.mtpDraftNMax))
    : chosen.mtpDraftNMax;

  const config: HostLaunchConfig = {
    engine,
    modelPath: model.path,
    modelAlias: model.id,
    port: internalPort,
    gpuLayers: chosen.gpuLayers,
    moeOffloadMode: chosen.moeOffloadMode,
    nCpuMoe: chosen.nCpuMoe,
    ctxSize: chosen.ctxSize,
    batchSize: chosen.batchSize,
    ubatchSize: chosen.ubatchSize,
    flashAttn: chosen.flashAttn,
    cacheTypeK: chosen.cacheTypeK,
    cacheTypeV: chosen.cacheTypeV,
    threads: optimalThreads,
    threadsBatch: Math.max(optimalThreads, Math.min(hardware.logicalCores, optimalThreads + 4)),
    parallel: chosen.parallel,
    mlock: false,
    noMmap: false,
    fitMode: chosen.vram.fitsInVram ? "off" : "on",
    fitTargetMiB: headroomMiB,
    mtpEnabled: chosen.mtpEnabled,
    mtpDraftNMax: engineMtpDraftNMax,
    mtpDraftNMin: 0,
    mtpDraftPMin: null,
    mtpSampling: "probabilistic",
    mtpBackendSampling: true,
    mtpSidecarPath: chosen.mtpEnabled ? sidecarPath : null,
    mtpDraftGpuLayers: "all",
    jinja: true,
    reasoningMode: isReasoningModel ? "on" : "auto",
    reasoningFormat: isReasoningModel ? "auto" : "none",
    reasoningEffort: "default",
    reasoningBudget: -1,
    reasoningPreserve: true,
    cachePrompt,
    cacheRamMiB,
    cacheReuse,
    ctxCheckpoints,
    checkpointMinStep,
    pleNgramPath: selectedPlePath,
    mmprojPath: model.mmprojPaths[0] ?? null,
    pleOffloadToCpu,
    lazyMode,
    extraArgs: [],
  };

  // Rough roofline throughput estimate (exclude PLE lookup table from dense matmul active bytes)
  const primaryGpuName = hardware.cuda.gpus[0]?.name ?? "";
  const bwGBs = estimateBandwidthGBs(primaryGpuName);
  const activeBytesGB =
    model.isMoe && model.expertCount > 0 && model.expertUsedCount > 0
      ? (baseTrunkBytes * (0.2 + 0.8 * (model.expertUsedCount / model.expertCount))) / 1e9
      : baseTrunkBytes / 1e9;
  let estimatedTokPerSec = 0;
  if (chosen.gpuOffloadPct === 100 && activeBytesGB > 0) {
    estimatedTokPerSec = Math.round((bwGBs * 0.72) / Math.max(0.4, activeBytesGB));
    if (chosen.mtpEnabled) {
      estimatedTokPerSec = Math.round(estimatedTokPerSec * 1.45);
    }
  } else if (chosen.moeOffloadMode !== "none") {
    // MoE CPU offload penalty (~15-35 tok/s depending on offloaded layers & DDR5 bandwidth)
    const gpuRatio = chosen.gpuOffloadPct / 100;
    estimatedTokPerSec = Math.max(8, Math.round(14 + gpuRatio * 38));
    if (chosen.mtpEnabled) estimatedTokPerSec = Math.round(estimatedTokPerSec * 1.25);
  } else {
    estimatedTokPerSec = Math.max(3, Math.round(4 + (chosen.gpuOffloadPct / 100) * 28));
  }

  const notes: string[] = [];
  const warnings: string[] = [];
  if (request.engine === "qwen4-engine" && !isQwen4Engine) {
    warnings.push(
      "Qwen4 Engine only runs single-file Qwen4 GGUF models. Staying on llama.cpp."
    );
  }

  if (isQwen4Engine) {
    notes.push(
      `Qwen4 Engine (qwen4-server): weights are auto-placed across free VRAM and pinned host RAM, FP16 KV cache, CUDA Graph decode${
        chosen.mtpEnabled ? ` with MTP k=${engineMtpDraftNMax}` : ""
      }. llama.cpp-only offload/KV flags are ignored.`
    );
  }

  if (hardware.cuda.gpus[0]) {
    notes.push(
      `Targeted ${hardware.cuda.gpus[0].name} (${vramBudgetMode === "free" ? "Free" : "Total"} VRAM: ${Math.round(rawVramMiB)} MiB, budget after ${headroomMiB} MiB headroom: ${Math.round(budgetMiB)} MiB).`
    );
  }
  if (model.recurrentLayerCount > 0) {
    notes.push(
      `Hybrid attention detected: ${model.fullAttentionLayerCount} full-attention + ${model.recurrentLayerCount} recurrent layers — KV cache scales only with full-attention layers.`
    );
  }
  if (isQwen4Engine) {
    if (selectedPlePath) {
      notes.push(
        `PLE n-gram table streamed from disk (--ple ${path.basename(selectedPlePath)}).`
      );
    } else {
      notes.push("PLE n-gram table disabled (--no-ple).");
    }
    if (chosen.mtpEnabled) {
      notes.push(
        `MTP speculative decoding enabled (--mtp ${engineMtpDraftNMax}) using embedded NextN tensors.`
      );
    }
    notes.push(
      "Context size, PLE, MTP depth, and reasoning mode are applied. GPU offload, KV type, flash attention, MoE split, and prompt-cache flags stay stored for llama.cpp."
    );
    if (!chosen.vram.fitsInVram) {
      warnings.push(
        `Estimated weights exceed the VRAM budget (${trunkMiB} MiB vs ${Math.round(budgetMiB)} MiB). qwen4-server keeps the overflow in pinned host RAM.`
      );
    }
  } else {
    notes.push(
      `Prompt token caching enabled (--cache-prompt --cache-ram ${cacheRamMiB} --ctx-checkpoints ${ctxCheckpoints} --checkpoint-min-step ${checkpointMinStep}${
        cacheReuse > 0 ? ` --cache-reuse ${cacheReuse}` : ""
      }).`
    );
    if (pleDiskStreamed) {
      const sizeText =
        pleTableMiB > 0 ? `${(pleTableMiB / 1024).toFixed(2)} GB` : "external/embedded";
      notes.push(
        `PLE n-gram table (${sizeText}) excluded from VRAM and resident RAM via --lazy-mode on and -ot per_layer_token_embd=CPU${
          selectedPlePath ? ` (--ple ${path.basename(selectedPlePath)})` : ""
        }.`
      );
    } else if (hasAnyPle && pleOffloadToCpu) {
      notes.push(
        `PLE n-gram table (${(pleTableMiB / 1024).toFixed(2)} GB) kept off VRAM (-ot per_layer_token_embd=CPU) in system RAM.`
      );
    }
    if (chosen.mtpEnabled) {
      notes.push(
        `MTP speculative decoding enabled (--spec-type draft-mtp --spec-draft-n-max ${chosen.mtpDraftNMax}) using ${model.mtpEmbedded ? "embedded NextN tensors" : "paired sidecar MTP GGUF"}.`
      );
    } else if (mtpSupported && wantMtp) {
      warnings.push(
        `MTP head was disabled automatically because keeping MTP in VRAM would force trunk layer spill onto system RAM.`
      );
    }
    if (chosen.moeOffloadMode !== "none") {
      notes.push(
        `MoE expert offloading engaged (${chosen.moeOffloadMode === "all" ? "--cpu-moe" : `--n-cpu-moe ${chosen.nCpuMoe}`}) so attention layers & KV cache remain 100% in VRAM.`
      );
    }
    if (chosen.gpuLayers !== "all" && chosen.moeOffloadMode === "none") {
      warnings.push(
        `Model exceeds VRAM budget (${trunkMiB} MiB vs ${Math.round(budgetMiB)} MiB). Offloading ${chosen.gpuLayers}/${trunkLayers} layers to GPU with --fit on.`
      );
    }
  }
  if (vramBudgetMode === "free" && totalGpuVramMiB > 0 && rawVramMiB < totalGpuVramMiB * 0.45) {
    warnings.push(
      `Another application is currently occupying ${Math.round(totalGpuVramMiB - rawVramMiB)} MiB of VRAM. Free VRAM budget is constrained to ${Math.round(rawVramMiB)} MiB.`
    );
  }
  if (chosen.estimatedRamMiB > freeRamMiB && chosen.estimatedRamMiB > totalRamMiB * 0.85) {
    warnings.push(
      `CPU offloaded layers require ~${(chosen.estimatedRamMiB / 1024).toFixed(1)} GB RAM (free RAM currently ${(freeRamMiB / 1024).toFixed(1)} GB).`
    );
  }

  return {
    config,
    vram: chosen.vram,
    estimatedRamMiB: chosen.estimatedRamMiB,
    estimatedTokPerSec,
    gpuOffloadPct: chosen.gpuOffloadPct,
    notes,
    warnings,
  };
}
