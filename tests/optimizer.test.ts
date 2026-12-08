import { describe, expect, test } from "bun:test";
import type { GgufModelInfo } from "../shared/types.ts";
import { computeOptimalSettings } from "../server/src/optimizer/analytical.ts";
import type { HardwareSnapshot } from "../server/src/runtime/cuda.ts";

const GIB = 1024 * 1024 * 1024;
const MIB = 1024 * 1024;

function makeHardware(totalMiB = 16303, freeMiB = 15200): HardwareSnapshot {
  return {
    cuda: {
      platform: "win32",
      arch: "x64",
      nvidiaSmiAvailable: true,
      driverVersion: "621.40",
      driverCudaVersion: "13.5",
      cuda13Ready: true,
      nvccAvailable: true,
      nvccVersion: "13.4.92",
      toolkitPaths: ["C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v13.4"],
      gpus: [
        {
          index: 0,
          name: "NVIDIA GeForce RTX 5070 Ti",
          architecture: "Blackwell",
          computeCapability: "sm_120",
          driverVersion: "621.40",
          memoryTotalMiB: totalMiB,
          memoryFreeMiB: freeMiB,
          powerLimitW: 300,
        },
      ],
      diagnostics: [],
    },
    totalRamBytes: 32 * GIB,
    freeRamBytes: 24 * GIB,
    logicalCores: 24,
    physicalCores: 16,
    cpuModel: "13th Gen Intel Core i7-13700K",
  };
}

function makeQwen4DenseModel(): GgufModelInfo {
  return {
    id: "Qwen4-9B-Instruct-Q4_K_M",
    name: "Qwen4-9B-Instruct",
    path: "C:\\models\\Qwen4-9B-Instruct-Q4_K_M.gguf",
    directory: "C:\\models",
    architecture: "qwen4exp",
    isQwen4: true,
    quantType: "Q4_K_M",
    fileSizeBytes: 6.2 * GIB,
    shardCount: 1,
    blockCount: 37,
    contextLength: 131072,
    embeddingLength: 4096,
    headCount: 32,
    headCountKv: 8,
    headDimK: 128,
    headDimV: 128,
    recurrentLayerCount: 27,
    fullAttentionLayerCount: 9,
    isMoe: false,
    expertCount: 0,
    expertUsedCount: 0,
    mtpEmbedded: true,
    nextnPredictLayers: 1,
    mtpTensorCount: 6,
    mtpSizeBytes: 420 * MIB,
    perLayerAvgBytes: 150 * MIB,
    moeExpertLayerBytes: 0,
    nonLayerBytes: 400 * MIB,
    isSidecarMtpFile: false,
    sidecarMtpPaths: [],
    modifiedAt: Date.now(),
  };
}

function makeQwen4LargeMoeModel(): GgufModelInfo {
  return {
    id: "Qwen4-35B-A3B-Q4_K_M",
    name: "Qwen4-35B-A3B-Instruct",
    path: "C:\\models\\Qwen4-35B-A3B-Q4_K_M.gguf",
    directory: "C:\\models",
    architecture: "qwen4exp",
    isQwen4: true,
    quantType: "Q4_K_M",
    fileSizeBytes: 22 * GIB,
    shardCount: 1,
    blockCount: 41,
    contextLength: 262144,
    embeddingLength: 2048,
    headCount: 16,
    headCountKv: 4,
    headDimK: 128,
    headDimV: 128,
    recurrentLayerCount: 30,
    fullAttentionLayerCount: 10,
    isMoe: true,
    expertCount: 128,
    expertUsedCount: 8,
    mtpEmbedded: true,
    nextnPredictLayers: 1,
    mtpTensorCount: 8,
    mtpSizeBytes: 650 * MIB,
    perLayerAvgBytes: 520 * MIB,
    moeExpertLayerBytes: 450 * MIB,
    nonLayerBytes: 500 * MIB,
    isSidecarMtpFile: false,
    sidecarMtpPaths: [],
    modifiedAt: Date.now(),
  };
}

describe("Analytical auto-optimizer", () => {
  test("fits Qwen4 9B fully in RTX 5070 Ti VRAM with FlashAttention and MTP enabled", () => {
    const hw = makeHardware(16303, 15400);
    const model = makeQwen4DenseModel();
    const res = computeOptimalSettings(model, hw, {
      modelPath: model.path,
      goal: "balanced",
      vramBudgetMode: "free",
      headroomMiB: 1024,
    });

    expect(res.config.gpuLayers).toBe("all");
    expect(res.config.flashAttn).toBe("on");
    expect(res.config.mtpEnabled).toBe(true);
    expect(res.config.mtpDraftNMax).toBe(2);
    expect(res.config.mtpSidecarPath).toBeNull();
    expect(res.vram.fitsInVram).toBe(true);
    expect(res.gpuOffloadPct).toBe(100);
    expect(res.config.ctxSize).toBeGreaterThanOrEqual(8192);
  });

  test("engages partial MoE expert CPU offloading for 22GB Qwen4 MoE on 16GB GPU", () => {
    const hw = makeHardware(16303, 15500);
    const moe = makeQwen4LargeMoeModel();
    const res = computeOptimalSettings(moe, hw, {
      modelPath: moe.path,
      goal: "balanced",
      vramBudgetMode: "free",
      headroomMiB: 1024,
    });

    expect(res.config.moeOffloadMode).toBe("partial");
    expect(res.config.nCpuMoe).toBeGreaterThan(0);
    expect(res.config.gpuLayers).toBe("all");
    expect(res.config.mtpEnabled).toBe(true);
    expect(res.vram.totalEstimatedMiB).toBeLessThanOrEqual(16303);
  });

  test("max_speed goal prefers draft-n-max 3 and max_context maximizes context with quantized KV", () => {
    const hw = makeHardware(16303, 15400);
    const model = makeQwen4DenseModel();

    const speed = computeOptimalSettings(model, hw, {
      modelPath: model.path,
      goal: "max_speed",
      vramBudgetMode: "free",
    });
    expect(speed.config.mtpDraftNMax).toBe(3);

    const ctx = computeOptimalSettings(model, hw, {
      modelPath: model.path,
      goal: "max_context",
      vramBudgetMode: "free",
    });
    expect(ctx.config.ctxSize).toBeGreaterThanOrEqual(32768);
    expect(ctx.config.cacheTypeK).toBe("q8_0");
  });
});
