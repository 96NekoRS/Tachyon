import { afterAll, describe, expect, test } from "bun:test";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import type { GgufModelInfo } from "../shared/types.ts";
import { computeOptimalSettings } from "../server/src/optimizer/analytical.ts";
import { generateBenchmarkCandidates } from "../server/src/optimizer/benchmark.ts";
import type { HardwareSnapshot } from "../server/src/runtime/cuda.ts";

const GIB = 1024 * 1024 * 1024;
const MIB = 1024 * 1024;

const tempDirs: string[] = [];
afterAll(() => {
  for (const d of tempDirs) {
    fs.rmSync(d, { recursive: true, force: true });
  }
});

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
    usesPleNgram: false,
    pleEmbedded: false,
    pleNgramSize: 0,
    pleSizeBytes: 0,
    isPleNgramFile: false,
    isMmprojFile: false,
    mmprojPaths: [],
    pleNgramPaths: [],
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
    usesPleNgram: false,
    pleEmbedded: false,
    pleNgramSize: 0,
    pleSizeBytes: 0,
    isPleNgramFile: false,
    isMmprojFile: false,
    mmprojPaths: [],
    pleNgramPaths: [],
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
    expect(res.config.reasoningMode).toBe("on");
    expect(res.config.reasoningFormat).toBe("auto");
    expect(res.config.reasoningEffort).toBe("default");
    expect(res.config.reasoningBudget).toBe(-1);
    expect(res.config.reasoningPreserve).toBe(true);
    expect(res.config.cachePrompt).toBe(true);
    expect(res.config.cacheRamMiB).toBeGreaterThanOrEqual(2048);
    expect(res.config.cacheReuse).toBe(0);
    expect(res.config.ctxCheckpoints).toBe(64);
    expect(res.config.checkpointMinStep).toBe(2048);

    // Dense non-recurrent model enables --cache-reuse 256 with standard checkpoints
    const denseModel: GgufModelInfo = {
      ...model,
      name: "Llama-3-8B-Instruct",
      isQwen4: false,
      recurrentLayerCount: 0,
      fullAttentionLayerCount: 37,
    };
    const denseRes = computeOptimalSettings(denseModel, hw, {
      modelPath: denseModel.path,
      goal: "balanced",
      vramBudgetMode: "free",
    });
    expect(denseRes.config.cachePrompt).toBe(true);
    expect(denseRes.config.cacheReuse).toBe(256);
    expect(denseRes.config.ctxCheckpoints).toBe(32);
    expect(denseRes.config.checkpointMinStep).toBe(8192);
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

  test("excludes 20GB embedded or external --ple n-gram table from VRAM and resident RAM via --lazy-mode on", () => {
    const hw = makeHardware(16303, 15400);
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "tachyon-ple-opt-"));
    tempDirs.push(dir);
    const externalPlePath = path.join(dir, "Qwen4-engram-Q8_0.gguf");
    // Write a sparse/truncated file of known size (8 MiB placeholder for external, test 20 GiB embedded first)
    fs.writeFileSync(externalPlePath, Buffer.alloc(4 * MIB));

    const qwen4WithEmbeddedPle: GgufModelInfo = {
      ...makeQwen4DenseModel(),
      fileSizeBytes: 26 * GIB,
      usesPleNgram: true,
      pleEmbedded: true,
      pleNgramSize: 3,
      pleSizeBytes: 20 * GIB,
      pleNgramPaths: [externalPlePath],
    };

    const res = computeOptimalSettings(qwen4WithEmbeddedPle, hw, {
      modelPath: qwen4WithEmbeddedPle.path,
      goal: "balanced",
      vramBudgetMode: "free",
      headroomMiB: 1024,
    });

    expect(res.config.pleNgramPath).toBe(externalPlePath);
    expect(res.config.pleOffloadToCpu).toBe(true);
    expect(res.config.lazyMode).toBe("on");
    expect(res.config.mlock).toBe(false);
    expect(res.config.noMmap).toBe(false);
    expect(res.config.gpuLayers).toBe("all");
    expect(res.vram.fitsInVram).toBe(true);
    // 6 GB trunk fits cleanly in 15.4 GB VRAM, excluding 20 GB n-gram table
    expect(res.vram.weightsMiB).toBeLessThan(7000);
    expect(res.vram.totalEstimatedMiB).toBeLessThanOrEqual(15400);
    // Resident RAM excludes disk-streamed n-gram too
    expect(res.estimatedRamMiB).toBeLessThan(2048);
    expect(res.vram.pleDiskStreamedMiB).toBe(4);
  });

  test("excludes large embedded 20GB PLE table from VRAM & RAM when no external --ple path is chosen", () => {
    const hw = makeHardware(16303, 15400);
    const model: GgufModelInfo = {
      ...makeQwen4DenseModel(),
      fileSizeBytes: 26 * GIB,
      usesPleNgram: true,
      pleEmbedded: true,
      pleNgramSize: 3,
      pleSizeBytes: 20 * GIB,
    };

    const res = computeOptimalSettings(model, hw, {
      modelPath: model.path,
      goal: "balanced",
      vramBudgetMode: "free",
      headroomMiB: 1024,
      pleNgramPath: null,
    });

    expect(res.config.pleOffloadToCpu).toBe(true);
    expect(res.config.lazyMode).toBe("on");
    expect(res.vram.pleDiskStreamedMiB).toBe(20 * 1024);
    expect(res.vram.weightsMiB).toBeLessThan(7000);
    expect(res.vram.fitsInVram).toBe(true);
    expect(res.estimatedRamMiB).toBeLessThan(2048);
  });

  test("selects qwen4-engine only for single-file Qwen4 models and clamps MTP trials", () => {
    const hw = makeHardware(16303, 15200);
    const model = makeQwen4DenseModel();
    const qwen = computeOptimalSettings(model, hw, {
      modelPath: model.path,
      engine: "qwen4-engine",
      goal: "max_speed",
      vramBudgetMode: "free",
    });
    expect(qwen.config.engine).toBe("qwen4-engine");
    expect(qwen.config.mtpDraftNMax).toBeLessThanOrEqual(3);
    expect(qwen.notes.join("\n")).toContain("Qwen4 Engine");
    expect(qwen.notes.join("\n")).not.toContain("--cache-prompt");

    const trials = generateBenchmarkCandidates(qwen.config, model);
    expect(trials.every((trial) => trial.config.engine === "qwen4-engine")).toBe(true);
    expect(trials.every((trial) => trial.config.mtpDraftNMax <= 3)).toBe(true);
    expect(trials.some((trial) => trial.config.mtpEnabled && trial.config.mtpDraftNMax === 3)).toBe(
      true
    );
    expect(trials.some((trial) => trial.id === "mtp-n4")).toBe(false);

    const sharded = computeOptimalSettings({ ...model, shardCount: 2 }, hw, {
      modelPath: model.path,
      engine: "qwen4-engine",
      goal: "balanced",
      vramBudgetMode: "free",
    });
    expect(sharded.config.engine).toBe("llama.cpp");
    expect(sharded.warnings.join("\n")).toContain("single-file");

    const other = computeOptimalSettings({ ...model, isQwen4: false, name: "Llama-3-8B" }, hw, {
      modelPath: model.path,
      engine: "qwen4-engine",
      goal: "balanced",
      vramBudgetMode: "free",
    });
    expect(other.config.engine).toBe("llama.cpp");
  });
});
