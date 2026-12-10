import { afterAll, describe, expect, test } from "bun:test";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import type { GgufModelInfo, HostLaunchConfig } from "../shared/types.ts";
import {
  buildLlamaServerArgs,
  buildQwen4ServerArgs,
  buildServerArgs,
} from "../server/src/runtime/process.ts";

const tempDirs: string[] = [];
afterAll(() => {
  for (const d of tempDirs) {
    fs.rmSync(d, { recursive: true, force: true });
  }
});

function baseConfig(overrides: Partial<HostLaunchConfig> = {}): HostLaunchConfig {
  return {
    modelPath: "C:\\models\\Qwen4-35B-A3B-Q4_K_M.gguf",
    modelAlias: "qwen4-35b",
    port: 8081,
    gpuLayers: "all",
    moeOffloadMode: "partial",
    nCpuMoe: 12,
    ctxSize: 32768,
    batchSize: 2048,
    ubatchSize: 512,
    flashAttn: "on",
    cacheTypeK: "q8_0",
    cacheTypeV: "q8_0",
    threads: 12,
    threadsBatch: 16,
    parallel: 1,
    mlock: false,
    noMmap: false,
    fitMode: "off",
    fitTargetMiB: 1024,
    mtpEnabled: true,
    mtpDraftNMax: 2,
    mtpDraftNMin: 0,
    mtpDraftPMin: null,
    mtpSampling: "probabilistic",
    mtpBackendSampling: true,
    mtpSidecarPath: null,
    mtpDraftGpuLayers: "all",
    jinja: true,
    reasoningMode: "on",
    reasoningFormat: "auto",
    reasoningEffort: "default",
    reasoningBudget: -1,
    reasoningPreserve: true,
    cachePrompt: true,
    cacheRamMiB: 8192,
    cacheReuse: 0,
    ctxCheckpoints: 64,
    checkpointMinStep: 2048,
    pleNgramPath: null,
    mmprojPath: null,
    pleOffloadToCpu: false,
    lazyMode: "auto",
    extraArgs: [],
    ...overrides,
  };
}

describe("llama-server CLI flag generator", () => {
  test("emits verified 2026 Qwen4 MTP & MoE flags and omits removed --draft-max", () => {
    const args = buildLlamaServerArgs(baseConfig());
    const joined = args.join(" ");

    expect(args).toContain("--spec-type");
    expect(joined).toContain("--spec-type draft-mtp");
    expect(joined).toContain("--spec-draft-n-max 2");
    expect(joined).toContain("--spec-draft-sampling probabilistic");
    expect(args).toContain("--spec-draft-backend-sampling");
    expect(joined).toContain("-fa on");
    expect(joined).toContain("--n-cpu-moe 12");
    expect(args).toContain("--metrics");
    expect(args).toContain("--slots");
    expect(joined).toContain("--reasoning on");
    expect(joined).toContain("--reasoning-format auto");
    expect(args).not.toContain("--reasoning-effort");
    expect(args).not.toContain("--reasoning-budget");
    expect(args).not.toContain("--no-reasoning-preserve");
    expect(args).toContain("--cache-prompt");
    expect(joined).toContain("--cache-ram 8192");
    expect(joined).toContain("--ctx-checkpoints 64");
    expect(joined).toContain("--checkpoint-min-step 2048");

    // Must never emit embedded sidecar path when mtpSidecarPath is null
    expect(args).not.toContain("--spec-draft-model");
    // Must never emit removed llama.cpp flags
    expect(args).not.toContain("--draft-max");
    expect(args).not.toContain("--draft");
    expect(args).not.toContain("--draft-n");
  });

  test("includes --spec-draft-model and --spec-draft-ngl only when sidecar MTP GGUF is specified", () => {
    const args = buildLlamaServerArgs(
      baseConfig({
        mtpSidecarPath: "C:\\models\\mtp-qwen4.gguf",
        mtpDraftGpuLayers: "all",
        moeOffloadMode: "all",
      })
    );
    const joined = args.join(" ");

    expect(joined).toContain("--spec-draft-model C:\\models\\mtp-qwen4.gguf");
    expect(joined).toContain("--spec-draft-ngl all");
    expect(args).toContain("--cpu-moe");
    expect(args).not.toContain("--n-cpu-moe");
  });

  test("emits --ple, -ot per_layer_token_embd=CPU, --lazy-mode on and suppresses --no-mmap/--mlock", () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "tachyon-ple-cli-"));
    tempDirs.push(dir);
    const ngramFile = path.join(dir, "qwen4-engram-Q8_0.gguf");
    fs.writeFileSync(ngramFile, Buffer.alloc(16));

    // Passing explicit n-gram file path
    const argsFile = buildLlamaServerArgs(
      baseConfig({
        pleNgramPath: ngramFile,
        pleOffloadToCpu: true,
        lazyMode: "on",
        mlock: true,
        noMmap: true,
      })
    );
    expect(argsFile).toContain("--ple");
    expect(argsFile[argsFile.indexOf("--ple") + 1]).toBe(ngramFile);
    expect(argsFile).toContain("-ot");
    expect(argsFile[argsFile.indexOf("-ot") + 1]).toBe("per_layer_token_embd=CPU");
    expect(argsFile).toContain("--lazy-mode");
    expect(argsFile[argsFile.indexOf("--lazy-mode") + 1]).toBe("on");
    expect(argsFile).not.toContain("--mlock");
    expect(argsFile).not.toContain("--no-mmap");

    // Passing n-gram folder resolves files inside it
    const argsDir = buildLlamaServerArgs(
      baseConfig({
        pleNgramPath: dir,
        pleOffloadToCpu: true,
        lazyMode: "on",
      })
    );
    expect(argsDir[argsDir.indexOf("--ple") + 1]).toBe(ngramFile);
  });

  test("emits explicit reasoning mode, format, effort, budget, and no-reasoning-preserve flags", () => {
    const args = buildLlamaServerArgs(
      baseConfig({
        reasoningMode: "on",
        reasoningFormat: "deepseek-legacy",
        reasoningEffort: "high",
        reasoningBudget: 4096,
        reasoningPreserve: false,
      })
    );
    expect(args[args.indexOf("--reasoning") + 1]).toBe("on");
    expect(args[args.indexOf("--reasoning-format") + 1]).toBe("deepseek-legacy");
    expect(args[args.indexOf("--reasoning-effort") + 1]).toBe("high");
    expect(args[args.indexOf("--reasoning-budget") + 1]).toBe("4096");
    expect(args).toContain("--no-reasoning-preserve");

    const argsNone = buildLlamaServerArgs(
      baseConfig({
        reasoningMode: "off",
        reasoningFormat: "none",
      })
    );
    expect(argsNone[argsNone.indexOf("--reasoning") + 1]).toBe("off");
    expect(argsNone[argsNone.indexOf("--reasoning-format") + 1]).toBe("none");

    // Dense non-recurrent model emits --cache-reuse while hybrid recurrent suppresses it
    const denseArgs = buildLlamaServerArgs(
      baseConfig({ cachePrompt: true, cacheReuse: 256, cacheRamMiB: 4096 }),
      {
        id: "dense",
        name: "Dense",
        path: "C:\\models\\dense.gguf",
        directory: "C:\\models",
        architecture: "llama",
        isQwen4: false,
        quantType: "Q4_K_M",
        fileSizeBytes: 5e9,
        shardCount: 1,
        blockCount: 32,
        contextLength: 32768,
        embeddingLength: 4096,
        headCount: 32,
        headCountKv: 8,
        headDimK: 128,
        headDimV: 128,
        recurrentLayerCount: 0,
        fullAttentionLayerCount: 32,
        isMoe: false,
        expertCount: 0,
        expertUsedCount: 0,
        mtpEmbedded: false,
        nextnPredictLayers: 0,
        mtpTensorCount: 0,
        mtpSizeBytes: 0,
        perLayerAvgBytes: 1e8,
        moeExpertLayerBytes: 0,
        nonLayerBytes: 1e8,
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
      }
    );
    expect(denseArgs[denseArgs.indexOf("--cache-reuse") + 1]).toBe("256");

    const disabledCacheArgs = buildLlamaServerArgs(
      baseConfig({ cachePrompt: false, cacheReuse: 256 })
    );
    expect(disabledCacheArgs).toContain("--no-cache-prompt");
    expect(disabledCacheArgs).not.toContain("--cache-reuse");
  });

  test("auto-falls back to modelInfo.pleNgramPaths[0] when usesPleNgram && !pleEmbedded even if config.pleNgramPath is null", () => {
    const ngramFile = "D:\\models\\qwen4\\ngram\\Qwen4-ngram-Q8_0.gguf";
    const modelInfo = {
      id: "Qwen4-35B-A3B",
      name: "Qwen4-35B-A3B",
      path: "D:\\models\\qwen4\\Qwen4-35B-A3B.gguf",
      directory: "D:\\models\\qwen4",
      architecture: "qwen4exp",
      isQwen4: true,
      quantType: "IQ3_XXS",
      fileSizeBytes: 15e9,
      shardCount: 1,
      blockCount: 40,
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
      mtpTensorCount: 4,
      mtpSizeBytes: 5e8,
      perLayerAvgBytes: 3e8,
      moeExpertLayerBytes: 2e8,
      nonLayerBytes: 2e8,
      isSidecarMtpFile: false,
      sidecarMtpPaths: [],
      usesPleNgram: true,
      pleEmbedded: false,
      pleNgramSize: 3,
      pleSizeBytes: 0,
      isPleNgramFile: false,
      isMmprojFile: false,
      mmprojPaths: [],
      pleNgramPaths: [ngramFile],
      modifiedAt: Date.now(),
    } satisfies GgufModelInfo;

    const args = buildLlamaServerArgs(
      baseConfig({
        pleNgramPath: null,
        pleOffloadToCpu: false,
        lazyMode: "auto",
        mlock: true,
        noMmap: true,
      }),
      modelInfo
    );
    expect(args).toContain("--ple");
    expect(args[args.indexOf("--ple") + 1]).toBe(ngramFile);
    expect(args).toContain("-ot");
    expect(args[args.indexOf("-ot") + 1]).toBe("per_layer_token_embd=CPU");
    expect(args).toContain("--lazy-mode");
    expect(args[args.indexOf("--lazy-mode") + 1]).toBe("on");
    expect(args).not.toContain("--mlock");
    expect(args).not.toContain("--no-mmap");
  });

  test("does not pass another model's n-gram file to a model without PLE", () => {
    const foreignPle = "D:\\ML\\Strata\\Models\\models\\qwen4-35b-a3b\\ngram\\Qwen4-35B-A3B-ngram-Q8_0.gguf";
    const gemma = {
      id: "Gemma-4-E4B",
      name: "Gemma-4-E4B",
      path: "D:\\models\\gemma4\\Gemma-4-E4B.gguf",
      directory: "D:\\models\\gemma4",
      architecture: "gemma4",
      isQwen4: false,
      quantType: "Q4_K_M",
      fileSizeBytes: 4e9,
      shardCount: 1,
      blockCount: 42,
      contextLength: 131072,
      embeddingLength: 2048,
      headCount: 16,
      headCountKv: 4,
      headDimK: 128,
      headDimV: 128,
      recurrentLayerCount: 0,
      fullAttentionLayerCount: 42,
      isMoe: false,
      expertCount: 0,
      expertUsedCount: 0,
      mtpEmbedded: false,
      nextnPredictLayers: 0,
      mtpTensorCount: 0,
      mtpSizeBytes: 0,
      perLayerAvgBytes: 1e8,
      moeExpertLayerBytes: 0,
      nonLayerBytes: 1e8,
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
    } satisfies GgufModelInfo;

    const args = buildLlamaServerArgs(
      baseConfig({
        modelPath: gemma.path,
        pleNgramPath: foreignPle,
        pleOffloadToCpu: true,
        lazyMode: "on",
        mlock: false,
        noMmap: false,
      }),
      gemma
    );
    expect(args).not.toContain("--ple");
    expect(args).not.toContain("-ot");
    expect(args).not.toContain(foreignPle);
  });

  test("emits --mmproj from the launch config or the model directory fallback", () => {
    const mmproj = "D:\\models\\qwen4\\mmproj-Qwen4-BF16.gguf";
    const fromConfig = buildLlamaServerArgs(baseConfig({ mmprojPath: mmproj }));
    expect(fromConfig[fromConfig.indexOf("--mmproj") + 1]).toBe(mmproj);

    const fromModel = buildLlamaServerArgs(baseConfig({ mmprojPath: null }), {
      mmprojPaths: [mmproj],
    } as GgufModelInfo);
    expect(fromModel[fromModel.indexOf("--mmproj") + 1]).toBe(mmproj);
  });
});

describe("qwen4-server CLI flag generator", () => {
  test("emits qwen4-server flags and clamps MTP depth to 1-3", () => {
    const args = buildQwen4ServerArgs(
      baseConfig({
        engine: "qwen4-engine",
        mtpEnabled: true,
        mtpDraftNMax: 9,
        pleNgramPath: null,
        reasoningMode: "on",
      })
    );
    const joined = args.join(" ");
    expect(joined).toContain("-m C:\\models\\Qwen4-35B-A3B-Q4_K_M.gguf");
    expect(joined).toContain("--host 127.0.0.1");
    expect(joined).toContain("--alias qwen4-35b");
    expect(joined).toContain("-c 32768");
    expect(args).toContain("--no-ple");
    expect(args).toContain("--mtp");
    expect(args[args.indexOf("--mtp") + 1]).toBe("3");
    expect(joined).toContain("--reasoning on");
    expect(args).not.toContain("--n-cpu-moe");
    expect(args).not.toContain("--metrics");
    expect(args).not.toContain("-ngl");
  });

  test("passes a PLE file and disables MTP when requested", () => {
    const ple = "D:\\models\\qwen4\\ngram\\Qwen4-ngram-Q8_0.gguf";
    const args = buildQwen4ServerArgs(
      baseConfig({
        engine: "qwen4-engine",
        pleNgramPath: ple,
        mtpEnabled: false,
      })
    );
    expect(args[args.indexOf("--ple") + 1]).toBe(ple);
    expect(args).toContain("--no-mtp");
    expect(args).not.toContain("--mtp");
  });

  test("buildServerArgs follows the per-model engine", () => {
    const qwen = buildServerArgs(baseConfig({ engine: "qwen4-engine", pleNgramPath: null }));
    expect(qwen).toContain("--no-ple");
    expect(qwen).not.toContain("--metrics");

    const llama = buildServerArgs(baseConfig({ engine: "llama.cpp" }));
    expect(llama).toContain("--metrics");
    expect(llama).not.toContain("--no-ple");

    const omitted = buildServerArgs(baseConfig());
    expect(omitted).toContain("--metrics");
  });
});
