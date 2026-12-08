import { describe, expect, test } from "bun:test";
import type { HostLaunchConfig } from "../shared/types.ts";
import { buildLlamaServerArgs } from "../server/src/runtime/process.ts";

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
    reasoningFormat: "auto",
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
    expect(joined).toContain("--reasoning-format auto");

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
});
