import { afterAll, describe, expect, test } from "bun:test";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import type { GgufModelInfo } from "../shared/types.ts";
import { closeDatabaseForTests, initDatabase } from "../server/src/db/database.ts";
import { BenchmarkAutoTuner } from "../server/src/optimizer/benchmark.ts";
import { LlamaServerManager } from "../server/src/runtime/process.ts";
import {
  computePowerTelemetry,
  parseTypeperfCsvRow,
  parseWindowsEnergyMeterHeader,
  parseWindowsEnergyMeterSample,
} from "../server/src/telemetry/collector.ts";

const GIB = 1024 * 1024 * 1024;
const MIB = 1024 * 1024;
const tempDirs: string[] = [];

afterAll(() => {
  closeDatabaseForTests();
  for (const d of tempDirs) {
    fs.rmSync(d, { recursive: true, force: true });
  }
});

function makeTestModel(modelPath: string): GgufModelInfo {
  return {
    id: "Test-Qwen4-9B",
    name: "Test Qwen4 9B",
    path: modelPath,
    directory: path.dirname(modelPath),
    architecture: "qwen4exp",
    isQwen4: true,
    quantType: "Q4_K_M",
    fileSizeBytes: 5.5 * GIB,
    shardCount: 1,
    blockCount: 37,
    contextLength: 65536,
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
    mtpSizeBytes: 380 * MIB,
    perLayerAvgBytes: 130 * MIB,
    moeExpertLayerBytes: 0,
    nonLayerBytes: 320 * MIB,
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

describe("CPU & Total Power Telemetry", () => {
  test("parses Windows Energy Meter CSV headers and avoids double-counting PP0/PP1/DRAM sub-domains", () => {
    const header =
      '"(PDH-CSV 4.0)","\\\\MARIUS-PC\\Energy Meter(RAPL_Package0_DRAM)\\Power","\\\\MARIUS-PC\\Energy Meter(RAPL_Package0_PKG)\\Power","\\\\MARIUS-PC\\Energy Meter(RAPL_Package0_PP0)\\Power","\\\\MARIUS-PC\\Energy Meter(RAPL_Package0_PP1)\\Power","\\\\MARIUS-PC\\Energy Meter(_Total)\\Power"';
    const colMap = parseWindowsEnergyMeterHeader(header);
    expect(colMap).not.toBeNull();
    expect(colMap!.pkgIndices).toEqual([2]);
    expect(colMap!.coreIndices).toEqual([3]);
    expect(colMap!.totalIndices).toEqual([5]);

    const row = '"12/08/2026 22:28:17.261","0.000000","147126.448324","134571.562718","0.000000","0.000000"';
    expect(parseTypeperfCsvRow(row).length).toBe(6);
    expect(parseWindowsEnergyMeterSample(row, colMap!)).toBe(147.1);

    expect(parseWindowsEnergyMeterSample("Exiting, please wait...", colMap!)).toBeNull();
    expect(parseWindowsEnergyMeterSample(header, colMap!)).toBeNull();
  });

  test("sums multi-socket CPU packages and falls back to core/total columns appropriately", () => {
    const multiPkgHeader =
      '"(PDH-CSV 4.0)","\\\\HOST\\Energy Meter(RAPL_Package0_PKG)\\Power","\\\\HOST\\Energy Meter(RAPL_Package1_PKG)\\Power","\\\\HOST\\Energy Meter(RAPL_Package0_PP0)\\Power"';
    const multiMap = parseWindowsEnergyMeterHeader(multiPkgHeader)!;
    expect(multiMap.pkgIndices).toEqual([1, 2]);
    const multiRow = '"12/08/2026 22:28:18.000","85250.0","91400.0","70000.0"';
    expect(parseWindowsEnergyMeterSample(multiRow, multiMap)).toBe(176.7);

    const coreOnlyHeader =
      '"(PDH-CSV 4.0)","\\\\HOST\\Energy Meter(RAPL_Package0_PP0)\\Power","\\\\HOST\\Energy Meter(_Total)\\Power"';
    const coreMap = parseWindowsEnergyMeterHeader(coreOnlyHeader)!;
    expect(coreMap.pkgIndices).toEqual([]);
    expect(coreMap.coreIndices).toEqual([1]);
    expect(parseWindowsEnergyMeterSample('"12/08/2026 22:28:18.000","42350.0","0.0"', coreMap)).toBe(42.4);

    const totalOnlyHeader = '"(PDH-CSV 4.0)","\\\\HOST\\Energy Meter(_Total)\\Power"';
    const totalMap = parseWindowsEnergyMeterHeader(totalOnlyHeader)!;
    expect(parseWindowsEnergyMeterSample('"12/08/2026 22:28:18.000","0.000000"', totalMap)).toBeNull();
    expect(parseWindowsEnergyMeterSample('"12/08/2026 22:28:18.000","55120.0"', totalMap)).toBe(55.1);
  });

  test("computes combined GPU+CPU total power, tok/W, gpuTokPerWatt, and Wh accumulators", () => {
    const combined = computePowerTelemetry({
      gpuPowerW: 200,
      gpuPowerLimitW: 300,
      cpuPowerW: 50,
      cpuPowerSource: "windows-emi",
      genTokPerSec: 125,
      sessionGpuEnergyWh: 1.2345,
      sessionCpuEnergyWh: 0.4567,
      sessionTotalEnergyWh: 1.6912,
    });
    expect(combined.totalMeasuredPowerW).toBe(250);
    expect(combined.tokPerWatt).toBe(0.5);
    expect(combined.gpuTokPerWatt).toBe(0.625);
    expect(combined.sessionGpuEnergyWh).toBe(1.235);
    expect(combined.sessionCpuEnergyWh).toBe(0.457);
    expect(combined.sessionTotalEnergyWh).toBe(1.691);

    const cpuOnly = computePowerTelemetry({
      gpuPowerW: null,
      gpuPowerLimitW: null,
      cpuPowerW: 65.4,
      cpuPowerSource: "rapl",
      genTokPerSec: 32.7,
      sessionGpuEnergyWh: 0,
      sessionCpuEnergyWh: 0.25,
      sessionTotalEnergyWh: 0.25,
    });
    expect(cpuOnly.totalMeasuredPowerW).toBe(65.4);
    expect(cpuOnly.tokPerWatt).toBe(0.5);
    expect(cpuOnly.gpuTokPerWatt).toBeNull();

    const none = computePowerTelemetry({
      gpuPowerW: null,
      gpuPowerLimitW: null,
      cpuPowerW: null,
      cpuPowerSource: "unavailable",
      genTokPerSec: 80,
      sessionGpuEnergyWh: 0,
      sessionCpuEnergyWh: 0,
      sessionTotalEnergyWh: 0,
    });
    expect(none.totalMeasuredPowerW).toBeNull();
    expect(none.tokPerWatt).toBeNull();
    expect(none.gpuTokPerWatt).toBeNull();
  });

  test("BenchmarkAutoTuner incorporates CPU power into low_power scoring and totals", async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "tachyon-pwr-bench-"));
    tempDirs.push(tmpDir);
    initDatabase(tmpDir);

    const modelPath = path.join(tmpDir, "Test-Qwen4-9B.gguf");
    fs.writeFileSync(modelPath, "GGUF");
    const model = makeTestModel(modelPath);

    const tuner = new BenchmarkAutoTuner();
    const hostManager = new LlamaServerManager();

    const result = await tuner.run({
      model,
      goal: "low_power",
      vramBudgetMode: "free",
      internalPort: 18999,
      hostManager,
      binaryPath: null,
      sampleGpuStats: () => ({ vramMiB: 6000, powerW: 100, cpuPowerW: 50, totalPowerW: 150 }),
      trialRunner: async (cfg) => {
        // Low-GPU / high-CPU candidate would win on GPU-only power (90W < 110W),
        // whereas MTP n=1 has much lower combined GPU+CPU power (110W + 15W = 125W vs 200W).
        const isLowestTotal = cfg.mtpEnabled && cfg.mtpDraftNMax === 1;
        return {
          generationTokPerSec: 100,
          promptTokPerSec: 500,
          ttftMs: 40,
          peakVramMiB: 6000,
          avgGpuPowerW: isLowestTotal ? 110 : 90,
          avgCpuPowerW: isLowestTotal ? 15 : 110,
          mtpAcceptanceRatePct: cfg.mtpEnabled ? 70 : null,
          mtpMeanAcceptedLen: cfg.mtpEnabled ? 2.2 : null,
        };
      },
    });

    expect(result.winnerId).toBe("mtp-n1");
    const winner = result.candidates.find((c) => c.id === result.winnerId)!;
    expect(winner.avgGpuPowerW).toBe(110);
    expect(winner.avgCpuPowerW).toBe(15);
    expect(winner.avgTotalPowerW).toBe(125);
    expect(winner.tokPerWatt).toBe(0.8);

    const control = result.candidates.find((c) => c.id === "mtp-off")!;
    expect(control.avgTotalPowerW).toBe(200);
    expect(control.tokPerWatt).toBe(0.5);
  });
});
