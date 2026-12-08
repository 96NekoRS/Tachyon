import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import { Database } from "bun:sqlite";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import type {
  BenchmarkStatus,
  GgufModelInfo,
  HostLaunchConfig,
  HostStatusResponse,
  OptimizationResult,
  PleNgramFileInfo,
  TelemetryHistoryResponse,
} from "../shared/types.ts";
import {
  closeDatabaseForTests,
  getModelProfile,
  initDatabase,
} from "../server/src/db/database.ts";
import { createAppServer, type AppServerInstance } from "../server/src/index.ts";

let mockUpstream: ReturnType<typeof Bun.serve> | null = null;
let appServer: AppServerInstance | null = null;
let tempRoot = "";
let modelFilePath = "";

function writeMinimalQwen4Gguf(targetPath: string) {
  const chunks: Buffer[] = [];
  const u32 = (n: number) => {
    const b = Buffer.allocUnsafe(4);
    b.writeUInt32LE(n, 0);
    chunks.push(b);
  };
  const u64 = (n: number) => {
    const b = Buffer.allocUnsafe(8);
    b.writeBigUInt64LE(BigInt(n), 0);
    chunks.push(b);
  };
  const str = (s: string) => {
    const buf = Buffer.from(s, "utf8");
    u64(buf.length);
    chunks.push(buf);
  };

  u32(0x46554747);
  u32(3);
  u64(2);
  u64(3);

  str("general.architecture");
  u32(8);
  str("qwen4exp");

  str("qwen4exp.block_count");
  u32(4);
  u32(25);

  str("qwen4exp.nextn_predict_layers");
  u32(4);
  u32(1);

  str("blk.0.attn_q.weight");
  u32(2);
  u64(1024);
  u64(1024);
  u32(12);
  u64(0);

  str("blk.24.nextn.eh_proj.weight");
  u32(2);
  u64(1024);
  u64(1024);
  u32(12);
  u64(2048);

  const head = Buffer.concat(chunks);
  const pad = (32 - (head.length % 32)) % 32;
  fs.writeFileSync(targetPath, Buffer.concat([head, Buffer.alloc(pad + 4096)]));
}

beforeAll(() => {
  tempRoot = fs.mkdtempSync(path.join(os.tmpdir(), "llama-host-api-"));
  const dataDir = path.join(tempRoot, "data");
  const modelsDir = path.join(tempRoot, "models");
  fs.mkdirSync(modelsDir, { recursive: true });
  modelFilePath = path.join(modelsDir, "Qwen4-Test-Q4_K_M.gguf");
  writeMinimalQwen4Gguf(modelFilePath);

  mockUpstream = Bun.serve({
    port: 0,
    hostname: "127.0.0.1",
    async fetch(req) {
      const url = new URL(req.url);
      if (url.pathname === "/health") {
        return Response.json({ status: "ok" });
      }
      if (url.pathname === "/metrics") {
        return new Response(
          "llamacpp:prompt_tokens_total 10\nllamacpp:tokens_predicted_total 20\n",
          { headers: { "Content-Type": "text/plain" } }
        );
      }
      if (url.pathname === "/v1/chat/completions") {
        const body = (await req.json()) as { stream?: boolean; model?: string };
        if (body.stream) {
          const enc = new TextEncoder();
          const stream = new ReadableStream({
            start(controller) {
              const frames = [
                { choices: [{ delta: { content: "Hello" } }] },
                { choices: [{ delta: { content: " Qwen4" } }] },
                {
                  choices: [{ delta: {} }],
                  usage: { prompt_tokens: 12, completion_tokens: 8, total_tokens: 20 },
                  timings: { predicted_per_second: 142.5, prompt_n: 12, predicted_n: 8 },
                },
              ];
              for (const f of frames) {
                controller.enqueue(enc.encode(`data: ${JSON.stringify(f)}\n\n`));
              }
              controller.enqueue(enc.encode("data: [DONE]\n\n"));
              controller.close();
            },
          });
          return new Response(stream, {
            headers: { "Content-Type": "text/event-stream" },
          });
        }

        return Response.json({
          id: "chatcmpl-test",
          object: "chat.completion",
          model: body.model ?? "Qwen4-Test-Q4_K_M",
          choices: [{ index: 0, message: { role: "assistant", content: "OK" }, finish_reason: "stop" }],
          usage: { prompt_tokens: 10, completion_tokens: 5, total_tokens: 15 },
          timings: { predicted_per_second: 120.0 },
        });
      }
      return new Response("Not Found", { status: 404 });
    },
  });

  appServer = createAppServer({
    port: 0,
    dataDir,
    modelDirs: [modelsDir],
    mockUpstreamUrl: `http://127.0.0.1:${mockUpstream.port}`,
    disableTelemetry: true,
    trialRunner: async (cfg) => {
      const speed = cfg.mtpEnabled ? 110 + cfg.mtpDraftNMax * 12 : 85;
      return {
        generationTokPerSec: speed,
        promptTokPerSec: 950,
        ttftMs: 42,
        peakVramMiB: 6400,
        avgGpuPowerW: 190,
        mtpAcceptanceRatePct: cfg.mtpEnabled ? 78.5 : null,
        mtpMeanAcceptedLen: cfg.mtpEnabled ? 2.5 : null,
      };
    },
  });
});

afterAll(async () => {
  if (appServer) await appServer.stop();
  if (mockUpstream) mockUpstream.stop(true);
  closeDatabaseForTests();
  if (tempRoot) fs.rmSync(tempRoot, { recursive: true, force: true });
});

describe("llama-host OpenAI API & Control Plane", () => {
  test("lists GGUF models via /v1/models and optimizes via /api/optimize", async () => {
    const modelsRes = await fetch(`${appServer!.url}/v1/models`);
    expect(modelsRes.status).toBe(200);
    const modelsJson = (await modelsRes.json()) as {
      object: string;
      data: Array<{ id: string; meta: { is_qwen4: boolean; mtp_supported: boolean } }>;
    };
    expect(modelsJson.object).toBe("list");
    expect(modelsJson.data.length).toBe(1);
    expect(modelsJson.data[0].id).toBe("Qwen4-Test-Q4_K_M");
    expect(modelsJson.data[0].meta.is_qwen4).toBe(true);
    expect(modelsJson.data[0].meta.mtp_supported).toBe(true);

    const optRes = await fetch(`${appServer!.url}/api/optimize`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        modelPath: modelFilePath,
        goal: "max_speed",
        vramBudgetMode: "total",
      }),
    });
    expect(optRes.status).toBe(200);
    const opt = (await optRes.json()) as OptimizationResult;
    expect(opt.config.mtpEnabled).toBe(true);
    expect(opt.config.mtpDraftNMax).toBe(3);
  });

  test("handles non-streaming and streaming SSE chat completions and persists token totals in SQLite", async () => {
    // Non-streaming
    const res1 = await fetch(`${appServer!.url}/v1/chat/completions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model: "Qwen4-Test-Q4_K_M",
        messages: [{ role: "user", content: "Hi" }],
        stream: false,
      }),
    });
    expect(res1.status).toBe(200);
    const j1 = (await res1.json()) as { choices: Array<{ message: { content: string } }> };
    expect(j1.choices[0].message.content).toBe("OK");

    // Streaming SSE
    const res2 = await fetch(`${appServer!.url}/v1/chat/completions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model: "Qwen4-Test-Q4_K_M",
        messages: [{ role: "user", content: "Stream test" }],
        stream: true,
      }),
    });
    expect(res2.status).toBe(200);
    const sseText = await res2.text();
    expect(sseText).toContain("Hello");
    expect(sseText).toContain("Qwen4");
    expect(sseText).toContain("[DONE]");

    const histRes = await fetch(`${appServer!.url}/api/telemetry/history`);
    expect(histRes.status).toBe(200);
    const hist = (await histRes.json()) as TelemetryHistoryResponse;
    expect(hist.totals.totalRequests).toBe(2);
    expect(hist.totals.promptTokens).toBe(22); // 10 + 12
    expect(hist.totals.completionTokens).toBe(13); // 5 + 8
    expect(hist.totals.totalTokens).toBe(35);
    expect(hist.recentRequests.length).toBe(2);
  });

  test("enforces optional OpenAI Bearer API key when configured", async () => {
    await fetch(`${appServer!.url}/api/settings`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ apiKey: "secret-key-123" }),
    });

    const denied = await fetch(`${appServer!.url}/v1/models`);
    expect(denied.status).toBe(401);

    const allowed = await fetch(`${appServer!.url}/v1/models`, {
      headers: { Authorization: "Bearer secret-key-123" },
    });
    expect(allowed.status).toBe(200);

    // Clear API key
    await fetch(`${appServer!.url}/api/settings`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ apiKey: "" }),
    });
  });

  test("runs empirical benchmark auto-tuner and selects highest scoring MTP config", async () => {
    const res = await fetch(`${appServer!.url}/api/benchmark/start`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        modelPath: modelFilePath,
        goal: "max_speed",
        wait: true,
      }),
    });
    expect(res.status).toBe(200);
    const bench = (await res.json()) as BenchmarkStatus;
    expect(bench.running).toBe(false);
    expect(bench.candidates.length).toBeGreaterThanOrEqual(4);
    expect(bench.winnerId).toBe("mtp-n4");

    const statusRes = await fetch(`${appServer!.url}/api/status`);
    expect(statusRes.status).toBe(200);
    const st = (await statusRes.json()) as HostStatusResponse;
    expect(st.cuda.platform).toBe(process.platform);
  });

  test("saves, reloads from SQLite, and deletes per-model settings without launching llama-server", async () => {
    const optRes = await fetch(`${appServer!.url}/api/optimize`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        modelPath: modelFilePath,
        goal: "balanced",
        vramBudgetMode: "total",
      }),
    });
    expect(optRes.status).toBe(200);
    const opt = (await optRes.json()) as OptimizationResult;

    const customConfig: HostLaunchConfig = {
      ...opt.config,
      ctxSize: 16384,
      mtpDraftNMax: 4,
      modelAlias: "custom-qwen4",
      extraArgs: ["--no-warmup"],
    };

    const saveRes = await fetch(`${appServer!.url}/api/models/profile`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ modelPath: modelFilePath, config: customConfig }),
    });
    expect(saveRes.status).toBe(200);
    const saveJson = (await saveRes.json()) as {
      saved: boolean;
      updatedAt: number;
      models: GgufModelInfo[];
    };
    expect(saveJson.saved).toBe(true);
    expect(saveJson.updatedAt).toBeGreaterThan(0);

    // GET /api/models immediately returns hydrated savedConfig without disk rescan
    const listRes = await fetch(`${appServer!.url}/api/models`);
    expect(listRes.status).toBe(200);
    const listJson = (await listRes.json()) as { models: GgufModelInfo[] };
    expect(listJson.models[0].savedConfig?.ctxSize).toBe(16384);
    expect(listJson.models[0].savedConfig?.mtpDraftNMax).toBe(4);
    expect(listJson.models[0].savedConfig?.modelAlias).toBe("custom-qwen4");
    expect(listJson.models[0].savedConfig?.extraArgs).toEqual(["--no-warmup"]);
    expect(listJson.models[0].savedProfileUpdatedAt).toBe(saveJson.updatedAt);

    // Reopening SQLite retains saved profile
    const dataDir = path.join(tempRoot, "data");
    closeDatabaseForTests();
    initDatabase(dataDir);
    const persisted = getModelProfile(modelFilePath);
    expect(persisted?.config.ctxSize).toBe(16384);
    expect(persisted?.config.mtpDraftNMax).toBe(4);
    expect(persisted?.config.modelAlias).toBe("custom-qwen4");
    expect(persisted?.config.extraArgs).toEqual(["--no-warmup"]);

    // DELETE /api/models/profile removes savedConfig cleanly
    const delRes = await fetch(
      `${appServer!.url}/api/models/profile?modelPath=${encodeURIComponent(modelFilePath)}`,
      { method: "DELETE" }
    );
    expect(delRes.status).toBe(200);
    const delJson = (await delRes.json()) as {
      deleted: boolean;
      models: GgufModelInfo[];
    };
    expect(delJson.deleted).toBe(true);
    expect(delJson.models[0].savedConfig).toBeNull();

    const listAfterDel = await fetch(`${appServer!.url}/api/models`);
    const listAfterJson = (await listAfterDel.json()) as { models: GgufModelInfo[] };
    expect(listAfterJson.models[0].savedConfig).toBeNull();
    expect(listAfterJson.models[0].savedProfileUpdatedAt).toBeNull();
  });

  test("discovers n-gram folder GGUFs, configures --ple with disk streaming, and saves --ple profile", async () => {
    const ngramDir = path.join(tempRoot, "ngram");
    fs.mkdirSync(ngramDir, { recursive: true });
    const ngramPath = path.join(ngramDir, "Qwen4-Test-engram-Q8_0.gguf");

    // Minimal valid GGUF containing per_layer_token_embd.weight
    const chunks: Buffer[] = [];
    const u32 = (n: number) => {
      const b = Buffer.allocUnsafe(4);
      b.writeUInt32LE(n, 0);
      chunks.push(b);
    };
    const u64 = (n: number) => {
      const b = Buffer.allocUnsafe(8);
      b.writeBigUInt64LE(BigInt(n), 0);
      chunks.push(b);
    };
    const str = (s: string) => {
      const buf = Buffer.from(s, "utf8");
      u64(buf.length);
      chunks.push(buf);
    };
    u32(0x46554747);
    u32(3);
    u64(1);
    u64(1);
    str("general.architecture");
    u32(8);
    str("qwen4exp");
    str("per_layer_token_embd.weight");
    u32(2);
    u64(256);
    u64(1000);
    u32(8);
    u64(0);
    const head = Buffer.concat(chunks);
    const pad = (32 - (head.length % 32)) % 32;
    fs.writeFileSync(ngramPath, Buffer.concat([head, Buffer.alloc(pad + 65536)]));

    const putSettings = await fetch(`${appServer!.url}/api/settings`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ngramDirs: [ngramDir] }),
    });
    expect(putSettings.status).toBe(200);

    const modelsRes = await fetch(`${appServer!.url}/api/models`);
    expect(modelsRes.status).toBe(200);
    const modelsJson = (await modelsRes.json()) as {
      models: GgufModelInfo[];
      ngramFiles: PleNgramFileInfo[];
      ngramDirs: string[];
    };
    expect(modelsJson.ngramDirs).toContain(path.resolve(ngramDir));
    expect(modelsJson.ngramFiles.length).toBe(1);
    expect(modelsJson.ngramFiles[0].path).toBe(path.resolve(ngramPath));
    expect(modelsJson.models.length).toBe(1);
    expect(modelsJson.models[0].pleNgramPaths).toContain(path.resolve(ngramPath));

    const optRes = await fetch(`${appServer!.url}/api/optimize`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        modelPath: modelFilePath,
        goal: "balanced",
        vramBudgetMode: "total",
        pleNgramPath: ngramPath,
      }),
    });
    expect(optRes.status).toBe(200);
    const opt = (await optRes.json()) as OptimizationResult;
    expect(opt.config.pleNgramPath).toBe(ngramPath);
    expect(opt.config.pleOffloadToCpu).toBe(true);
    expect(opt.config.lazyMode).toBe("on");
    expect(opt.config.mlock).toBe(false);
    expect(opt.config.noMmap).toBe(false);
    expect(opt.vram.pleDiskStreamedMiB).toBe(Math.round(fs.statSync(ngramPath).size / (1024 * 1024)));

    const saveRes = await fetch(`${appServer!.url}/api/models/profile`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ modelPath: modelFilePath, config: opt.config }),
    });
    expect(saveRes.status).toBe(200);
    const savedProfile = getModelProfile(modelFilePath);
    expect(savedProfile?.config.pleNgramPath).toBe(ngramPath);
    expect(savedProfile?.config.pleOffloadToCpu).toBe(true);
    expect(savedProfile?.config.lazyMode).toBe("on");
  });

  test("auto-hydrates legacy saved profile without pleNgramPath from <modelDir>/ngram/", async () => {
    const modelsDir = path.dirname(modelFilePath);
    const localNgramDir = path.join(modelsDir, "ngram");
    fs.mkdirSync(localNgramDir, { recursive: true });
    const localNgramPath = path.join(localNgramDir, "Qwen4-Test-local-ngram-Q8_0.gguf");
    fs.writeFileSync(localNgramPath, Buffer.alloc(1024));

    // Write a legacy model_profiles JSON row lacking pleNgramPath / lazyMode / pleOffloadToCpu
    const legacyConfig = {
      modelPath: modelFilePath,
      modelAlias: "legacy-qwen4",
      port: 8081,
      gpuLayers: "all",
      moeOffloadMode: "partial",
      nCpuMoe: 10,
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
      fitMode: "on",
      fitTargetMiB: 1024,
      mtpEnabled: true,
      mtpDraftNMax: 3,
      mtpDraftNMin: 0,
      mtpDraftPMin: null,
      mtpSampling: "probabilistic",
      mtpBackendSampling: true,
      mtpSidecarPath: null,
      mtpDraftGpuLayers: "all",
      jinja: true,
      reasoningFormat: "auto",
      extraArgs: [],
    };
    const db = new Database(path.join(tempRoot, "data", "llama-host.db"));
    db.query(
      "INSERT OR REPLACE INTO model_profiles (model_path, config_json, benchmark_json, updated_at) VALUES (?, ?, NULL, ?)"
    ).run(path.resolve(modelFilePath), JSON.stringify(legacyConfig), Date.now());
    db.close();

    // Rescan with empty ngramDirs; local <modelDir>/ngram/ must still be discovered & auto-hydrated
    await fetch(`${appServer!.url}/api/models/scan`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ngramDirs: [] }),
    });

    const res = await fetch(`${appServer!.url}/api/models`);
    expect(res.status).toBe(200);
    const json = (await res.json()) as {
      models: GgufModelInfo[];
      ngramFiles: PleNgramFileInfo[];
    };
    expect(json.models[0].pleNgramPaths[0]).toBe(path.resolve(localNgramPath));
    expect(json.models[0].savedConfig?.pleNgramPath).toBe(path.resolve(localNgramPath));
    expect(json.models[0].savedConfig?.pleOffloadToCpu).toBe(true);
    expect(json.models[0].savedConfig?.lazyMode).toBe("on");
  });

  test("exposes saved modelAlias consistently in GET /v1/models and GET /v1/models/:id", async () => {
    const modelsRes = await fetch(`${appServer!.url}/api/models`);
    const modelsJson = (await modelsRes.json()) as { models: GgufModelInfo[] };
    const saved = modelsJson.models[0].savedConfig!;
    await fetch(`${appServer!.url}/api/models/profile`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        modelPath: modelFilePath,
        config: { ...saved, modelAlias: "harness-qwen4-alias" },
      }),
    });

    const v1List = await fetch(`${appServer!.url}/v1/models`);
    expect(v1List.status).toBe(200);
    const v1Json = (await v1List.json()) as { data: Array<{ id: string }> };
    expect(v1Json.data[0].id).toBe("harness-qwen4-alias");

    const v1Single = await fetch(`${appServer!.url}/v1/models/harness-qwen4-alias`);
    expect(v1Single.status).toBe(200);
    const singleJson = (await v1Single.json()) as { id: string };
    expect(singleJson.id).toBe("harness-qwen4-alias");
  });
});
