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
  saveModelProfile,
} from "../server/src/db/database.ts";
import { createAppServer, type AppServerInstance } from "../server/src/index.ts";

let mockUpstream: ReturnType<typeof Bun.serve> | null = null;
let lastUpstreamChatBody: Record<string, unknown> | null = null;
let mockSlotNCtx = 4096;
let overflowAttempts = 0;
let appServer: AppServerInstance | null = null;
let tempRoot = "";
let modelFilePath = "";

function writeMinimalLlamaGguf(targetPath: string) {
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
  str("llama");
  str("token_embd.weight");
  u32(2);
  u64(32);
  u64(32);
  u32(0);
  u64(0);
  const head = Buffer.concat(chunks);
  const pad = (32 - (head.length % 32)) % 32;
  fs.writeFileSync(targetPath, Buffer.concat([head, Buffer.alloc(pad + 64)]));
}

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
  u64(4);

  str("general.architecture");
  u32(8);
  str("qwen4exp");

  str("qwen4exp.block_count");
  u32(4);
  u32(25);

  str("qwen4exp.nextn_predict_layers");
  u32(4);
  u32(1);

  str("qwen4exp.ple.ngram_size");
  u32(4);
  u32(4096);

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
  tempRoot = fs.mkdtempSync(path.join(os.tmpdir(), "tachyon-api-"));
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
      if (url.pathname === "/props") {
        return Response.json({
          default_generation_settings: { n_ctx: mockSlotNCtx },
        });
      }
      if (url.pathname === "/metrics") {
        return new Response(
          "llamacpp:prompt_tokens_total 10\nllamacpp:tokens_predicted_total 20\n",
          { headers: { "Content-Type": "text/plain" } }
        );
      }
      if (url.pathname === "/v1/chat/completions") {
        const body = (await req.json()) as {
          stream?: boolean;
          model?: string;
          messages?: Array<{ role?: string; content?: string }>;
        } & Record<string, unknown>;
        lastUpstreamChatBody = body;
        const wantsThinking = JSON.stringify(body.messages ?? []).includes("__THINK__");
        const wantsCached = JSON.stringify(body.messages ?? []).includes("__CACHED__");
        const wantsOverflow = JSON.stringify(body.messages ?? []).includes("__OVERFLOW__");

        if (wantsOverflow) {
          const msgLen = JSON.stringify(body.messages ?? []).length;
          if (msgLen > 900 && overflowAttempts === 0) {
            overflowAttempts += 1;
            return Response.json(
              {
                error: {
                  type: "exceed_context_size_error",
                  message: "request (3200 tokens) exceeds the available context size (2048 tokens), try increasing it",
                  n_prompt_tokens: 3200,
                  n_ctx: 2048,
                },
              },
              { status: 400 }
            );
          }
          return Response.json({
            id: "chatcmpl-recovered",
            object: "chat.completion",
            model: body.model ?? "Qwen4-Test-Q4_K_M",
            choices: [
              {
                index: 0,
                message: { role: "assistant", content: "Recovered cleanly!" },
                finish_reason: "stop",
              },
            ],
            usage: {
              prompt_tokens: 512,
              completion_tokens: 12,
              total_tokens: 524,
              prompt_tokens_details: { cached_tokens: 400 },
            },
            timings: { predicted_per_second: 145.0, prompt_n: 512, predicted_n: 12, cache_n: 400 },
          });
        }

        if (body.stream) {
          const enc = new TextEncoder();
          const stream = new ReadableStream({
            start(controller) {
              const frames = wantsThinking
                ? [
                    { choices: [{ index: 0, delta: { role: "assistant", content: null }, finish_reason: null }] },
                    { choices: [{ index: 0, delta: { reasoning_content: "Let me" }, finish_reason: null }] },
                    { choices: [{ index: 0, delta: { reasoning_content: " check." }, finish_reason: null }] },
                    { choices: [{ index: 0, delta: { content: "Answer" }, finish_reason: null }] },
                    { choices: [{ index: 0, delta: {}, finish_reason: "stop" }] },
                    {
                      choices: [],
                      usage: { prompt_tokens: 15, completion_tokens: 10, total_tokens: 25 },
                      timings: { predicted_per_second: 150, prompt_n: 15, predicted_n: 10 },
                    },
                  ]
                : wantsCached
                ? [
                    { choices: [{ delta: { content: "Cached Stream" } }] },
                    {
                      choices: [],
                      usage: {
                        prompt_tokens: 210,
                        completion_tokens: 6,
                        total_tokens: 216,
                        prompt_tokens_details: { cached_tokens: 185 },
                      },
                      timings: { predicted_per_second: 160, prompt_n: 210, predicted_n: 6, cache_n: 185 },
                    },
                  ]
                : [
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

        if (wantsThinking) {
          return Response.json({
            id: "chatcmpl-think",
            object: "chat.completion",
            model: body.model ?? "Qwen4-Test-Q4_K_M",
            choices: [
              {
                index: 0,
                message: {
                  role: "assistant",
                  content: "Answer",
                  reasoning_content: "Thought process.",
                },
                finish_reason: "stop",
              },
            ],
            usage: { prompt_tokens: 14, completion_tokens: 9, total_tokens: 23 },
            timings: { predicted_per_second: 135.0 },
          });
        }

        if (wantsCached) {
          return Response.json({
            id: "chatcmpl-cached",
            object: "chat.completion",
            model: body.model ?? "Qwen4-Test-Q4_K_M",
            choices: [{ index: 0, message: { role: "assistant", content: "Cached OK" }, finish_reason: "stop" }],
            usage: {
              prompt_tokens: 200,
              completion_tokens: 5,
              total_tokens: 205,
              prompt_tokens_details: { cached_tokens: 180 },
            },
            timings: { predicted_per_second: 155.0, prompt_n: 200, predicted_n: 5, cache_n: 180 },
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
      if (url.pathname === "/v1/messages/count_tokens") {
        return Response.json({ input_tokens: 9 });
      }
      if (url.pathname === "/v1/messages") {
        const body = (await req.json()) as { model?: string };
        return Response.json({
          id: "msg-test",
          type: "message",
          role: "assistant",
          model: body.model ?? "Qwen4-Test-Q4_K_M",
          content: [
            { type: "thinking", thinking: "Step 1" },
            { type: "text", text: "Done" },
          ],
          usage: { input_tokens: 6, output_tokens: 4 },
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

describe("Tachyon OpenAI API & Control Plane", () => {
  test("lists GGUF models via /v1/models and optimizes via /api/optimize", async () => {
    const modelsRes = await fetch(`${appServer!.url}/v1/models`);
    expect(modelsRes.status).toBe(200);
    const modelsJson = (await modelsRes.json()) as {
      object: string;
      data: Array<{
        id: string;
        capabilities: { reasoning: boolean; tool_calling: boolean };
        meta: {
          is_qwen4: boolean;
          mtp_supported: boolean;
          reasoning_supported: boolean;
          thinking_output_mode: string;
        };
      }>;
    };
    expect(modelsJson.object).toBe("list");
    expect(modelsJson.data.length).toBe(1);
    expect(modelsJson.data[0].id).toBe("Qwen4-Test-Q4_K_M");
    expect(modelsJson.data[0].capabilities.reasoning).toBe(true);
    expect(modelsJson.data[0].meta.is_qwen4).toBe(true);
    expect(modelsJson.data[0].meta.reasoning_supported).toBe(true);
    expect(modelsJson.data[0].meta.thinking_output_mode).toBe("both");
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

    // Loopback control plane stays usable so the local UI can load settings.
    const localStatus = await fetch(`${appServer!.url}/api/status`);
    expect(localStatus.status).toBe(200);
    const localJson = (await localStatus.json()) as HostStatusResponse;
    expect(localJson.settings.apiKey).toBe("secret-key-123");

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

  test("saves a per-model Qwen4 Engine choice and rejects it for other architectures", async () => {
    const optRes = await fetch(`${appServer!.url}/api/optimize`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        modelPath: modelFilePath,
        engine: "qwen4-engine",
        goal: "balanced",
        vramBudgetMode: "total",
      }),
    });
    expect(optRes.status).toBe(200);
    const opt = (await optRes.json()) as OptimizationResult;
    expect(opt.config.engine).toBe("qwen4-engine");
    expect(opt.config.mtpDraftNMax).toBeLessThanOrEqual(3);
    expect(opt.notes.join("\n")).toContain("Qwen4 Engine");

    const saveRes = await fetch(`${appServer!.url}/api/models/profile`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        modelPath: modelFilePath,
        config: { ...opt.config, modelAlias: "engine-switch" },
      }),
    });
    expect(saveRes.status).toBe(200);
    const listed = (await (await fetch(`${appServer!.url}/api/models`)).json()) as {
      models: GgufModelInfo[];
    };
    const saved = listed.models.find((m) => m.path === modelFilePath);
    expect(saved?.savedConfig?.engine).toBe("qwen4-engine");
    expect(saved?.savedConfig?.modelAlias).toBe("engine-switch");

    const statusRes = await fetch(`${appServer!.url}/api/status`);
    const status = (await statusRes.json()) as HostStatusResponse;
    expect(typeof status.runtime.qwen4EngineFound).toBe("boolean");

    const llamaPath = path.join(path.dirname(modelFilePath), "Llama-Test-Q4_K_M.gguf");
    writeMinimalLlamaGguf(llamaPath);
    const scanRes = await fetch(`${appServer!.url}/api/models/scan`, { method: "POST" });
    expect(scanRes.status).toBe(200);

    const startRes = await fetch(`${appServer!.url}/api/host/start`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        config: { ...opt.config, modelPath: llamaPath, engine: "qwen4-engine" },
      }),
    });
    expect(startRes.status).toBe(400);
    const startJson = (await startRes.json()) as { error?: string };
    expect(startJson.error ?? "").toContain("single-file Qwen4");

    fs.rmSync(llamaPath, { force: true });
    await fetch(`${appServer!.url}/api/models/profile?modelPath=${encodeURIComponent(modelFilePath)}`, {
      method: "DELETE",
    });
    const cleanup = await fetch(`${appServer!.url}/api/models/scan`, { method: "POST" });
    expect(cleanup.status).toBe(200);
    const after = (await cleanup.json()) as { models: GgufModelInfo[] };
    expect(after.models.some((m) => m.path === llamaPath)).toBe(false);
    expect(after.models.find((m) => m.path === modelFilePath)?.savedConfig).toBeNull();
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
    const db = new Database(path.join(tempRoot, "data", "tachyon.db"));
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
    expect(json.models[0].savedConfig?.reasoningMode).toBe("on");
    expect(json.models[0].savedConfig?.reasoningEffort).toBe("default");
    expect(json.models[0].savedConfig?.reasoningBudget).toBe(-1);
    expect(json.models[0].savedConfig?.reasoningPreserve).toBe(true);
  });

  test("emits thinking tokens cleanly in all thinkingOutputMode formats, normalizes inbound fields, and proxies /v1/messages", async () => {
    const parseSse = (raw: string) =>
      raw
        .split(/\r?\n/)
        .map((l) => l.trim())
        .filter((l) => l.startsWith("data:") && !l.endsWith("[DONE]"))
        .map((l) => JSON.parse(l.slice(5).trim()) as {
          choices?: Array<{
            delta?: { content?: string | null; reasoning_content?: string; reasoning?: string };
            finish_reason?: string | null;
          }>;
        });

    // 1. Default mode: "both" (non-streaming + streaming + inbound normalization)
    const inboundPayload = {
      model: "Qwen4-Test-Q4_K_M",
      messages: [
        { role: "user", content: "__THINK__ first" },
        { role: "assistant", content: "ok", reasoning: "prior thought" },
        { role: "user", content: "__THINK__ again" },
      ],
      reasoning: { effort: "medium", max_tokens: 1024 },
      enable_thinking: true,
      stream: false,
    };
    const nonStreamBoth = await fetch(`${appServer!.url}/v1/chat/completions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(inboundPayload),
    });
    expect(nonStreamBoth.status).toBe(200);
    const nonStreamBothJson = (await nonStreamBoth.json()) as {
      choices: Array<{ message: { content: string; reasoning_content?: string; reasoning?: string } }>;
    };
    expect(nonStreamBothJson.choices[0].message.reasoning_content).toBe("Thought process.");
    expect(nonStreamBothJson.choices[0].message.reasoning).toBe("Thought process.");
    expect(nonStreamBothJson.choices[0].message.content).toBe("Answer");

    // Verify inbound normalization forwarded Qwen4-safe effort & multi-turn reasoning_content
    expect((lastUpstreamChatBody?.messages as Array<{ reasoning_content?: string }>)[1].reasoning_content).toBe(
      "prior thought"
    );
    expect(lastUpstreamChatBody?.reasoning_effort).toBe("high");
    expect(lastUpstreamChatBody?.reasoning_budget_tokens).toBe(1024);
    expect(
      (lastUpstreamChatBody?.chat_template_kwargs as { enable_thinking?: boolean })?.enable_thinking
    ).toBe(true);

    const streamBothRes = await fetch(`${appServer!.url}/v1/chat/completions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...inboundPayload, stream: true }),
    });
    expect(streamBothRes.status).toBe(200);
    const bothFrames = parseSse(await streamBothRes.text());
    expect(bothFrames[0].choices?.[0].delta?.reasoning).toBeUndefined();
    expect(bothFrames[1].choices?.[0].delta?.reasoning_content).toBe("Let me");
    expect(bothFrames[1].choices?.[0].delta?.reasoning).toBe("Let me");
    expect(bothFrames[3].choices?.[0].delta?.content).toBe("Answer");
    expect(bothFrames[3].choices?.[0].delta?.reasoning).toBeUndefined();

    // 2. Mode: "reasoning" only
    await fetch(`${appServer!.url}/api/settings`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ thinkingOutputMode: "reasoning" }),
    });
    const streamReasonRes = await fetch(`${appServer!.url}/v1/chat/completions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: "Qwen4-Test-Q4_K_M", messages: [{ role: "user", content: "__THINK__" }], stream: true }),
    });
    const reasonFrames = parseSse(await streamReasonRes.text());
    expect(reasonFrames[1].choices?.[0].delta?.reasoning).toBe("Let me");
    expect(reasonFrames[1].choices?.[0].delta?.reasoning_content).toBeUndefined();

    // 3. Mode: "reasoning_content" only
    await fetch(`${appServer!.url}/api/settings`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ thinkingOutputMode: "reasoning_content" }),
    });
    const nonStreamRcRes = await fetch(`${appServer!.url}/v1/chat/completions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: "Qwen4-Test-Q4_K_M", messages: [{ role: "user", content: "__THINK__" }], stream: false }),
    });
    const rcJson = (await nonStreamRcRes.json()) as {
      choices: Array<{ message: { reasoning_content?: string; reasoning?: string } }>;
    };
    expect(rcJson.choices[0].message.reasoning_content).toBe("Thought process.");
    expect(rcJson.choices[0].message.reasoning).toBeUndefined();

    // 4. Mode: "inline_tags" (<think>...</think>\n inside content)
    await fetch(`${appServer!.url}/api/settings`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ thinkingOutputMode: "inline_tags" }),
    });
    const nonStreamInlineRes = await fetch(`${appServer!.url}/v1/chat/completions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: "Qwen4-Test-Q4_K_M", messages: [{ role: "user", content: "__THINK__" }], stream: false }),
    });
    const inlineJson = (await nonStreamInlineRes.json()) as {
      choices: Array<{ message: { content: string; reasoning_content?: string; reasoning?: string } }>;
    };
    expect(inlineJson.choices[0].message.content).toBe("<think>Thought process.</think>\nAnswer");
    expect(inlineJson.choices[0].message.reasoning_content).toBeUndefined();
    expect(inlineJson.choices[0].message.reasoning).toBeUndefined();

    const streamInlineRes = await fetch(`${appServer!.url}/v1/chat/completions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: "Qwen4-Test-Q4_K_M", messages: [{ role: "user", content: "__THINK__" }], stream: true }),
    });
    const inlineFrames = parseSse(await streamInlineRes.text());
    const joinedInline = inlineFrames
      .map((f) => f.choices?.[0]?.delta?.content ?? "")
      .join("");
    expect(joinedInline).toBe("<think>Let me check.</think>\nAnswer");

    // 5. Anthropic-style thinking object normalization on /v1/chat/completions
    const anthropicThinkRes = await fetch(`${appServer!.url}/v1/chat/completions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model: "Qwen4-Test-Q4_K_M",
        messages: [{ role: "user", content: "__THINK__" }],
        thinking: { type: "enabled", budget_tokens: 2048 },
        stream: false,
      }),
    });
    expect(anthropicThinkRes.status).toBe(200);
    expect(lastUpstreamChatBody?.thinking_budget_tokens).toBe(2048);
    expect(
      (lastUpstreamChatBody?.chat_template_kwargs as { enable_thinking?: boolean })?.enable_thinking
    ).toBe(true);

    // 6. Proxy /v1/messages cleanly
    const msgRes = await fetch(`${appServer!.url}/v1/messages`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: "Qwen4-Test-Q4_K_M", messages: [{ role: "user", content: "Hi" }] }),
    });
    expect(msgRes.status).toBe(200);
    const msgJson = (await msgRes.json()) as {
      type: string;
      content: Array<{ type: string; thinking?: string; text?: string }>;
    };
    expect(msgJson.type).toBe("message");
    expect(msgJson.content[0]).toEqual({ type: "thinking", thinking: "Step 1" });

    const countRes = await fetch(`${appServer!.url}/v1/messages/count_tokens`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: "Qwen4-Test-Q4_K_M", messages: [{ role: "user", content: "Hi" }] }),
    });
    expect(countRes.status).toBe(200);
    const countJson = (await countRes.json()) as { input_tokens: number };
    expect(countJson.input_tokens).toBe(9);

    // Restore default "both" mode
    await fetch(`${appServer!.url}/api/settings`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ thinkingOutputMode: "both" }),
    });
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

  test("reports cached prompt tokens from usage/timings and auto-sets cache_prompt: true", async () => {
    const beforeHist = (await (await fetch(`${appServer!.url}/api/telemetry/history`)).json()) as TelemetryHistoryResponse;
    const prevCached = beforeHist.totals.cachedTokens;

    const r1 = await fetch(`${appServer!.url}/v1/chat/completions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model: "Qwen4-Test-Q4_K_M",
        messages: [{ role: "user", content: "__CACHED__ non-stream" }],
        stream: false,
      }),
    });
    expect(r1.status).toBe(200);
    expect(r1.headers.get("X-Tachyon-Cached-Tokens")).toBe("180");
    expect(lastUpstreamChatBody?.cache_prompt).toBe(true);

    const r2 = await fetch(`${appServer!.url}/v1/chat/completions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model: "Qwen4-Test-Q4_K_M",
        messages: [{ role: "user", content: "__CACHED__ stream" }],
        stream: true,
      }),
    });
    expect(r2.status).toBe(200);
    await r2.text();

    const afterHist = (await (await fetch(`${appServer!.url}/api/telemetry/history`)).json()) as TelemetryHistoryResponse;
    expect(afterHist.totals.cachedTokens - prevCached).toBe(365); // 180 + 185
    expect(afterHist.recentRequests[0].cachedTokens).toBe(185);
    expect(afterHist.recentRequests[1].cachedTokens).toBe(180);
  });

  test("proactively compresses long contexts via anchor cache and recovers from HTTP 400 exceed_context_size_error", async () => {
    await fetch(`${appServer!.url}/api/settings`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        contextCompressionMode: "extractive",
        contextTriggerPct: 75,
        contextTargetPct: 50,
        contextPreserveRecentMessages: 4,
      }),
    });

    // Proactive compression with mockSlotNCtx = 2048
    mockSlotNCtx = 2048;
    const longMessages: Array<{ role: string; content: string }> = [
      { role: "system", content: "You are a systems engineer." },
    ];
    for (let i = 0; i < 8; i++) {
      longMessages.push({
        role: "user",
        content: `Turn ${i}: inspect src/worker_${i}.ts with detailed log output ` + "chunk ".repeat(60),
      });
      longMessages.push({
        role: "assistant",
        content: `Checked src/worker_${i}.ts successfully. ` + "summary ".repeat(45),
      });
    }

    const resProactive = await fetch(`${appServer!.url}/v1/chat/completions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model: "Qwen4-Test-Q4_K_M",
        messages: longMessages,
        stream: false,
      }),
    });
    expect(resProactive.status).toBe(200);
    expect(resProactive.headers.get("X-Tachyon-Context-Compressed")).toBe("true");
    expect((lastUpstreamChatBody?.messages as unknown[]).length).toBeLessThan(longMessages.length);

    // Reactive overflow recovery when upstream returns HTTP 400 exceed_context_size_error
    mockSlotNCtx = 65536; // bypass proactive trigger first so upstream returns 400 overflow
    overflowAttempts = 0;
    const hugeSinglePrompt = [
      { role: "system", content: "System." },
      { role: "user", content: "__OVERFLOW__ " + "word ".repeat(350) },
      { role: "assistant", content: "Middle step " + "data ".repeat(120) },
      { role: "user", content: "Now recover cleanly." },
    ];
    const resOverflow = await fetch(`${appServer!.url}/v1/chat/completions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model: "Qwen4-Test-Q4_K_M",
        messages: hugeSinglePrompt,
        stream: false,
      }),
    });
    expect(resOverflow.status).toBe(200);
    const overflowJson = (await resOverflow.json()) as {
      choices: Array<{ message: { content: string } }>;
    };
    expect(overflowJson.choices[0].message.content).toBe("Recovered cleanly!");
    expect(resOverflow.headers.get("X-Tachyon-Context-Compressed")).toBe("true");

    const hist = (await (await fetch(`${appServer!.url}/api/telemetry/history`)).json()) as TelemetryHistoryResponse;
    expect(hist.totals.contextCompressions).toBeGreaterThanOrEqual(2);
    expect(hist.totals.compressedTokensSaved).toBeGreaterThan(0);

    // Restore default settings
    mockSlotNCtx = 4096;
    await fetch(`${appServer!.url}/api/settings`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        contextCompressionMode: "hybrid",
        contextTriggerPct: 85,
        contextTargetPct: 65,
        contextPreserveRecentMessages: 8,
      }),
    });
  });

  test("reloads a saved profile when only the Windows drive-letter case differs", async () => {
    if (process.platform !== "win32") return;
    const modelsRes = await fetch(`${appServer!.url}/api/models`);
    const modelsJson = (await modelsRes.json()) as { models: GgufModelInfo[] };
    const saved = modelsJson.models[0]?.savedConfig;
    if (!saved) return;

    const alias = `case-fold-${Date.now()}`;
    saveModelProfile(modelFilePath, { ...saved, modelAlias: alias });
    const flipped = modelFilePath.replace(/^([A-Za-z]):/, (_m, drive: string) =>
      `${drive.toLowerCase() === drive ? drive.toUpperCase() : drive.toLowerCase()}:`
    );
    expect(flipped.toLowerCase()).toBe(modelFilePath.toLowerCase());
    expect(getModelProfile(flipped)?.config.modelAlias).toBe(alias);
    saveModelProfile(modelFilePath, saved);
  });

  test("normalizes OpenAI and Anthropic file attachments for llama-server", async () => {
    const notes = Buffer.from("# Hello from notes\n", "utf8").toString("base64");
    const res = await fetch(`${appServer!.url}/v1/chat/completions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model: "Qwen4-Test-Q4_K_M",
        messages: [
          {
            role: "user",
            content: [
              { type: "text", text: "Summarize the attachments" },
              {
                type: "file",
                file: {
                  filename: "notes.md",
                  file_data: `data:text/markdown;base64,${notes}`,
                },
              },
              {
                type: "image_url",
                image_url: { url: "data:image/png;base64,aaaa" },
              },
              {
                type: "image",
                source: { type: "base64", media_type: "image/jpeg", data: "bbbb" },
              },
            ],
          },
        ],
        stream: false,
      }),
    });
    expect(res.status).toBe(200);
    const content = (lastUpstreamChatBody?.messages as Array<{ content: unknown }>)[0].content as Array<{
      type: string;
      text?: string;
      image_url?: { url: string };
    }>;
    expect(content[0].type).toBe("text");
    expect(content[0].text).toContain("Summarize the attachments");
    expect(content[0].text).toContain('<file name="notes.md">');
    expect(content[0].text).toContain("# Hello from notes");
    expect(content[1]).toEqual({
      type: "image_url",
      image_url: { url: "data:image/png;base64,aaaa" },
    });
    expect(content[2]).toEqual({
      type: "image_url",
      image_url: { url: "data:image/jpeg;base64,bbbb" },
    });

    const textOnly = await fetch(`${appServer!.url}/v1/chat/completions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model: "Qwen4-Test-Q4_K_M",
        messages: [
          {
            role: "user",
            content: [
              {
                type: "document",
                title: "plain.txt",
                source: { type: "text", media_type: "text/plain", data: "line one" },
              },
            ],
          },
        ],
        stream: false,
      }),
    });
    expect(textOnly.status).toBe(200);
    const textContent = (lastUpstreamChatBody?.messages as Array<{ content: unknown }>)[0].content;
    expect(textContent).toBe('<file name="plain.txt">\nline one\n</file>');

    const video = await fetch(`${appServer!.url}/v1/chat/completions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model: "Qwen4-Test-Q4_K_M",
        messages: [
          {
            role: "user",
            content: [
              { type: "text", text: "What is in this clip?" },
              {
                type: "file",
                file: {
                  filename: "snatchr_x_2128246744014352562.mp4",
                  file_data: "data:video/mp4;base64,AAAA",
                },
              },
            ],
          },
        ],
        stream: false,
      }),
    });
    expect(video.status).toBe(200);
    const videoContent = (lastUpstreamChatBody?.messages as Array<{ content: unknown }>)[0]
      .content as Array<{ type: string; text?: string; video_url?: { url: string } }>;
    expect(videoContent[0].text).toBe("What is in this clip?");
    expect(videoContent[1]).toEqual({
      type: "video_url",
      video_url: { url: "data:video/mp4;base64,AAAA" },
    });
  });
});
