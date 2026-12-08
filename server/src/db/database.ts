import path from "node:path";
import fs from "node:fs";
import { Database } from "bun:sqlite";
import type {
  AppSettings,
  BenchmarkCandidateResult,
  HostLaunchConfig,
  RequestLogEntry,
  ThinkingOutputMode,
  TokenTotals,
} from "../../../shared/types.ts";
import {
  getDataDir,
  getDefaultModelsDir,
  getDefaultNgramDir,
  getEnvHostPort,
  getEnvInternalPort,
} from "../config.ts";

let db: Database | null = null;
let currentDbPath: string | null = null;

const VALID_THINKING_OUTPUT_MODES = new Set<ThinkingOutputMode>([
  "both",
  "reasoning_content",
  "reasoning",
  "inline_tags",
]);

function normalizeThinkingOutputMode(
  val: unknown,
  fallback: ThinkingOutputMode = "both"
): ThinkingOutputMode {
  return typeof val === "string" && VALID_THINKING_OUTPUT_MODES.has(val as ThinkingOutputMode)
    ? (val as ThinkingOutputMode)
    : fallback;
}

function defaultSettings(): AppSettings {
  return {
    modelDirs: [getDefaultModelsDir()],
    ngramDirs: [getDefaultNgramDir()],
    customLlamaServerPath: process.env.LLAMA_SERVER_PATH || null,
    hostPort: getEnvHostPort() ?? 8080,
    internalPort: getEnvInternalPort() ?? 8081,
    apiKey: process.env.LLAMA_HOST_API_KEY ?? "",
    lastModelPath: null,
    autoOptimizeVramMode: "free",
    autoOptimizeHeadroomMiB: 1024,
    thinkingOutputMode: "both",
  };
}

export function initDatabase(customDataDir?: string): Database {
  const dir = customDataDir ? path.resolve(customDataDir) : getDataDir();
  fs.mkdirSync(dir, { recursive: true });
  const targetPath = path.join(dir, "llama-host.db");

  if (db && currentDbPath === targetPath) {
    return db;
  }

  if (db) {
    db.close();
    db = null;
  }

  const instance = new Database(targetPath, { create: true });
  instance.exec("PRAGMA journal_mode = WAL;");
  instance.exec("PRAGMA busy_timeout = 3000;");

  instance.exec(`
    CREATE TABLE IF NOT EXISTS kv_settings (
      key TEXT PRIMARY KEY,
      value TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS token_totals (
      id INTEGER PRIMARY KEY CHECK (id = 1),
      prompt_tokens INTEGER NOT NULL DEFAULT 0,
      completion_tokens INTEGER NOT NULL DEFAULT 0,
      total_tokens INTEGER NOT NULL DEFAULT 0,
      total_requests INTEGER NOT NULL DEFAULT 0,
      updated_at INTEGER NOT NULL DEFAULT 0
    );

    CREATE TABLE IF NOT EXISTS request_logs (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      timestamp INTEGER NOT NULL,
      endpoint TEXT NOT NULL,
      model TEXT NOT NULL,
      prompt_tokens INTEGER NOT NULL DEFAULT 0,
      completion_tokens INTEGER NOT NULL DEFAULT 0,
      total_tokens INTEGER NOT NULL DEFAULT 0,
      duration_ms REAL NOT NULL DEFAULT 0,
      ttft_ms REAL,
      tokens_per_sec REAL,
      stream INTEGER NOT NULL DEFAULT 0,
      status INTEGER NOT NULL DEFAULT 200
    );

    CREATE TABLE IF NOT EXISTS model_profiles (
      model_path TEXT PRIMARY KEY,
      config_json TEXT NOT NULL,
      benchmark_json TEXT,
      updated_at INTEGER NOT NULL
    );
  `);

  instance
    .query(
      "INSERT OR IGNORE INTO token_totals (id, prompt_tokens, completion_tokens, total_tokens, total_requests, updated_at) VALUES (1, 0, 0, 0, 0, ?)"
    )
    .run(Date.now());

  db = instance;
  currentDbPath = targetPath;
  return db;
}

function getDb(): Database {
  return db ?? initDatabase();
}

export function closeDatabaseForTests(): void {
  if (db) {
    db.close();
    db = null;
    currentDbPath = null;
  }
}

export function getSettings(): AppSettings {
  const database = getDb();
  const defaults = defaultSettings();
  const row = database
    .query("SELECT value FROM kv_settings WHERE key = 'app_settings'")
    .get() as { value: string } | null;

  let merged = defaults;
  if (row?.value) {
    try {
      const parsed = JSON.parse(row.value) as Partial<AppSettings>;
      merged = {
        ...defaults,
        ...parsed,
        modelDirs:
          Array.isArray(parsed.modelDirs) && parsed.modelDirs.length > 0
            ? parsed.modelDirs
            : defaults.modelDirs,
        ngramDirs: Array.isArray(parsed.ngramDirs)
          ? parsed.ngramDirs
          : defaults.ngramDirs,
        thinkingOutputMode: normalizeThinkingOutputMode(
          parsed.thinkingOutputMode,
          defaults.thinkingOutputMode
        ),
      };
    } catch {
      merged = defaults;
    }
  }

  // Env vars take explicit runtime precedence when provided
  const envHostPort = getEnvHostPort();
  if (envHostPort !== null) merged.hostPort = envHostPort;
  const envInternalPort = getEnvInternalPort();
  if (envInternalPort !== null) merged.internalPort = envInternalPort;
  if (process.env.LLAMA_HOST_API_KEY !== undefined) {
    merged.apiKey = process.env.LLAMA_HOST_API_KEY;
  }

  return merged;
}

export function updateSettings(patch: Partial<AppSettings>): AppSettings {
  const database = getDb();
  const current = getSettings();
  const next: AppSettings = {
    ...current,
    ...patch,
    modelDirs:
      patch.modelDirs !== undefined
        ? patch.modelDirs.map((d) => path.resolve(d)).filter(Boolean)
        : current.modelDirs,
    ngramDirs:
      patch.ngramDirs !== undefined
        ? patch.ngramDirs.map((d) => path.resolve(d)).filter(Boolean)
        : current.ngramDirs,
    thinkingOutputMode:
      patch.thinkingOutputMode !== undefined
        ? normalizeThinkingOutputMode(patch.thinkingOutputMode, current.thinkingOutputMode)
        : current.thinkingOutputMode,
  };
  if (next.modelDirs.length === 0) {
    next.modelDirs = [getDefaultModelsDir()];
  }

  database
    .query(
      "INSERT INTO kv_settings (key, value) VALUES ('app_settings', ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value"
    )
    .run(JSON.stringify(next));

  return next;
}

export function recordRequestUsage(entry: {
  timestamp?: number;
  endpoint: string;
  model: string;
  promptTokens: number;
  completionTokens: number;
  totalTokens?: number;
  durationMs: number;
  ttftMs: number | null;
  tokensPerSec: number | null;
  stream: boolean;
  status: number;
}): TokenTotals {
  const database = getDb();
  const ts = entry.timestamp ?? Date.now();
  const promptTokens = Math.max(0, Math.round(entry.promptTokens || 0));
  const completionTokens = Math.max(0, Math.round(entry.completionTokens || 0));
  const totalTokens = Math.max(
    promptTokens + completionTokens,
    Math.round(entry.totalTokens ?? promptTokens + completionTokens)
  );

  const tx = database.transaction(() => {
    database
      .query(
        `UPDATE token_totals
         SET prompt_tokens = prompt_tokens + ?,
             completion_tokens = completion_tokens + ?,
             total_tokens = total_tokens + ?,
             total_requests = total_requests + 1,
             updated_at = ?
         WHERE id = 1`
      )
      .run(promptTokens, completionTokens, totalTokens, ts);

    database
      .query(
        `INSERT INTO request_logs
         (timestamp, endpoint, model, prompt_tokens, completion_tokens, total_tokens, duration_ms, ttft_ms, tokens_per_sec, stream, status)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
      )
      .run(
        ts,
        entry.endpoint,
        entry.model,
        promptTokens,
        completionTokens,
        totalTokens,
        Math.round(entry.durationMs * 10) / 10,
        entry.ttftMs !== null ? Math.round(entry.ttftMs * 10) / 10 : null,
        entry.tokensPerSec !== null ? Math.round(entry.tokensPerSec * 100) / 100 : null,
        entry.stream ? 1 : 0,
        entry.status
      );

    database
      .query(
        `DELETE FROM request_logs
         WHERE id NOT IN (SELECT id FROM request_logs ORDER BY id DESC LIMIT 200)`
      )
      .run();
  });

  tx();
  return getTokenTotals();
}

export function getTokenTotals(): TokenTotals {
  const database = getDb();
  const row = database
    .query(
      "SELECT prompt_tokens, completion_tokens, total_tokens, total_requests, updated_at FROM token_totals WHERE id = 1"
    )
    .get() as {
    prompt_tokens: number;
    completion_tokens: number;
    total_tokens: number;
    total_requests: number;
    updated_at: number;
  } | null;

  return {
    promptTokens: row?.prompt_tokens ?? 0,
    completionTokens: row?.completion_tokens ?? 0,
    totalTokens: row?.total_tokens ?? 0,
    totalRequests: row?.total_requests ?? 0,
    updatedAt: row?.updated_at ?? 0,
  };
}

export function getRecentRequests(limit = 50): RequestLogEntry[] {
  const database = getDb();
  const rows = database
    .query(
      `SELECT id, timestamp, endpoint, model, prompt_tokens, completion_tokens, total_tokens, duration_ms, ttft_ms, tokens_per_sec, stream, status
       FROM request_logs
       ORDER BY id DESC
       LIMIT ?`
    )
    .all(limit) as Array<{
    id: number;
    timestamp: number;
    endpoint: string;
    model: string;
    prompt_tokens: number;
    completion_tokens: number;
    total_tokens: number;
    duration_ms: number;
    ttft_ms: number | null;
    tokens_per_sec: number | null;
    stream: number;
    status: number;
  }>;

  return rows.map((r) => ({
    id: r.id,
    timestamp: r.timestamp,
    endpoint: r.endpoint,
    model: r.model,
    promptTokens: r.prompt_tokens,
    completionTokens: r.completion_tokens,
    totalTokens: r.total_tokens,
    durationMs: r.duration_ms,
    ttftMs: r.ttft_ms,
    tokensPerSec: r.tokens_per_sec,
    stream: r.stream === 1,
    status: r.status,
  }));
}

export function saveModelProfile(
  modelPath: string,
  config: HostLaunchConfig,
  benchmarkResults?: BenchmarkCandidateResult[] | null
): {
  config: HostLaunchConfig;
  benchmark: BenchmarkCandidateResult[] | null;
  updatedAt: number;
} {
  const database = getDb();
  const normalized = path.resolve(modelPath);
  const existing = getModelProfile(normalized);
  const finalBenchmark =
    benchmarkResults !== undefined ? benchmarkResults ?? null : existing?.benchmark ?? null;
  const benchJson = finalBenchmark ? JSON.stringify(finalBenchmark) : null;
  const updatedAt = Date.now();

  database
    .query(
      `INSERT INTO model_profiles (model_path, config_json, benchmark_json, updated_at)
       VALUES (?, ?, ?, ?)
       ON CONFLICT(model_path) DO UPDATE SET
         config_json = excluded.config_json,
         benchmark_json = excluded.benchmark_json,
         updated_at = excluded.updated_at`
    )
    .run(normalized, JSON.stringify(config), benchJson, updatedAt);

  return { config, benchmark: finalBenchmark, updatedAt };
}

export function deleteModelProfile(modelPath: string): boolean {
  const database = getDb();
  const normalized = path.resolve(modelPath);
  const res = database
    .query("DELETE FROM model_profiles WHERE model_path = ?")
    .run(normalized);
  return res.changes > 0;
}

export function getModelProfile(modelPath: string): {
  config: HostLaunchConfig;
  benchmark: BenchmarkCandidateResult[] | null;
  updatedAt: number;
  hasExplicitPleSetting: boolean;
} | null {
  const database = getDb();
  const normalized = path.resolve(modelPath);
  const row = database
    .query("SELECT config_json, benchmark_json, updated_at FROM model_profiles WHERE model_path = ?")
    .get(normalized) as {
    config_json: string;
    benchmark_json: string | null;
    updated_at: number;
  } | null;

  if (!row) return null;
  try {
    const parsedConfig = JSON.parse(row.config_json) as HostLaunchConfig;
    const hasExplicitPleSetting = Object.prototype.hasOwnProperty.call(
      parsedConfig,
      "pleNgramPath"
    );
    return {
      config: {
        ...parsedConfig,
        reasoningMode:
          parsedConfig.reasoningMode ??
          (parsedConfig.reasoningFormat === "none" ? "auto" : "on"),
        reasoningFormat: parsedConfig.reasoningFormat ?? "auto",
        reasoningEffort: parsedConfig.reasoningEffort ?? "default",
        reasoningBudget:
          typeof parsedConfig.reasoningBudget === "number" &&
          Number.isFinite(parsedConfig.reasoningBudget)
            ? parsedConfig.reasoningBudget
            : -1,
        reasoningPreserve: parsedConfig.reasoningPreserve ?? true,
        pleNgramPath: parsedConfig.pleNgramPath ?? null,
        pleOffloadToCpu: parsedConfig.pleOffloadToCpu ?? false,
        lazyMode: parsedConfig.lazyMode ?? "auto",
      },
      benchmark: row.benchmark_json
        ? (JSON.parse(row.benchmark_json) as BenchmarkCandidateResult[])
        : null,
      updatedAt: row.updated_at,
      hasExplicitPleSetting,
    };
  } catch {
    return null;
  }
}
