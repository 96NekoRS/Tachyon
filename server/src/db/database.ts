import path from "node:path";
import fs from "node:fs";
import { Database } from "bun:sqlite";
import type {
  AppSettings,
  BenchmarkCandidateResult,
  ContextCompressionMode,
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
let settingsCache: AppSettings | null = null;
const REQUEST_LOG_CAP = 200;
let requestLogsSinceTrim = 0;

const VALID_THINKING_OUTPUT_MODES = new Set<ThinkingOutputMode>([
  "both",
  "reasoning_content",
  "reasoning",
  "inline_tags",
]);

const VALID_COMPRESSION_MODES = new Set<ContextCompressionMode>([
  "hybrid",
  "extractive",
  "off",
]);

function normalizeThinkingOutputMode(
  val: unknown,
  fallback: ThinkingOutputMode = "both"
): ThinkingOutputMode {
  return typeof val === "string" && VALID_THINKING_OUTPUT_MODES.has(val as ThinkingOutputMode)
    ? (val as ThinkingOutputMode)
    : fallback;
}

function normalizeCompressionMode(
  val: unknown,
  fallback: ContextCompressionMode = "hybrid"
): ContextCompressionMode {
  return typeof val === "string" && VALID_COMPRESSION_MODES.has(val as ContextCompressionMode)
    ? (val as ContextCompressionMode)
    : fallback;
}

function clampInt(val: unknown, min: number, max: number, fallback: number): number {
  if (typeof val !== "number" || !Number.isFinite(val)) return fallback;
  return Math.max(min, Math.min(max, Math.round(val)));
}

function ensureColumn(
  database: Database,
  table: string,
  column: string,
  ddlTypeAndDefault: string
): void {
  const cols = database.query(`PRAGMA table_info(${table})`).all() as Array<{ name: string }>;
  if (!cols.some((c) => c.name === column)) {
    database.exec(`ALTER TABLE ${table} ADD COLUMN ${column} ${ddlTypeAndDefault}`);
  }
}

function defaultSettings(): AppSettings {
  return {
    modelDirs: [getDefaultModelsDir()],
    ngramDirs: [getDefaultNgramDir()],
    customLlamaServerPath: process.env.LLAMA_SERVER_PATH || null,
    customQwen4ServerPath: process.env.QWEN4_SERVER_PATH || null,
    hostPort: getEnvHostPort() ?? 8080,
    internalPort: getEnvInternalPort() ?? 8081,
    apiKey: process.env.TACHYON_API_KEY ?? process.env.LLAMA_HOST_API_KEY ?? "",
    lastModelPath: null,
    autoOptimizeVramMode: "free",
    autoOptimizeHeadroomMiB: 1024,
    thinkingOutputMode: "both",
    contextCompressionMode: "hybrid",
    contextTriggerPct: 85,
    contextTargetPct: 65,
    contextPreserveRecentMessages: 8,
  };
}

export function initDatabase(customDataDir?: string): Database {
  const dir = customDataDir ? path.resolve(customDataDir) : getDataDir();
  fs.mkdirSync(dir, { recursive: true });
  const primaryPath = path.join(dir, "tachyon.db");
  const legacyPath = path.join(dir, "llama-host.db");
  const targetPath =
    !fs.existsSync(primaryPath) && fs.existsSync(legacyPath) ? legacyPath : primaryPath;

  if (db && currentDbPath === targetPath) {
    return db;
  }

  if (db) {
    db.close();
    db = null;
  }
  settingsCache = null;
  requestLogsSinceTrim = 0;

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

  ensureColumn(instance, "token_totals", "cached_tokens", "INTEGER NOT NULL DEFAULT 0");
  ensureColumn(instance, "token_totals", "context_compressions", "INTEGER NOT NULL DEFAULT 0");
  ensureColumn(instance, "token_totals", "compressed_tokens_saved", "INTEGER NOT NULL DEFAULT 0");

  ensureColumn(instance, "request_logs", "cached_tokens", "INTEGER NOT NULL DEFAULT 0");
  ensureColumn(instance, "request_logs", "context_compressed", "INTEGER NOT NULL DEFAULT 0");
  ensureColumn(instance, "request_logs", "compressed_tokens_saved", "INTEGER NOT NULL DEFAULT 0");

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
  settingsCache = null;
  requestLogsSinceTrim = 0;
}

function readStoredSettings(): AppSettings {
  if (settingsCache) return settingsCache;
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
        contextCompressionMode: normalizeCompressionMode(
          parsed.contextCompressionMode,
          defaults.contextCompressionMode
        ),
        contextTriggerPct: clampInt(parsed.contextTriggerPct, 50, 95, defaults.contextTriggerPct),
        contextTargetPct: clampInt(
          parsed.contextTargetPct,
          35,
          Math.min(
            85,
            clampInt(parsed.contextTriggerPct, 50, 95, defaults.contextTriggerPct) - 5
          ),
          defaults.contextTargetPct
        ),
        contextPreserveRecentMessages: clampInt(
          parsed.contextPreserveRecentMessages,
          2,
          30,
          defaults.contextPreserveRecentMessages
        ),
      };
    } catch {
      merged = defaults;
    }
  }

  settingsCache = merged;
  return merged;
}

function applyEnvOverrides(settings: AppSettings): AppSettings {
  const merged: AppSettings = {
    ...settings,
    modelDirs: [...settings.modelDirs],
    ngramDirs: [...settings.ngramDirs],
  };
  const envHostPort = getEnvHostPort();
  if (envHostPort !== null) merged.hostPort = envHostPort;
  const envInternalPort = getEnvInternalPort();
  if (envInternalPort !== null) merged.internalPort = envInternalPort;
  if (process.env.TACHYON_API_KEY !== undefined) {
    merged.apiKey = process.env.TACHYON_API_KEY;
  } else if (process.env.LLAMA_HOST_API_KEY !== undefined) {
    merged.apiKey = process.env.LLAMA_HOST_API_KEY;
  }
  return merged;
}

export function getSettings(): AppSettings {
  return applyEnvOverrides(readStoredSettings());
}

export function updateSettings(patch: Partial<AppSettings>): AppSettings {
  const database = getDb();
  const current = readStoredSettings();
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
    contextCompressionMode:
      patch.contextCompressionMode !== undefined
        ? normalizeCompressionMode(patch.contextCompressionMode, current.contextCompressionMode)
        : current.contextCompressionMode,
    contextTriggerPct:
      patch.contextTriggerPct !== undefined
        ? clampInt(patch.contextTriggerPct, 50, 95, current.contextTriggerPct)
        : current.contextTriggerPct,
    contextTargetPct: (() => {
      const trig =
        patch.contextTriggerPct !== undefined
          ? clampInt(patch.contextTriggerPct, 50, 95, current.contextTriggerPct)
          : current.contextTriggerPct;
      const rawTarget =
        patch.contextTargetPct !== undefined ? patch.contextTargetPct : current.contextTargetPct;
      return clampInt(rawTarget, 35, Math.min(85, trig - 5), Math.min(current.contextTargetPct, trig - 5));
    })(),
    contextPreserveRecentMessages:
      patch.contextPreserveRecentMessages !== undefined
        ? clampInt(
            patch.contextPreserveRecentMessages,
            2,
            30,
            current.contextPreserveRecentMessages
          )
        : current.contextPreserveRecentMessages,
  };
  if (next.modelDirs.length === 0) {
    next.modelDirs = [getDefaultModelsDir()];
  }

  database
    .query(
      "INSERT INTO kv_settings (key, value) VALUES ('app_settings', ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value"
    )
    .run(JSON.stringify(next));

  settingsCache = next;
  return applyEnvOverrides(next);
}

export function recordRequestUsage(entry: {
  timestamp?: number;
  endpoint: string;
  model: string;
  promptTokens: number;
  completionTokens: number;
  totalTokens?: number;
  cachedTokens?: number;
  contextCompressed?: boolean;
  compressedTokensSaved?: number;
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
  const cachedTokens = Math.max(0, Math.round(entry.cachedTokens ?? 0));
  const contextCompressed = entry.contextCompressed ? 1 : 0;
  const compressedTokensSaved = Math.max(0, Math.round(entry.compressedTokensSaved ?? 0));

  const tx = database.transaction(() => {
    database
      .query(
        `UPDATE token_totals
         SET prompt_tokens = prompt_tokens + ?,
             completion_tokens = completion_tokens + ?,
             total_tokens = total_tokens + ?,
             cached_tokens = cached_tokens + ?,
             context_compressions = context_compressions + ?,
             compressed_tokens_saved = compressed_tokens_saved + ?,
             total_requests = total_requests + 1,
             updated_at = ?
         WHERE id = 1`
      )
      .run(
        promptTokens,
        completionTokens,
        totalTokens,
        cachedTokens,
        contextCompressed,
        compressedTokensSaved,
        ts
      );

    database
      .query(
        `INSERT INTO request_logs
         (timestamp, endpoint, model, prompt_tokens, completion_tokens, total_tokens, cached_tokens, context_compressed, compressed_tokens_saved, duration_ms, ttft_ms, tokens_per_sec, stream, status)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
      )
      .run(
        ts,
        entry.endpoint,
        entry.model,
        promptTokens,
        completionTokens,
        totalTokens,
        cachedTokens,
        contextCompressed,
        compressedTokensSaved,
        Math.round(entry.durationMs * 10) / 10,
        entry.ttftMs !== null ? Math.round(entry.ttftMs * 10) / 10 : null,
        entry.tokensPerSec !== null ? Math.round(entry.tokensPerSec * 100) / 100 : null,
        entry.stream ? 1 : 0,
        entry.status
      );

    requestLogsSinceTrim++;
    if (requestLogsSinceTrim >= REQUEST_LOG_CAP) {
      database
        .query(
          `DELETE FROM request_logs
           WHERE id NOT IN (SELECT id FROM request_logs ORDER BY id DESC LIMIT ${REQUEST_LOG_CAP})`
        )
        .run();
      requestLogsSinceTrim = 0;
    }
  });

  tx();
  return getTokenTotals();
}

export function getTokenTotals(): TokenTotals {
  const database = getDb();
  const row = database
    .query(
      "SELECT prompt_tokens, completion_tokens, total_tokens, cached_tokens, total_requests, context_compressions, compressed_tokens_saved, updated_at FROM token_totals WHERE id = 1"
    )
    .get() as {
    prompt_tokens: number;
    completion_tokens: number;
    total_tokens: number;
    cached_tokens: number;
    total_requests: number;
    context_compressions: number;
    compressed_tokens_saved: number;
    updated_at: number;
  } | null;

  return {
    promptTokens: row?.prompt_tokens ?? 0,
    completionTokens: row?.completion_tokens ?? 0,
    totalTokens: row?.total_tokens ?? 0,
    cachedTokens: row?.cached_tokens ?? 0,
    totalRequests: row?.total_requests ?? 0,
    contextCompressions: row?.context_compressions ?? 0,
    compressedTokensSaved: row?.compressed_tokens_saved ?? 0,
    updatedAt: row?.updated_at ?? 0,
  };
}

export function getRecentRequests(limit = 50): RequestLogEntry[] {
  const database = getDb();
  const rows = database
    .query(
      `SELECT id, timestamp, endpoint, model, prompt_tokens, completion_tokens, total_tokens, cached_tokens, context_compressed, compressed_tokens_saved, duration_ms, ttft_ms, tokens_per_sec, stream, status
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
    cached_tokens: number;
    context_compressed: number;
    compressed_tokens_saved: number;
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
    cachedTokens: r.cached_tokens ?? 0,
    contextCompressed: (r.context_compressed ?? 0) === 1,
    compressedTokensSaved: r.compressed_tokens_saved ?? 0,
    durationMs: r.duration_ms,
    ttftMs: r.ttft_ms,
    tokensPerSec: r.tokens_per_sec,
    stream: r.stream === 1,
    status: r.status,
  }));
}

interface ProfileRow {
  model_path: string;
  config_json: string;
  benchmark_json: string | null;
  updated_at: number;
}

function findProfileRow(database: Database, modelPath: string): ProfileRow | null {
  const normalized = path.resolve(modelPath);
  const sql =
    "SELECT model_path, config_json, benchmark_json, updated_at FROM model_profiles WHERE model_path = ?";
  const exact = database.query(sql).get(normalized) as ProfileRow | null;
  if (exact) return exact;
  if (process.platform !== "win32") return null;
  return (database.query(`${sql} COLLATE NOCASE`).get(normalized) as ProfileRow | null) ?? null;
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
  const existingRow = findProfileRow(database, normalized);
  const storedPath = existingRow?.model_path ?? normalized;
  const existing = getModelProfile(storedPath);
  const finalBenchmark =
    benchmarkResults !== undefined ? benchmarkResults ?? null : existing?.benchmark ?? null;
  const benchJson = finalBenchmark ? JSON.stringify(finalBenchmark) : null;
  const updatedAt = Date.now();
  const storedConfig: HostLaunchConfig = {
    ...config,
    engine: config.engine === "qwen4-engine" ? "qwen4-engine" : "llama.cpp",
  };

  database
    .query(
      `INSERT INTO model_profiles (model_path, config_json, benchmark_json, updated_at)
       VALUES (?, ?, ?, ?)
       ON CONFLICT(model_path) DO UPDATE SET
         config_json = excluded.config_json,
         benchmark_json = excluded.benchmark_json,
         updated_at = excluded.updated_at`
    )
    .run(storedPath, JSON.stringify(storedConfig), benchJson, updatedAt);

  return { config: storedConfig, benchmark: finalBenchmark, updatedAt };
}

export function deleteModelProfile(modelPath: string): boolean {
  const database = getDb();
  const normalized = path.resolve(modelPath);
  const res =
    process.platform === "win32"
      ? database
          .query("DELETE FROM model_profiles WHERE model_path = ? COLLATE NOCASE")
          .run(normalized)
      : database.query("DELETE FROM model_profiles WHERE model_path = ?").run(normalized);
  return res.changes > 0;
}

export function getModelProfile(modelPath: string): {
  config: HostLaunchConfig;
  benchmark: BenchmarkCandidateResult[] | null;
  updatedAt: number;
  hasExplicitPleSetting: boolean;
} | null {
  const database = getDb();
  const row = findProfileRow(database, modelPath);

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
        engine: parsedConfig.engine === "qwen4-engine" ? "qwen4-engine" : "llama.cpp",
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
        cachePrompt: parsedConfig.cachePrompt ?? true,
        cacheRamMiB:
          typeof parsedConfig.cacheRamMiB === "number" &&
          Number.isFinite(parsedConfig.cacheRamMiB)
            ? parsedConfig.cacheRamMiB
            : 8192,
        cacheReuse:
          typeof parsedConfig.cacheReuse === "number" && Number.isFinite(parsedConfig.cacheReuse)
            ? Math.max(0, parsedConfig.cacheReuse)
            : 0,
        ctxCheckpoints:
          typeof parsedConfig.ctxCheckpoints === "number" &&
          Number.isFinite(parsedConfig.ctxCheckpoints)
            ? Math.max(0, parsedConfig.ctxCheckpoints)
            : 64,
        checkpointMinStep:
          typeof parsedConfig.checkpointMinStep === "number" &&
          Number.isFinite(parsedConfig.checkpointMinStep)
            ? Math.max(0, parsedConfig.checkpointMinStep)
            : 2048,
        pleNgramPath: parsedConfig.pleNgramPath ?? null,
        mmprojPath: parsedConfig.mmprojPath ?? null,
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
