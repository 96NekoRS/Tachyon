import path from "node:path";
import fs from "node:fs";

export const PROJECT_ROOT = path.resolve(import.meta.dir, "../..");

export function getDataDir(): string {
  const raw = process.env.TACHYON_DATA_DIR || process.env.LLAMA_HOST_DATA_DIR;
  const dir = raw ? path.resolve(raw) : path.join(PROJECT_ROOT, "data");
  fs.mkdirSync(dir, { recursive: true });
  return dir;
}

export function getRuntimeDir(): string {
  const raw = process.env.TACHYON_RUNTIME_DIR || process.env.LLAMA_HOST_RUNTIME_DIR;
  const dir = raw ? path.resolve(raw) : path.join(PROJECT_ROOT, "runtime", "llama-cpp");
  fs.mkdirSync(dir, { recursive: true });
  return dir;
}

export function getDefaultModelsDir(): string {
  const raw = process.env.TACHYON_MODELS_DIR || process.env.LLAMA_HOST_MODELS_DIR;
  const dir = raw ? path.resolve(raw) : path.join(PROJECT_ROOT, "models");
  fs.mkdirSync(dir, { recursive: true });
  return dir;
}

export function getDefaultNgramDir(): string {
  const raw = process.env.TACHYON_NGRAM_DIR || process.env.LLAMA_HOST_NGRAM_DIR;
  const dir = raw ? path.resolve(raw) : path.join(getDefaultModelsDir(), "ngram");
  fs.mkdirSync(dir, { recursive: true });
  return dir;
}

/** Build output folder of the bundled custom Qwen4 CUDA engine (qwen4-server). */
export function getQwen4EngineDir(): string {
  return path.join(PROJECT_ROOT, "qwen4-engine", "build");
}

export function getClientDistDir(): string {
  return path.join(PROJECT_ROOT, "client", "dist");
}

export function getAssetsDir(): string {
  return path.join(PROJECT_ROOT, "assets");
}

export function getEnvHostPort(): number | null {
  const raw = process.env.TACHYON_PORT ?? process.env.LLAMA_HOST_PORT;
  if (!raw) return null;
  const parsed = Number.parseInt(raw, 10);
  return Number.isFinite(parsed) && parsed >= 0 ? parsed : null;
}

/** Public bind address. Defaults to loopback so the control plane is not exposed on the LAN. */
export function getEnvHostname(): string {
  const raw = process.env.TACHYON_HOST ?? process.env.LLAMA_HOST_HOST;
  const host = raw?.trim();
  return host ? host : "127.0.0.1";
}

export function getEnvInternalPort(): number | null {
  const raw = process.env.TACHYON_INTERNAL_PORT ?? process.env.LLAMA_SERVER_PORT;
  if (!raw) return null;
  const parsed = Number.parseInt(raw, 10);
  return Number.isFinite(parsed) && parsed > 0 ? parsed : null;
}
