import path from "node:path";
import fs from "node:fs";

export const PROJECT_ROOT = path.resolve(import.meta.dir, "../..");

export function getDataDir(): string {
  const dir = process.env.LLAMA_HOST_DATA_DIR
    ? path.resolve(process.env.LLAMA_HOST_DATA_DIR)
    : path.join(PROJECT_ROOT, "data");
  fs.mkdirSync(dir, { recursive: true });
  return dir;
}

export function getRuntimeDir(): string {
  const dir = process.env.LLAMA_HOST_RUNTIME_DIR
    ? path.resolve(process.env.LLAMA_HOST_RUNTIME_DIR)
    : path.join(PROJECT_ROOT, "runtime", "llama-cpp");
  fs.mkdirSync(dir, { recursive: true });
  return dir;
}

export function getDefaultModelsDir(): string {
  const dir = process.env.LLAMA_HOST_MODELS_DIR
    ? path.resolve(process.env.LLAMA_HOST_MODELS_DIR)
    : path.join(PROJECT_ROOT, "models");
  fs.mkdirSync(dir, { recursive: true });
  return dir;
}

export function getDefaultNgramDir(): string {
  const dir = process.env.LLAMA_HOST_NGRAM_DIR
    ? path.resolve(process.env.LLAMA_HOST_NGRAM_DIR)
    : path.join(getDefaultModelsDir(), "ngram");
  fs.mkdirSync(dir, { recursive: true });
  return dir;
}

export function getClientDistDir(): string {
  return path.join(PROJECT_ROOT, "client", "dist");
}

export function getAssetsDir(): string {
  return path.join(PROJECT_ROOT, "assets");
}

export function getEnvHostPort(): number | null {
  const raw = process.env.LLAMA_HOST_PORT;
  if (!raw) return null;
  const parsed = Number.parseInt(raw, 10);
  return Number.isFinite(parsed) && parsed >= 0 ? parsed : null;
}

export function getEnvInternalPort(): number | null {
  const raw = process.env.LLAMA_SERVER_PORT;
  if (!raw) return null;
  const parsed = Number.parseInt(raw, 10);
  return Number.isFinite(parsed) && parsed > 0 ? parsed : null;
}
