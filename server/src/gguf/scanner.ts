import fs from "node:fs";
import path from "node:path";
import type { GgufModelInfo } from "../../../shared/types.ts";
import { getModelProfile } from "../db/database.ts";
import { inspectGgufModel } from "./parser.ts";

interface CachedEntry {
  mtimeMs: number;
  size: number;
  info: GgufModelInfo;
}

const modelCache = new Map<string, CachedEntry>();

const SPLIT_RE = /^(.*)-(\d{5})-of-(\d{5})\.gguf$/i;

function walkGgufFiles(dir: string, depth = 0, maxDepth = 4, out: string[] = []): string[] {
  if (depth > maxDepth || !fs.existsSync(dir)) return out;
  let entries: fs.Dirent[];
  try {
    entries = fs.readdirSync(dir, { withFileTypes: true });
  } catch {
    return out;
  }

  for (const entry of entries) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      if (!entry.name.startsWith(".") && entry.name !== "node_modules") {
        walkGgufFiles(full, depth + 1, maxDepth, out);
      }
    } else if (entry.isFile() && entry.name.toLowerCase().endsWith(".gguf")) {
      out.push(path.resolve(full));
    }
  }
  return out;
}

export function scanModelDirectories(dirs: string[]): GgufModelInfo[] {
  const allFilesSet = new Set<string>();
  for (const dir of dirs) {
    for (const file of walkGgufFiles(path.resolve(dir))) {
      allFilesSet.add(file);
    }
  }

  const allFiles = [...allFilesSet].sort();

  // Group split shards and single files
  const splitGroups = new Map<string, { shardIndex: number; path: string }[]>();
  const standaloneFiles: string[] = [];

  for (const filePath of allFiles) {
    const match = path.basename(filePath).match(SPLIT_RE);
    if (match) {
      const groupKey = path.join(path.dirname(filePath), match[1].toLowerCase());
      const shardIndex = Number.parseInt(match[2], 10);
      const list = splitGroups.get(groupKey) ?? [];
      list.push({ shardIndex, path: filePath });
      splitGroups.set(groupKey, list);
    } else {
      standaloneFiles.push(filePath);
    }
  }

  const modelGroups: Array<{ primary: string; shards: string[] }> = [];
  for (const file of standaloneFiles) {
    modelGroups.push({ primary: file, shards: [file] });
  }
  for (const group of splitGroups.values()) {
    group.sort((a, b) => a.shardIndex - b.shardIndex);
    modelGroups.push({
      primary: group[0].path,
      shards: group.map((g) => g.path),
    });
  }

  // First pass: parse headers with caching
  const parsed: GgufModelInfo[] = [];
  for (const group of modelGroups) {
    try {
      const stat = fs.statSync(group.primary);
      const cached = modelCache.get(group.primary);
      let info: GgufModelInfo;
      if (cached && cached.mtimeMs === stat.mtimeMs && cached.size === stat.size) {
        info = { ...cached.info };
      } else {
        info = inspectGgufModel(group.primary, group.shards);
        modelCache.set(group.primary, {
          mtimeMs: stat.mtimeMs,
          size: stat.size,
          info,
        });
      }
      parsed.push(info);
    } catch (err) {
      console.warn(`[gguf] Skipping unreadable GGUF '${group.primary}':`, (err as Error).message);
    }
  }

  // Pair standalone MTP sidecars in the same directory with main models
  const sidecarsByDir = new Map<string, string[]>();
  for (const m of parsed) {
    if (m.isSidecarMtpFile) {
      const list = sidecarsByDir.get(m.directory) ?? [];
      list.push(m.path);
      sidecarsByDir.set(m.directory, list);
    }
  }

  const models: GgufModelInfo[] = [];
  for (const m of parsed) {
    if (m.isSidecarMtpFile) continue;
    const sidecars = sidecarsByDir.get(m.directory) ?? [];
    const profile = getModelProfile(m.path);
    models.push({
      ...m,
      sidecarMtpPaths: sidecars,
      savedConfig: profile?.config ?? null,
      savedProfileUpdatedAt: profile?.updatedAt ?? null,
      lastBenchmark: profile?.benchmark ?? null,
    });
  }

  models.sort((a, b) => {
    if (a.isQwen4 !== b.isQwen4) return a.isQwen4 ? -1 : 1;
    return b.modifiedAt - a.modifiedAt;
  });

  return models;
}

export function hydrateModelProfiles(models: GgufModelInfo[]): GgufModelInfo[] {
  return models.map((m) => {
    const profile = getModelProfile(m.path);
    return {
      ...m,
      savedConfig: profile?.config ?? null,
      savedProfileUpdatedAt: profile?.updatedAt ?? null,
      lastBenchmark: profile?.benchmark ?? null,
    };
  });
}

export function getSingleModelInfo(modelPath: string, scanDirs?: string[]): GgufModelInfo | null {
  const resolved = path.resolve(modelPath);
  if (!fs.existsSync(resolved)) return null;

  if (scanDirs && scanDirs.length > 0) {
    const all = scanModelDirectories(scanDirs);
    const match = all.find((m) => m.path === resolved);
    if (match) return match;
  }

  const dir = path.dirname(resolved);
  const allInDir = scanModelDirectories([dir]);
  return allInDir.find((m) => m.path === resolved) ?? inspectGgufModel(resolved);
}
