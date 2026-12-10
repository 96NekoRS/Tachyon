import fs from "node:fs";
import path from "node:path";
import type {
  GgufModelInfo,
  HostLaunchConfig,
  PleNgramFileInfo,
} from "../../../shared/types.ts";
import { getModelProfile } from "../db/database.ts";
import { inspectGgufModel } from "./parser.ts";

interface CachedEntry {
  mtimeMs: number;
  size: number;
  info: GgufModelInfo;
}

const modelCache = new Map<string, CachedEntry>();

const SPLIT_RE = /^(.*)-(\d{5})-of-(\d{5})\.(gguf|gguf_file)$/i;
const NGRAM_FOLDER_NAMES = ["ngram", "ngrams", "engram", "engrams", "ple"];

function isGgufFilename(name: string): boolean {
  const lower = name.toLowerCase();
  return lower.endsWith(".gguf") || lower.endsWith(".gguf_file");
}

function walkGgufFiles(dir: string, depth = 0, maxDepth = 8, out: string[] = []): string[] {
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
    } else if (entry.isFile() && isGgufFilename(entry.name)) {
      out.push(path.resolve(full));
    }
  }
  return out;
}

export function isLocalModelNgram(modelDir: string, ngramPath: string): boolean {
  const normModelDir = path.resolve(modelDir).toLowerCase();
  const normNgramDir = path.dirname(path.resolve(ngramPath)).toLowerCase();
  for (const sub of NGRAM_FOLDER_NAMES) {
    const candidate = path.join(normModelDir, sub);
    if (normNgramDir === candidate || normNgramDir.startsWith(candidate + path.sep)) {
      return true;
    }
  }
  return false;
}

export function findLocalMmprojFiles(modelDir: string): string[] {
  const resolvedDir = path.resolve(modelDir);
  if (!fs.existsSync(resolvedDir)) return [];
  let entries: fs.Dirent[];
  try {
    entries = fs.readdirSync(resolvedDir, { withFileTypes: true });
  } catch {
    return [];
  }
  return entries
    .filter((entry) => entry.isFile() && isGgufFilename(entry.name) && /mmproj/i.test(entry.name))
    .map((entry) => path.join(resolvedDir, entry.name))
    .sort();
}

export function findLocalNgramFiles(modelDir: string): string[] {
  const resolvedDir = path.resolve(modelDir);
  const found = new Set<string>();
  for (const sub of NGRAM_FOLDER_NAMES) {
    const candidate = path.join(resolvedDir, sub);
    if (fs.existsSync(candidate)) {
      for (const file of walkGgufFiles(candidate, 0, 2)) {
        found.add(file);
      }
    }
  }
  return [...found].sort();
}

function isInsideNgramFolder(filePath: string, normalizedNgramDirs: string[]): boolean {
  const resolved = path.resolve(filePath).toLowerCase();
  const dir = path.dirname(resolved);
  for (const ngDir of normalizedNgramDirs) {
    if (dir === ngDir || dir.startsWith(ngDir + path.sep)) {
      return true;
    }
  }
  const segments = dir.split(path.sep);
  return segments.some((seg) => NGRAM_FOLDER_NAMES.includes(seg));
}

function rankNgramFilesForModel(model: GgufModelInfo, ngramFiles: PleNgramFileInfo[]): string[] {
  if (model.architecture.toLowerCase() === "clip") {
    return [];
  }

  const modelTokens = new Set(
    `${model.id} ${model.name}`
      .toLowerCase()
      .split(/[^a-z0-9]+/)
      .filter((t) => t.length >= 2)
  );
  const modelDirLower = model.directory.toLowerCase();

  const scored = ngramFiles.map((n) => {
    let score = 0;
    const nDirLower = n.directory.toLowerCase();
    if (isLocalModelNgram(model.directory, n.path)) {
      score += 200;
    } else if (nDirLower === modelDirLower || nDirLower.startsWith(modelDirLower + path.sep)) {
      score += 100;
    }
    if (n.architecture !== "unknown" && n.architecture === model.architecture) {
      score += 50;
    }
    const nTokens = n.name
      .toLowerCase()
      .split(/[^a-z0-9]+/)
      .filter((t) => t.length >= 2);
    for (const t of nTokens) {
      if (modelTokens.has(t)) score += 20;
    }
    if (n.hasPerLayerEmbdTensor) score += 5;
    return { path: n.path, score, modifiedAt: n.modifiedAt };
  });

  scored.sort((a, b) => {
    if (b.score !== a.score) return b.score - a.score;
    return b.modifiedAt - a.modifiedAt;
  });

  // A shared n-gram library must not be offered to unrelated models.
  // Local files always qualify. External files qualify only for models that
  // actually need a PLE table and that share architecture or a name token.
  return scored
    .filter((entry) => entry.score >= 100 || (model.usesPleNgram && entry.score >= 70))
    .map((entry) => entry.path);
}

/** True when this n-gram file is the model's own table, not another model's. */
export function isCompatiblePlePath(
  model: GgufModelInfo | null | undefined,
  plePath: string | null | undefined
): boolean {
  const trimmed = plePath?.trim() || "";
  if (!trimmed) return false;
  if (!model) return true;
  if (isLocalModelNgram(model.directory, trimmed)) return true;
  if (!(model.usesPleNgram && !model.pleEmbedded)) return false;
  const resolved = path.resolve(trimmed).toLowerCase();
  return model.pleNgramPaths.some((candidate) => path.resolve(candidate).toLowerCase() === resolved);
}

function hydrateProfileWithLocalPle(
  model: GgufModelInfo,
  profile: ReturnType<typeof getModelProfile>
): HostLaunchConfig | null {
  if (!profile) return null;
  let config = profile.config;
  if (config.pleNgramPath && !isCompatiblePlePath(model, config.pleNgramPath)) {
    config = {
      ...config,
      pleNgramPath: null,
      pleOffloadToCpu: false,
      lazyMode: config.lazyMode === "on" ? "auto" : config.lazyMode,
    };
  }
  const localPle =
    model.pleNgramPaths.find((p) => isLocalModelNgram(model.directory, p)) ?? null;
  const fallbackRequiredPle =
    model.usesPleNgram && !model.pleEmbedded ? model.pleNgramPaths[0] ?? null : null;
  const preferredPle = localPle ?? fallbackRequiredPle;

  // PLE is optional on the custom Qwen4 engine: respect an explicit "no PLE" choice.
  if (config.engine === "qwen4-engine" && profile.hasExplicitPleSetting && !config.pleNgramPath) {
    return config;
  }

  if (
    preferredPle &&
    (!profile.hasExplicitPleSetting ||
      (model.usesPleNgram && !model.pleEmbedded && !config.pleNgramPath))
  ) {
    return {
      ...config,
      pleNgramPath: preferredPle,
      pleOffloadToCpu: true,
      lazyMode: "on",
      mlock: false,
      noMmap: false,
    };
  }
  return config;
}

export function scanModelLibrary(
  dirs: string[],
  ngramDirs: string[] = []
): { models: GgufModelInfo[]; ngramFiles: PleNgramFileInfo[] } {
  const scanRoots = new Set<string>();
  for (const dir of [...dirs, ...ngramDirs]) {
    if (!dir) continue;
    const resolved = path.resolve(dir);
    scanRoots.add(resolved);
    for (const sub of NGRAM_FOLDER_NAMES) {
      const sibling = path.join(path.dirname(resolved), sub);
      if (fs.existsSync(sibling)) scanRoots.add(path.resolve(sibling));
      const child = path.join(resolved, sub);
      if (fs.existsSync(child)) scanRoots.add(path.resolve(child));
    }
  }

  const allFilesSet = new Set<string>();
  for (const root of scanRoots) {
    for (const file of walkGgufFiles(root)) {
      allFilesSet.add(file);
    }
  }

  // Ensure <modelDir>/ngram/ subfolders alongside every discovered file are included
  for (const discovered of [...allFilesSet]) {
    for (const localNg of findLocalNgramFiles(path.dirname(discovered))) {
      allFilesSet.add(localNg);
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

  const normalizedNgramDirs = ngramDirs.filter(Boolean).map((d) => path.resolve(d).toLowerCase());
  const sidecarsByDir = new Map<string, string[]>();
  const mmprojByDir = new Map<string, string[]>();
  const ngramFiles: PleNgramFileInfo[] = [];
  const mainParsed: GgufModelInfo[] = [];

  for (const group of modelGroups) {
    if (/mmproj/i.test(path.basename(group.primary))) {
      const dirKey = path.resolve(path.dirname(group.primary)).toLowerCase();
      const list = mmprojByDir.get(dirKey) ?? [];
      list.push(path.resolve(group.primary));
      mmprojByDir.set(dirKey, list);
      continue;
    }
    const inNgramFolder = isInsideNgramFolder(group.primary, normalizedNgramDirs);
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

      if (info.isSidecarMtpFile) {
        const list = sidecarsByDir.get(info.directory) ?? [];
        list.push(info.path);
        sidecarsByDir.set(info.directory, list);
        continue;
      }

      if (inNgramFolder || info.isPleNgramFile) {
        ngramFiles.push({
          path: info.path,
          name: path.basename(info.path),
          directory: info.directory,
          quantType: info.quantType,
          fileSizeBytes: info.fileSizeBytes,
          architecture: info.architecture,
          hasPerLayerEmbdTensor: info.pleSizeBytes > 0,
          modifiedAt: info.modifiedAt,
        });
        continue;
      }

      mainParsed.push(info);
    } catch (err) {
      if (inNgramFolder) {
        try {
          const stat = fs.statSync(group.primary);
          ngramFiles.push({
            path: path.resolve(group.primary),
            name: path.basename(group.primary),
            directory: path.dirname(path.resolve(group.primary)),
            quantType: "UNKNOWN",
            fileSizeBytes: stat.size,
            architecture: "unknown",
            hasPerLayerEmbdTensor: false,
            modifiedAt: stat.mtimeMs,
          });
        } catch {
          // ignore un-stat-able file
        }
      } else {
        console.warn(`[gguf] Skipping unreadable GGUF '${group.primary}':`, (err as Error).message);
      }
    }
  }

  ngramFiles.sort((a, b) => b.modifiedAt - a.modifiedAt);

  const models: GgufModelInfo[] = [];
  for (const m of mainParsed) {
    const sidecars = sidecarsByDir.get(m.directory) ?? [];
    const rankedPle = rankNgramFilesForModel(m, ngramFiles);
    const dirKey = path.resolve(m.directory).toLowerCase();
    const enriched: GgufModelInfo = {
      ...m,
      sidecarMtpPaths: sidecars,
      pleNgramPaths: rankedPle,
      mmprojPaths: [...(mmprojByDir.get(dirKey) ?? [])].sort(),
    };
    const profile = getModelProfile(m.path);
    const hydratedConfig = hydrateProfileWithLocalPle(enriched, profile);
    models.push({
      ...enriched,
      savedConfig: hydratedConfig,
      savedProfileUpdatedAt: profile?.updatedAt ?? null,
      lastBenchmark: profile?.benchmark ?? null,
    });
  }

  models.sort((a, b) => {
    if (a.isQwen4 !== b.isQwen4) return a.isQwen4 ? -1 : 1;
    return b.modifiedAt - a.modifiedAt;
  });

  return { models, ngramFiles };
}

export function scanModelDirectories(dirs: string[], ngramDirs: string[] = []): GgufModelInfo[] {
  return scanModelLibrary(dirs, ngramDirs).models;
}

export function hydrateModelProfiles(models: GgufModelInfo[]): GgufModelInfo[] {
  return models.map((m) => {
    const profile = getModelProfile(m.path);
    const hydratedConfig = hydrateProfileWithLocalPle(m, profile);
    return {
      ...m,
      savedConfig: hydratedConfig,
      savedProfileUpdatedAt: profile?.updatedAt ?? null,
      lastBenchmark: profile?.benchmark ?? null,
    };
  });
}

export function getSingleModelInfo(
  modelPath: string,
  scanDirs?: string[],
  ngramDirs?: string[]
): GgufModelInfo | null {
  const resolved = path.resolve(modelPath);
  if (!fs.existsSync(resolved)) return null;

  if (scanDirs && scanDirs.length > 0) {
    const all = scanModelDirectories(scanDirs, ngramDirs);
    const match = all.find((m) => m.path === resolved);
    if (match) return match;
  }

  const dir = path.dirname(resolved);
  const allInDir = scanModelDirectories([dir], ngramDirs);
  const matched = allInDir.find((m) => m.path === resolved);
  if (matched) return matched;

  const inspected = inspectGgufModel(resolved);
  if (inspected.isPleNgramFile || inspected.isSidecarMtpFile || inspected.isMmprojFile) return null;
  return inspected;
}
