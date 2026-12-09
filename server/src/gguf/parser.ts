import fs from "node:fs";
import path from "node:path";
import type { GgufModelInfo } from "../../../shared/types.ts";

const GGUF_MAGIC = 0x46554747; // "GGUF" little-endian

const enum GgufType {
  UINT8 = 0,
  INT8 = 1,
  UINT16 = 2,
  INT16 = 3,
  UINT32 = 4,
  INT32 = 5,
  FLOAT32 = 6,
  BOOL = 7,
  STRING = 8,
  ARRAY = 9,
  UINT64 = 10,
  INT64 = 11,
  FLOAT64 = 12,
}

const FIXED_TYPE_SIZE: Partial<Record<number, number>> = {
  [GgufType.UINT8]: 1,
  [GgufType.INT8]: 1,
  [GgufType.UINT16]: 2,
  [GgufType.INT16]: 2,
  [GgufType.UINT32]: 4,
  [GgufType.INT32]: 4,
  [GgufType.FLOAT32]: 4,
  [GgufType.BOOL]: 1,
  [GgufType.UINT64]: 8,
  [GgufType.INT64]: 8,
  [GgufType.FLOAT64]: 8,
};

const FILE_TYPE_NAMES: Record<number, string> = {
  0: "F32",
  1: "F16",
  2: "Q4_0",
  3: "Q4_1",
  7: "Q8_0",
  8: "Q5_0",
  9: "Q5_1",
  10: "Q2_K",
  11: "Q3_K_S",
  12: "Q3_K_M",
  13: "Q3_K_L",
  14: "Q4_K_S",
  15: "Q4_K_M",
  16: "Q5_K_S",
  17: "Q5_K_M",
  18: "Q6_K",
  19: "IQ2_XXS",
  20: "IQ2_XS",
  21: "Q2_K_S",
  22: "IQ3_XS",
  23: "IQ3_XXS",
  24: "IQ1_S",
  25: "IQ4_NL",
  26: "IQ3_S",
  27: "IQ3_M",
  28: "IQ2_S",
  29: "IQ2_M",
  30: "IQ4_XS",
  31: "IQ1_M",
  32: "BF16",
  36: "TQ1_0",
  37: "TQ2_0",
  38: "MXFP4_MOE",
};

const CHUNK_SIZE = 1024 * 1024; // 1 MiB buffered sequential reader

class BufferedFileReader {
  private fd: number;
  private fileSize: number;
  private buf: Buffer;
  private bufFileStart = 0;
  private bufLen = 0;
  private pos = 0;

  constructor(fd: number, fileSize: number) {
    this.fd = fd;
    this.fileSize = fileSize;
    this.buf = Buffer.allocUnsafe(CHUNK_SIZE);
  }

  get offset(): number {
    return this.pos;
  }

  get size(): number {
    return this.fileSize;
  }

  private ensure(needed: number): void {
    if (this.pos + needed > this.fileSize) {
      throw new Error(
        `Unexpected EOF reading GGUF at offset ${this.pos} (needed ${needed}, size ${this.fileSize})`
      );
    }

    const bufOffset = this.pos - this.bufFileStart;
    if (bufOffset >= 0 && bufOffset + needed <= this.bufLen) {
      return;
    }

    if (needed > this.buf.length) {
      this.buf = Buffer.allocUnsafe(Math.max(needed, CHUNK_SIZE));
    }

    // Preserve unread tail in buffer if overlapping
    let keep = 0;
    if (bufOffset >= 0 && bufOffset < this.bufLen) {
      keep = this.bufLen - bufOffset;
      this.buf.copy(this.buf, 0, bufOffset, this.bufLen);
    }

    this.bufFileStart = this.pos;
    this.bufLen = keep;

    while (this.bufLen < needed) {
      const toRead = Math.min(
        this.buf.length - this.bufLen,
        this.fileSize - (this.bufFileStart + this.bufLen)
      );
      if (toRead <= 0) break;
      const bytesRead = fs.readSync(
        this.fd,
        this.buf,
        this.bufLen,
        toRead,
        this.bufFileStart + this.bufLen
      );
      if (bytesRead <= 0) break;
      this.bufLen += bytesRead;
    }

    if (this.bufLen < needed) {
      throw new Error(`Short read in GGUF at offset ${this.pos}`);
    }
  }

  skip(bytes: number): void {
    if (bytes <= 0) return;
    if (this.pos + bytes > this.fileSize) {
      throw new Error(`Skip past EOF in GGUF at offset ${this.pos} + ${bytes}`);
    }
    this.pos += bytes;
  }

  readU8(): number {
    this.ensure(1);
    const v = this.buf.readUInt8(this.pos - this.bufFileStart);
    this.pos += 1;
    return v;
  }

  readI8(): number {
    this.ensure(1);
    const v = this.buf.readInt8(this.pos - this.bufFileStart);
    this.pos += 1;
    return v;
  }

  readU16(): number {
    this.ensure(2);
    const v = this.buf.readUInt16LE(this.pos - this.bufFileStart);
    this.pos += 2;
    return v;
  }

  readI16(): number {
    this.ensure(2);
    const v = this.buf.readInt16LE(this.pos - this.bufFileStart);
    this.pos += 2;
    return v;
  }

  readU32(): number {
    this.ensure(4);
    const v = this.buf.readUInt32LE(this.pos - this.bufFileStart);
    this.pos += 4;
    return v;
  }

  readI32(): number {
    this.ensure(4);
    const v = this.buf.readInt32LE(this.pos - this.bufFileStart);
    this.pos += 4;
    return v;
  }

  readF32(): number {
    this.ensure(4);
    const v = this.buf.readFloatLE(this.pos - this.bufFileStart);
    this.pos += 4;
    return v;
  }

  readU64(): number {
    this.ensure(8);
    const v = this.buf.readBigUInt64LE(this.pos - this.bufFileStart);
    this.pos += 8;
    return Number(v);
  }

  readI64(): number {
    this.ensure(8);
    const v = this.buf.readBigInt64LE(this.pos - this.bufFileStart);
    this.pos += 8;
    return Number(v);
  }

  readF64(): number {
    this.ensure(8);
    const v = this.buf.readDoubleLE(this.pos - this.bufFileStart);
    this.pos += 8;
    return v;
  }

  readString(): string {
    const len = this.readU64();
    if (len === 0) return "";
    if (len > 4 * 1024 * 1024) {
      // Avoid giant allocations for oversized blobs like chat templates or vocab strings
      this.skip(len);
      return "";
    }
    this.ensure(len);
    const start = this.pos - this.bufFileStart;
    const str = this.buf.toString("utf8", start, start + len);
    this.pos += len;
    return str;
  }

  skipString(): void {
    const len = this.readU64();
    this.skip(len);
  }
}

function readValue(reader: BufferedFileReader, valueType: number, key = ""): unknown {
  switch (valueType) {
    case GgufType.UINT8:
      return reader.readU8();
    case GgufType.INT8:
      return reader.readI8();
    case GgufType.UINT16:
      return reader.readU16();
    case GgufType.INT16:
      return reader.readI16();
    case GgufType.UINT32:
      return reader.readU32();
    case GgufType.INT32:
      return reader.readI32();
    case GgufType.FLOAT32:
      return reader.readF32();
    case GgufType.BOOL:
      return reader.readU8() !== 0;
    case GgufType.STRING:
      if (key.startsWith("tokenizer.")) {
        reader.skipString();
        return undefined;
      }
      return reader.readString();
    case GgufType.UINT64:
      return reader.readU64();
    case GgufType.INT64:
      return reader.readI64();
    case GgufType.FLOAT64:
      return reader.readF64();
    case GgufType.ARRAY: {
      const elemType = reader.readU32();
      const count = reader.readU64();
      const skipArray = key.startsWith("tokenizer.") || count > 8192;

      if (skipArray) {
        const fixedSize = FIXED_TYPE_SIZE[elemType];
        if (fixedSize !== undefined) {
          reader.skip(count * fixedSize);
        } else {
          for (let i = 0; i < count; i++) {
            skipValue(reader, elemType);
          }
        }
        return undefined;
      }

      const out: unknown[] = new Array(count);
      for (let i = 0; i < count; i++) {
        out[i] = readValue(reader, elemType);
      }
      return out;
    }
    default:
      throw new Error(`Unsupported GGUF value type ${valueType} for key '${key}'`);
  }
}

function skipValue(reader: BufferedFileReader, valueType: number): void {
  const fixedSize = FIXED_TYPE_SIZE[valueType];
  if (fixedSize !== undefined) {
    reader.skip(fixedSize);
    return;
  }
  if (valueType === GgufType.STRING) {
    reader.skipString();
    return;
  }
  if (valueType === GgufType.ARRAY) {
    const elemType = reader.readU32();
    const count = reader.readU64();
    const elemFixed = FIXED_TYPE_SIZE[elemType];
    if (elemFixed !== undefined) {
      reader.skip(count * elemFixed);
    } else {
      for (let i = 0; i < count; i++) {
        skipValue(reader, elemType);
      }
    }
    return;
  }
  throw new Error(`Unsupported GGUF skip value type ${valueType}`);
}

export interface ParsedTensorRecord {
  name: string;
  nDims: number;
  dims: number[];
  ggmlType: number;
  offset: number;
  sizeBytes: number;
}

export interface RawGgufHeader {
  filePath: string;
  fileSize: number;
  version: number;
  metadata: Record<string, unknown>;
  tensors: ParsedTensorRecord[];
}

function alignUp(value: number, alignment: number): number {
  const a = alignment > 0 ? alignment : 32;
  const rem = value % a;
  return rem === 0 ? value : value + (a - rem);
}

export function parseGgufHeader(filePath: string): RawGgufHeader {
  const stat = fs.statSync(filePath);
  const fd = fs.openSync(filePath, "r");
  try {
    const reader = new BufferedFileReader(fd, stat.size);
    const magic = reader.readU32();
    if (magic !== GGUF_MAGIC) {
      throw new Error(`Not a GGUF file (bad magic 0x${magic.toString(16)})`);
    }

    const version = reader.readU32();
    if (version < 2 || version > 3) {
      throw new Error(`Unsupported GGUF version ${version}`);
    }

    const tensorCount = reader.readU64();
    const metadataKvCount = reader.readU64();

    const metadata: Record<string, unknown> = {};
    for (let i = 0; i < metadataKvCount; i++) {
      const key = reader.readString();
      const valueType = reader.readU32();
      const val = readValue(reader, valueType, key);
      if (val !== undefined) {
        metadata[key] = val;
      }
    }

    const tensors: ParsedTensorRecord[] = [];
    for (let i = 0; i < tensorCount; i++) {
      const name = reader.readString();
      const nDims = reader.readU32();
      const dims: number[] = [];
      for (let d = 0; d < nDims; d++) {
        dims.push(reader.readU64());
      }
      const ggmlType = reader.readU32();
      const offset = reader.readU64();
      tensors.push({ name, nDims, dims, ggmlType, offset, sizeBytes: 0 });
    }

    const alignment = Number(metadata["general.alignment"] ?? 32);
    const tensorDataStart = alignUp(reader.offset, alignment);

    const byOffset = [...tensors].sort((a, b) => a.offset - b.offset);
    for (let i = 0; i < byOffset.length; i++) {
      const curr = byOffset[i];
      if (i + 1 < byOffset.length) {
        curr.sizeBytes = Math.max(0, byOffset[i + 1].offset - curr.offset);
      } else {
        curr.sizeBytes = Math.max(0, stat.size - (tensorDataStart + curr.offset));
      }
    }

    return {
      filePath,
      fileSize: stat.size,
      version,
      metadata,
      tensors,
    };
  } finally {
    fs.closeSync(fd);
  }
}

function numericMeta(meta: Record<string, unknown>, key: string, fallback = 0): number {
  const val = meta[key];
  if (typeof val === "number" && Number.isFinite(val)) return val;
  if (Array.isArray(val) && val.length > 0) {
    const nums = val.filter((x): x is number => typeof x === "number" && Number.isFinite(x) && x > 0);
    if (nums.length > 0) return Math.max(...nums);
  }
  return fallback;
}

function detectQuantFromFilename(filename: string): string | null {
  const match = filename.match(
    /(UD-[A-Z0-9_]+|IQ[1-4]_[A-Z0-9]+|Q[2-8]_[0-9A-Z_]+|BF16|F16|F32|MXFP4(?:_MOE)?)/i
  );
  return match ? match[1].toUpperCase() : null;
}

function isNextnTensor(name: string): boolean {
  return /(^|\.)nextn\./i.test(name);
}

function isPleNgramTensor(name: string): boolean {
  return /^per_layer_token_embd(\.|$)/i.test(name);
}

function isMoeExpertTensor(name: string): boolean {
  return /blk\.\d+\..*(exps|expert)/i.test(name);
}

function extractBlockIndex(name: string): number | null {
  const m = name.match(/^blk\.(\d+)\./);
  return m ? Number.parseInt(m[1], 10) : null;
}

export function inspectGgufModel(
  primaryPath: string,
  allShardPaths: string[] = [primaryPath],
  sidecarMtpPaths: string[] = []
): GgufModelInfo {
  const resolvedPrimary = path.resolve(primaryPath);
  const shardPaths = allShardPaths.length > 0 ? allShardPaths.map((p) => path.resolve(p)) : [resolvedPrimary];

  const primaryHeader = parseGgufHeader(resolvedPrimary);
  const allTensors: ParsedTensorRecord[] = [...primaryHeader.tensors];
  let totalSizeBytes = primaryHeader.fileSize;

  for (const shard of shardPaths) {
    if (shard === resolvedPrimary) continue;
    try {
      const h = parseGgufHeader(shard);
      totalSizeBytes += h.fileSize;
      allTensors.push(...h.tensors);
    } catch {
      try {
        totalSizeBytes += fs.statSync(shard).size;
      } catch {
        // ignore missing stat
      }
    }
  }

  const stat = fs.statSync(resolvedPrimary);
  const meta = primaryHeader.metadata;
  const arch = String(meta["general.architecture"] ?? "unknown");
  const baseName = path.basename(resolvedPrimary);
  const displayName = String(
    meta["general.name"] ??
      baseName
        .replace(/-\d{5}-of-\d{5}\.(gguf|gguf_file)$/i, "")
        .replace(/\.(gguf|gguf_file)$/i, "")
  );

  const isQwen4 =
    /^qwen4/i.test(arch) ||
    /qwen4/i.test(displayName) ||
    /qwen4/i.test(baseName);

  const blockCount = Math.max(1, numericMeta(meta, `${arch}.block_count`, 32));
  const contextLength = Math.max(512, numericMeta(meta, `${arch}.context_length`, 32768));
  const embeddingLength = Math.max(256, numericMeta(meta, `${arch}.embedding_length`, 4096));
  const headCount = Math.max(1, numericMeta(meta, `${arch}.attention.head_count`, 32));
  const headCountKv = Math.max(1, numericMeta(meta, `${arch}.attention.head_count_kv`, headCount));
  const headDimK = Math.max(
    32,
    numericMeta(meta, `${arch}.attention.key_length`, Math.round(embeddingLength / headCount))
  );
  const headDimV = Math.max(32, numericMeta(meta, `${arch}.attention.value_length`, headDimK));

  const expertCount = numericMeta(meta, `${arch}.expert_count`, 0);
  const expertUsedCount = numericMeta(meta, `${arch}.expert_used_count`, 0);

  let nextnPredictLayers = numericMeta(meta, `${arch}.nextn_predict_layers`, 0);

  let mtpTensorCount = 0;
  let mtpSizeBytes = 0;
  let pleTensorCount = 0;
  let pleSizeBytes = 0;
  let nonLayerBytes = 0;
  let totalMoeExpertBytes = 0;
  let totalAttentionDenseBytes = 0;
  const moeLayerSet = new Set<number>();
  const trunkLayerSet = new Set<number>();
  const nextnLayerSet = new Set<number>();

  for (const t of allTensors) {
    if (isPleNgramTensor(t.name)) {
      pleTensorCount += 1;
      pleSizeBytes += t.sizeBytes;
      continue;
    }
    const blk = extractBlockIndex(t.name);
    if (isNextnTensor(t.name)) {
      mtpTensorCount += 1;
      mtpSizeBytes += t.sizeBytes;
      if (blk !== null) nextnLayerSet.add(blk);
      continue;
    }
    if (blk === null) {
      nonLayerBytes += t.sizeBytes;
      continue;
    }
    trunkLayerSet.add(blk);
    if (isMoeExpertTensor(t.name)) {
      totalMoeExpertBytes += t.sizeBytes;
      moeLayerSet.add(blk);
    } else {
      totalAttentionDenseBytes += t.sizeBytes;
    }
  }

  if (nextnPredictLayers === 0 && nextnLayerSet.size > 0) {
    nextnPredictLayers = nextnLayerSet.size;
  }

  const mtpEmbedded = nextnPredictLayers > 0 || mtpTensorCount > 0;
  const trunkLayerCount = Math.max(
    1,
    blockCount - nextnPredictLayers,
    trunkLayerSet.size
  );

  // Hybrid linear/recurrent vs full-attention calculation (Qwen4 / QwenNext / Qwen3.5)
  let recurrentLayerCount = 0;
  const recMeta = meta[`${arch}.attention.recurrent_layers`];
  if (Array.isArray(recMeta)) {
    // Either boolean/0-1 mask per layer or explicit list of layer indices
    const looksBooleanOrMask =
      recMeta.length >= trunkLayerCount &&
      recMeta.every((v) => typeof v === "boolean" || v === 0 || v === 1);
    if (looksBooleanOrMask) {
      recurrentLayerCount = recMeta.filter((v) => v === true || v === 1).length;
    } else {
      recurrentLayerCount = recMeta.length;
    }
  } else {
    const fullAttnInterval = numericMeta(meta, `${arch}.full_attention_interval`, 0);
    if (fullAttnInterval > 1) {
      const fullCount = Math.max(1, Math.floor(trunkLayerCount / fullAttnInterval));
      recurrentLayerCount = Math.max(0, trunkLayerCount - fullCount);
    }
  }
  recurrentLayerCount = Math.min(recurrentLayerCount, Math.max(0, trunkLayerCount - 1));
  const fullAttentionLayerCount = Math.max(1, trunkLayerCount - recurrentLayerCount);

  const isMoe = expertCount > 1 || moeLayerSet.size > 0;
  const perLayerAvgBytes = Math.round(
    (totalAttentionDenseBytes + totalMoeExpertBytes) / trunkLayerCount
  );
  const moeExpertLayerBytes =
    moeLayerSet.size > 0 ? Math.round(totalMoeExpertBytes / moeLayerSet.size) : 0;

  const fileTypeCode = meta["general.file_type"];
  const quantType =
    detectQuantFromFilename(baseName) ??
    (typeof fileTypeCode === "number" ? FILE_TYPE_NAMES[fileTypeCode] : undefined) ??
    "UNKNOWN";

  const isSidecarMtpFile =
    (/^mtp[-_.]/i.test(baseName) || /\.mtp\./i.test(baseName)) ||
    (allTensors.length > 0 && mtpTensorCount / allTensors.length >= 0.5 && trunkLayerSet.size === 0);

  const pleNgramSize = numericMeta(meta, `${arch}.ple.ngram_size`, 0);
  const hasPleMeta =
    pleNgramSize > 0 ||
    Boolean(meta[`${arch}.ple.layers`]) ||
    numericMeta(meta, `${arch}.embedding_length_per_layer_input`, 0) > 0;
  const pleEmbedded = pleSizeBytes > 0;
  const usesPleNgram = hasPleMeta || pleEmbedded;
  const isPleNgramFile =
    (allTensors.length > 0 && pleTensorCount > 0 && trunkLayerSet.size === 0) ||
    (trunkLayerSet.size === 0 &&
      !isSidecarMtpFile &&
      /(^|[-_.\\/])(ngram|engram|ple)([-_.\\/]|$)/i.test(resolvedPrimary));
  const isMmprojFile = /mmproj/i.test(path.basename(resolvedPrimary));

  return {
    id: baseName
      .replace(/-\d{5}-of-\d{5}\.(gguf|gguf_file)$/i, "")
      .replace(/\.(gguf|gguf_file)$/i, ""),
    name: displayName,
    path: resolvedPrimary,
    directory: path.dirname(resolvedPrimary),
    architecture: arch,
    isQwen4,
    quantType,
    fileSizeBytes: totalSizeBytes,
    shardCount: shardPaths.length,
    blockCount,
    contextLength,
    embeddingLength,
    headCount,
    headCountKv,
    headDimK,
    headDimV,
    recurrentLayerCount,
    fullAttentionLayerCount,
    isMoe,
    expertCount,
    expertUsedCount,
    mtpEmbedded,
    nextnPredictLayers,
    mtpTensorCount,
    mtpSizeBytes,
    perLayerAvgBytes,
    moeExpertLayerBytes,
    nonLayerBytes,
    isSidecarMtpFile,
    sidecarMtpPaths,
    usesPleNgram,
    pleEmbedded,
    pleNgramSize,
    pleSizeBytes,
    isPleNgramFile,
    pleNgramPaths: [],
    isMmprojFile,
    mmprojPaths: [],
    modifiedAt: stat.mtimeMs,
  };
}
