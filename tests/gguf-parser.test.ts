import { afterAll, describe, expect, test } from "bun:test";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { inspectGgufModel } from "../server/src/gguf/parser.ts";
import { scanModelDirectories, scanModelLibrary } from "../server/src/gguf/scanner.ts";

type KvEntry =
  | { key: string; type: "uint32"; value: number }
  | { key: string; type: "string"; value: string }
  | { key: string; type: "bool_array"; value: boolean[] }
  | { key: string; type: "string_array"; value: string[] };

interface TensorSpec {
  name: string;
  dims: number[];
  ggmlType?: number;
  byteSize: number;
}

function buildSyntheticGguf(kvs: KvEntry[], tensors: TensorSpec[]): Uint8Array {
  const chunks: Buffer[] = [];
  const pushU32 = (n: number) => {
    const b = Buffer.allocUnsafe(4);
    b.writeUInt32LE(n, 0);
    chunks.push(b);
  };
  const pushU64 = (n: number) => {
    const b = Buffer.allocUnsafe(8);
    b.writeBigUInt64LE(BigInt(n), 0);
    chunks.push(b);
  };
  const pushStr = (s: string) => {
    const utf = Buffer.from(s, "utf8");
    pushU64(utf.length);
    chunks.push(utf);
  };

  // Magic "GGUF", version 3, tensorCount, kvCount
  pushU32(0x46554747);
  pushU32(3);
  pushU64(tensors.length);
  pushU64(kvs.length);

  for (const kv of kvs) {
    pushStr(kv.key);
    if (kv.type === "uint32") {
      pushU32(4);
      pushU32(kv.value);
    } else if (kv.type === "string") {
      pushU32(8);
      pushStr(kv.value);
    } else if (kv.type === "bool_array") {
      pushU32(9);
      pushU32(7); // BOOL
      pushU64(kv.value.length);
      for (const b of kv.value) {
        chunks.push(Buffer.from([b ? 1 : 0]));
      }
    } else if (kv.type === "string_array") {
      pushU32(9);
      pushU32(8); // STRING
      pushU64(kv.value.length);
      for (const s of kv.value) {
        pushStr(s);
      }
    }
  }

  let runningOffset = 0;
  for (const t of tensors) {
    pushStr(t.name);
    pushU32(t.dims.length);
    for (const d of t.dims) pushU64(d);
    pushU32(t.ggmlType ?? 12); // Q4_K
    pushU64(runningOffset);
    runningOffset += t.byteSize;
  }

  const headerBuf = Buffer.concat(chunks);
  const rem = headerBuf.length % 32;
  const padLen = rem === 0 ? 0 : 32 - rem;
  const totalPayload = Buffer.alloc(padLen + runningOffset);
  return new Uint8Array(Buffer.concat([headerBuf, totalPayload]));
}

const tempDirs: string[] = [];
function makeTempDir(): string {
  const d = fs.mkdtempSync(path.join(os.tmpdir(), "tachyon-gguf-"));
  tempDirs.push(d);
  return d;
}

afterAll(() => {
  for (const d of tempDirs) {
    fs.rmSync(d, { recursive: true, force: true });
  }
});

describe("GGUF binary parser & scanner", () => {
  test("parses Qwen4Exp MoE + hybrid recurrent + embedded MTP NextN + skips large vocab arrays", () => {
    const dir = makeTempDir();
    const modelPath = path.join(dir, "Qwen4-35B-A3B-Q4_K_M.gguf");

    // 40 trunk layers (30 recurrent + 10 full attention) + 1 NextN MTP block = 41
    const recurrentMask = Array.from({ length: 40 }, (_, i) => i % 4 !== 3);
    const vocab = Array.from({ length: 200 }, (_, i) => `tok_${i}`);

    const bytes = buildSyntheticGguf(
      [
        { key: "general.architecture", type: "string", value: "qwen4exp" },
        { key: "general.name", type: "string", value: "Qwen4-35B-A3B-Instruct" },
        { key: "general.file_type", type: "uint32", value: 15 }, // Q4_K_M
        { key: "qwen4exp.block_count", type: "uint32", value: 41 },
        { key: "qwen4exp.context_length", type: "uint32", value: 262144 },
        { key: "qwen4exp.embedding_length", type: "uint32", value: 2048 },
        { key: "qwen4exp.attention.head_count", type: "uint32", value: 16 },
        { key: "qwen4exp.attention.head_count_kv", type: "uint32", value: 4 },
        { key: "qwen4exp.attention.key_length", type: "uint32", value: 128 },
        { key: "qwen4exp.attention.value_length", type: "uint32", value: 128 },
        { key: "qwen4exp.attention.recurrent_layers", type: "bool_array", value: recurrentMask },
        { key: "qwen4exp.expert_count", type: "uint32", value: 128 },
        { key: "qwen4exp.expert_used_count", type: "uint32", value: 8 },
        { key: "qwen4exp.nextn_predict_layers", type: "uint32", value: 1 },
        { key: "tokenizer.ggml.tokens", type: "string_array", value: vocab },
      ],
      [
        { name: "token_embd.weight", dims: [2048, 151936], byteSize: 4096 },
        { name: "blk.0.attn_q.weight", dims: [2048, 2048], byteSize: 2048 },
        { name: "blk.0.ffn_gate_exps.weight", dims: [2048, 1024, 128], byteSize: 16384 },
        { name: "blk.1.attn_q.weight", dims: [2048, 2048], byteSize: 2048 },
        { name: "blk.1.ffn_gate_exps.weight", dims: [2048, 1024, 128], byteSize: 16384 },
        { name: "blk.40.nextn.eh_proj.weight", dims: [4096, 2048], byteSize: 8192 },
        { name: "blk.40.nextn.enorm.weight", dims: [2048], byteSize: 512 },
        { name: "output.weight", dims: [2048, 151936], byteSize: 4096 },
      ]
    );

    fs.writeFileSync(modelPath, bytes);
    const info = inspectGgufModel(modelPath);

    expect(info.architecture).toBe("qwen4exp");
    expect(info.isQwen4).toBe(true);
    expect(info.quantType).toBe("Q4_K_M");
    expect(info.blockCount).toBe(41);
    expect(info.contextLength).toBe(262144);
    expect(info.isMoe).toBe(true);
    expect(info.expertCount).toBe(128);
    expect(info.expertUsedCount).toBe(8);
    expect(info.mtpEmbedded).toBe(true);
    expect(info.nextnPredictLayers).toBe(1);
    expect(info.mtpTensorCount).toBe(2);
    expect(info.mtpSizeBytes).toBe(8192 + 512);
    expect(info.nonLayerBytes).toBe(8192);
    expect(info.moeExpertLayerBytes).toBe(16384);
    expect(info.recurrentLayerCount).toBe(30);
    expect(info.fullAttentionLayerCount).toBe(10);
  });

  test("deduplicates split GGUF shards and pairs standalone MTP sidecars", () => {
    const dir = makeTempDir();
    const shard1 = path.join(dir, "Llama-3-8B-Q4_K_M-00001-of-00002.gguf");
    const shard2 = path.join(dir, "Llama-3-8B-Q4_K_M-00002-of-00002.gguf");
    const sidecar = path.join(dir, "mtp-Llama-3-8B-Q4_0.gguf");

    fs.writeFileSync(
      shard1,
      buildSyntheticGguf(
        [
          { key: "general.architecture", type: "string", value: "llama" },
          { key: "llama.block_count", type: "uint32", value: 32 },
          { key: "llama.context_length", type: "uint32", value: 8192 },
        ],
        [{ name: "blk.0.attn_q.weight", dims: [4096, 4096], byteSize: 4096 }]
      )
    );
    fs.writeFileSync(
      shard2,
      buildSyntheticGguf(
        [{ key: "general.architecture", type: "string", value: "llama" }],
        [{ name: "blk.16.attn_q.weight", dims: [4096, 4096], byteSize: 8192 }]
      )
    );
    fs.writeFileSync(
      sidecar,
      buildSyntheticGguf(
        [{ key: "general.architecture", type: "string", value: "llama" }],
        [
          { name: "blk.32.nextn.eh_proj.weight", dims: [4096, 4096], byteSize: 2048 },
          { name: "blk.32.nextn.enorm.weight", dims: [4096], byteSize: 512 },
        ]
      )
    );

    const scanned = scanModelDirectories([dir]);
    expect(scanned.length).toBe(1);
    expect(scanned[0].shardCount).toBe(2);
    expect(scanned[0].isQwen4).toBe(false);
    expect(scanned[0].sidecarMtpPaths).toEqual([path.resolve(sidecar)]);
  });

  test("detects embedded per_layer_token_embd separately from nonLayerBytes and discovers n-gram folder files", () => {
    const dir = makeTempDir();
    const modelsDir = path.join(dir, "models");
    const ngramDir = path.join(dir, "ngram-store");
    fs.mkdirSync(modelsDir, { recursive: true });
    fs.mkdirSync(ngramDir, { recursive: true });

    const modelPath = path.join(modelsDir, "Qwen4-35B-A3B-Q4_K_M.gguf");
    const externalPlePath = path.join(ngramDir, "Qwen4-35B-A3B-engram-Q8_0.gguf");

    fs.writeFileSync(
      modelPath,
      buildSyntheticGguf(
        [
          { key: "general.architecture", type: "string", value: "qwen4exp" },
          { key: "qwen4exp.block_count", type: "uint32", value: 40 },
          { key: "qwen4exp.ple.ngram_size", type: "uint32", value: 3 },
        ],
        [
          { name: "token_embd.weight", dims: [2048, 151936], byteSize: 4096 },
          { name: "per_layer_token_embd.weight", dims: [256, 500000], byteSize: 65536 },
          { name: "blk.0.attn_q.weight", dims: [2048, 2048], byteSize: 2048 },
        ]
      )
    );

    fs.writeFileSync(
      externalPlePath,
      buildSyntheticGguf(
        [{ key: "general.architecture", type: "string", value: "qwen4exp" }],
        [{ name: "per_layer_token_embd.weight", dims: [256, 500000], byteSize: 131072 }]
      )
    );

    const parsed = inspectGgufModel(modelPath);
    expect(parsed.usesPleNgram).toBe(true);
    expect(parsed.pleEmbedded).toBe(true);
    expect(parsed.pleNgramSize).toBe(3);
    expect(parsed.pleSizeBytes).toBe(65536);
    expect(parsed.nonLayerBytes).toBe(4096);

    const library = scanModelLibrary([modelsDir], [ngramDir]);
    expect(library.models.length).toBe(1);
    expect(library.ngramFiles.length).toBe(1);
    expect(library.ngramFiles[0].path).toBe(path.resolve(externalPlePath));
    expect(library.ngramFiles[0].hasPerLayerEmbdTensor).toBe(true);
    expect(library.models[0].pleNgramPaths).toEqual([path.resolve(externalPlePath)]);
  });

  test("auto-discovers <modelDir>/ngram/ at deep paths with zero ngramDirs configured", () => {
    const root = makeTempDir();
    const deepModelDir = path.join(root, "org", "repo", "quant", "v2", "nested");
    const localNgramDir = path.join(deepModelDir, "ngram");
    fs.mkdirSync(localNgramDir, { recursive: true });

    const deepModelPath = path.join(deepModelDir, "Qwen4-Deep-Q4_K_M.gguf");
    const localNgramPath = path.join(localNgramDir, "Qwen4-Deep-ngram-Q8_0.gguf");

    fs.writeFileSync(
      deepModelPath,
      buildSyntheticGguf(
        [
          { key: "general.architecture", type: "string", value: "qwen4exp" },
          { key: "qwen4exp.block_count", type: "uint32", value: 40 },
          { key: "qwen4exp.ple.ngram_size", type: "uint32", value: 3 },
        ],
        [{ name: "blk.0.attn_q.weight", dims: [2048, 2048], byteSize: 2048 }]
      )
    );
    fs.writeFileSync(
      localNgramPath,
      buildSyntheticGguf(
        [{ key: "general.architecture", type: "string", value: "unknown" }],
        [{ name: "per_layer_token_embd.weight", dims: [256, 1000], byteSize: 32768 }]
      )
    );

    const library = scanModelLibrary([root], []);
    expect(library.models.length).toBe(1);
    expect(library.ngramFiles.length).toBe(1);
    expect(library.ngramFiles[0].path).toBe(path.resolve(localNgramPath));
    expect(library.models[0].pleNgramPaths[0]).toBe(path.resolve(localNgramPath));
  });

  test("pairs an mmproj GGUF in the model directory and does not list it as a model", () => {
    const root = makeTempDir();
    const modelPath = path.join(root, "Qwen4-35B-A3B.gguf");
    const mmprojPath = path.join(root, "mmproj-Qwen4-35B-A3B-BF16.gguf");
    fs.writeFileSync(
      modelPath,
      buildSyntheticGguf(
        [
          { key: "general.architecture", type: "string", value: "qwen4exp" },
          { key: "qwen4exp.block_count", type: "uint32", value: 8 },
        ],
        [{ name: "blk.0.attn_q.weight", dims: [64, 64], byteSize: 256 }]
      )
    );
    fs.writeFileSync(mmprojPath, Buffer.from("not-a-real-gguf"));

    const library = scanModelLibrary([root], []);
    expect(library.models.map((model) => model.name)).not.toContain("mmproj-Qwen4-35B-A3B-BF16");
    expect(library.models).toHaveLength(1);
    expect(library.models[0].mmprojPaths).toEqual([path.resolve(mmprojPath)]);
    expect(library.models[0].isMmprojFile).toBe(false);
  });
});
