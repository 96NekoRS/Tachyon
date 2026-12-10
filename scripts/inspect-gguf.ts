import { parseGgufHeader } from "../server/src/gguf/parser";

const file = process.argv[2];
const h = parseGgufHeader(file);
console.log("version:", h.version);
const meta = h.metadata as Record<string, unknown>;
for (const [k, v] of Object.entries(meta)) {
  const s = JSON.stringify(v);
  console.log("META", k, s.length > 300 ? s.slice(0, 300) + "..." : s);
}
console.log("tensors:", h.tensors.length);
const byType = new Map<string, { count: number; bytes: number }>();
for (const t of h.tensors) {
  const e = byType.get(t.typeName ?? String(t.type)) ?? { count: 0, bytes: 0 };
  e.count += 1;
  e.bytes += t.sizeBytes;
  byType.set(t.typeName ?? String(t.type), e);
}
for (const [k, v] of byType) console.log("TYPE", k, v.count, (v.bytes / 1e9).toFixed(2), "GB");
console.log("--- first 80 tensors ---");
for (const t of h.tensors.slice(0, 80)) console.log(t.name, t.typeName ?? t.type, t.dims.join("x"), (t.sizeBytes / 1e6).toFixed(2), "MB");
console.log("--- sample blk.0 ---");
for (const t of h.tensors.filter((t) => t.name.startsWith("blk.0."))) console.log(t.name, t.typeName ?? t.type, t.dims.join("x"), (t.sizeBytes / 1e6).toFixed(2), "MB");
console.log("--- sample blk.3 (full attn) ---");
for (const t of h.tensors.filter((t) => t.name.startsWith("blk.3."))) console.log(t.name, t.typeName ?? t.type, t.dims.join("x"), (t.sizeBytes / 1e6).toFixed(2), "MB");
console.log("--- non-blk ---");
for (const t of h.tensors.filter((t) => !t.name.startsWith("blk."))) console.log(t.name, t.typeName ?? t.type, t.dims.join("x"), (t.sizeBytes / 1e6).toFixed(2), "MB");