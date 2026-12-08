import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";
import { getAssetsDir } from "../server/src/config.ts";

const CRC_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) {
      c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[n] = c >>> 0;
  }
  return table;
})();

function crc32(buf: Buffer): number {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function pngChunk(type: string, data: Buffer): Buffer {
  const typeBuf = Buffer.from(type, "ascii");
  const lenBuf = Buffer.allocUnsafe(4);
  lenBuf.writeUInt32BE(data.length, 0);
  const crcInput = Buffer.concat([typeBuf, data]);
  const crcBuf = Buffer.allocUnsafe(4);
  crcBuf.writeUInt32BE(crc32(crcInput), 0);
  return Buffer.concat([lenBuf, crcInput, crcBuf]);
}

function inRoundedRect(nx: number, ny: number, half: number, radius: number): boolean {
  const ax = Math.abs(nx - 32);
  const ay = Math.abs(ny - 32);
  const inner = half - radius;
  if (ax > half || ay > half) return false;
  if (ax <= inner || ay <= inner) return true;
  const dx = ax - inner;
  const dy = ay - inner;
  return dx * dx + dy * dy <= radius * radius;
}

function inTachyonGlyph(nx: number, ny: number): boolean {
  const sx = nx - (32 - ny) * 0.16;
  // Forward-swept top bar
  if (ny >= 16.5 && ny <= 24.0 && sx >= 14.5 && sx <= 49.5) return true;
  // Forward-swept stem
  if (ny >= 24.0 && ny <= 48.5 && sx >= 28.0 && sx <= 36.0) return true;
  return false;
}

/**
 * Generates an RGBA PNG buffer of size x size matching assets/icon.svg (#ec4899->#be185d + white "T").
 */
export function generatePngBuffer(size: number): Buffer {
  const stride = size * 4 + 1;
  const raw = Buffer.alloc(stride * size);
  const samples = 4; // 4x4 supersampling for crisp anti-aliased edges
  const invSamples2 = 1 / (samples * samples);

  for (let y = 0; y < size; y++) {
    const rowStart = y * stride;
    raw[rowStart] = 0; // PNG filter type 0 (None)
    const gradT = size > 1 ? y / (size - 1) : 0;
    const bgR = 236 + (190 - 236) * gradT;
    const bgG = 72 + (24 - 72) * gradT;
    const bgB = 153 + (93 - 153) * gradT;

    for (let x = 0; x < size; x++) {
      let bgHits = 0;
      let fgHits = 0;
      for (let sy = 0; sy < samples; sy++) {
        const ny = ((y + (sy + 0.5) / samples) / size) * 64;
        for (let sx = 0; sx < samples; sx++) {
          const nx = ((x + (sx + 0.5) / samples) / size) * 64;
          if (inRoundedRect(nx, ny, 31.5, 14.0)) {
            bgHits += 1;
            if (inTachyonGlyph(nx, ny)) {
              fgHits += 1;
            }
          }
        }
      }

      const bgAlpha = bgHits * invSamples2;
      const fgMix = bgHits > 0 ? fgHits / bgHits : 0;

      // Vertical pink gradient blended cleanly toward white #ffffff for glyph coverage
      const r = Math.round(bgR + (255 - bgR) * fgMix);
      const g = Math.round(bgG + (255 - bgG) * fgMix);
      const b = Math.round(bgB + (255 - bgB) * fgMix);
      const a = Math.round(bgAlpha * 255);

      const offset = rowStart + 1 + x * 4;
      raw[offset] = r;
      raw[offset + 1] = g;
      raw[offset + 2] = b;
      raw[offset + 3] = a;
    }
  }

  const ihdr = Buffer.allocUnsafe(13);
  ihdr.writeUInt32BE(size, 0);
  ihdr.writeUInt32BE(size, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 6; // color type RGBA
  ihdr[10] = 0; // compression
  ihdr[11] = 0; // filter
  ihdr[12] = 0; // interlace

  const idat = zlib.deflateSync(raw, { level: 9 });
  const signature = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
  return Buffer.concat([
    signature,
    pngChunk("IHDR", ihdr),
    pngChunk("IDAT", idat),
    pngChunk("IEND", Buffer.alloc(0)),
  ]);
}

/**
 * Generates a multi-resolution Windows .ico buffer embedding PNG icon frames.
 */
export function generateIcoBuffer(sizes: number[] = [16, 32, 48, 64, 128, 256]): Buffer {
  const frames = sizes.map((size) => ({ size, png: generatePngBuffer(size) }));
  const headerSize = 6;
  const dirEntrySize = 16;
  let dataOffset = headerSize + frames.length * dirEntrySize;

  const header = Buffer.allocUnsafe(headerSize);
  header.writeUInt16LE(0, 0); // reserved
  header.writeUInt16LE(1, 2); // image type 1 = ICO
  header.writeUInt16LE(frames.length, 4);

  const entries: Buffer[] = [];
  for (const frame of frames) {
    const entry = Buffer.allocUnsafe(dirEntrySize);
    entry[0] = frame.size >= 256 ? 0 : frame.size;
    entry[1] = frame.size >= 256 ? 0 : frame.size;
    entry[2] = 0; // color palette count
    entry[3] = 0; // reserved
    entry.writeUInt16LE(1, 4); // color planes
    entry.writeUInt16LE(32, 6); // bits per pixel
    entry.writeUInt32LE(frame.png.length, 8);
    entry.writeUInt32LE(dataOffset, 12);
    dataOffset += frame.png.length;
    entries.push(entry);
  }

  return Buffer.concat([header, ...entries, ...frames.map((f) => f.png)]);
}

/**
 * Generates icon.ico, icon-192.png, and icon-512.png into assetsDir when missing or forced.
 */
export function ensureAppIcons(
  assetsDir: string,
  force = false
): { icoPath: string; png192Path: string; png512Path: string } {
  fs.mkdirSync(assetsDir, { recursive: true });
  const icoPath = path.join(assetsDir, "icon.ico");
  const png192Path = path.join(assetsDir, "icon-192.png");
  const png512Path = path.join(assetsDir, "icon-512.png");

  if (force || !fs.existsSync(icoPath)) {
    fs.writeFileSync(icoPath, generateIcoBuffer());
  }
  if (force || !fs.existsSync(png192Path)) {
    fs.writeFileSync(png192Path, generatePngBuffer(192));
  }
  if (force || !fs.existsSync(png512Path)) {
    fs.writeFileSync(png512Path, generatePngBuffer(512));
  }

  return { icoPath, png192Path, png512Path };
}

if (import.meta.main) {
  const result = ensureAppIcons(getAssetsDir(), true);
  console.log("[generate-icon] Generated:", result);
}
