import { afterAll, describe, expect, test } from "bun:test";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { extractZipWithDotNet } from "../server/src/runtime/downloader.ts";

const tempDirs: string[] = [];
afterAll(() => {
  for (const dir of tempDirs) fs.rmSync(dir, { recursive: true, force: true });
});

describe("llama.cpp archive extraction", () => {
  test("extracts a zip with .NET when Expand-Archive is unavailable", async () => {
    const root = fs.mkdtempSync(path.join(os.tmpdir(), "tachyon-unzip-"));
    tempDirs.push(root);
    const src = path.join(root, "src", "nested");
    fs.mkdirSync(src, { recursive: true });
    fs.writeFileSync(path.join(src, "hello.txt"), "llama.cpp");
    const zipPath = path.join(root, "runtime.zip");
    const pack = Bun.spawn(["tar", "-a", "-cf", zipPath, "-C", path.join(root, "src"), "nested"], {
      stdout: "pipe",
      stderr: "pipe",
    });
    const [packErr, packCode] = await Promise.all([
      new Response(pack.stderr).text(),
      pack.exited,
    ]);
    expect(packCode, packErr).toBe(0);

    const dest = path.join(root, "out");
    await extractZipWithDotNet(zipPath, dest);
    expect(fs.readFileSync(path.join(dest, "nested", "hello.txt"), "utf8")).toBe("llama.cpp");
  });
});
