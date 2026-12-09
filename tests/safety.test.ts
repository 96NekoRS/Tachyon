import { describe, expect, test } from "bun:test";
import os from "node:os";
import path from "node:path";
import { readUsageAccounting } from "../server/src/routes/openai.ts";
import { resolveHuggingFaceDownloadPath } from "../server/src/runtime/hf-downloader.ts";
import { isContainedPath, isLoopbackAddress } from "../server/src/safe-path.ts";

describe("request safety helpers", () => {
  test("path containment rejects sibling directories that share a prefix", () => {
    const root = path.resolve(os.tmpdir(), "tachyon-dist");
    expect(isContainedPath(root, path.join(root, "index.html"))).toBe(true);
    expect(isContainedPath(root, root)).toBe(true);
    expect(isContainedPath(root, path.resolve(root, "../tachyon-dist-evil/secret.txt"))).toBe(false);
    expect(isContainedPath(root, path.resolve(root, "../package.json"))).toBe(false);
  });

  test("loopback detection accepts local addresses only", () => {
    expect(isLoopbackAddress("127.0.0.1")).toBe(true);
    expect(isLoopbackAddress("127.0.0.8")).toBe(true);
    expect(isLoopbackAddress("::1")).toBe(true);
    expect(isLoopbackAddress("::ffff:127.0.0.1")).toBe(true);
    expect(isLoopbackAddress("192.168.1.20")).toBe(false);
    expect(isLoopbackAddress(null)).toBe(false);
    expect(isLoopbackAddress("")).toBe(false);
  });

  test("usage accounting does not add cached tokens on top of OpenAI prompt_tokens", () => {
    const both = readUsageAccounting({
      prompt_tokens: 100,
      completion_tokens: 8,
      total_tokens: 108,
      input_tokens: 100,
      cache_read_input_tokens: 80,
      prompt_tokens_details: { cached_tokens: 80 },
    });
    expect(both.promptTokens).toBe(100);
    expect(both.cachedTokens).toBe(80);
    expect(both.completionTokens).toBe(8);
    expect(both.totalTokens).toBe(108);

    const anthropic = readUsageAccounting({
      input_tokens: 20,
      output_tokens: 5,
      cache_read_input_tokens: 80,
    });
    expect(anthropic.promptTokens).toBe(100);
    expect(anthropic.cachedTokens).toBe(80);
    expect(anthropic.completionTokens).toBe(5);
    expect(anthropic.totalTokens).toBe(105);
  });

  test("HuggingFace downloads cannot escape the models directory", () => {
    const modelsDir = path.resolve(os.tmpdir(), "tachyon-models");
    const dest = resolveHuggingFaceDownloadPath(
      modelsDir,
      "owner/model",
      "subdir/model.gguf"
    );
    expect(dest.endsWith(path.join("owner--model", "subdir", "model.gguf"))).toBe(true);
    expect(() =>
      resolveHuggingFaceDownloadPath(modelsDir, "owner/model", "../../windows/system32/evil.gguf")
    ).toThrow(/unsafe|outside/i);
    expect(() =>
      resolveHuggingFaceDownloadPath(modelsDir, "owner/model", "/etc/passwd")
    ).toThrow(/unsafe|outside/i);
  });
});
