import { afterAll, beforeEach, describe, expect, test } from "bun:test";
import {
  clearCompactionAnchorCache,
  compactToolOutput,
  compressChatCompletionContext,
  estimateChatRequestTokens,
  groupIntoTurnBlocks,
  parseExceedContextError,
  type ChatMessage,
} from "../server/src/context/compressor.ts";

let mockServer: ReturnType<typeof Bun.serve> | null = null;

afterAll(() => {
  if (mockServer) mockServer.stop(true);
});

beforeEach(() => {
  clearCompactionAnchorCache();
});

describe("Multi-stage Context Compression Engine", () => {
  test("Stage 1 hygiene strips old reasoning_content, deduplicates superseded tool reads, and cleans ANSI spam", async () => {
    const repeatedFile = "Line 1 content\n".repeat(45);
    const messages: ChatMessage[] = [
      { role: "system", content: "You are a helpful coding assistant." },
      { role: "user", content: "Read config" },
      {
        role: "assistant",
        content: "Reading file",
        reasoning_content: "A".repeat(2500),
        tool_calls: [{ id: "tc1", type: "function", function: { name: "read_file", arguments: "{\"path\":\"app.ts\"}" } }],
      },
      { role: "tool", tool_call_id: "tc1", name: "read_file", content: `\x1b[32m${repeatedFile}\x1b[0m` },
      { role: "user", content: "Read again" },
      {
        role: "assistant",
        content: "Reading again",
        reasoning_content: "B".repeat(1600),
        tool_calls: [{ id: "tc2", type: "function", function: { name: "read_file", arguments: "{\"path\":\"app.ts\"}" } }],
      },
      { role: "tool", tool_call_id: "tc2", name: "read_file", content: `${repeatedFile}\n${"duplicate log line\n".repeat(12)}` },
      { role: "user", content: "Recent question" },
      { role: "assistant", content: "Recent answer", reasoning_content: "Recent thinking must stay!" },
      { role: "user", content: "Follow-up" },
    ];

    const est = estimateChatRequestTokens({ messages });
    // Choose nCtx so hygiene alone can bring usage below targetPct
    const nCtx = Math.round(est * 1.05);

    const res = await compressChatCompletionContext({
      messages,
      model: "qwen4-test",
      nCtx,
      mode: "hybrid",
      triggerPct: 75,
      targetPct: 60,
      preserveRecentMessages: 3,
      upstreamBase: null,
    });

    expect(res.compressed).toBe(true);
    expect(res.stage).toBe("hygiene");
    expect(res.tokensSaved).toBeGreaterThan(0);

    // Recent assistant reasoning is preserved untouched
    const recentAssistant = res.messages.find((m) => m.content === "Recent answer");
    expect(recentAssistant?.reasoning_content).toBe("Recent thinking must stay!");

    // Old assistant reasoning was stripped
    const oldAssistant = res.messages.find((m) => m.content === "Reading file");
    expect(oldAssistant?.reasoning_content).toBeUndefined();

    // First duplicate read of app.ts was deduplicated into a marker
    const firstTool = res.messages.find((m) => m.tool_call_id === "tc1");
    expect(String(firstTool?.content)).toContain("Superseded earlier tool output");
  });

  test("Stage 2 compactToolOutput preserves head, tail, errors, and symbol declarations", () => {
    const noiseLines = Array.from({ length: 120 }, (_, i) => `verbose trace entry line #${i}`);
    const full = [
      "HEADER_START: src/server.ts",
      "export async function startServer(port: number) {",
      ...noiseLines.slice(0, 60),
      "Error: EADDRINUSE port 8080 already bound",
      ...noiseLines.slice(60),
      "TAIL_RESULT: exit code 1",
    ].join("\n");

    const compacted = compactToolOutput(full, 650);
    expect(compacted.length).toBeLessThanOrEqual(660);
    expect(compacted).toContain("HEADER_START: src/server.ts");
    expect(compacted).toContain("export async function startServer");
    expect(compacted).toContain("Error: EADDRINUSE");
    expect(compacted).toContain("TAIL_RESULT: exit code 1");
  });

  test("Stage 3 hybrid LLM summary uses cache_prompt:false & enable_thinking:false, keeps tool pairs atomic, and falls back to extractive", async () => {
    let seenSummarizerBody = null as Record<string, unknown> | null;
    let shouldFail = false;

    mockServer = Bun.serve({
      port: 0,
      hostname: "127.0.0.1",
      async fetch(req) {
        const url = new URL(req.url);
        if (url.pathname === "/v1/chat/completions") {
          seenSummarizerBody = (await req.json()) as Record<string, unknown>;
          if (shouldFail) {
            return new Response("upstream error", { status: 500 });
          }
          return Response.json({
            choices: [
              {
                index: 0,
                message: {
                  role: "assistant",
                  content:
                    "## Goal\nFix auth bug in src/auth.ts.\n## Progress\nIdentified token expiry check at line 42.",
                },
              },
            ],
          });
        }
        return new Response("Not Found", { status: 404 });
      },
    });

    const upstreamBase = `http://127.0.0.1:${mockServer.port}`;
    const messages: ChatMessage[] = [
      { role: "system", content: "System instructions for agent." },
    ];
    for (let i = 0; i < 6; i++) {
      messages.push({ role: "user", content: `Task step ${i}: inspect src/module_${i}.ts ` + "details ".repeat(65) });
      messages.push({
        role: "assistant",
        content: `Checking step ${i}.`,
        tool_calls: [{ id: `call_${i}`, type: "function", function: { name: "read_file", arguments: `{"path":"src/module_${i}.ts"}` } }],
      });
      messages.push({
        role: "tool",
        tool_call_id: `call_${i}`,
        name: "read_file",
        content: `Contents of src/module_${i}.ts:\n` + `export const v${i} = ${i};\n`.repeat(15),
      });
    }
    messages.push({ role: "user", content: "Final step check." });

    const res = await compressChatCompletionContext({
      messages,
      model: "Qwen4-Test",
      nCtx: 2048,
      maxTokens: 256,
      mode: "hybrid",
      triggerPct: 80,
      targetPct: 55,
      preserveRecentMessages: 4,
      upstreamBase,
    });

    expect(res.compressed).toBe(true);
    expect(res.stage).toBe("llm_summary");
    expect(seenSummarizerBody?.cache_prompt).toBe(false);
    expect((seenSummarizerBody?.chat_template_kwargs as { enable_thinking?: boolean })?.enable_thinking).toBe(false);
    expect(seenSummarizerBody?.reasoning_effort).toBe("off");
    expect(seenSummarizerBody?.tools).toBeUndefined();
    expect(res.messages[0].role).toBe("system");
    expect(String(res.messages[1].content)).toContain("[Compressed Conversation Context Summary]");
    expect(String(res.messages[1].content)).toContain("src/auth.ts");

    // Verify tool_call -> tool invariant across the entire compressed array
    for (let i = 0; i < res.messages.length; i++) {
      if (res.messages[i].role === "tool") {
        // Must belong to a preceding assistant tool_call block
        let foundOwner = false;
        for (let k = i - 1; k >= 0; k--) {
          if (res.messages[k].role === "tool") continue;
          if (res.messages[k].role === "assistant" && Array.isArray(res.messages[k].tool_calls)) {
            foundOwner = true;
          }
          break;
        }
        expect(foundOwner).toBe(true);
      }
    }

    // Fallback to extractive when LLM summary endpoint fails
    clearCompactionAnchorCache();
    shouldFail = true;
    const fallbackRes = await compressChatCompletionContext({
      messages,
      model: "Qwen4-Test",
      nCtx: 2048,
      maxTokens: 256,
      mode: "hybrid",
      triggerPct: 80,
      targetPct: 55,
      preserveRecentMessages: 4,
      upstreamBase,
    });
    expect(fallbackRes.compressed).toBe(true);
    expect(fallbackRes.stage).toBe("extractive");
    expect(String(fallbackRes.messages[1].content)).toContain("[Compressed Conversation Context Summary]");
    expect(String(fallbackRes.messages[1].content)).toContain("src/module_0.ts");
  });

  test("Prefix-anchored rolling cache yields byte-identical prefix hits across turns", async () => {
    const turnMessages: ChatMessage[] = [
      { role: "system", content: "Anchor test system prompt." },
    ];
    for (let i = 0; i < 8; i++) {
      turnMessages.push({
        role: "user",
        content: `Turn ${i}: refactor server/file_${i}.ts with extra context ` + "word ".repeat(55),
      });
      turnMessages.push({
        role: "assistant",
        content: `Completed step ${i} for server/file_${i}.ts. ` + "notes ".repeat(40),
      });
    }

    const res1 = await compressChatCompletionContext({
      messages: turnMessages,
      model: "anchor-model",
      nCtx: 2048,
      maxTokens: 256,
      mode: "extractive",
      triggerPct: 70,
      targetPct: 45,
      preserveRecentMessages: 4,
    });
    expect(res1.compressed).toBe(true);
    expect(res1.cacheHit).toBe(false);
    expect(res1.stage).toBe("extractive");

    // Turn N+1 appends a short user follow-up to the full original history
    const turn2Messages: ChatMessage[] = [
      ...turnMessages,
      { role: "assistant", content: "Latest status update." },
      { role: "user", content: "What should we do next?" },
    ];

    const res2 = await compressChatCompletionContext({
      messages: turn2Messages,
      model: "anchor-model",
      nCtx: 2048,
      maxTokens: 256,
      mode: "extractive",
      triggerPct: 70,
      targetPct: 45,
      preserveRecentMessages: 4,
    });
    expect(res2.compressed).toBe(true);
    expect(res2.cacheHit).toBe(true);
    expect(res2.stage).toBe("anchor_cache");
    // Compressed prefix is byte-identical to Turn 1 so KV cache hits!
    expect(JSON.stringify(res2.messages.slice(0, 3))).toBe(JSON.stringify(res1.messages.slice(0, 3)));
  });

  test("Stage 5 emergency compaction fits gigantic single tool dump under nCtx and parses exceed_context_size_error", async () => {
    const messages: ChatMessage[] = [
      { role: "system", content: "System." },
      { role: "user", content: "Analyze huge log." },
      {
        role: "assistant",
        content: "",
        tool_calls: [{ id: "tc_huge", type: "function", function: { name: "bash", arguments: "{}" } }],
      },
      {
        role: "tool",
        tool_call_id: "tc_huge",
        name: "bash",
        content: Array.from({ length: 500 }, (_, i) => `log entry #${i} payload=abcdef0123456789`).join("\n"),
      },
    ];

    const res = await compressChatCompletionContext({
      messages,
      model: "huge-tool-test",
      nCtx: 1500,
      maxTokens: 256,
      mode: "extractive",
      triggerPct: 80,
      targetPct: 60,
      preserveRecentMessages: 4,
    });

    expect(res.compressed).toBe(true);
    expect(res.stage).toBe("emergency");
    expect(res.compressedTokens).toBeLessThanOrEqual(1500);
    expect(groupIntoTurnBlocks(res.messages).blocks[0][0].role).toBe("user");

    const parsedErr = parseExceedContextError(
      400,
      JSON.stringify({
        error: {
          type: "exceed_context_size_error",
          message: "request (4120 tokens) exceeds the available context size (4096 tokens), try increasing it",
          n_prompt_tokens: 4120,
          n_ctx: 4096,
        },
      })
    );
    expect(parsedErr).toEqual({ nPromptTokens: 4120, nCtx: 4096 });
  });

  test("tool compaction keeps image attachments on the rewritten message", async () => {
    const image = { type: "image_url", image_url: { url: "data:image/png;base64,aaaa" } };
    const res = await compressChatCompletionContext({
      messages: [
        { role: "user", content: "Inspect the screenshot and log" },
        {
          role: "assistant",
          content: "",
          tool_calls: [
            { id: "t1", type: "function", function: { name: "read", arguments: "{}" } },
          ],
        },
        {
          role: "tool",
          tool_call_id: "t1",
          name: "read",
          content: [{ type: "text", text: "log line with detail\n".repeat(80) }, image],
        },
        { role: "user", content: "What does the image show?" },
        { role: "assistant", content: "Looking now." },
      ],
      model: "vision-file-test",
      nCtx: 700,
      mode: "extractive",
      triggerPct: 60,
      targetPct: 40,
      preserveRecentMessages: 2,
    });

    expect(res.compressed).toBe(true);
    expect(JSON.stringify(res.messages)).toContain("data:image/png;base64,aaaa");
  });
});
