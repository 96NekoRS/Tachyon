import crypto from "node:crypto";
import type { ContextCompressionMode } from "../../../shared/types.ts";

export type ChatMessage = Record<string, unknown> & {
  role: string;
  content?: unknown;
  reasoning_content?: string;
  reasoning?: string;
  tool_calls?: Array<{
    id?: string;
    type?: string;
    function?: { name?: string; arguments?: string };
  }>;
  tool_call_id?: string;
  name?: string;
};

export type CompressionStage =
  | "none"
  | "anchor_cache"
  | "hygiene"
  | "tool_compaction"
  | "llm_summary"
  | "extractive"
  | "emergency";

export interface CompressionOptions {
  messages: ChatMessage[];
  tools?: unknown[];
  model?: string;
  nCtx: number;
  maxTokens?: number;
  mode: ContextCompressionMode;
  triggerPct: number;
  targetPct: number;
  preserveRecentMessages: number;
  upstreamBase?: string | null;
  signal?: AbortSignal;
  forceCompress?: boolean;
  observedPromptTokens?: number;
  chatTemplateKwargs?: unknown;
  reasoningEffort?: unknown;
}

export interface CompressionResult {
  messages: ChatMessage[];
  compressed: boolean;
  stage: CompressionStage;
  originalTokens: number;
  compressedTokens: number;
  tokensSaved: number;
  exactTokenCountUsed: boolean;
  cacheHit: boolean;
}

interface AnchorEntry {
  anchorOrigCount: number;
  prefixHash: string;
  compressedPrefix: ChatMessage[];
  stage: CompressionStage;
  originalTokens: number;
  compressedTokens: number;
  updatedAt: number;
}

const ANCHOR_CACHE_MAX = 32;
const anchorCache = new Map<string, AnchorEntry>();

const SUMMARY_SYSTEM_PROMPT = `You are a precision technical conversation compressor for an AI coding & reasoning agent.
Compress the earlier conversation turns into a dense, lossless factual handoff summary.
Preserve EVERY concrete detail that affects correctness or continuity:
1. User goal, constraints, requirements, and explicit preferences.
2. Exact file paths, symbol names, CLI commands, URLs, config values, and API contracts discovered or modified.
3. Key technical findings, architectural decisions, and outcomes of tool calls.
4. Errors encountered, root causes identified, and fixes verified.
5. Current state of work and exact pending next steps.

Format with concise bullet sections. Omit filler, raw verbose logs, and obsolete superseded drafts.`;

export function clearCompactionAnchorCache(): void {
  anchorCache.clear();
}

function isPlainObject(val: unknown): val is Record<string, unknown> {
  return typeof val === "object" && val !== null && !Array.isArray(val);
}

function cloneMessage(msg: ChatMessage): ChatMessage {
  return structuredClone(msg);
}

function extractTextFromContent(content: unknown): { text: string; imageCount: number } {
  if (typeof content === "string") {
    return { text: content, imageCount: 0 };
  }
  if (Array.isArray(content)) {
    const parts: string[] = [];
    let imageCount = 0;
    for (const part of content) {
      if (typeof part === "string") {
        parts.push(part);
      } else if (isPlainObject(part)) {
        const type = typeof part.type === "string" ? part.type : "";
        if (type === "text" || type === "input_text" || type === "output_text") {
          parts.push(typeof part.text === "string" ? part.text : "");
        } else if (type === "image_url" || type === "input_image" || type === "image") {
          imageCount += 1;
        } else if (type === "video_url" || type === "input_video" || type === "video") {
          imageCount += 8;
        } else {
          parts.push(JSON.stringify(part));
        }
      }
    }
    return { text: parts.join("\n"), imageCount };
  }
  if (content === null || content === undefined) {
    return { text: "", imageCount: 0 };
  }
  return { text: JSON.stringify(content), imageCount: 0 };
}

function isPreservedMediaPart(part: unknown): boolean {
  if (!isPlainObject(part)) return false;
  const type = typeof part.type === "string" ? part.type : "";
  return (
    type === "image_url" ||
    type === "input_image" ||
    type === "image" ||
    type === "video_url" ||
    type === "input_video" ||
    type === "video"
  );
}

function writeTextToContent(msg: ChatMessage, text: string): ChatMessage {
  if (!Array.isArray(msg.content)) return { ...msg, content: text };
  const media = msg.content.filter(isPreservedMediaPart);
  if (media.length === 0) return { ...msg, content: text };
  return { ...msg, content: [{ type: "text", text }, ...media] };
}

export function estimateMessageTokens(msg: ChatMessage, scaleFactor = 1): number {
  const { text, imageCount } = extractTextFromContent(msg.content);
  let chars = (msg.role?.length ?? 0) + text.length;
  if (typeof msg.name === "string") chars += msg.name.length;
  if (typeof msg.tool_call_id === "string") chars += msg.tool_call_id.length;
  if (typeof msg.reasoning_content === "string") chars += msg.reasoning_content.length;
  if (typeof msg.reasoning === "string") chars += msg.reasoning.length;
  if (Array.isArray(msg.tool_calls) && msg.tool_calls.length > 0) {
    chars += JSON.stringify(msg.tool_calls).length;
  }
  const base = Math.ceil(chars / 3.4) + 6 + imageCount * 256;
  return Math.max(1, Math.round(base * scaleFactor));
}

export function estimateChatRequestTokens(
  body: { messages: ChatMessage[]; tools?: unknown[] },
  scaleFactor = 1
): number {
  let total = 12;
  for (const m of body.messages) {
    total += estimateMessageTokens(m, scaleFactor);
  }
  if (Array.isArray(body.tools) && body.tools.length > 0) {
    total += Math.round(Math.ceil(JSON.stringify(body.tools).length / 3.4) * scaleFactor) + 16;
  }
  return total;
}

function combinedSignal(timeoutMs: number, externalSignal?: AbortSignal): AbortSignal {
  const timer = AbortSignal.timeout(timeoutMs);
  if (!externalSignal) return timer;
  if (typeof AbortSignal.any === "function") {
    return AbortSignal.any([timer, externalSignal]);
  }
  return timer;
}

export async function countExactPromptTokens(
  upstreamBase: string,
  body: {
    messages: ChatMessage[];
    tools?: unknown[];
    chatTemplateKwargs?: unknown;
    reasoningEffort?: unknown;
  },
  signal?: AbortSignal
): Promise<number | null> {
  try {
    const applyRes = await fetch(`${upstreamBase}/apply-template`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        messages: body.messages,
        ...(Array.isArray(body.tools) ? { tools: body.tools } : {}),
        ...(body.chatTemplateKwargs !== undefined
          ? { chat_template_kwargs: body.chatTemplateKwargs }
          : {}),
        ...(body.reasoningEffort !== undefined
          ? { reasoning_effort: body.reasoningEffort }
          : {}),
      }),
      signal: combinedSignal(1500, signal),
    });
    if (!applyRes.ok) return null;
    const applyJson = (await applyRes.json()) as { prompt?: unknown };
    if (typeof applyJson.prompt !== "string") return null;

    const tokRes = await fetch(`${upstreamBase}/tokenize`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        content: applyJson.prompt,
        add_special: false,
        parse_special: true,
      }),
      signal: combinedSignal(1500, signal),
    });
    if (!tokRes.ok) return null;
    const tokJson = (await tokRes.json()) as { tokens?: unknown };
    return Array.isArray(tokJson.tokens) ? tokJson.tokens.length : null;
  } catch {
    return null;
  }
}

export function sanitizeToolText(raw: string): string {
  // Strip ANSI escape codes and carriage-return spinner overwrites
  let cleaned = raw
    .replace(/\x1b\[[0-9;]*[a-zA-Z]/g, "")
    .replace(/^.*\r(?!\n)/gm, "");

  // Collapse 4+ consecutive identical lines
  const lines = cleaned.split(/\r?\n/);
  if (lines.length < 4) return cleaned;

  const out: string[] = [];
  let prev = lines[0];
  let repeatCount = 1;
  const flushPrev = () => {
    out.push(prev);
    if (repeatCount >= 4) {
      out.push(`... [repeated ${repeatCount - 1} identical lines]`);
    } else {
      for (let k = 1; k < repeatCount; k++) out.push(prev);
    }
  };

  for (let i = 1; i < lines.length; i++) {
    if (lines[i] === prev) {
      repeatCount += 1;
    } else {
      flushPrev();
      prev = lines[i];
      repeatCount = 1;
    }
  }
  flushPrev();
  return out.join("\n");
}

const HIGH_SIGNAL_LINE_RE =
  /(?:error|exception|fail(?:ed|ure)?|fatal|panic|traceback|exit code|warn(?:ing)?|passed|failed|^\s*(?:export\s+)?(?:async\s+)?(?:function|class|interface|type|const|def|struct|fn|impl)\b|[A-Za-z0-9_.-]+(?:\/|\\)[A-Za-z0-9_./\\-]+\.[A-Za-z0-9]+(?::\d+)?|^@@\s|^[+-]{3}\s)/i;

/**
 * Compacts verbose tool output while retaining head, tail, and high-signal
 * middle lines (errors, file paths, symbol declarations, diff headers).
 */
export function compactToolOutput(raw: string, maxChars: number): string {
  const sanitized = sanitizeToolText(raw);
  if (sanitized.length <= maxChars) return sanitized;
  if (maxChars <= 160) {
    return sanitized.slice(0, Math.max(40, maxChars - 24)) + "\n... [compacted]";
  }

  const lines = sanitized.split(/\r?\n/);
  if (lines.length <= 6) {
    const headLen = Math.floor(maxChars * 0.55);
    const tailLen = Math.max(40, maxChars - headLen - 40);
    return `${sanitized.slice(0, headLen)}\n... [omitted ${sanitized.length - headLen - tailLen} chars] ...\n${sanitized.slice(-tailLen)}`;
  }

  const headBudget = Math.floor(maxChars * 0.38);
  const middleBudget = Math.floor(maxChars * 0.25);
  const tailBudget = Math.floor(maxChars * 0.28);

  const headLines: string[] = [];
  let headIdx = 0;
  let used = 0;
  while (headIdx < lines.length && used + lines[headIdx].length + 1 <= headBudget) {
    const line = lines[headIdx];
    headLines.push(line.slice(0, Math.max(120, headBudget)));
    used += line.length + 1;
    headIdx += 1;
  }
  if (headIdx === 0) {
    headLines.push(lines[0].slice(0, headBudget));
    headIdx = 1;
  }

  const tailLines: string[] = [];
  let tailIdx = lines.length - 1;
  used = 0;
  while (tailIdx >= headIdx && used + lines[tailIdx].length + 1 <= tailBudget) {
    const line = lines[tailIdx];
    tailLines.unshift(line.slice(0, Math.max(120, tailBudget)));
    used += line.length + 1;
    tailIdx -= 1;
  }
  if (tailLines.length === 0 && tailIdx >= headIdx) {
    tailLines.push(lines[lines.length - 1].slice(-tailBudget));
    tailIdx = lines.length - 2;
  }

  const middleLines: string[] = [];
  used = 0;
  for (let i = headIdx; i <= tailIdx; i++) {
    const line = lines[i];
    if (!HIGH_SIGNAL_LINE_RE.test(line)) continue;
    const formatted = `[L${i + 1}] ${line.trim().slice(0, 220)}`;
    if (used + formatted.length + 1 > middleBudget) break;
    middleLines.push(formatted);
    used += formatted.length + 1;
  }

  const omittedCount = Math.max(0, tailIdx - headIdx + 1 - middleLines.length);
  const sections: string[] = [headLines.join("\n")];
  if (middleLines.length > 0) {
    sections.push(`... [key middle lines (${omittedCount} omitted)] ...\n${middleLines.join("\n")}`);
  } else if (omittedCount > 0) {
    sections.push(`... [${omittedCount} lines omitted] ...`);
  }
  if (tailLines.length > 0) {
    sections.push(tailLines.join("\n"));
  }

  const combined = sections.join("\n");
  if (combined.length <= maxChars) return combined;
  return `${combined.slice(0, Math.floor(maxChars * 0.6))}\n... [truncated] ...\n${combined.slice(-Math.floor(maxChars * 0.3))}`;
}

export function groupIntoTurnBlocks(messages: ChatMessage[]): {
  leadingSystem: ChatMessage[];
  blocks: ChatMessage[][];
} {
  let sysEnd = 0;
  while (
    sysEnd < messages.length &&
    (messages[sysEnd].role === "system" || messages[sysEnd].role === "developer")
  ) {
    sysEnd += 1;
  }

  const leadingSystem = messages.slice(0, sysEnd).map(cloneMessage);
  const blocks: ChatMessage[][] = [];
  let i = sysEnd;

  while (i < messages.length) {
    const cur = messages[i];
    if (
      cur.role === "assistant" &&
      Array.isArray(cur.tool_calls) &&
      cur.tool_calls.length > 0
    ) {
      const group: ChatMessage[] = [cloneMessage(cur)];
      let j = i + 1;
      while (j < messages.length && messages[j].role === "tool") {
        group.push(cloneMessage(messages[j]));
        j += 1;
      }
      blocks.push(group);
      i = j;
    } else {
      blocks.push([cloneMessage(cur)]);
      i += 1;
    }
  }

  return { leadingSystem, blocks };
}

function flattenBlocks(leadingSystem: ChatMessage[], blocks: ChatMessage[][]): ChatMessage[] {
  const out: ChatMessage[] = [...leadingSystem];
  for (const b of blocks) {
    for (const m of b) out.push(m);
  }
  return out;
}

function hashMessages(messages: ChatMessage[]): string {
  return crypto.createHash("sha256").update(JSON.stringify(messages)).digest("hex");
}

function computeConversationKey(model: string | undefined, messages: ChatMessage[]): string | null {
  const sysTexts: string[] = [];
  let firstUser = "";
  for (const m of messages) {
    if ((m.role === "system" || m.role === "developer") && !firstUser) {
      sysTexts.push(extractTextFromContent(m.content).text);
    } else if (m.role === "user") {
      firstUser = extractTextFromContent(m.content).text;
      break;
    } else {
      break;
    }
  }
  if (!firstUser && sysTexts.length === 0) return null;
  return crypto
    .createHash("sha256")
    .update(`${model ?? ""}\0${sysTexts.join("\0")}\0${firstUser}`)
    .digest("hex");
}

function setAnchorEntry(key: string, entry: AnchorEntry): void {
  if (anchorCache.has(key)) anchorCache.delete(key);
  anchorCache.set(key, entry);
  while (anchorCache.size > ANCHOR_CACHE_MAX) {
    const oldestKey = anchorCache.keys().next().value;
    if (oldestKey === undefined) break;
    anchorCache.delete(oldestKey);
  }
}

function splitPreservedTail(
  blocks: ChatMessage[][],
  preserveRecentMessages: number
): { prefixBlocks: ChatMessage[][]; tailBlocks: ChatMessage[][] } {
  if (blocks.length <= 1) {
    return { prefixBlocks: [], tailBlocks: blocks };
  }

  const tailBlocks: ChatMessage[][] = [];
  let tailCount = 0;
  let splitIdx = blocks.length;

  for (let i = blocks.length - 1; i >= 1; i--) {
    tailBlocks.unshift(blocks[i]);
    tailCount += blocks[i].length;
    splitIdx = i;
    if (tailCount >= preserveRecentMessages) break;
  }

  return {
    prefixBlocks: blocks.slice(0, splitIdx),
    tailBlocks,
  };
}

function buildToolDedupSignature(
  msg: ChatMessage,
  prevAssistantMsg: ChatMessage | null
): string | null {
  const { text } = extractTextFromContent(msg.content);
  if (text.length < 300) return null;

  if (msg.tool_call_id && prevAssistantMsg?.tool_calls) {
    const call = prevAssistantMsg.tool_calls.find((c) => c.id === msg.tool_call_id);
    if (call?.function?.name) {
      return `call:${call.function.name}:${call.function.arguments ?? ""}`;
    }
  }
  if (msg.name) {
    const prefixHash = crypto.createHash("sha256").update(text).digest("hex").slice(0, 16);
    return `exact:${msg.name}:${prefixHash}`;
  }
  const textHash = crypto.createHash("sha256").update(text).digest("hex").slice(0, 16);
  return `hash:${textHash}`;
}

function applyHygieneToBlocks(blocks: ChatMessage[][]): boolean {
  let changed = false;

  // Map latest index of each tool output signature across blocks
  const latestToolPos = new Map<string, { b: number; m: number }>();
  const signatures: Array<Array<string | null>> = blocks.map((block, bIdx) =>
    block.map((msg, mIdx) => {
      if (msg.role !== "tool") return null;
      const assistant = block[0]?.role === "assistant" ? block[0] : null;
      const sig = buildToolDedupSignature(msg, assistant);
      if (sig) latestToolPos.set(sig, { b: bIdx, m: mIdx });
      return sig;
    })
  );

  for (let b = 0; b < blocks.length; b++) {
    const block = blocks[b];
    for (let m = 0; m < block.length; m++) {
      const msg = block[m];
      if (msg.role === "assistant") {
        if (typeof msg.reasoning_content === "string" && msg.reasoning_content.length > 0) {
          delete msg.reasoning_content;
          changed = true;
        }
        if (typeof msg.reasoning === "string" && msg.reasoning.length > 0) {
          delete msg.reasoning;
          changed = true;
        }
      } else if (msg.role === "tool") {
        const sig = signatures[b][m];
        const latest = sig ? latestToolPos.get(sig) : null;
        const { text } = extractTextFromContent(msg.content);
        if (latest && (latest.b !== b || latest.m !== m) && text.length > 400) {
          block[m] = writeTextToContent(
            msg,
            `[Superseded earlier tool output (${text.length} chars) — newer output retained later in conversation]`
          );
          changed = true;
        } else {
          const sanitized = sanitizeToolText(text);
          if (sanitized !== text) {
            block[m] = writeTextToContent(msg, sanitized);
            changed = true;
          }
        }
      }
    }
  }

  return changed;
}

function serializeBlocksForSummary(blocks: ChatMessage[][], maxTotalChars: number): string {
  const chunks: string[] = [];
  let total = 0;

  for (let i = 0; i < blocks.length; i++) {
    const lines: string[] = [];
    for (const msg of blocks[i]) {
      if (msg.role === "user") {
        const { text } = extractTextFromContent(msg.content);
        lines.push(`USER: ${text.slice(0, 3000)}`);
      } else if (msg.role === "assistant") {
        const { text } = extractTextFromContent(msg.content);
        const toolStr =
          Array.isArray(msg.tool_calls) && msg.tool_calls.length > 0
            ? " | TOOLS: " +
              msg.tool_calls
                .map((tc) => `${tc.function?.name ?? "tool"}(${(tc.function?.arguments ?? "").slice(0, 220)})`)
                .join(", ")
            : "";
        lines.push(`ASSISTANT: ${text.slice(0, 2500)}${toolStr}`);
      } else if (msg.role === "tool") {
        const { text } = extractTextFromContent(msg.content);
        const label = msg.name ? `TOOL[${msg.name}]` : "TOOL";
        lines.push(`${label}: ${compactToolOutput(text, 1400)}`);
      } else {
        const { text } = extractTextFromContent(msg.content);
        lines.push(`${msg.role.toUpperCase()}: ${text.slice(0, 1000)}`);
      }
    }
    const piece = lines.join("\n");
    if (total + piece.length > maxTotalChars && chunks.length > 0) {
      chunks.push(`... [${blocks.length - i} additional turn(s) omitted to fit summarizer budget] ...`);
      break;
    }
    chunks.push(piece);
    total += piece.length;
  }

  return chunks.join("\n---\n");
}

function buildExtractiveDigest(blocks: ChatMessage[][], maxChars: number): string {
  const userPoints: string[] = [];
  const actions: string[] = [];
  const findings: string[] = [];
  const fileRefs = new Set<string>();
  const errors: string[] = [];

  const filePathRe = /(?:[A-Za-z]:\\|\/|\b[\w.-]+\/)[\w./\\-]+\.[A-Za-z0-9]{1,8}(?::\d+)?/g;

  for (const block of blocks) {
    for (const msg of block) {
      const { text } = extractTextFromContent(msg.content);
      for (const match of text.matchAll(filePathRe)) {
        if (fileRefs.size < 25) fileRefs.add(match[0]);
      }

      if (msg.role === "user") {
        const clean = text.trim();
        if (clean.startsWith("[Compressed Conversation Context Summary]")) {
          userPoints.push(clean.slice(0, 1200));
        } else if (clean) {
          userPoints.push(clean.replace(/\s+/g, " ").slice(0, 280));
        }
      } else if (msg.role === "assistant") {
        if (Array.isArray(msg.tool_calls)) {
          for (const tc of msg.tool_calls) {
            const args = (tc.function?.arguments ?? "").slice(0, 140);
            for (const match of args.matchAll(filePathRe)) {
              if (fileRefs.size < 25) fileRefs.add(match[0]);
            }
            actions.push(`${tc.function?.name ?? "tool"}(${args})`);
          }
        }
        const clean = text.trim();
        if (clean && !clean.startsWith("Understood. I have the compressed context")) {
          findings.push(clean.replace(/\s+/g, " ").slice(0, 320));
        }
      } else if (msg.role === "tool") {
        for (const line of text.split(/\r?\n/)) {
          if (/error|exception|failed|fatal/i.test(line) && errors.length < 10) {
            errors.push(line.trim().slice(0, 200));
          }
        }
      }
    }
  }

  const sections: string[] = [
    "[Compressed Conversation Context Summary]",
    userPoints.length > 0
      ? `## User Requests & Context\n${userPoints.slice(-10).map((p) => `- ${p}`).join("\n")}`
      : "",
    fileRefs.size > 0
      ? `## Referenced Files & Paths\n${[...fileRefs].map((f) => `- ${f}`).join("\n")}`
      : "",
    actions.length > 0
      ? `## Earlier Tool Calls\n${actions.slice(-15).map((a) => `- ${a}`).join("\n")}`
      : "",
    findings.length > 0
      ? `## Key Findings & Decisions\n${findings.slice(-10).map((f) => `- ${f}`).join("\n")}`
      : "",
    errors.length > 0
      ? `## Earlier Errors Observed\n${errors.slice(-8).map((e) => `- ${e}`).join("\n")}`
      : "",
  ].filter(Boolean);

  const joined = sections.join("\n\n");
  return joined.length <= maxChars ? joined : joined.slice(0, maxChars - 16) + "\n... [truncated]";
}

function collectMediaParts(blocks: ChatMessage[][]): unknown[] {
  const media: unknown[] = [];
  for (const block of blocks) {
    for (const msg of block) {
      if (!Array.isArray(msg.content)) continue;
      for (const part of msg.content) {
        if (isPreservedMediaPart(part)) media.push(part);
      }
    }
  }
  return media;
}

function wrapSummaryBlocks(
  summaryText: string,
  tailBlocks: ChatMessage[][],
  media: unknown[] = []
): ChatMessage[][] {
  const trimmed = summaryText.trim().startsWith("[Compressed Conversation Context Summary]")
    ? summaryText.trim()
    : `[Compressed Conversation Context Summary]\n${summaryText.trim()}`;

  const summaryBlock: ChatMessage[] = [
    {
      role: "user",
      content: media.length > 0 ? [{ type: "text", text: trimmed }, ...media] : trimmed,
    },
  ];
  const firstTailRole = tailBlocks[0]?.[0]?.role;

  // Keep clean user/assistant alternation when preserved tail begins with a user message
  if (firstTailRole === "user" || firstTailRole === "system" || firstTailRole === "developer") {
    summaryBlock.push({
      role: "assistant",
      content: "Understood. Continuing from the compressed context summary above.",
    });
  }

  return [summaryBlock];
}

async function runLlmSummary(
  upstreamBase: string,
  model: string | undefined,
  blocks: ChatMessage[][],
  nCtx: number,
  targetTokens: number,
  signal?: AbortSignal
): Promise<string | null> {
  const maxPromptChars = Math.max(2400, Math.floor(nCtx * 0.55 * 3.2));
  const maxChunkCount = Math.ceil(
    blocks.reduce((sum, b) => sum + b.reduce((s, m) => s + estimateMessageTokens(m), 0), 0) /
      Math.max(512, Math.floor(nCtx * 0.5))
  );

  const callSummarizer = async (transcript: string, maxOutTokens: number): Promise<string | null> => {
    try {
      const res = await fetch(`${upstreamBase}/v1/chat/completions`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model: model || "local-model",
          messages: [
            { role: "system", content: SUMMARY_SYSTEM_PROMPT },
            {
              role: "user",
              content: `Summarize the following earlier conversation turns concisely while preserving every file path, command, error, decision, and open task:\n\n${transcript}`,
            },
          ],
          stream: false,
          temperature: 0.1,
          max_tokens: maxOutTokens,
          // Never evict or pollute the interactive slot's KV cache during compaction
          cache_prompt: false,
          chat_template_kwargs: { enable_thinking: false },
          reasoning_effort: "off",
        }),
        signal: combinedSignal(25_000, signal),
      });
      if (!res.ok) return null;
      const json = (await res.json()) as {
        choices?: Array<{ message?: { content?: unknown } }>;
      };
      const content = json?.choices?.[0]?.message?.content;
      return typeof content === "string" && content.trim().length >= 16 ? content.trim() : null;
    } catch {
      return null;
    }
  };

  const outTokens = Math.min(1200, Math.max(384, Math.floor(targetTokens * 0.25)));

  if (maxChunkCount <= 1) {
    const serialized = serializeBlocksForSummary(blocks, maxPromptChars);
    return await callSummarizer(serialized, outTokens);
  }

  // Chunked map-reduce fold for oversized histories
  const mid = Math.ceil(blocks.length / 2);
  const firstHalf = await callSummarizer(
    serializeBlocksForSummary(blocks.slice(0, mid), maxPromptChars),
    Math.min(700, outTokens)
  );
  if (!firstHalf) return null;

  const secondTranscript = `EARLIER SUMMARY:\n${firstHalf}\n---\nSUBSEQUENT TURNS:\n${serializeBlocksForSummary(
    blocks.slice(mid),
    Math.max(1200, maxPromptChars - firstHalf.length)
  )}`;
  return await callSummarizer(secondTranscript, outTokens);
}

export function parseExceedContextError(
  status: number,
  text: string
): { nPromptTokens: number; nCtx: number } | null {
  if (status !== 400) return null;
  try {
    const parsed = JSON.parse(text) as {
      error?: {
        type?: string;
        message?: string;
        n_prompt_tokens?: number;
        n_ctx?: number;
      };
    };
    const err = parsed?.error;
    if (err?.type === "exceed_context_size_error") {
      if (typeof err.n_prompt_tokens === "number" && typeof err.n_ctx === "number") {
        return { nPromptTokens: err.n_prompt_tokens, nCtx: err.n_ctx };
      }
    }
    const msg = err?.message ?? text;
    const match = msg.match(
      /(?:request|input)\s*\((\d+)\s*tokens?\)\s*(?:exceeds the available context size|is larger than the max context size)\s*\((\d+)\s*tokens?\)/i
    );
    if (match) {
      return {
        nPromptTokens: Number.parseInt(match[1], 10),
        nCtx: Number.parseInt(match[2], 10),
      };
    }
  } catch {
    const match = text.match(
      /(?:request|input)\s*\((\d+)\s*tokens?\)\s*(?:exceeds the available context size|is larger than the max context size)\s*\((\d+)\s*tokens?\)/i
    );
    if (match) {
      return {
        nPromptTokens: Number.parseInt(match[1], 10),
        nCtx: Number.parseInt(match[2], 10),
      };
    }
  }
  return null;
}

export async function compressChatCompletionContext(
  options: CompressionOptions
): Promise<CompressionResult> {
  const rawMessages = options.messages.map(cloneMessage);
  const tools = options.tools;

  if (options.mode === "off" || !Number.isFinite(options.nCtx) || options.nCtx <= 0) {
    const origTok = estimateChatRequestTokens({ messages: rawMessages, tools });
    return {
      messages: rawMessages,
      compressed: false,
      stage: "none",
      originalTokens: origTok,
      compressedTokens: origTok,
      tokensSaved: 0,
      exactTokenCountUsed: false,
      cacheHit: false,
    };
  }

  const nCtx = Math.max(512, Math.round(options.nCtx));
  const rawEstimate = estimateChatRequestTokens({ messages: rawMessages, tools });
  const scaleFactor =
    options.observedPromptTokens && options.observedPromptTokens > rawEstimate && rawEstimate > 0
      ? Math.max(1, options.observedPromptTokens / rawEstimate)
      : 1;

  const effectiveReserve = Math.min(
    typeof options.maxTokens === "number" && options.maxTokens > 0 ? options.maxTokens : 4096,
    Math.max(256, Math.floor(nCtx * 0.2))
  );
  const usableBudget = Math.max(512, nCtx - effectiveReserve);
  const triggerTokens = Math.floor(
    Math.min(usableBudget, nCtx * (Math.min(98, Math.max(30, options.triggerPct)) / 100))
  );
  let targetTokens = Math.floor(
    Math.min(
      Math.max(256, Math.floor(triggerTokens * 0.85)),
      nCtx * (Math.min(90, Math.max(20, options.targetPct)) / 100)
    )
  );
  if (options.forceCompress) {
    targetTokens = Math.min(targetTokens, Math.floor(usableBudget * 0.78));
  }

  const convKey = computeConversationKey(options.model, rawMessages);
  const cachedAnchor = convKey ? anchorCache.get(convKey) : undefined;

  let workingMessages = rawMessages;
  let baseOrigAnchor = 0;
  let prevPrefixLen = 0;
  let anchoredHit = false;

  if (
    cachedAnchor &&
    rawMessages.length > cachedAnchor.anchorOrigCount &&
    hashMessages(rawMessages.slice(0, cachedAnchor.anchorOrigCount)) === cachedAnchor.prefixHash
  ) {
    workingMessages = [
      ...cachedAnchor.compressedPrefix.map(cloneMessage),
      ...rawMessages.slice(cachedAnchor.anchorOrigCount),
    ];
    baseOrigAnchor = cachedAnchor.anchorOrigCount;
    prevPrefixLen = cachedAnchor.compressedPrefix.length;
    anchoredHit = true;
  }

  let estTokens = estimateChatRequestTokens({ messages: workingMessages, tools }, scaleFactor);
  let exactTokenCountUsed = false;

  // Fast exit when below trigger (and not forced by reactive overflow)
  if (!options.forceCompress && estTokens <= Math.floor(triggerTokens * 0.88)) {
    return {
      messages: workingMessages,
      compressed: anchoredHit,
      stage: anchoredHit ? "anchor_cache" : "none",
      originalTokens: Math.max(rawEstimate, estTokens),
      compressedTokens: estTokens,
      tokensSaved: anchoredHit ? Math.max(0, rawEstimate - estTokens) : 0,
      exactTokenCountUsed: false,
      cacheHit: anchoredHit,
    };
  }

  // Exact tokenize check near threshold when upstreamBase is live
  let effectiveScale = scaleFactor;
  if (!options.forceCompress && options.upstreamBase && estTokens > Math.floor(triggerTokens * 0.72)) {
    const exact = await countExactPromptTokens(
      options.upstreamBase,
      {
        messages: workingMessages,
        tools,
        chatTemplateKwargs: options.chatTemplateKwargs,
        reasoningEffort: options.reasoningEffort,
      },
      options.signal
    );
    if (exact !== null && exact > 0) {
      exactTokenCountUsed = true;
      if (estTokens > 0) {
        effectiveScale = Math.max(1, (exact / estTokens) * scaleFactor);
      }
      estTokens = exact;
    }
  }

  if (!options.forceCompress && estTokens <= triggerTokens) {
    return {
      messages: workingMessages,
      compressed: anchoredHit,
      stage: anchoredHit ? "anchor_cache" : "none",
      originalTokens: Math.max(rawEstimate, estTokens),
      compressedTokens: estTokens,
      tokensSaved: anchoredHit ? Math.max(0, rawEstimate - estTokens) : 0,
      exactTokenCountUsed,
      cacheHit: anchoredHit,
    };
  }

  const originalTokens = Math.max(rawEstimate, estTokens, options.observedPromptTokens ?? 0);
  const measureWorking = (msgs: ChatMessage[]) =>
    estimateChatRequestTokens({ messages: msgs, tools }, effectiveScale);

  const { leadingSystem, blocks } = groupIntoTurnBlocks(workingMessages);
  const { prefixBlocks, tailBlocks } = splitPreservedTail(
    blocks,
    Math.max(2, options.preserveRecentMessages)
  );

  // Determine how many tail messages must stay untouched at the end when rolling an anchor
  const splitIdxInWorking =
    leadingSystem.length + prefixBlocks.reduce((sum, b) => sum + b.length, 0);

  const saveAnchor = (
    compressedPrefix: ChatMessage[],
    stage: CompressionStage,
    compTok: number,
    extraEvictedCount = 0
  ) => {
    const workingPrefixSpan = splitIdxInWorking + extraEvictedCount;
    if (!convKey || (prefixBlocks.length === 0 && extraEvictedCount === 0)) return;
    // Exact original array boundary covered by this compressed prefix
    const anchorOrigCount =
      anchoredHit && workingPrefixSpan >= prevPrefixLen
        ? baseOrigAnchor + (workingPrefixSpan - prevPrefixLen)
        : !anchoredHit
        ? workingPrefixSpan
        : null;
    if (anchorOrigCount !== null && anchorOrigCount > 0 && anchorOrigCount <= rawMessages.length) {
      setAnchorEntry(convKey, {
        anchorOrigCount,
        prefixHash: hashMessages(rawMessages.slice(0, anchorOrigCount)),
        compressedPrefix: compressedPrefix.map(cloneMessage),
        stage,
        originalTokens,
        compressedTokens: compTok,
        updatedAt: Date.now(),
      });
    }
  };

  let highestStage: CompressionStage = anchoredHit ? "anchor_cache" : "none";
  let currentPrefixBlocks = prefixBlocks.map((b) => b.map(cloneMessage));
  let currentTailBlocks = tailBlocks.map((b) => b.map(cloneMessage));

  // Stage 1: Hygiene on older compressible blocks
  if (currentPrefixBlocks.length > 0 && applyHygieneToBlocks(currentPrefixBlocks)) {
    highestStage = "hygiene";
    const candidate = flattenBlocks(leadingSystem, [...currentPrefixBlocks, ...currentTailBlocks]);
    const tok = measureWorking(candidate);
    if (tok <= targetTokens) {
      saveAnchor(flattenBlocks(leadingSystem, currentPrefixBlocks), "hygiene", tok);
      return {
        messages: candidate,
        compressed: true,
        stage: "hygiene",
        originalTokens,
        compressedTokens: tok,
        tokensSaved: Math.max(0, originalTokens - tok),
        exactTokenCountUsed,
        cacheHit: false,
      };
    }
  }

  // Stage 2: Smart compaction of verbose tool outputs in older blocks
  let compactedTool = false;
  for (let b = 0; b < currentPrefixBlocks.length; b++) {
    for (let m = 0; m < currentPrefixBlocks[b].length; m++) {
      const msg = currentPrefixBlocks[b][m];
      if (msg.role === "tool") {
        const { text } = extractTextFromContent(msg.content);
        if (text.length > 900) {
          const nextText = compactToolOutput(text, 750);
          if (nextText.length < text.length) {
            currentPrefixBlocks[b][m] = writeTextToContent(msg, nextText);
            compactedTool = true;
          }
        }
      }
    }
    if (compactedTool) {
      const candidate = flattenBlocks(leadingSystem, [...currentPrefixBlocks, ...currentTailBlocks]);
      const tok = measureWorking(candidate);
      if (tok <= targetTokens) {
        saveAnchor(flattenBlocks(leadingSystem, currentPrefixBlocks), "tool_compaction", tok);
        return {
          messages: candidate,
          compressed: true,
          stage: "tool_compaction",
          originalTokens,
          compressedTokens: tok,
          tokensSaved: Math.max(0, originalTokens - tok),
          exactTokenCountUsed,
          cacheHit: false,
        };
      }
    }
  }
  if (compactedTool) highestStage = "tool_compaction";

  // Stage 3 & 4: Summarize older blocks via local LLM (hybrid) or deterministic extractive digest
  if (currentPrefixBlocks.length > 0) {
    let summaryText: string | null = null;
    let summaryStage: CompressionStage = "extractive";

    if (options.mode === "hybrid" && options.upstreamBase) {
      summaryText = await runLlmSummary(
        options.upstreamBase,
        options.model,
        currentPrefixBlocks,
        nCtx,
        targetTokens,
        options.signal
      );
      if (summaryText) {
        summaryStage = "llm_summary";
      }
    }

    if (!summaryText) {
      const digestBudgetChars = Math.max(1200, Math.floor(targetTokens * 0.35 * 3.2));
      summaryText = buildExtractiveDigest(currentPrefixBlocks, digestBudgetChars);
      summaryStage = "extractive";
    }

    const summarizedMedia = collectMediaParts(currentPrefixBlocks);
    currentPrefixBlocks = wrapSummaryBlocks(summaryText, currentTailBlocks, summarizedMedia);
    highestStage = summaryStage;
    const candidate = flattenBlocks(leadingSystem, [...currentPrefixBlocks, ...currentTailBlocks]);
    const tok = measureWorking(candidate);
    if (tok <= targetTokens || tok <= usableBudget) {
      saveAnchor(flattenBlocks(leadingSystem, currentPrefixBlocks), summaryStage, tok);
      return {
        messages: candidate,
        compressed: true,
        stage: summaryStage,
        originalTokens,
        compressedTokens: tok,
        tokensSaved: Math.max(0, originalTokens - tok),
        exactTokenCountUsed,
        cacheHit: false,
      };
    }
  }

  // Stage 5: Emergency compaction when recent tail or massive single tool output still exceeds budget
  let emergencyChanged = false;
  applyHygieneToBlocks(currentTailBlocks);

  // Shrink oversized tool outputs inside recent tail (oldest tail block first)
  for (let passMaxChars of [2400, 1000, 450]) {
    let tokNow = measureWorking(
      flattenBlocks(leadingSystem, [...currentPrefixBlocks, ...currentTailBlocks])
    );
    if (tokNow <= usableBudget) break;

    for (let b = 0; b < currentTailBlocks.length - 1; b++) {
      for (let m = 0; m < currentTailBlocks[b].length; m++) {
        const msg = currentTailBlocks[b][m];
        if (msg.role === "tool") {
          const { text } = extractTextFromContent(msg.content);
          if (text.length > passMaxChars) {
            currentTailBlocks[b][m] = writeTextToContent(msg, compactToolOutput(text, passMaxChars));
            emergencyChanged = true;
          }
        }
      }
    }

    tokNow = measureWorking(
      flattenBlocks(leadingSystem, [...currentPrefixBlocks, ...currentTailBlocks])
    );
    if (tokNow <= usableBudget) break;

    // Last resort: also compact huge tool outputs or oversized messages inside the very last block
    const lastBlock = currentTailBlocks[currentTailBlocks.length - 1];
    if (lastBlock) {
      for (let m = 0; m < lastBlock.length; m++) {
        const msg = lastBlock[m];
        const { text } = extractTextFromContent(msg.content);
        if (msg.role === "tool" && text.length > passMaxChars) {
          lastBlock[m] = writeTextToContent(msg, compactToolOutput(text, passMaxChars));
          emergencyChanged = true;
        }
      }
    }
  }

  // If tail has > 2 blocks and STILL exceeds usableBudget, fold older tail blocks into extractive digest
  let extraEvictedCount = 0;
  while (
    currentTailBlocks.length > 2 &&
    measureWorking(flattenBlocks(leadingSystem, [...currentPrefixBlocks, ...currentTailBlocks])) >
      usableBudget
  ) {
    const evicted = currentTailBlocks.shift()!;
    extraEvictedCount += evicted.length;
    const mergedForDigest = [...currentPrefixBlocks, evicted];
    const digest = buildExtractiveDigest(
      mergedForDigest,
      Math.max(800, Math.floor(usableBudget * 0.28 * 3.0))
    );
    currentPrefixBlocks = wrapSummaryBlocks(
      digest,
      currentTailBlocks,
      collectMediaParts(mergedForDigest)
    );
    emergencyChanged = true;
  }

  // Final safeguard: trim the single largest remaining user/assistant text if STILL over usableBudget
  let finalMessages = flattenBlocks(leadingSystem, [...currentPrefixBlocks, ...currentTailBlocks]);
  let finalTok = measureWorking(finalMessages);
  if (finalTok > usableBudget) {
    const excessChars = Math.max(400, Math.round(((finalTok - usableBudget) * 3.6) / effectiveScale));
    for (let i = leadingSystem.length; i < finalMessages.length && finalTok > usableBudget; i++) {
      const m = finalMessages[i];
      const { text } = extractTextFromContent(m.content);
      if (text.length > excessChars + 400) {
        finalMessages[i] = writeTextToContent(
          m,
          compactToolOutput(text, Math.max(400, text.length - excessChars))
        );
        emergencyChanged = true;
        finalTok = measureWorking(finalMessages);
      }
    }
  }

  const finalStage: CompressionStage = emergencyChanged ? "emergency" : highestStage;
  if (finalStage !== "none") {
    saveAnchor(
      flattenBlocks(leadingSystem, currentPrefixBlocks),
      finalStage,
      finalTok,
      extraEvictedCount
    );
  }

  return {
    messages: finalMessages,
    compressed: finalStage !== "none",
    stage: finalStage,
    originalTokens,
    compressedTokens: finalTok,
    tokensSaved: Math.max(0, originalTokens - finalTok),
    exactTokenCountUsed,
    cacheHit: false,
  };
}
