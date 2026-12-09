import type {
  AppSettings,
  GgufModelInfo,
  HostProcessState,
  ThinkingOutputMode,
} from "../../../shared/types.ts";
import {
  compressChatCompletionContext,
  parseExceedContextError,
  type ChatMessage,
  type CompressionResult,
} from "../context/compressor.ts";
import { recordRequestUsage } from "../db/database.ts";
import type { TelemetryCollector } from "../telemetry/collector.ts";

export interface OpenAiRouterDeps {
  getSettings: () => AppSettings;
  getHostState: () => HostProcessState;
  getUpstreamBaseUrl: () => string | null;
  listModels: () => GgufModelInfo[];
  telemetry: TelemetryCollector;
}

const CORS_HEADERS: Record<string, string> = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, POST, PUT, DELETE, OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type, Authorization, x-api-key",
  "Access-Control-Expose-Headers":
    "X-Tachyon-Cached-Tokens, X-Tachyon-Context-Compressed, X-Tachyon-Context-Original-Tokens, X-Tachyon-Context-Compressed-Tokens, X-Tachyon-Context-Stage",
};

const REASONING_NAME_RE = /deepseek|qwen3|qwen4|qwq|r1|think|reason|gemma-?4|gpt-oss/i;

function isReasoningCapableModel(nameOrId: string, isQwen4?: boolean): boolean {
  return Boolean(isQwen4) || REASONING_NAME_RE.test(nameOrId);
}

function isPlainObject(val: unknown): val is Record<string, unknown> {
  return typeof val === "object" && val !== null && !Array.isArray(val);
}

const MAX_INLINED_FILE_CHARS = 120_000;
const MAX_IMAGE_URL_CHARS = 12_000_000;
const MAX_VIDEO_URL_CHARS = 96_000_000;

interface NormalizedImagePart {
  type: "image_url";
  image_url: { url: string };
}

interface NormalizedVideoPart {
  type: "video_url";
  video_url: { url: string };
}

type NormalizedMediaPart = NormalizedImagePart | NormalizedVideoPart;

function safeFileName(name: unknown): string {
  const raw = typeof name === "string" && name.trim() ? name.trim() : "file";
  return raw.replace(/[\r\n"]/g, "_").slice(0, 180);
}

function parseDataUrl(url: string): { mediaType: string; payload: string; base64: boolean } | null {
  const match = /^data:([^;,]+)?((?:;[^,]*)*),([\s\S]*)$/i.exec(url);
  if (!match) return null;
  return {
    mediaType: (match[1] || "application/octet-stream").toLowerCase(),
    base64: /;base64/i.test(match[2] || ""),
    payload: match[3],
  };
}

function isImageMedia(mediaType: string): boolean {
  return mediaType.toLowerCase().startsWith("image/");
}

function isVideoMedia(mediaType: string): boolean {
  return mediaType.toLowerCase().startsWith("video/");
}

function isVideoName(name: string): boolean {
  return /\.(mp4|webm|mov|mkv|avi|m4v|mpeg|mpg)$/i.test(name);
}

function isTextMedia(mediaType: string): boolean {
  const type = mediaType.toLowerCase();
  return (
    type.startsWith("text/") ||
    type === "application/json" ||
    type === "application/xml" ||
    type === "application/yaml" ||
    type === "application/x-yaml" ||
    type === "application/javascript" ||
    type === "application/typescript" ||
    type.endsWith("+json") ||
    type.endsWith("+xml")
  );
}

function decodeBase64Text(payload: string): string | null {
  try {
    const bytes = Buffer.from(payload.replace(/\s/g, ""), "base64");
    if (bytes.length === 0 || bytes.includes(0)) return null;
    const text = bytes.toString("utf8");
    if (text.includes("\uFFFD")) return null;
    return text;
  } catch {
    return null;
  }
}

function clipText(text: string): string {
  if (text.length <= MAX_INLINED_FILE_CHARS) return text;
  return `${text.slice(0, MAX_INLINED_FILE_CHARS)}\n\n... [truncated]`;
}

function fileTextBlock(name: string, text: string): string {
  return `<file name="${safeFileName(name)}">\n${clipText(text)}\n</file>`;
}

function imagePartFromUrl(url: string): NormalizedImagePart | { note: string } {
  if (url.length > MAX_IMAGE_URL_CHARS) {
    return { note: "[Image omitted: larger than the API attachment limit]" };
  }
  return { type: "image_url", image_url: { url } };
}

function videoPartFromUrl(url: string): NormalizedVideoPart | { note: string } {
  if (url.length > MAX_VIDEO_URL_CHARS) {
    return { note: "[Video omitted: larger than the 64 MB API attachment limit]" };
  }
  return { type: "video_url", video_url: { url } };
}

function payloadToParts(
  raw: string,
  mediaType: string | undefined,
  filename: string
): Array<string | NormalizedMediaPart> {
  const type = (mediaType || "").toLowerCase();
  const data = parseDataUrl(raw);
  if (data) {
    if (isImageMedia(data.mediaType)) {
      const image = imagePartFromUrl(raw);
      return "note" in image ? [image.note] : [image];
    }
    if (isVideoMedia(data.mediaType) || isVideoName(filename)) {
      const video = videoPartFromUrl(raw);
      return "note" in video ? [video.note] : [video];
    }
    let text: string | null = null;
    if (data.base64) {
      text = decodeBase64Text(data.payload);
    } else {
      try {
        text = decodeURIComponent(data.payload);
      } catch {
        text = data.payload;
      }
    }
    if (text !== null && (isTextMedia(data.mediaType) || !data.mediaType.startsWith("application/"))) {
      return [fileTextBlock(filename, text)];
    }
    return [
      `[Attached file ${safeFileName(filename)} (${data.mediaType}) was not inlined. Send text or an image.]`,
    ];
  }

  if (isImageMedia(type)) {
    const url = raw.startsWith("data:") ? raw : `data:${type};base64,${raw.replace(/\s/g, "")}`;
    const image = imagePartFromUrl(url);
    return "note" in image ? [image.note] : [image];
  }

  if (isVideoMedia(type) || isVideoName(filename)) {
    const media = isVideoMedia(type) ? type : "video/mp4";
    const url = raw.startsWith("data:") ? raw : `data:${media};base64,${raw.replace(/\s/g, "")}`;
    const video = videoPartFromUrl(url);
    return "note" in video ? [video.note] : [video];
  }

  if (!type || isTextMedia(type)) {
    const decoded = !type && /^[A-Za-z0-9+/=\s]+$/.test(raw) && raw.length > 32
      ? decodeBase64Text(raw)
      : null;
    return [fileTextBlock(filename, decoded ?? raw)];
  }

  const decoded = decodeBase64Text(raw);
  if (decoded !== null) return [fileTextBlock(filename, decoded)];
  return [
    `[Attached file ${safeFileName(filename)} (${type || "unknown"}) was not inlined. Send text or an image.]`,
  ];
}

function imageUrlOf(value: unknown): string | null {
  if (typeof value === "string" && value.trim()) return value.trim();
  if (isPlainObject(value) && typeof value.url === "string" && value.url.trim()) return value.url.trim();
  return null;
}

/**
 * Turns OpenAI, Responses, and Anthropic file, image, and video content parts
 * into the text, `image_url`, and `video_url` parts llama-server accepts.
 */
export function normalizeMessageContent(content: unknown): unknown {
  const parts = Array.isArray(content)
    ? content
    : isPlainObject(content) && typeof content.type === "string"
      ? [content]
      : null;
  if (!parts) return content;

  const texts: string[] = [];
  const media: NormalizedMediaPart[] = [];

  for (const part of parts) {
    if (typeof part === "string") {
      if (part) texts.push(part);
      continue;
    }
    if (!isPlainObject(part)) continue;
    const type = typeof part.type === "string" ? part.type : "";

    if (type === "text" || type === "input_text" || type === "output_text") {
      if (typeof part.text === "string" && part.text) texts.push(part.text);
      continue;
    }

    if (type === "image_url" || type === "input_image") {
      const url = imageUrlOf(part.image_url) ?? imageUrlOf(part.url);
      if (!url) continue;
      const image = imagePartFromUrl(url);
      if ("note" in image) texts.push(image.note);
      else media.push(image);
      continue;
    }

    if (type === "video_url" || type === "input_video") {
      const videoObj = isPlainObject(part.video_url)
        ? part.video_url
        : isPlainObject(part.input_video)
          ? part.input_video
          : part;
      const url =
        imageUrlOf(videoObj) ??
        (typeof videoObj.data === "string" ? videoObj.data : null) ??
        imageUrlOf(part.url);
      if (!url) continue;
      const videoUrl = url.startsWith("data:") || url.startsWith("http") || url.startsWith("file:")
        ? url
        : `data:video/mp4;base64,${url.replace(/\s/g, "")}`;
      const video = videoPartFromUrl(videoUrl);
      if ("note" in video) texts.push(video.note);
      else media.push(video);
      continue;
    }

    if (type === "image") {
      const direct = imageUrlOf(part.url) ?? imageUrlOf(part.image_url);
      if (direct) {
        const image = imagePartFromUrl(direct);
        if ("note" in image) texts.push(image.note);
        else media.push(image);
        continue;
      }
      const source = isPlainObject(part.source) ? part.source : null;
      if (source?.type === "base64" && typeof source.data === "string") {
        const mediaType = typeof source.media_type === "string" ? source.media_type : "image/png";
        const image = imagePartFromUrl(`data:${mediaType};base64,${source.data}`);
        if ("note" in image) texts.push(image.note);
        else media.push(image);
      } else if (source?.type === "url" && typeof source.url === "string") {
        const image = imagePartFromUrl(source.url);
        if ("note" in image) texts.push(image.note);
        else media.push(image);
      }
      continue;
    }

    if (type === "video") {
      const source = isPlainObject(part.source) ? part.source : null;
      const direct = typeof part.video === "string" ? part.video : imageUrlOf(part.url);
      if (direct) {
        const video = videoPartFromUrl(direct);
        if ("note" in video) texts.push(video.note);
        else media.push(video);
      } else if (source?.type === "base64" && typeof source.data === "string") {
        const mediaType = typeof source.media_type === "string" ? source.media_type : "video/mp4";
        const video = videoPartFromUrl(`data:${mediaType};base64,${source.data}`);
        if ("note" in video) texts.push(video.note);
        else media.push(video);
      } else if (source?.type === "url" && typeof source.url === "string") {
        const video = videoPartFromUrl(source.url);
        if ("note" in video) texts.push(video.note);
        else media.push(video);
      }
      continue;
    }

    if (type === "file" || type === "input_file" || type === "document") {
      const file = isPlainObject(part.file) ? part.file : part;
      const source = isPlainObject(part.source) ? part.source : null;
      const filename = safeFileName(
        file.filename ?? file.name ?? part.filename ?? part.title ?? source?.name ?? "file"
      );
      const mediaType =
        (typeof file.mime_type === "string" && file.mime_type) ||
        (typeof file.media_type === "string" && file.media_type) ||
        (typeof source?.media_type === "string" && source.media_type) ||
        undefined;
      const raw =
        (typeof file.file_data === "string" && file.file_data) ||
        (typeof part.file_data === "string" && part.file_data) ||
        (typeof source?.data === "string" && source.data) ||
        (typeof file.url === "string" && file.url) ||
        "";
      if (!raw) {
        texts.push(`[Attached file ${filename} had no data.]`);
        continue;
      }
      for (const piece of payloadToParts(raw, mediaType || (isVideoName(filename) ? "video/mp4" : undefined), filename)) {
        if (typeof piece === "string") texts.push(piece);
        else media.push(piece);
      }
    }
  }

  const text = texts.filter(Boolean).join("\n\n");
  if (media.length === 0) return text;
  const out: Array<{ type: "text"; text: string } | NormalizedMediaPart> = [];
  if (text) out.push({ type: "text", text });
  out.push(...media);
  return out;
}

function jsonError(
  status: number,
  message: string,
  type = "invalid_request_error",
  code: string | null = null
): Response {
  return new Response(
    JSON.stringify({
      error: { message, type, param: null, code },
    }),
    {
      status,
      headers: {
        "Content-Type": "application/json",
        ...CORS_HEADERS,
      },
    }
  );
}

function jsonOk(data: unknown, status = 200): Response {
  return new Response(JSON.stringify(data), {
    status,
    headers: {
      "Content-Type": "application/json",
      ...CORS_HEADERS,
    },
  });
}

export function checkAuth(req: Request, settings: AppSettings): boolean {
  const configured = settings.apiKey.trim();
  if (!configured) return true;
  const auth = req.headers.get("authorization") || "";
  if (auth.toLowerCase().startsWith("bearer ")) {
    if (auth.slice(7).trim() === configured) return true;
  }
  const xApiKey = req.headers.get("x-api-key")?.trim();
  return xApiKey === configured;
}

function getEffectiveModelId(
  m: GgufModelInfo,
  activeId: string | null,
  activeModelPath: string | null
): string {
  if (activeModelPath && m.path === activeModelPath && activeId) {
    return activeId;
  }
  return m.savedConfig?.modelAlias?.trim() || m.id;
}

function toOpenAiModelObject(
  m: GgufModelInfo,
  activeId: string | null,
  activeModelPath: string | null,
  thinkingOutputMode: ThinkingOutputMode
) {
  const effectiveId = getEffectiveModelId(m, activeId, activePathOrNull(activeModelPath));
  const isActive = Boolean(
    activeId && (effectiveId === activeId || (activeModelPath && m.path === activeModelPath))
  );
  const reasoningSupported = isReasoningCapableModel(m.name, m.isQwen4);
  return {
    id: effectiveId,
    object: "model",
    created: Math.floor(m.modifiedAt / 1000),
    owned_by: "tachyon",
    capabilities: {
      reasoning: reasoningSupported,
      tool_calling: true,
    },
    meta: {
      architecture: m.architecture,
      quantization: m.quantType,
      context_length: m.contextLength,
      is_qwen4: m.isQwen4,
      reasoning_supported: reasoningSupported,
      thinking_output_mode: thinkingOutputMode,
      mtp_supported: m.mtpEmbedded || m.sidecarMtpPaths.length > 0,
      is_moe: m.isMoe,
      file_size_bytes: m.fileSizeBytes,
      active: isActive,
    },
  };
}

function activePathOrNull(p: string | null): string | null {
  return p || null;
}

/**
 * Normalizes OpenAI / OpenRouter / Anthropic / Vercel AI SDK thinking request fields
 * into parameters that llama-server understands without failing strict Jinja template checks.
 */
export function normalizeChatCompletionRequest(
  parsedBody: Record<string, unknown>,
  hostState: HostProcessState,
  isStream: boolean
): Record<string, unknown> {
  const next: Record<string, unknown> = { ...parsedBody };

  // Mirror multi-turn assistant message.reasoning -> message.reasoning_content for llama-server templates
  if (Array.isArray(next.messages)) {
    next.messages = next.messages.map((item) => {
      if (!isPlainObject(item)) return item;
      const normalizedContent = normalizeMessageContent(item.content);
      const withContent = normalizedContent === item.content ? item : { ...item, content: normalizedContent };
      if (
        typeof withContent.reasoning === "string" &&
        withContent.reasoning.length > 0 &&
        withContent.reasoning_content === undefined
      ) {
        return { ...withContent, reasoning_content: withContent.reasoning };
      }
      return withContent;
    });
  }

  let kwargs: Record<string, unknown> | null = isPlainObject(next.chat_template_kwargs)
    ? { ...next.chat_template_kwargs }
    : null;

  const setEnableThinking = (val: boolean) => {
    if (!kwargs) kwargs = {};
    if (kwargs.enable_thinking === undefined) {
      kwargs.enable_thinking = val;
      next.chat_template_kwargs = kwargs;
    }
  };

  // OpenRouter / OpenAI Responses-style `reasoning: { effort, max_tokens, enabled }`
  if (isPlainObject(next.reasoning)) {
    const r = next.reasoning;
    if (typeof r.effort === "string" && next.reasoning_effort === undefined) {
      next.reasoning_effort = r.effort;
    }
    if (typeof r.max_tokens === "number" && next.reasoning_budget_tokens === undefined) {
      next.reasoning_budget_tokens = r.max_tokens;
    }
    if (typeof r.enabled === "boolean") {
      setEnableThinking(r.enabled);
    }
  }

  // Anthropic-style `thinking: { type: "enabled" | "disabled", budget_tokens }`
  if (isPlainObject(next.thinking)) {
    const t = next.thinking;
    if (t.type === "enabled") {
      setEnableThinking(true);
      if (typeof t.budget_tokens === "number" && next.thinking_budget_tokens === undefined) {
        next.thinking_budget_tokens = t.budget_tokens;
      }
    } else if (t.type === "disabled") {
      setEnableThinking(false);
    }
  }

  // Top-level `enable_thinking` convenience boolean (e.g. Qwen API style)
  if (typeof next.enable_thinking === "boolean") {
    setEnableThinking(next.enable_thinking);
  }

  // Map unsupported OpenAI reasoning_effort levels (e.g. "medium" on Qwen4) to template-supported levels
  if (typeof next.reasoning_effort === "string") {
    const effort = next.reasoning_effort.trim().toLowerCase();
    const caps = hostState.chatTemplateCaps;
    const isQwen4 =
      Boolean(hostState.activeModel?.isQwen4) ||
      /qwen4/i.test(
        `${hostState.activeConfig?.modelAlias ?? ""} ${hostState.activeModel?.id ?? ""} ${String(
          next.model ?? ""
        )}`
      );
    const supported = caps?.reasoningEffortLevels ?? (isQwen4 ? ["low", "high", "xhigh"] : []);
    const rejected =
      caps?.reasoningEffortRejected ?? (isQwen4 ? ["minimal", "medium", "max"] : []);

    if (rejected.includes(effort) && effort !== "none" && effort !== "off") {
      let mapped: string | undefined;
      if (effort === "minimal") {
        mapped = supported.includes("low") ? "low" : supported[0];
      } else if (effort === "medium") {
        mapped = supported.includes("high")
          ? "high"
          : supported.includes("low")
          ? "low"
          : supported[0];
      } else if (effort === "max") {
        mapped = supported.includes("xhigh")
          ? "xhigh"
          : supported.includes("high")
          ? "high"
          : supported[supported.length - 1];
      } else if (supported.length > 0) {
        mapped = supported[0];
      }

      if (mapped) {
        next.reasoning_effort = mapped;
      } else {
        delete next.reasoning_effort;
      }
    }
  }

  if (isStream) {
    const existingOpts = isPlainObject(next.stream_options) ? next.stream_options : {};
    if (existingOpts.include_usage === undefined) {
      next.stream_options = { ...existingOpts, include_usage: true };
    }
  }

  // Enable upstream prompt KV caching unless the caller explicitly disabled it
  if (next.cache_prompt === undefined) {
    next.cache_prompt = true;
  }

  return next;
}

async function resolveEffectiveNCtx(
  hostState: HostProcessState,
  upstreamBase: string,
  signal?: AbortSignal
): Promise<number | null> {
  if (typeof hostState.slotNCtx === "number" && hostState.slotNCtx > 0) {
    return hostState.slotNCtx;
  }
  if (typeof hostState.activeConfig?.ctxSize === "number" && hostState.activeConfig.ctxSize > 0) {
    return hostState.activeConfig.ctxSize;
  }
  try {
    const timeoutSig = AbortSignal.timeout(700);
    const sig =
      signal && typeof AbortSignal.any === "function"
        ? AbortSignal.any([timeoutSig, signal])
        : timeoutSig;
    const res = await fetch(`${upstreamBase}/props`, { signal: sig });
    if (!res.ok) return null;
    const props = (await res.json()) as {
      default_generation_settings?: { n_ctx?: number };
    };
    const nCtx = props?.default_generation_settings?.n_ctx;
    return typeof nCtx === "number" && Number.isFinite(nCtx) && nCtx > 0 ? Math.round(nCtx) : null;
  } catch {
    return null;
  }
}

function readReasoningField(obj: Record<string, unknown>): string | null {
  if (typeof obj.reasoning_content === "string" && obj.reasoning_content.length > 0) {
    return obj.reasoning_content;
  }
  if (typeof obj.reasoning === "string" && obj.reasoning.length > 0) {
    return obj.reasoning;
  }
  return null;
}

export interface UsageAccounting {
  promptTokens: number;
  completionTokens: number;
  totalTokens: number;
  cachedTokens: number;
}

/**
 * OpenAI `prompt_tokens` already includes cached prompt tokens.
 * Anthropic `input_tokens` does not, so cache reads are added only in that case.
 */
export function readUsageAccounting(
  usage:
    | {
        prompt_tokens?: number;
        completion_tokens?: number;
        total_tokens?: number;
        input_tokens?: number;
        output_tokens?: number;
        cache_read_input_tokens?: number;
        prompt_tokens_details?: { cached_tokens?: number };
        input_tokens_details?: { cached_tokens?: number };
      }
    | undefined,
  timings?: {
    predicted_n?: number;
    prompt_n?: number;
    cache_n?: number;
  }
): UsageAccounting {
  const cachedTokens = Math.max(
    0,
    Math.round(
      usage?.prompt_tokens_details?.cached_tokens ??
        usage?.input_tokens_details?.cached_tokens ??
        usage?.cache_read_input_tokens ??
        timings?.cache_n ??
        0
    )
  );

  let promptTokens = 0;
  if (typeof usage?.prompt_tokens === "number") {
    promptTokens = usage.prompt_tokens;
  } else if (typeof usage?.input_tokens === "number") {
    const cacheRead =
      typeof usage.cache_read_input_tokens === "number"
        ? Math.max(0, Math.round(usage.cache_read_input_tokens))
        : 0;
    promptTokens = usage.input_tokens + cacheRead;
  } else if (typeof timings?.prompt_n === "number") {
    promptTokens = timings.prompt_n;
  }

  const completionTokens =
    usage?.completion_tokens ?? usage?.output_tokens ?? timings?.predicted_n ?? 0;
  const totalTokens = usage?.total_tokens ?? promptTokens + completionTokens;

  return {
    promptTokens: Math.max(0, Math.round(promptTokens)),
    completionTokens: Math.max(0, Math.round(completionTokens)),
    totalTokens: Math.max(0, Math.round(totalTokens)),
    cachedTokens,
  };
}

/**
 * Normalizes non-streaming `/v1/chat/completions` response messages according to the
 * configured `thinkingOutputMode`.
 */
export function transformChatCompletionResponse(
  json: Record<string, unknown>,
  mode: ThinkingOutputMode
): Record<string, unknown> {
  if (!Array.isArray(json.choices)) return json;
  for (const choice of json.choices) {
    if (!isPlainObject(choice)) continue;
    if (!isPlainObject(choice.message)) continue;
    const msg = choice.message;
    const reasoning = readReasoningField(msg);
    if (reasoning === null) continue;

    if (mode === "both") {
      msg.reasoning_content = reasoning;
      msg.reasoning = reasoning;
    } else if (mode === "reasoning_content") {
      msg.reasoning_content = reasoning;
      delete msg.reasoning;
    } else if (mode === "reasoning") {
      msg.reasoning = reasoning;
      delete msg.reasoning_content;
    } else if (mode === "inline_tags") {
      const content = typeof msg.content === "string" ? msg.content : "";
      const alreadyTagged = content.trimStart().startsWith("<think>");
      msg.content = alreadyTagged
        ? content
        : `<think>${reasoning}</think>${content.length > 0 ? `\n${content}` : ""}`;
      delete msg.reasoning_content;
      delete msg.reasoning;
    }
  }
  return json;
}

/**
 * Stateful SSE chunk transformer for `/v1/chat/completions` streaming responses.
 */
export function createChatStreamThinkingTransformer(mode: ThinkingOutputMode) {
  const openedChoices = new Set<number>();
  const closedChoices = new Set<number>();
  let lastMeta: {
    id?: unknown;
    created?: unknown;
    model?: unknown;
    system_fingerprint?: unknown;
  } = {};

  function buildCloseChunk(index: number): Record<string, unknown> {
    closedChoices.add(index);
    return {
      ...(lastMeta.id !== undefined ? { id: lastMeta.id } : { id: "chatcmpl-think-close" }),
      object: "chat.completion.chunk",
      created: lastMeta.created ?? Math.floor(Date.now() / 1000),
      model: lastMeta.model ?? "local-model",
      ...(lastMeta.system_fingerprint !== undefined
        ? { system_fingerprint: lastMeta.system_fingerprint }
        : {}),
      choices: [
        {
          index,
          delta: { content: "</think>\n" },
          finish_reason: null,
        },
      ],
    };
  }

  return {
    transformChunk(obj: Record<string, unknown>): Record<string, unknown>[] {
      if (obj.id !== undefined) lastMeta.id = obj.id;
      if (obj.created !== undefined) lastMeta.created = obj.created;
      if (obj.model !== undefined) lastMeta.model = obj.model;
      if (obj.system_fingerprint !== undefined) {
        lastMeta.system_fingerprint = obj.system_fingerprint;
      }

      if (!Array.isArray(obj.choices) || obj.choices.length === 0) {
        return [obj];
      }

      const preChunks: Record<string, unknown>[] = [];

      for (const choice of obj.choices) {
        if (!isPlainObject(choice)) continue;
        const idx = typeof choice.index === "number" ? choice.index : 0;
        const delta = isPlainObject(choice.delta) ? choice.delta : null;
        if (!delta) {
          if (
            mode === "inline_tags" &&
            choice.finish_reason !== undefined &&
            choice.finish_reason !== null &&
            openedChoices.has(idx) &&
            !closedChoices.has(idx)
          ) {
            preChunks.push(buildCloseChunk(idx));
          }
          continue;
        }

        const reasoning = readReasoningField(delta);
        const existingContent = typeof delta.content === "string" ? delta.content : null;

        if (mode === "both") {
          if (reasoning !== null) {
            delta.reasoning_content = reasoning;
            delta.reasoning = reasoning;
          }
        } else if (mode === "reasoning_content") {
          if (reasoning !== null) {
            delta.reasoning_content = reasoning;
          }
          delete delta.reasoning;
        } else if (mode === "reasoning") {
          if (reasoning !== null) {
            delta.reasoning = reasoning;
          }
          delete delta.reasoning_content;
        } else if (mode === "inline_tags") {
          delete delta.reasoning_content;
          delete delta.reasoning;

          if (reasoning !== null) {
            const prefix = !openedChoices.has(idx) ? "<think>" : "";
            openedChoices.add(idx);
            if (existingContent !== null && existingContent.length > 0) {
              closedChoices.add(idx);
              delta.content = `${prefix}${reasoning}</think>\n${existingContent}`;
            } else {
              delta.content = `${prefix}${reasoning}`;
            }
          } else if (
            existingContent !== null &&
            existingContent.length > 0 &&
            openedChoices.has(idx) &&
            !closedChoices.has(idx)
          ) {
            closedChoices.add(idx);
            delta.content = `</think>\n${existingContent}`;
          } else if (
            openedChoices.has(idx) &&
            !closedChoices.has(idx) &&
            (delta.tool_calls !== undefined ||
              (choice.finish_reason !== undefined && choice.finish_reason !== null))
          ) {
            preChunks.push(buildCloseChunk(idx));
          }
        }
      }

      return preChunks.length > 0 ? [...preChunks, obj] : [obj];
    },

    flushCloseChunks(): Record<string, unknown>[] {
      if (mode !== "inline_tags") return [];
      const out: Record<string, unknown>[] = [];
      for (const idx of openedChoices) {
        if (!closedChoices.has(idx)) {
          out.push(buildCloseChunk(idx));
        }
      }
      return out;
    },
  };
}

export function createOpenAiHandler(deps: OpenAiRouterDeps) {
  return async function handleOpenAiRequest(req: Request, url: URL): Promise<Response | null> {
    const pathname = url.pathname;
    const isHealth = pathname === "/health";
    const isV1 = pathname === "/v1" || pathname.startsWith("/v1/");
    if (!isHealth && !isV1) return null;

    if (req.method === "OPTIONS") {
      return new Response(null, { status: 204, headers: CORS_HEADERS });
    }

    if (isHealth) {
      const host = deps.getHostState();
      const activeId =
        host.activeConfig?.modelAlias?.trim() || host.activeModel?.id || null;
      return jsonOk({
        status: host.state === "running" ? "ok" : host.state,
        active_model: activeId,
        error: host.error,
      });
    }

    const settings = deps.getSettings();
    if (!checkAuth(req, settings)) {
      return jsonError(401, "Invalid or missing API key.", "authentication_error", "invalid_api_key");
    }

    // GET /v1/models
    if (req.method === "GET" && pathname === "/v1/models") {
      const host = deps.getHostState();
      const activeId =
        host.state === "running"
          ? host.activeConfig?.modelAlias?.trim() || host.activeModel?.id || null
          : null;
      const activePath =
        host.state === "running" ? host.activeModel?.path ?? host.activeConfig?.modelPath ?? null : null;
      const scanned = deps.listModels();
      const data = scanned
        .map((m) => toOpenAiModelObject(m, activeId, activePath, settings.thinkingOutputMode))
        .sort((a, b) => Number(b.meta.active) - Number(a.meta.active));

      if (activeId && !data.some((d) => d.id === activeId)) {
        const reasoningSupported = isReasoningCapableModel(activeId, host.activeModel?.isQwen4);
        data.unshift({
          id: activeId,
          object: "model",
          created: Math.floor((host.readyAt ?? Date.now()) / 1000),
          owned_by: "tachyon",
          capabilities: {
            reasoning: reasoningSupported,
            tool_calling: true,
          },
          meta: {
            architecture: host.activeModel?.architecture ?? "unknown",
            quantization: host.activeModel?.quantType ?? "UNKNOWN",
            context_length: host.activeConfig?.ctxSize ?? 8192,
            is_qwen4: host.activeModel?.isQwen4 ?? false,
            reasoning_supported: reasoningSupported,
            thinking_output_mode: settings.thinkingOutputMode,
            mtp_supported: Boolean(host.activeConfig?.mtpEnabled),
            is_moe: host.activeModel?.isMoe ?? false,
            file_size_bytes: host.activeModel?.fileSizeBytes ?? 0,
            active: true,
          },
        });
      }

      return jsonOk({ object: "list", data });
    }

    // GET /v1/models/:id
    if (req.method === "GET" && pathname.startsWith("/v1/models/")) {
      const id = decodeURIComponent(pathname.slice("/v1/models/".length));
      const host = deps.getHostState();
      const activeId =
        host.state === "running"
          ? host.activeConfig?.modelAlias?.trim() || host.activeModel?.id || null
          : null;
      const activePath =
        host.state === "running" ? host.activeModel?.path ?? host.activeConfig?.modelPath ?? null : null;
      const scanned = deps.listModels();
      const found = scanned.find(
        (m) =>
          getEffectiveModelId(m, activeId, activePath) === id ||
          m.id === id ||
          m.name === id ||
          m.savedConfig?.modelAlias?.trim() === id
      );
      if (found) {
        return jsonOk(toOpenAiModelObject(found, activeId, activePath, settings.thinkingOutputMode));
      }
      if (activeId && id === activeId) {
        const reasoningSupported = isReasoningCapableModel(activeId, host.activeModel?.isQwen4);
        return jsonOk({
          id: activeId,
          object: "model",
          created: Math.floor((host.readyAt ?? Date.now()) / 1000),
          owned_by: "tachyon",
          capabilities: {
            reasoning: reasoningSupported,
            tool_calling: true,
          },
        });
      }
      return jsonError(404, `Model '${id}' not found.`, "invalid_request_error", "model_not_found");
    }

    // Inference endpoints
    const supportedPost =
      req.method === "POST" &&
      (pathname === "/v1/chat/completions" ||
        pathname === "/v1/completions" ||
        pathname === "/v1/embeddings" ||
        pathname === "/v1/responses" ||
        pathname === "/v1/messages" ||
        pathname === "/v1/messages/count_tokens");

    if (!supportedPost) {
      return jsonError(404, `Unknown OpenAI endpoint: ${req.method} ${pathname}`);
    }

    const upstreamBase = deps.getUpstreamBaseUrl();
    if (!upstreamBase) {
      const host = deps.getHostState();
      const detail =
        host.state === "loading"
          ? "Model is currently loading into VRAM. Please retry shortly."
          : "No model is currently running in Tachyon. Start a model in the UI or via POST /api/host/start.";
      return jsonError(503, detail, "server_error", "model_not_loaded");
    }

    const rawBody = await req.text();
    let parsedBody: Record<string, unknown> = {};
    try {
      parsedBody = rawBody ? (JSON.parse(rawBody) as Record<string, unknown>) : {};
    } catch {
      return jsonError(400, "Invalid JSON request body.");
    }

    const isStream = parsedBody.stream === true;
    const hostState = deps.getHostState();
    const requestedModel =
      typeof parsedBody.model === "string" && parsedBody.model.trim()
        ? parsedBody.model.trim()
        : hostState.activeConfig?.modelAlias || hostState.activeModel?.id || "local-model";

    let forwardBody = rawBody;
    let normalizedBody: Record<string, unknown> | null = null;
    let compressionInfo: CompressionResult | null = null;

    if (pathname === "/v1/chat/completions") {
      normalizedBody = normalizeChatCompletionRequest(parsedBody, hostState, isStream);
      const effectiveNCtx = await resolveEffectiveNCtx(hostState, upstreamBase, req.signal);
      if (
        settings.contextCompressionMode !== "off" &&
        Array.isArray(normalizedBody.messages) &&
        effectiveNCtx
      ) {
        compressionInfo = await compressChatCompletionContext({
          messages: normalizedBody.messages as ChatMessage[],
          tools: Array.isArray(normalizedBody.tools) ? normalizedBody.tools : undefined,
          model: requestedModel,
          nCtx: effectiveNCtx,
          maxTokens:
            typeof normalizedBody.max_tokens === "number" ? normalizedBody.max_tokens : undefined,
          mode: settings.contextCompressionMode,
          triggerPct: settings.contextTriggerPct,
          targetPct: settings.contextTargetPct,
          preserveRecentMessages: settings.contextPreserveRecentMessages,
          upstreamBase,
          signal: req.signal,
          chatTemplateKwargs: normalizedBody.chat_template_kwargs,
          reasoningEffort: normalizedBody.reasoning_effort,
        });
        if (compressionInfo.compressed) {
          normalizedBody = {
            ...normalizedBody,
            messages: compressionInfo.messages,
          };
        }
      }
      forwardBody = JSON.stringify(normalizedBody);
    } else if (pathname === "/v1/completions") {
      let modified = false;
      if (parsedBody.cache_prompt === undefined) {
        parsedBody.cache_prompt = true;
        modified = true;
      }
      if (isStream) {
        const existingOpts = isPlainObject(parsedBody.stream_options) ? parsedBody.stream_options : {};
        if (existingOpts.include_usage === undefined) {
          parsedBody.stream_options = { ...existingOpts, include_usage: true };
          modified = true;
        }
      }
      if (modified) {
        forwardBody = JSON.stringify(parsedBody);
      }
    }

    const startedAt = performance.now();
    const upstreamUrl = `${upstreamBase}${pathname}${url.search}`;

    const fetchUpstream = (bodyStr: string) =>
      fetch(upstreamUrl, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          ...(isStream ? { Accept: "text/event-stream" } : {}),
        },
        body: bodyStr,
        signal: req.signal,
      });

    let upstreamRes: Response;
    let preReadErrorText: string | null = null;
    try {
      upstreamRes = await fetchUpstream(forwardBody);
      if (
        upstreamRes.status === 400 &&
        pathname === "/v1/chat/completions" &&
        normalizedBody &&
        Array.isArray(normalizedBody.messages) &&
        settings.contextCompressionMode !== "off"
      ) {
        const errText = await upstreamRes.text();
        const overflow = parseExceedContextError(400, errText);
        if (overflow) {
          const prevOrigTokens = compressionInfo?.compressed
            ? compressionInfo.originalTokens
            : overflow.nPromptTokens;
          const retryComp = await compressChatCompletionContext({
            messages: normalizedBody.messages as ChatMessage[],
            tools: Array.isArray(normalizedBody.tools) ? normalizedBody.tools : undefined,
            model: requestedModel,
            nCtx: overflow.nCtx,
            maxTokens:
              typeof normalizedBody.max_tokens === "number"
                ? normalizedBody.max_tokens
                : undefined,
            mode: settings.contextCompressionMode,
            triggerPct: settings.contextTriggerPct,
            targetPct: settings.contextTargetPct,
            preserveRecentMessages: settings.contextPreserveRecentMessages,
            upstreamBase,
            signal: req.signal,
            forceCompress: true,
            observedPromptTokens: overflow.nPromptTokens,
            chatTemplateKwargs: normalizedBody.chat_template_kwargs,
            reasoningEffort: normalizedBody.reasoning_effort,
          });
          if (retryComp.compressed) {
            compressionInfo = {
              ...retryComp,
              originalTokens: Math.max(prevOrigTokens, retryComp.originalTokens),
              tokensSaved: Math.max(
                0,
                Math.max(prevOrigTokens, retryComp.originalTokens) - retryComp.compressedTokens
              ),
            };
            normalizedBody = {
              ...normalizedBody,
              messages: retryComp.messages,
            };
            forwardBody = JSON.stringify(normalizedBody);
            upstreamRes = await fetchUpstream(forwardBody);
          } else {
            preReadErrorText = errText;
          }
        } else {
          preReadErrorText = errText;
        }
      }
    } catch (err) {
      return jsonError(
        502,
        `Upstream llama-server unreachable: ${(err as Error).message}`,
        "server_error",
        "upstream_unreachable"
      );
    }

    const compressionHeaders: Record<string, string> = {};
    if (compressionInfo?.compressed) {
      compressionHeaders["X-Tachyon-Context-Compressed"] = "true";
      compressionHeaders["X-Tachyon-Context-Original-Tokens"] = String(
        compressionInfo.originalTokens
      );
      compressionHeaders["X-Tachyon-Context-Compressed-Tokens"] = String(
        compressionInfo.compressedTokens
      );
      compressionHeaders["X-Tachyon-Context-Stage"] = compressionInfo.stage;
    }

    if (!upstreamRes.ok || !isStream || !upstreamRes.body) {
      let text = preReadErrorText ?? (await upstreamRes.text());
      const durationMs = performance.now() - startedAt;

      let promptTokens = 0;
      let completionTokens = 0;
      let totalTokens = 0;
      let cachedTokens = 0;
      let tokensPerSec: number | null = null;

      try {
        const json = JSON.parse(text) as {
          choices?: unknown;
          usage?: {
            prompt_tokens?: number;
            completion_tokens?: number;
            total_tokens?: number;
            input_tokens?: number;
            output_tokens?: number;
            cache_read_input_tokens?: number;
            prompt_tokens_details?: { cached_tokens?: number };
            input_tokens_details?: { cached_tokens?: number };
          };
          timings?: {
            predicted_per_second?: number;
            predicted_n?: number;
            prompt_n?: number;
            cache_n?: number;
          };
        } & Record<string, unknown>;
        const accounted = readUsageAccounting(json.usage, json.timings);
        promptTokens = accounted.promptTokens;
        completionTokens = accounted.completionTokens;
        totalTokens = accounted.totalTokens;
        cachedTokens = accounted.cachedTokens;
        if (json.timings?.predicted_per_second) {
          tokensPerSec = json.timings.predicted_per_second;
        } else if (completionTokens > 0 && durationMs > 0) {
          tokensPerSec = (completionTokens / durationMs) * 1000;
        }

        if (upstreamRes.ok && pathname === "/v1/chat/completions") {
          if (cachedTokens > 0 && isPlainObject(json.usage) && !json.usage.prompt_tokens_details) {
            (json.usage as Record<string, unknown>).prompt_tokens_details = {
              cached_tokens: cachedTokens,
            };
          }
          const transformed = transformChatCompletionResponse(json, settings.thinkingOutputMode);
          text = JSON.stringify(transformed);
        }
      } catch {
        // non-JSON error or plain text response
      }

      if (upstreamRes.ok) {
        deps.telemetry.recordGatewayUsage(promptTokens, completionTokens, cachedTokens);
      }

      recordRequestUsage({
        endpoint: pathname,
        model: requestedModel,
        promptTokens,
        completionTokens,
        totalTokens,
        cachedTokens,
        contextCompressed: Boolean(compressionInfo?.compressed),
        compressedTokensSaved: compressionInfo?.compressed ? compressionInfo.tokensSaved : 0,
        durationMs,
        ttftMs: upstreamRes.ok ? durationMs : null,
        tokensPerSec,
        stream: false,
        status: upstreamRes.status,
      });

      return new Response(text, {
        status: upstreamRes.status,
        headers: {
          "Content-Type": upstreamRes.headers.get("content-type") || "application/json",
          ...CORS_HEADERS,
          ...compressionHeaders,
          ...(cachedTokens > 0 ? { "X-Tachyon-Cached-Tokens": String(cachedTokens) } : {}),
        },
      });
    }

    // Streaming SSE tap (with thinking-token compatibility transformation on /v1/chat/completions)
    deps.telemetry.beginStreamingRequest();
    const decoder = new TextDecoder();
    const encoder = new TextEncoder();
    const isChatCmpl = pathname === "/v1/chat/completions";
    const chatTransformer = isChatCmpl
      ? createChatStreamThinkingTransformer(settings.thinkingOutputMode)
      : null;

    let carry = "";
    let ttftMs: number | null = null;
    let streamedChunks = 0;
    let promptTokens = 0;
    let completionTokens = 0;
    let totalTokens = 0;
    let cachedTokens = 0;
    let serverTokPerSec: number | null = null;
    let finalized = false;

    const finalize = (statusCode: number) => {
      if (finalized) return;
      finalized = true;
      deps.telemetry.endStreamingRequest();
      const durationMs = performance.now() - startedAt;
      const finalComp = completionTokens > 0 ? completionTokens : streamedChunks;
      const finalTotal = totalTokens > 0 ? totalTokens : promptTokens + finalComp;
      const decodeMs = Math.max(1, durationMs - (ttftMs ?? 0));
      const rate =
        serverTokPerSec ?? (finalComp > 0 ? (finalComp / decodeMs) * 1000 : null);

      deps.telemetry.recordGatewayUsage(promptTokens, finalComp, cachedTokens);
      recordRequestUsage({
        endpoint: pathname,
        model: requestedModel,
        promptTokens,
        completionTokens: finalComp,
        totalTokens: finalTotal,
        cachedTokens,
        contextCompressed: Boolean(compressionInfo?.compressed),
        compressedTokensSaved: compressionInfo?.compressed ? compressionInfo.tokensSaved : 0,
        durationMs,
        ttftMs,
        tokensPerSec: rate,
        stream: true,
        status: statusCode,
      });
    };

    const inspectParsedChunk = (obj: Record<string, unknown>) => {
      const choices = obj.choices as
        | Array<{
            delta?: { content?: string; reasoning_content?: string; reasoning?: string };
          }>
        | undefined;
      const delta = choices?.[0]?.delta;
      if (delta && (delta.content || delta.reasoning_content || delta.reasoning)) {
        if (ttftMs === null) ttftMs = performance.now() - startedAt;
        streamedChunks += 1;
        deps.telemetry.recordStreamTokenTick(1);
      } else if (
        obj.type === "response.output_text.delta" ||
        obj.type === "response.reasoning_text.delta" ||
        obj.type === "response.reasoning_summary_text.delta"
      ) {
        if (typeof obj.delta === "string" && obj.delta.length > 0) {
          if (ttftMs === null) ttftMs = performance.now() - startedAt;
          streamedChunks += 1;
          deps.telemetry.recordStreamTokenTick(1);
        }
      } else if (obj.type === "content_block_delta" && isPlainObject(obj.delta)) {
        const d = obj.delta;
        if (
          (typeof d.thinking === "string" && d.thinking.length > 0) ||
          (typeof d.text === "string" && d.text.length > 0)
        ) {
          if (ttftMs === null) ttftMs = performance.now() - startedAt;
          streamedChunks += 1;
          deps.telemetry.recordStreamTokenTick(1);
        }
      }

      const responseObj = isPlainObject(obj.response) ? obj.response : undefined;
      const messageObj = isPlainObject(obj.message) ? obj.message : undefined;
      const usage = (obj.usage ?? responseObj?.usage ?? messageObj?.usage) as
        | {
            prompt_tokens?: number;
            completion_tokens?: number;
            total_tokens?: number;
            input_tokens?: number;
            output_tokens?: number;
            cache_read_input_tokens?: number;
            prompt_tokens_details?: { cached_tokens?: number };
            input_tokens_details?: { cached_tokens?: number };
          }
        | undefined;
      if (usage) {
        const accounted = readUsageAccounting(usage, undefined);
        promptTokens = accounted.promptTokens;
        completionTokens = accounted.completionTokens;
        if (usage.total_tokens !== undefined) totalTokens = accounted.totalTokens;
        cachedTokens = accounted.cachedTokens;
      }

      const timings = obj.timings as
        | {
            predicted_per_second?: number;
            predicted_n?: number;
            prompt_n?: number;
            cache_n?: number;
          }
        | undefined;
      if (timings) {
        if (timings.prompt_n !== undefined && promptTokens === 0) {
          promptTokens = timings.prompt_n;
        }
        if (timings.predicted_n !== undefined && completionTokens === 0) {
          completionTokens = timings.predicted_n;
        }
        if (typeof timings.cache_n === "number" && cachedTokens === 0) {
          cachedTokens = Math.max(0, Math.round(timings.cache_n));
        }
        if (timings.predicted_per_second !== undefined) {
          serverTokPerSec = timings.predicted_per_second;
        }
      }
    };

    const handleSseLine = (
      line: string,
      eol: string,
      controller: TransformStreamDefaultController<Uint8Array> | null
    ) => {
      const trimmed = line.trim();
      if (!trimmed.startsWith("data:")) {
        if (chatTransformer && controller) {
          controller.enqueue(encoder.encode(line + eol));
        }
        return;
      }

      const payload = trimmed.slice(5).trim();
      if (payload === "[DONE]") {
        if (chatTransformer && controller) {
          for (const closeChunk of chatTransformer.flushCloseChunks()) {
            controller.enqueue(encoder.encode(`data: ${JSON.stringify(closeChunk)}${eol}${eol}`));
          }
          controller.enqueue(encoder.encode(`data: [DONE]${eol}`));
        }
        return;
      }

      if (!payload) {
        if (chatTransformer && controller) {
          controller.enqueue(encoder.encode(line + eol));
        }
        return;
      }

      try {
        const obj = JSON.parse(payload) as Record<string, unknown>;
        inspectParsedChunk(obj);
        if (chatTransformer && controller) {
          const transformed = chatTransformer.transformChunk(obj);
          for (let i = 0; i < transformed.length; i++) {
            const suffix = i < transformed.length - 1 ? `${eol}${eol}` : eol;
            controller.enqueue(encoder.encode(`data: ${JSON.stringify(transformed[i])}${suffix}`));
          }
        }
      } catch {
        // partial or non-JSON SSE event
        if (chatTransformer && controller) {
          controller.enqueue(encoder.encode(line + eol));
        }
      }
    };

    const tap = new TransformStream<Uint8Array, Uint8Array>({
      transform(chunk, controller) {
        try {
          if (!chatTransformer) {
            // Zero-buffer byte pass-through for non-/v1/chat/completions streams
            controller.enqueue(chunk);
          }
          carry += decoder.decode(chunk, { stream: true });
          let nlIdx: number;
          while ((nlIdx = carry.indexOf("\n")) !== -1) {
            const rawLine = carry.slice(0, nlIdx);
            carry = carry.slice(nlIdx + 1);
            const hasCr = rawLine.endsWith("\r");
            const line = hasCr ? rawLine.slice(0, -1) : rawLine;
            const eol = hasCr ? "\r\n" : "\n";
            handleSseLine(line, eol, chatTransformer ? controller : null);
          }
        } catch (err) {
          finalize(499);
          throw err;
        }
      },
      flush(controller) {
        carry += decoder.decode();
        if (carry.length > 0) {
          const hasCr = carry.endsWith("\r");
          const line = hasCr ? carry.slice(0, -1) : carry;
          const eol = hasCr ? "\r\n" : "\n";
          handleSseLine(line, eol, chatTransformer ? controller : null);
        }
        if (chatTransformer) {
          for (const closeChunk of chatTransformer.flushCloseChunks()) {
            controller.enqueue(encoder.encode(`data: ${JSON.stringify(closeChunk)}\n\n`));
          }
        }
        finalize(upstreamRes.status);
      },
    });

    req.signal.addEventListener(
      "abort",
      () => {
        finalize(499);
      },
      { once: true }
    );

    const streamBody = upstreamRes.body.pipeThrough(tap);
    return new Response(streamBody, {
      status: upstreamRes.status,
      headers: {
        "Content-Type": "text/event-stream; charset=utf-8",
        "Cache-Control": "no-cache, no-transform",
        Connection: "keep-alive",
        ...CORS_HEADERS,
        ...compressionHeaders,
      },
    });
  };
}
