import type {
  AppSettings,
  GgufModelInfo,
  HostProcessState,
} from "../../../shared/types.ts";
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
};

function jsonError(status: number, message: string, type = "invalid_request_error", code: string | null = null): Response {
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

function checkAuth(req: Request, settings: AppSettings): boolean {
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
  activeModelPath: string | null
) {
  const effectiveId = getEffectiveModelId(m, activeId, activeModelPath);
  const isActive = Boolean(
    activeId && (effectiveId === activeId || (activeModelPath && m.path === activeModelPath))
  );
  return {
    id: effectiveId,
    object: "model",
    created: Math.floor(m.modifiedAt / 1000),
    owned_by: "llama-host",
    meta: {
      architecture: m.architecture,
      quantization: m.quantType,
      context_length: m.contextLength,
      is_qwen4: m.isQwen4,
      mtp_supported: m.mtpEmbedded || m.sidecarMtpPaths.length > 0,
      is_moe: m.isMoe,
      file_size_bytes: m.fileSizeBytes,
      active: isActive,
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
        .map((m) => toOpenAiModelObject(m, activeId, activePath))
        .sort((a, b) => Number(b.meta.active) - Number(a.meta.active));

      if (activeId && !data.some((d) => d.id === activeId)) {
        data.unshift({
          id: activeId,
          object: "model",
          created: Math.floor((host.readyAt ?? Date.now()) / 1000),
          owned_by: "llama-host",
          meta: {
            architecture: host.activeModel?.architecture ?? "unknown",
            quantization: host.activeModel?.quantType ?? "UNKNOWN",
            context_length: host.activeConfig?.ctxSize ?? 8192,
            is_qwen4: host.activeModel?.isQwen4 ?? false,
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
        return jsonOk(toOpenAiModelObject(found, activeId, activePath));
      }
      if (activeId && id === activeId) {
        return jsonOk({
          id: activeId,
          object: "model",
          created: Math.floor((host.readyAt ?? Date.now()) / 1000),
          owned_by: "llama-host",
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
        pathname === "/v1/responses");

    if (!supportedPost) {
      return jsonError(404, `Unknown OpenAI endpoint: ${req.method} ${pathname}`);
    }

    const upstreamBase = deps.getUpstreamBaseUrl();
    if (!upstreamBase) {
      const host = deps.getHostState();
      const detail =
        host.state === "loading"
          ? "Model is currently loading into VRAM. Please retry shortly."
          : "No model is currently running in llama-host. Start a model in the UI or via POST /api/host/start.";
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

    // Ensure llama-server returns usage in final SSE chunk when streaming
    let forwardBody = rawBody;
    if (
      isStream &&
      (pathname === "/v1/chat/completions" || pathname === "/v1/completions")
    ) {
      const existingOpts =
        typeof parsedBody.stream_options === "object" && parsedBody.stream_options !== null
          ? (parsedBody.stream_options as Record<string, unknown>)
          : {};
      if (existingOpts.include_usage === undefined) {
        parsedBody.stream_options = { ...existingOpts, include_usage: true };
        forwardBody = JSON.stringify(parsedBody);
      }
    }

    const startedAt = performance.now();
    const upstreamUrl = `${upstreamBase}${pathname}${url.search}`;

    let upstreamRes: Response;
    try {
      upstreamRes = await fetch(upstreamUrl, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          ...(isStream ? { Accept: "text/event-stream" } : {}),
        },
        body: forwardBody,
        signal: req.signal,
      });
    } catch (err) {
      return jsonError(
        502,
        `Upstream llama-server unreachable: ${(err as Error).message}`,
        "server_error",
        "upstream_unreachable"
      );
    }

    if (!upstreamRes.ok || !isStream || !upstreamRes.body) {
      const text = await upstreamRes.text();
      const durationMs = performance.now() - startedAt;

      let promptTokens = 0;
      let completionTokens = 0;
      let totalTokens = 0;
      let tokensPerSec: number | null = null;

      try {
        const json = JSON.parse(text) as {
          usage?: {
            prompt_tokens?: number;
            completion_tokens?: number;
            total_tokens?: number;
            input_tokens?: number;
            output_tokens?: number;
          };
          timings?: { predicted_per_second?: number; predicted_n?: number; prompt_n?: number };
        };
        promptTokens = json.usage?.prompt_tokens ?? json.usage?.input_tokens ?? json.timings?.prompt_n ?? 0;
        completionTokens =
          json.usage?.completion_tokens ?? json.usage?.output_tokens ?? json.timings?.predicted_n ?? 0;
        totalTokens = json.usage?.total_tokens ?? promptTokens + completionTokens;
        if (json.timings?.predicted_per_second) {
          tokensPerSec = json.timings.predicted_per_second;
        } else if (completionTokens > 0 && durationMs > 0) {
          tokensPerSec = (completionTokens / durationMs) * 1000;
        }
      } catch {
        // non-JSON error
      }

      if (upstreamRes.ok) {
        deps.telemetry.recordGatewayUsage(promptTokens, completionTokens);
      }

      recordRequestUsage({
        endpoint: pathname,
        model: requestedModel,
        promptTokens,
        completionTokens,
        totalTokens,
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
        },
      });
    }

    // Streaming SSE tap with zero-buffer forwarding
    deps.telemetry.beginStreamingRequest();
    const decoder = new TextDecoder();
    let carry = "";
    let ttftMs: number | null = null;
    let streamedChunks = 0;
    let promptTokens = 0;
    let completionTokens = 0;
    let totalTokens = 0;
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

      deps.telemetry.recordGatewayUsage(promptTokens, finalComp);
      recordRequestUsage({
        endpoint: pathname,
        model: requestedModel,
        promptTokens,
        completionTokens: finalComp,
        totalTokens: finalTotal,
        durationMs,
        ttftMs,
        tokensPerSec: rate,
        stream: true,
        status: statusCode,
      });
    };

    const inspectLine = (rawLine: string) => {
      const line = rawLine.trim();
      if (!line.startsWith("data:")) return;
      const payload = line.slice(5).trim();
      if (!payload || payload === "[DONE]") return;
      try {
        const obj = JSON.parse(payload) as {
          choices?: Array<{ delta?: { content?: string; reasoning_content?: string } }>;
          usage?: {
            prompt_tokens?: number;
            completion_tokens?: number;
            total_tokens?: number;
            input_tokens?: number;
            output_tokens?: number;
          };
          response?: {
            usage?: { input_tokens?: number; output_tokens?: number; total_tokens?: number };
          };
          timings?: { predicted_per_second?: number; predicted_n?: number; prompt_n?: number };
        };

        const delta = obj.choices?.[0]?.delta;
        if (delta && (delta.content || delta.reasoning_content)) {
          if (ttftMs === null) ttftMs = performance.now() - startedAt;
          streamedChunks += 1;
          deps.telemetry.recordStreamTokenTick(1);
        }
        const usage:
          | {
              prompt_tokens?: number;
              completion_tokens?: number;
              total_tokens?: number;
              input_tokens?: number;
              output_tokens?: number;
            }
          | undefined = obj.usage ?? obj.response?.usage;
        if (usage) {
          if (usage.prompt_tokens !== undefined) promptTokens = usage.prompt_tokens;
          if (usage.input_tokens !== undefined) promptTokens = usage.input_tokens;
          if (usage.completion_tokens !== undefined) completionTokens = usage.completion_tokens;
          if (usage.output_tokens !== undefined) completionTokens = usage.output_tokens;
          if (usage.total_tokens !== undefined) totalTokens = usage.total_tokens;
        }
        if (obj.timings) {
          if (obj.timings.prompt_n !== undefined && promptTokens === 0) {
            promptTokens = obj.timings.prompt_n;
          }
          if (obj.timings.predicted_n !== undefined && completionTokens === 0) {
            completionTokens = obj.timings.predicted_n;
          }
          if (obj.timings.predicted_per_second !== undefined) {
            serverTokPerSec = obj.timings.predicted_per_second;
          }
        }
      } catch {
        // partial or non-JSON SSE event
      }
    };

    const tap = new TransformStream<Uint8Array, Uint8Array>({
      transform(chunk, controller) {
        // Forward immediately with zero delay
        controller.enqueue(chunk);
        carry += decoder.decode(chunk, { stream: true });
        const lines = carry.split(/\r?\n/);
        carry = lines.pop() ?? "";
        for (const l of lines) inspectLine(l);
      },
      flush() {
        if (carry) inspectLine(carry);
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
      },
    });
  };
}
