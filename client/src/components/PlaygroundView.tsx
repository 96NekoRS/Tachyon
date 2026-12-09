import React, { useMemo, useRef, useState } from "react";
import { Check, ChevronDown, ChevronRight, Code2, Copy, Send, Square, Trash2 } from "lucide-react";
import type { AppSettings, HostProcessState } from "@shared/types.ts";

interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  reasoning?: string;
  stats?: {
    tokens: number;
    tokPerSec: number | null;
    ttftMs: number | null;
  };
}

function splitThinkBlocks(text: string): { reasoning: string; visible: string } {
  const match = text.match(/^<think>([\s\S]*?)(?:<\/think>([\s\S]*))?$/);
  if (!match) return { reasoning: "", visible: text };
  return {
    reasoning: match[1].trim(),
    visible: (match[2] ?? "").trimStart(),
  };
}

export function PlaygroundView({
  host,
  settings,
}: {
  host: HostProcessState | null;
  settings: AppSettings | null;
}) {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [temperature, setTemperature] = useState(0.6);
  const [maxTokens, setMaxTokens] = useState(1024);
  const [streaming, setStreaming] = useState(false);
  const [showSnippets, setShowSnippets] = useState(false);
  const [snippetTab, setSnippetTab] = useState<"curl" | "python" | "ts" | "harness">("harness");
  const [copied, setCopied] = useState(false);
  const [copiedId, setCopiedId] = useState(false);
  const [expandedThink, setExpandedThink] = useState<Record<string, boolean>>({});
  const abortRef = useRef<AbortController | null>(null);

  const activeModelId =
    host?.activeConfig?.modelAlias?.trim() || host?.activeModel?.id || "local-model";
  const baseUrl = `${window.location.origin}/v1`;
  const isRunning = host?.state === "running";

  const snippets = useMemo(() => {
    const authHeader = settings?.apiKey ? ` -H "Authorization: Bearer ${settings.apiKey}"` : "";
    const apiKeyPy = settings?.apiKey || "not-needed";
    return {
      harness: JSON.stringify(
        {
          baseURL: baseUrl,
          model: activeModelId,
          apiKey: apiKeyPy,
        },
        null,
        2
      ),
      curl: `curl ${baseUrl}/chat/completions \\\n  -H "Content-Type: application/json"${authHeader} \\\n  -d '{\n    "model": "${activeModelId}",\n    "messages": [{"role": "user", "content": "Hello!"}],\n    "stream": true\n  }'`,
      python: `from openai import OpenAI\n\nclient = OpenAI(base_url="${baseUrl}", api_key="${apiKeyPy}")\nresp = client.chat.completions.create(\n    model="${activeModelId}",\n    messages=[{"role": "user", "content": "Explain MTP decoding."}],\n    stream=True,\n)\nfor chunk in resp:\n    delta = chunk.choices[0].delta if chunk.choices else None\n    if not delta:\n        continue\n    thought = getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None)\n    if thought:\n        print(thought, end="", flush=True)\n    if delta.content:\n        print(delta.content, end="", flush=True)`,
      ts: `import OpenAI from "openai";\n\nconst client = new OpenAI({ baseURL: "${baseUrl}", apiKey: "${apiKeyPy}" });\nconst stream = await client.chat.completions.create({\n  model: "${activeModelId}",\n  messages: [{ role: "user", content: "Hello from TypeScript!" }],\n  stream: true,\n});\nfor await (const chunk of stream) {\n  const delta = chunk.choices[0]?.delta as { content?: string; reasoning_content?: string; reasoning?: string } | undefined;\n  const thought = delta?.reasoning_content ?? delta?.reasoning;\n  if (thought) process.stdout.write(thought);\n  if (delta?.content) process.stdout.write(delta.content);\n}`,
    };
  }, [activeModelId, baseUrl, settings?.apiKey]);

  const sendMessage = async (e: React.FormEvent) => {
    e.preventDefault();
    const text = input.trim();
    if (!text || streaming) return;

    const userMsg: ChatMessage = { id: `u-${Date.now()}`, role: "user", content: text };
    const assistantId = `a-${Date.now() + 1}`;
    const assistantMsg: ChatMessage = {
      id: assistantId,
      role: "assistant",
      content: "",
      reasoning: "",
    };

    const nextMessages = [...messages, userMsg];
    setMessages([...nextMessages, assistantMsg]);
    setInput("");
    setStreaming(true);

    const ctrl = new AbortController();
    abortRef.current = ctrl;
    const t0 = performance.now();
    let ttft: number | null = null;
    let rawContent = "";
    let rawReasoning = "";
    let tokCount = 0;
    let serverRate: number | null = null;

    try {
      const headers: Record<string, string> = { "Content-Type": "application/json" };
      if (settings?.apiKey) headers.Authorization = `Bearer ${settings.apiKey}`;

      const res = await fetch("/v1/chat/completions", {
        method: "POST",
        headers,
        body: JSON.stringify({
          model: activeModelId,
          messages: nextMessages.map((m) => ({
            role: m.role,
            content: m.content,
            ...(m.role === "assistant" && m.reasoning
              ? { reasoning_content: m.reasoning }
              : {}),
          })),
          temperature,
          max_tokens: maxTokens,
          stream: true,
        }),
        signal: ctrl.signal,
      });

      if (!res.ok || !res.body) {
        const errText = await res.text();
        throw new Error(errText || `HTTP ${res.status}`);
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buf = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        const lines = buf.split(/\r?\n/);
        buf = lines.pop() ?? "";
        for (const l of lines) {
          const t = l.trim();
          if (!t.startsWith("data:")) continue;
          const payload = t.slice(5).trim();
          if (payload === "[DONE]") continue;
          try {
            const obj = JSON.parse(payload) as {
              choices?: Array<{
                delta?: { content?: string; reasoning_content?: string; reasoning?: string };
              }>;
              usage?: { completion_tokens?: number };
              timings?: { predicted_per_second?: number };
            };
            const d = obj.choices?.[0]?.delta;
            const deltaReasoning = d?.reasoning_content ?? d?.reasoning;
            if (deltaReasoning) {
              if (ttft === null) ttft = performance.now() - t0;
              rawReasoning += deltaReasoning;
              tokCount += 1;
            }
            if (d?.content) {
              if (ttft === null) ttft = performance.now() - t0;
              rawContent += d.content;
              tokCount += 1;
            }
            if (obj.usage?.completion_tokens) tokCount = obj.usage.completion_tokens;
            if (obj.timings?.predicted_per_second) serverRate = obj.timings.predicted_per_second;

            const parsedThink = splitThinkBlocks(rawContent);
            const finalReasoning = rawReasoning || parsedThink.reasoning;
            const elapsedSec = Math.max(0.05, (performance.now() - t0 - (ttft ?? 0)) / 1000);
            const rate = serverRate ?? (tokCount > 1 ? tokCount / elapsedSec : null);

            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId
                  ? {
                      ...m,
                      content: rawReasoning ? rawContent : parsedThink.visible,
                      reasoning: finalReasoning,
                      stats: {
                        tokens: tokCount,
                        tokPerSec: rate ? Math.round(rate * 10) / 10 : null,
                        ttftMs: ttft !== null ? Math.round(ttft) : null,
                      },
                    }
                  : m
              )
            );
          } catch {
            // ignore
          }
        }
      }
    } catch (err) {
      if ((err as Error).name !== "AbortError") {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantId
              ? { ...m, content: `Error: ${(err as Error).message}` }
              : m
          )
        );
      }
    } finally {
      setStreaming(false);
      abortRef.current = null;
    }
  };

  return (
    <div className="flex h-[calc(100vh-118px)] flex-col gap-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h1 className="text-lg font-semibold text-white">OpenAI API Chat Playground</h1>
          <p className="text-xs text-slate-400">
            Streaming directly through <code className="text-pink-300">/v1/chat/completions</code>{" "}
            with Qwen4 reasoning support
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-xs">
          <label className="flex items-center gap-1.5 rounded-lg border border-slate-800 bg-[#0e131d] px-2.5 py-1.5 text-slate-300">
            <span>Temp</span>
            <input
              type="number"
              step={0.1}
              min={0}
              max={2}
              value={temperature}
              onChange={(e) => setTemperature(Number(e.target.value))}
              className="w-12 bg-transparent font-mono text-white focus:outline-none"
            />
          </label>
          <label className="flex items-center gap-1.5 rounded-lg border border-slate-800 bg-[#0e131d] px-2.5 py-1.5 text-slate-300">
            <span>Max Tokens</span>
            <input
              type="number"
              step={128}
              min={64}
              max={16384}
              value={maxTokens}
              onChange={(e) => setMaxTokens(Number(e.target.value))}
              className="w-16 bg-transparent font-mono text-white focus:outline-none"
            />
          </label>
          <button
            type="button"
            onClick={async () => {
              await navigator.clipboard.writeText(activeModelId);
              setCopiedId(true);
              setTimeout(() => setCopiedId(false), 1500);
            }}
            title={`Copy Model ID (${activeModelId})`}
            className="inline-flex items-center gap-1.5 rounded-lg border border-pink-500/40 bg-pink-500/10 px-2.5 py-1.5 font-mono text-pink-200 hover:bg-pink-500/20"
          >
            {copiedId ? (
              <Check className="h-3.5 w-3.5 text-emerald-400" />
            ) : (
              <Copy className="h-3.5 w-3.5" />
            )}
            <span className="max-w-[180px] truncate">
              {copiedId ? "Copied ID" : activeModelId}
            </span>
          </button>
          <button
            type="button"
            onClick={() => setShowSnippets((v) => !v)}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-slate-200 hover:border-slate-600"
          >
            <Code2 className="h-3.5 w-3.5" />
            API Snippets
          </button>
          <button
            type="button"
            onClick={() => setMessages([])}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-900 px-2.5 py-1.5 text-slate-400 hover:text-white"
          >
            <Trash2 className="h-3.5 w-3.5" />
            Clear
          </button>
        </div>
      </div>

      {showSnippets && (
        <div className="rounded-xl border border-slate-800 bg-[#0e131d] p-3">
          <div className="mb-2 flex items-center justify-between">
            <div className="flex gap-1 text-xs">
              {(["harness", "curl", "python", "ts"] as const).map((t) => (
                <button
                  key={t}
                  type="button"
                  onClick={() => setSnippetTab(t)}
                  className={`rounded px-2.5 py-1 font-medium uppercase ${
                    snippetTab === t
                      ? "bg-pink-600 text-white"
                      : "text-slate-400 hover:bg-slate-800"
                  }`}
                >
                  {t}
                </button>
              ))}
            </div>
            <button
              type="button"
              onClick={async () => {
                await navigator.clipboard.writeText(snippets[snippetTab]);
                setCopied(true);
                setTimeout(() => setCopied(false), 1500);
              }}
              className="inline-flex items-center gap-1 text-xs text-slate-300 hover:text-white"
            >
              {copied ? <Check className="h-3.5 w-3.5 text-emerald-400" /> : <Copy className="h-3.5 w-3.5" />}
              Copy
            </button>
          </div>
          <pre className="overflow-x-auto rounded-lg bg-[#080a0f] p-3 font-mono text-[11px] text-slate-300">
            {snippets[snippetTab]}
          </pre>
        </div>
      )}

      {/* Messages */}
      <div className="flex-1 space-y-3 overflow-y-auto rounded-xl border border-slate-800/80 bg-[#0e131d] p-4">
        {messages.length === 0 ? (
          <div className="flex h-full flex-col items-center justify-center text-center text-xs text-slate-400">
            <p className="text-sm font-medium text-slate-200">
              {isRunning
                ? `Connected to ${activeModelId}`
                : "No model is currently running — launch one in Models & Tuner"}
            </p>
            <p className="mt-1">
              Every completion here runs through the OpenAI-compatible gateway and updates token telemetry in real time.
            </p>
          </div>
        ) : (
          messages.map((m) => {
            const isExpanded = expandedThink[m.id] ?? false;
            return (
              <div
                key={m.id}
                className={`flex flex-col ${
                  m.role === "user" ? "items-end" : "items-start"
                }`}
              >
                <div
                  className={`max-w-3xl rounded-xl px-4 py-3 text-sm leading-relaxed ${
                    m.role === "user"
                      ? "bg-pink-600/20 text-pink-50 ring-1 ring-pink-500/30"
                      : "bg-[#151b28] text-slate-100 ring-1 ring-slate-800"
                  }`}
                >
                  {m.reasoning && (
                    <div className="mb-2 border-b border-slate-700/60 pb-2">
                      <button
                        type="button"
                        onClick={() =>
                          setExpandedThink((prev) => ({ ...prev, [m.id]: !isExpanded }))
                        }
                        className="inline-flex items-center gap-1 text-xs font-medium text-amber-300"
                      >
                        {isExpanded ? (
                          <ChevronDown className="h-3.5 w-3.5" />
                        ) : (
                          <ChevronRight className="h-3.5 w-3.5" />
                        )}
                        Thinking Trace ({m.reasoning.length} chars)
                      </button>
                      {isExpanded && (
                        <pre className="mt-1.5 whitespace-pre-wrap font-mono text-xs text-slate-400">
                          {m.reasoning}
                        </pre>
                      )}
                    </div>
                  )}
                  <div className="whitespace-pre-wrap">{m.content || (streaming ? "..." : "")}</div>
                  {m.stats && (
                    <div className="mt-2 flex flex-wrap gap-3 border-t border-slate-700/40 pt-1.5 font-mono text-[10px] text-slate-400 tabular-nums">
                      <span>{m.stats.tokens} tokens</span>
                      {m.stats.tokPerSec !== null && (
                        <span className="text-pink-400">{m.stats.tokPerSec} tok/s</span>
                      )}
                      {m.stats.ttftMs !== null && <span>TTFT {m.stats.ttftMs} ms</span>}
                    </div>
                  )}
                </div>
              </div>
            );
          })
        )}
      </div>

      {/* Input */}
      <form onSubmit={sendMessage} className="flex gap-2">
        <input
          type="text"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder={
            isRunning
              ? `Message ${activeModelId}...`
              : "Load a model first, or send to test 503 OpenAI error response..."
          }
          className="flex-1 rounded-xl border border-slate-800 bg-[#0e131d] px-4 py-3 text-sm text-slate-100 placeholder-slate-500 focus:border-pink-500/60 focus:outline-none"
        />
        {streaming ? (
          <button
            type="button"
            onClick={() => abortRef.current?.abort()}
            className="inline-flex items-center gap-1.5 rounded-xl bg-rose-600 px-5 py-3 text-xs font-semibold text-white hover:bg-rose-500"
          >
            <Square className="h-4 w-4" />
            Stop
          </button>
        ) : (
          <button
            type="submit"
            disabled={!input.trim()}
            className="inline-flex items-center gap-1.5 rounded-xl bg-pink-600 px-5 py-3 text-xs font-semibold text-white hover:bg-pink-500 disabled:opacity-40"
          >
            <Send className="h-4 w-4" />
            Send
          </button>
        )}
      </form>
    </div>
  );
}
