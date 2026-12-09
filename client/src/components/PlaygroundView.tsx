import React, { useMemo, useRef, useState } from "react";
import {
  Check,
  ChevronDown,
  ChevronRight,
  Code2,
  Copy,
  FileText,
  Paperclip,
  Video,
  Send,
  Square,
  Trash2,
  X,
} from "lucide-react";
import type { AppSettings, HostProcessState } from "@shared/types.ts";
import { formatBytes } from "../lib/api.ts";

const MAX_FILES = 8;
const MAX_TOTAL_BYTES = 80 * 1024 * 1024;
const MAX_IMAGE_BYTES = 8 * 1024 * 1024;
const MAX_VIDEO_BYTES = 64 * 1024 * 1024;
const MAX_TEXT_BYTES = 1_500_000;
const MAX_TEXT_CHARS = 120_000;

const IMAGE_EXT = new Set(["png", "jpg", "jpeg", "gif", "webp", "bmp"]);
const VIDEO_EXT = new Set(["mp4", "webm", "mov", "mkv", "avi", "m4v", "mpeg", "mpg"]);
const TEXT_EXT = new Set([
  "txt", "md", "markdown", "json", "jsonl", "csv", "tsv", "yaml", "yml", "xml",
  "html", "css", "js", "jsx", "mjs", "cjs", "ts", "tsx", "py", "rs", "go", "java",
  "c", "cpp", "h", "hpp", "cs", "toml", "ini", "log", "sh", "ps1", "sql", "vue",
  "svelte", "rb", "php", "swift", "kt", "r", "tex", "env", "gitignore", "dockerfile",
]);

type ContentPart =
  | { type: "text"; text: string }
  | { type: "image_url"; image_url: { url: string } }
  | { type: "video_url"; video_url: { url: string } };

interface PlaygroundFile {
  id: string;
  name: string;
  mediaType: string;
  size: number;
  kind: "image" | "text" | "video";
  text?: string;
  dataUrl?: string;
}

interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  apiContent?: string | ContentPart[];
  attachments?: PlaygroundFile[];
  reasoning?: string;
  stats?: {
    tokens: number;
    tokPerSec: number | null;
    ttftMs: number | null;
  };
}

function fileExtension(name: string): string {
  const base = name.split(/[/\\]/).pop() ?? name;
  const dot = base.lastIndexOf(".");
  if (dot <= 0) return base.toLowerCase();
  return base.slice(dot + 1).toLowerCase();
}

function readAsDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result ?? ""));
    reader.onerror = () => reject(reader.error ?? new Error(`Could not read ${file.name}`));
    reader.readAsDataURL(file);
  });
}

async function looksLikeText(file: File): Promise<boolean> {
  const sample = new Uint8Array(await file.slice(0, 8000).arrayBuffer());
  if (sample.length === 0) return true;
  if (sample.includes(0)) return false;
  let control = 0;
  for (const byte of sample) {
    if (byte < 9 || (byte > 13 && byte < 32)) control += 1;
  }
  return control / sample.length < 0.05;
}

async function fileFromBrowserFile(file: File): Promise<PlaygroundFile> {
  const ext = fileExtension(file.name);
  const isImage = IMAGE_EXT.has(ext) || file.type.startsWith("image/");
  const isVideo = VIDEO_EXT.has(ext) || file.type.startsWith("video/");
  if (isVideo) {
    if (file.size > MAX_VIDEO_BYTES) {
      throw new Error(`${file.name} is larger than ${formatBytes(MAX_VIDEO_BYTES)}.`);
    }
    return {
      id: crypto.randomUUID(),
      name: file.name,
      mediaType: file.type.startsWith("video/") ? file.type : `video/${ext === "mov" ? "quicktime" : ext || "mp4"}`,
      size: file.size,
      kind: "video",
      dataUrl: await readAsDataUrl(file),
    };
  }
  if (isImage) {
    if (file.size > MAX_IMAGE_BYTES) {
      throw new Error(`${file.name} is larger than ${formatBytes(MAX_IMAGE_BYTES)}.`);
    }
    return {
      id: crypto.randomUUID(),
      name: file.name,
      mediaType: file.type || `image/${ext || "png"}`,
      size: file.size,
      kind: "image",
      dataUrl: await readAsDataUrl(file),
    };
  }

  const knownText = TEXT_EXT.has(ext) || file.type.startsWith("text/") || file.type === "application/json";
  if (!knownText && !(await looksLikeText(file))) {
    throw new Error(`${file.name} is not a text, image, or video file.`);
  }
  if (file.size > MAX_TEXT_BYTES) {
    throw new Error(`${file.name} is larger than ${formatBytes(MAX_TEXT_BYTES)}.`);
  }
  let text = await file.text();
  if (text.length > MAX_TEXT_CHARS) {
    text = `${text.slice(0, MAX_TEXT_CHARS)}\n\n... [truncated]`;
  }
  return {
    id: crypto.randomUUID(),
    name: file.name,
    mediaType: file.type || "text/plain",
    size: file.size,
    kind: "text",
    text,
  };
}

function buildApiContent(text: string, files: PlaygroundFile[]): string | ContentPart[] {
  const textBlocks: string[] = [];
  if (text) textBlocks.push(text);
  for (const file of files) {
    if (file.kind === "text" && file.text !== undefined) {
      textBlocks.push(`<file name="${file.name}">\n${file.text}\n</file>`);
    }
  }
  const combined = textBlocks.join("\n\n");
  const media = files.filter(
    (file) => (file.kind === "image" || file.kind === "video") && file.dataUrl
  );
  if (media.length === 0) return combined;
  const parts: ContentPart[] = [];
  if (combined) parts.push({ type: "text", text: combined });
  for (const file of media) {
    if (file.kind === "video") {
      parts.push({ type: "video_url", video_url: { url: file.dataUrl! } });
    } else {
      parts.push({ type: "image_url", image_url: { url: file.dataUrl! } });
    }
  }
  return parts.length === 1 && parts[0].type === "text" ? parts[0].text : parts;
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
  const [files, setFiles] = useState<PlaygroundFile[]>([]);
  const [fileError, setFileError] = useState<string | null>(null);
  const [dragOver, setDragOver] = useState(false);
  const abortRef = useRef<AbortController | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const addFiles = async (list: FileList | File[]) => {
    const incoming = [...list];
    if (incoming.length === 0) return;
    const errors: string[] = [];
    const accepted: PlaygroundFile[] = [];
    let usedBytes = files.reduce((sum, file) => sum + file.size, 0);
    for (const file of incoming) {
      if (files.length + accepted.length >= MAX_FILES) {
        errors.push(`Only ${MAX_FILES} files can be attached at once.`);
        break;
      }
      if (usedBytes + file.size > MAX_TOTAL_BYTES) {
        errors.push(`${file.name} would exceed the ${formatBytes(MAX_TOTAL_BYTES)} attachment limit.`);
        continue;
      }
      try {
        const parsed = await fileFromBrowserFile(file);
        accepted.push(parsed);
        usedBytes += parsed.size;
      } catch (err) {
        errors.push((err as Error).message);
      }
    }
    if (accepted.length > 0) {
      setFiles((prev) => [...prev, ...accepted].slice(0, MAX_FILES));
    }
    setFileError(errors.length > 0 ? errors.join(" ") : null);
  };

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
    if ((!text && files.length === 0) || streaming) return;

    const attached = files;
    const userMsg: ChatMessage = {
      id: `u-${Date.now()}`,
      role: "user",
      content: text,
      apiContent: buildApiContent(text, attached),
      attachments: attached,
    };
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
    setFiles([]);
    setFileError(null);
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
            content: m.apiContent ?? m.content,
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
    <div
      className="flex h-[calc(100vh-118px)] flex-col gap-3"
      onDragOver={(e) => {
        if (![...e.dataTransfer.types].includes("Files")) return;
        e.preventDefault();
        setDragOver(true);
      }}
      onDragLeave={(e) => {
        if (e.currentTarget.contains(e.relatedTarget as Node | null)) return;
        setDragOver(false);
      }}
      onDrop={(e) => {
        if (![...e.dataTransfer.types].includes("Files")) return;
        e.preventDefault();
        setDragOver(false);
        void addFiles(e.dataTransfer.files);
      }}
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h1 className="text-lg font-semibold text-white">OpenAI API Chat Playground</h1>
          <p className="text-xs text-slate-400">
            Streaming directly through <code className="text-pink-300">/v1/chat/completions</code>.
            Attach text files, images, or video with the paperclip, paste, or drag and drop.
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
            onClick={() => {
              setMessages([]);
              setFiles([]);
              setFileError(null);
            }}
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
              Drop text files, images, or video here. They are sent with the next message.
            </p>
          </div>
        ) : (
          messages.map((m) => {
            const isExpanded = expandedThink[m.id] ?? false;
            const isLive = streaming && m.id === messages[messages.length - 1]?.id;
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
                  {m.attachments && m.attachments.length > 0 && (
                    <div className={`flex flex-wrap gap-2 ${m.content ? "mb-2" : ""}`}>
                      {m.attachments.map((file) => (
                        <div
                          key={file.id}
                          className="flex max-w-full items-center gap-2 rounded-lg bg-black/20 px-2 py-1 text-[11px]"
                        >
                          {file.kind === "image" && file.dataUrl ? (
                            <img
                              src={file.dataUrl}
                              alt=""
                              className="h-10 w-10 rounded object-cover"
                            />
                          ) : file.kind === "video" && file.dataUrl ? (
                            <video
                              src={file.dataUrl}
                              className="h-10 w-10 rounded object-cover"
                              muted
                            />
                          ) : (
                            <FileText className="h-3.5 w-3.5 shrink-0 opacity-70" />
                          )}
                          <span className="truncate">{file.name}</span>
                          <span className="shrink-0 font-mono opacity-60">{formatBytes(file.size)}</span>
                        </div>
                      ))}
                    </div>
                  )}
                  {(m.content || (isLive && !m.content)) && (
                    <div className="whitespace-pre-wrap">
                      {m.content || "..."}
                    </div>
                  )}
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
      <form
        onSubmit={sendMessage}
        className={`rounded-xl border bg-[#0e131d] ${
          dragOver ? "border-pink-500 ring-2 ring-pink-500/30" : "border-slate-800"
        }`}
      >
        {files.length > 0 && (
          <div className="flex flex-wrap gap-2 px-3 pt-3">
            {files.map((file) => (
              <div
                key={file.id}
                className="flex max-w-full items-center gap-2 rounded-lg bg-[#151b28] px-2 py-1 text-[11px] text-slate-200 ring-1 ring-slate-800"
              >
                {file.kind === "image" && file.dataUrl ? (
                  <img src={file.dataUrl} alt="" className="h-8 w-8 rounded object-cover" />
                ) : file.kind === "video" ? (
                  <Video className="h-3.5 w-3.5 shrink-0 text-slate-400" />
                ) : (
                  <FileText className="h-3.5 w-3.5 shrink-0 text-slate-400" />
                )}
                <span className="max-w-[180px] truncate">{file.name}</span>
                <span className="shrink-0 font-mono text-slate-500">{formatBytes(file.size)}</span>
                <button
                  type="button"
                  onClick={() => setFiles((prev) => prev.filter((item) => item.id !== file.id))}
                  className="rounded p-0.5 text-slate-400 hover:bg-slate-800 hover:text-white"
                  aria-label={`Remove ${file.name}`}
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              </div>
            ))}
          </div>
        )}
        {fileError && <p className="px-3 pt-2 text-xs text-rose-300">{fileError}</p>}
        <div className="flex items-end gap-2 p-2">
          <input
            ref={fileInputRef}
            type="file"
            multiple
            className="hidden"
            onChange={(e) => {
              if (e.target.files) void addFiles(e.target.files);
              e.target.value = "";
            }}
          />
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            disabled={streaming}
            title="Attach text files, images, or video"
            className="inline-flex h-11 w-11 shrink-0 items-center justify-center rounded-lg text-slate-300 hover:bg-slate-800 hover:text-white disabled:opacity-40"
          >
            <Paperclip className="h-4 w-4" />
          </button>
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onPaste={(e) => {
              if (e.clipboardData.files.length > 0) {
                e.preventDefault();
                void addFiles(e.clipboardData.files);
              }
            }}
            placeholder={
              dragOver
                ? "Drop files to attach them"
                : isRunning
                  ? `Message ${activeModelId}...`
                  : "Load a model first, or attach files and send to test the gateway..."
            }
            className="min-w-0 flex-1 bg-transparent px-2 py-2.5 text-sm text-slate-100 placeholder-slate-500 focus:outline-none"
          />
          {streaming ? (
            <button
              type="button"
              onClick={() => abortRef.current?.abort()}
              className="inline-flex items-center gap-1.5 rounded-lg bg-rose-600 px-4 py-2.5 text-xs font-semibold text-white hover:bg-rose-500"
            >
              <Square className="h-4 w-4" />
              Stop
            </button>
          ) : (
            <button
              type="submit"
              disabled={!input.trim() && files.length === 0}
              className="inline-flex items-center gap-1.5 rounded-lg bg-pink-600 px-4 py-2.5 text-xs font-semibold text-white hover:bg-pink-500 disabled:opacity-40"
            >
              <Send className="h-4 w-4" />
              Send
            </button>
          )}
        </div>
      </form>
    </div>
  );
}
