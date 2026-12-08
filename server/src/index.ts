import fs from "node:fs";
import path from "node:path";
import type {
  DownloadProgress,
  GgufModelInfo,
  PleNgramFileInfo,
  WsServerEvent,
} from "../../shared/types.ts";
import { getAssetsDir, getClientDistDir, PROJECT_ROOT } from "./config.ts";
import { getSettings, initDatabase, updateSettings } from "./db/database.ts";
import { hydrateModelProfiles, scanModelLibrary } from "./gguf/scanner.ts";
import { BenchmarkAutoTuner, type TrialRunner } from "./optimizer/benchmark.ts";
import { createApiHandler } from "./routes/api.ts";
import { createOpenAiHandler } from "./routes/openai.ts";
import { LlamaServerManager } from "./runtime/process.ts";
import { TelemetryCollector } from "./telemetry/collector.ts";

export interface AppServerOptions {
  port?: number;
  dataDir?: string;
  modelDirs?: string[];
  ngramDirs?: string[];
  mockUpstreamUrl?: string | null;
  trialRunner?: TrialRunner;
  disableTelemetry?: boolean;
}

export interface AppServerInstance {
  port: number;
  url: string;
  hostManager: LlamaServerManager;
  telemetry: TelemetryCollector;
  benchmarkTuner: BenchmarkAutoTuner;
  stop: () => Promise<void>;
}

const MIME_MAP: Record<string, string> = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".json": "application/json",
  ".ico": "image/x-icon",
  ".webmanifest": "application/manifest+json",
  ".woff2": "font/woff2",
};

function serveStaticFile(filePath: string): Response {
  const ext = path.extname(filePath).toLowerCase();
  const contentType = MIME_MAP[ext] ?? "application/octet-stream";
  return new Response(Bun.file(filePath), {
    headers: { "Content-Type": contentType },
  });
}

export function createAppServer(options: AppServerOptions = {}): AppServerInstance {
  initDatabase(options.dataDir);
  if (
    (options.modelDirs && options.modelDirs.length > 0) ||
    options.ngramDirs !== undefined
  ) {
    updateSettings({
      ...(options.modelDirs && options.modelDirs.length > 0
        ? { modelDirs: options.modelDirs }
        : {}),
      ...(options.ngramDirs !== undefined ? { ngramDirs: options.ngramDirs } : {}),
    });
  }
  const settings = getSettings();

  const hostManager = new LlamaServerManager();
  const telemetry = new TelemetryCollector(hostManager);
  const benchmarkTuner = new BenchmarkAutoTuner();
  const activeDownloads = new Map<string, DownloadProgress>();

  const initialScan = scanModelLibrary(settings.modelDirs, settings.ngramDirs);
  let cachedModels: GgufModelInfo[] = initialScan.models;
  let cachedNgramFiles: PleNgramFileInfo[] = initialScan.ngramFiles;
  const refreshModels = (dirs?: string[], ngramDirs?: string[]): GgufModelInfo[] => {
    const curr = getSettings();
    const res = scanModelLibrary(dirs ?? curr.modelDirs, ngramDirs ?? curr.ngramDirs);
    cachedModels = res.models;
    cachedNgramFiles = res.ngramFiles;
    return cachedModels;
  };

  const wsClients = new Set<{ send: (data: string) => void }>();
  const broadcast = (event: WsServerEvent) => {
    const payload = JSON.stringify(event);
    for (const client of wsClients) {
      try {
        client.send(payload);
      } catch {
        wsClients.delete(client);
      }
    }
  };

  const broadcastDownload = (p: DownloadProgress) => {
    if (p.status === "completed" || p.status === "error" || p.status === "cancelled") {
      setTimeout(() => activeDownloads.delete(p.id), 15_000);
    }
    activeDownloads.set(p.id, p);
    broadcast({ type: "download", data: p });
  };

  hostManager.onStateChange((state) => broadcast({ type: "host_state", data: state }));
  hostManager.onLog((entry) => broadcast({ type: "log", data: entry }));
  telemetry.onSample((sample) => broadcast({ type: "telemetry", data: sample }));
  benchmarkTuner.onUpdate((status) => broadcast({ type: "benchmark", data: status }));

  if (!options.disableTelemetry) {
    telemetry.start();
  }

  const openAiHandler = createOpenAiHandler({
    getSettings,
    getHostState: () => hostManager.getState(),
    getUpstreamBaseUrl: () => {
      if (options.mockUpstreamUrl) return options.mockUpstreamUrl;
      const st = hostManager.getState();
      if (st.state === "running" && st.activeConfig) {
        return `http://127.0.0.1:${st.activeConfig.port}`;
      }
      return null;
    },
    listModels: () => hydrateModelProfiles(cachedModels),
    telemetry,
  });

  const apiHandler = createApiHandler({
    hostManager,
    telemetry,
    benchmarkTuner,
    getCachedModels: () => cachedModels,
    getCachedNgramFiles: () => cachedNgramFiles,
    refreshModels,
    activeDownloads,
    broadcastDownload,
    trialRunner: options.trialRunner,
  });

  const listenPort = options.port ?? settings.hostPort;
  const distDir = getClientDistDir();
  const assetsDir = getAssetsDir();

  const server = Bun.serve({
    port: listenPort,
    hostname: "0.0.0.0",
    idleTimeout: 120,
    async fetch(req, srv) {
      const url = new URL(req.url);

      // WebSocket upgrade for live telemetry & control events
      if (url.pathname === "/ws/telemetry") {
        if (srv.upgrade(req)) {
          return undefined as unknown as Response;
        }
        return new Response("WebSocket upgrade failed", { status: 400 });
      }

      // OpenAI API & /health
      const openAiRes = await openAiHandler(req, url);
      if (openAiRes) return openAiRes;

      // Control plane REST API
      const apiRes = await apiHandler(req, url);
      if (apiRes) return apiRes;

      // Static assets fallback
      if (url.pathname === "/assets/icon.svg" || url.pathname === "/favicon.svg") {
        const iconPath = path.join(assetsDir, "icon.svg");
        if (fs.existsSync(iconPath)) {
          return serveStaticFile(iconPath);
        }
      }
      if (url.pathname === "/assets/icon.ico" || url.pathname === "/favicon.ico") {
        const icoPath = path.join(assetsDir, "icon.ico");
        if (fs.existsSync(icoPath)) {
          return serveStaticFile(icoPath);
        }
      }
      if (url.pathname === "/assets/icon-192.png") {
        const pngPath = path.join(assetsDir, "icon-192.png");
        if (fs.existsSync(pngPath)) {
          return serveStaticFile(pngPath);
        }
      }
      if (url.pathname === "/assets/icon-512.png") {
        const pngPath = path.join(assetsDir, "icon-512.png");
        if (fs.existsSync(pngPath)) {
          return serveStaticFile(pngPath);
        }
      }
      if (url.pathname === "/manifest.webmanifest") {
        const distManifest = path.join(distDir, "manifest.webmanifest");
        if (fs.existsSync(distManifest)) {
          return serveStaticFile(distManifest);
        }
        const pubManifest = path.join(PROJECT_ROOT, "client", "public", "manifest.webmanifest");
        if (fs.existsSync(pubManifest)) {
          return serveStaticFile(pubManifest);
        }
      }

      if (fs.existsSync(distDir)) {
        const rel = url.pathname === "/" ? "index.html" : url.pathname.replace(/^\/+/, "");
        const candidate = path.resolve(distDir, rel);
        if (
          candidate.startsWith(distDir) &&
          fs.existsSync(candidate) &&
          fs.statSync(candidate).isFile()
        ) {
          return serveStaticFile(candidate);
        }

        // SPA fallback
        const indexPath = path.join(distDir, "index.html");
        if (fs.existsSync(indexPath)) {
          return serveStaticFile(indexPath);
        }
      }

      return new Response(
        `<!doctype html><html><body style="background:#080a0f;color:#e5e7eb;font-family:system-ui;padding:2rem;">
        <h2>llama-host API server running</h2>
        <p>OpenAI-compatible base URL: <code>http://localhost:${srv.port}/v1</code></p>
        <p>Web UI bundle not built yet. Run <code>bun run build</code> or start Vite dev server via <code>bun run dev</code>.</p>
        </body></html>`,
        { headers: { "Content-Type": "text/html; charset=utf-8" } }
      );
    },
    websocket: {
      open(ws) {
        wsClients.add(ws);
        const latest = telemetry.getLatest();
        if (latest) {
          ws.send(JSON.stringify({ type: "telemetry", data: latest } satisfies WsServerEvent));
        }
        ws.send(
          JSON.stringify({
            type: "host_state",
            data: hostManager.getState(),
          } satisfies WsServerEvent)
        );
      },
      message() {
        // read-only stream
      },
      close(ws) {
        wsClients.delete(ws);
      },
    },
  });

  return {
    port: server.port ?? listenPort,
    url: `http://127.0.0.1:${server.port ?? listenPort}`,
    hostManager,
    telemetry,
    benchmarkTuner,
    async stop() {
      telemetry.stop();
      benchmarkTuner.cancel();
      await hostManager.stop();
      server.stop(true);
    },
  };
}

if (import.meta.main) {
  const app = createAppServer();
  console.log(`[llama-host] Listening on ${app.url}`);
  console.log(`[llama-host] OpenAI API available at ${app.url}/v1`);

  let stopping = false;
  const onSignal = async (sig: string) => {
    if (stopping) return;
    stopping = true;
    console.log(`\n[llama-host] Received ${sig}, shutting down cleanly...`);
    await app.stop();
    process.exit(0);
  };

  process.on("SIGINT", () => void onSignal("SIGINT"));
  process.on("SIGTERM", () => void onSignal("SIGTERM"));
}
