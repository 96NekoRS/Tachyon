import { useCallback, useEffect, useRef, useState } from "react";
import type {
  BenchmarkStatus,
  DownloadProgress,
  GgufModelInfo,
  HostStatusResponse,
  PleNgramFileInfo,
  RequestLogEntry,
  ServerLogEntry,
  TelemetrySample,
  TokenTotals,
  WsServerEvent,
} from "@shared/types.ts";
import { api } from "../lib/api.ts";

export interface TelemetryStore {
  connected: boolean;
  loading: boolean;
  status: HostStatusResponse | null;
  samples: TelemetrySample[];
  latest: TelemetrySample | null;
  recentRequests: RequestLogEntry[];
  totals: TokenTotals;
  models: GgufModelInfo[];
  ngramFiles: PleNgramFileInfo[];
  logs: ServerLogEntry[];
  downloads: Record<string, DownloadProgress>;
  benchmark: BenchmarkStatus | null;
  refreshAll: () => Promise<void>;
  refreshHistoryOnly: () => Promise<void>;
  refreshModels: () => Promise<void>;
}

const EMPTY_TOTALS: TokenTotals = {
  promptTokens: 0,
  completionTokens: 0,
  totalTokens: 0,
  cachedTokens: 0,
  totalRequests: 0,
  contextCompressions: 0,
  compressedTokensSaved: 0,
  updatedAt: 0,
};

export function useTelemetry(): TelemetryStore {
  const [connected, setConnected] = useState(false);
  const [loading, setLoading] = useState(true);
  const [status, setStatus] = useState<HostStatusResponse | null>(null);
  const [samples, setSamples] = useState<TelemetrySample[]>([]);
  const [recentRequests, setRecentRequests] = useState<RequestLogEntry[]>([]);
  const [totals, setTotals] = useState<TokenTotals>(EMPTY_TOTALS);
  const [models, setModels] = useState<GgufModelInfo[]>([]);
  const [ngramFiles, setNgramFiles] = useState<PleNgramFileInfo[]>([]);
  const [logs, setLogs] = useState<ServerLogEntry[]>([]);
  const [downloads, setDownloads] = useState<Record<string, DownloadProgress>>({});
  const [benchmark, setBenchmark] = useState<BenchmarkStatus | null>(null);

  const wsRef = useRef<WebSocket | null>(null);
  const reconnectTimer = useRef<number | null>(null);

  const refreshHistoryOnly = useCallback(async () => {
    try {
      const hist = await api.getTelemetryHistory();
      setSamples(hist.samples);
      setRecentRequests(hist.recentRequests);
      setTotals(hist.totals);
    } catch {
      // ignore transient poll failure
    }
  }, []);

  const refreshModels = useCallback(async () => {
    try {
      const res = await api.getModels();
      setModels(res.models);
      setNgramFiles(res.ngramFiles ?? []);
    } catch {
      // ignore
    }
  }, []);

  const refreshAll = useCallback(async () => {
    try {
      const [st, hist, mdls, logRes] = await Promise.all([
        api.getStatus(),
        api.getTelemetryHistory(),
        api.getModels(),
        api.getLogs(),
      ]);
      setStatus(st);
      setBenchmark(st.benchmark);
      setSamples(hist.samples);
      setRecentRequests(hist.recentRequests);
      setTotals(hist.totals);
      setModels(mdls.models);
      setNgramFiles(mdls.ngramFiles ?? []);
      setLogs(logRes.logs);
      const dlMap: Record<string, DownloadProgress> = {};
      for (const d of st.downloads) dlMap[d.id] = d;
      setDownloads(dlMap);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void refreshAll();
  }, [refreshAll]);

  useEffect(() => {
    let disposed = false;

    const connect = () => {
      if (disposed) return;
      const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
      const wsUrl = `${proto}//${window.location.host}/ws/telemetry`;
      const ws = new WebSocket(wsUrl);
      wsRef.current = ws;

      ws.onopen = () => {
        if (!disposed) setConnected(true);
      };

      ws.onmessage = (ev) => {
        try {
          const msg = JSON.parse(ev.data) as WsServerEvent;
          switch (msg.type) {
            case "telemetry": {
              const sample = msg.data;
              setSamples((prev) => {
                const next = [...prev, sample];
                return next.length > 300 ? next.slice(next.length - 300) : next;
              });
              setTotals((prev) => ({
                ...prev,
                promptTokens: sample.llm.lifetimePromptTokens,
                completionTokens: sample.llm.lifetimeCompletionTokens,
                totalTokens: sample.llm.lifetimeTotalTokens,
                cachedTokens: sample.llm.lifetimeCachedTokens,
                totalRequests: sample.llm.totalRequests,
                contextCompressions: sample.llm.contextCompressions,
                compressedTokensSaved: sample.llm.compressedTokensSaved,
              }));
              break;
            }
            case "host_state": {
              setStatus((prev) => (prev ? { ...prev, host: msg.data } : prev));
              break;
            }
            case "log": {
              setLogs((prev) => {
                const next = [...prev, msg.data];
                return next.length > 400 ? next.slice(next.length - 400) : next;
              });
              break;
            }
            case "download": {
              const dl = msg.data;
              setDownloads((prev) => {
                const next: Record<string, DownloadProgress> = {};
                for (const [id, existing] of Object.entries(prev)) {
                  if (dl.kind === "runtime" && existing.kind === "runtime" && id !== dl.id) continue;
                  next[id] = existing;
                }
                next[dl.id] = dl;
                return next;
              });
              if (dl.status === "completed" || dl.status === "error" || dl.status === "cancelled") {
                void refreshAll();
              }
              break;
            }
            case "benchmark": {
              setBenchmark(msg.data);
              setStatus((prev) => (prev ? { ...prev, benchmark: msg.data } : prev));
              if (!msg.data.running && msg.data.winnerId) {
                void refreshModels();
              }
              break;
            }
          }
        } catch {
          // ignore malformed event
        }
      };

      ws.onclose = () => {
        if (!disposed) {
          setConnected(false);
          reconnectTimer.current = window.setTimeout(connect, 1500);
        }
      };

      ws.onerror = () => {
        ws.close();
      };
    };

    connect();
    return () => {
      disposed = true;
      if (reconnectTimer.current !== null) {
        window.clearTimeout(reconnectTimer.current);
      }
      wsRef.current?.close();
    };
  }, [refreshAll, refreshModels]);

  // Periodically refresh recent request table when requests arrive
  useEffect(() => {
    const id = window.setInterval(() => {
      void refreshHistoryOnly();
    }, 5000);
    return () => window.clearInterval(id);
  }, [refreshHistoryOnly]);

  const latest = samples.length > 0 ? samples[samples.length - 1] : null;

  return {
    connected,
    loading,
    status,
    samples,
    latest,
    recentRequests,
    totals,
    models,
    ngramFiles,
    logs,
    downloads,
    benchmark,
    refreshAll,
    refreshHistoryOnly,
    refreshModels,
  };
}
