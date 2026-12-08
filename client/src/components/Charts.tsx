import React, { useId, useMemo, useState } from "react";
import type { VramBreakdown } from "@shared/types.ts";

export function Sparkline({
  values,
  color = "#ec4899",
  min = 0,
  max,
  height = 36,
}: {
  values: number[];
  color?: string;
  min?: number;
  max?: number;
  height?: number;
}) {
  const gradId = useId();
  const data = values.length > 1 ? values : [0, ...(values.length ? values : [0])];
  const computedMax = max ?? Math.max(min + 1, ...data);
  const span = Math.max(0.001, computedMax - min);
  const w = 160;
  const h = height;

  const points = data.map((v, i) => {
    const x = (i / (data.length - 1)) * w;
    const clamped = Math.max(min, Math.min(computedMax, v));
    const y = h - ((clamped - min) / span) * (h - 6) - 3;
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  });

  const linePath = `M ${points.join(" L ")}`;
  const areaPath = `${linePath} L ${w},${h} L 0,${h} Z`;

  return (
    <svg viewBox={`0 0 ${w} ${h}`} className="w-full overflow-visible" style={{ height }}>
      <defs>
        <linearGradient id={gradId} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor={color} stopOpacity="0.28" />
          <stop offset="100%" stopColor={color} stopOpacity="0.01" />
        </linearGradient>
      </defs>
      <path d={areaPath} fill={`url(#${gradId})`} />
      <path d={linePath} fill="none" stroke={color} strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

export interface ChartSeries {
  key: string;
  label: string;
  color: string;
  unit?: string;
  values: Array<number | null>;
}

export function TimeSeriesChart({
  title,
  subtitle,
  timestamps,
  series,
  yMaxFixed,
  yUnit = "",
  height = 220,
}: {
  title: string;
  subtitle?: string;
  timestamps: number[];
  series: ChartSeries[];
  yMaxFixed?: number;
  yUnit?: string;
  height?: number;
}) {
  const [hidden, setHidden] = useState<Record<string, boolean>>({});
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const visibleSeries = useMemo(
    () => series.filter((s) => !hidden[s.key]),
    [series, hidden]
  );

  const len = Math.max(2, timestamps.length);
  const computedMax = useMemo(() => {
    if (yMaxFixed !== undefined) return yMaxFixed;
    let mx = 10;
    for (const s of visibleSeries) {
      for (const v of s.values) {
        if (v !== null && v > mx) mx = v;
      }
    }
    return Math.ceil(mx * 1.15);
  }, [visibleSeries, yMaxFixed]);

  const padLeft = 44;
  const padRight = 14;
  const padTop = 14;
  const padBottom = 24;
  const svgW = 720;
  const svgH = height;
  const plotW = svgW - padLeft - padRight;
  const plotH = svgH - padTop - padBottom;

  const yTicks = [0, 0.25, 0.5, 0.75, 1];

  const handleMouseMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const relX = ((e.clientX - rect.left) / rect.width) * svgW;
    const norm = (relX - padLeft) / plotW;
    if (norm < 0 || norm > 1) {
      setHoverIdx(null);
      return;
    }
    const idx = Math.round(norm * (len - 1));
    setHoverIdx(Math.max(0, Math.min(len - 1, idx)));
  };

  const formatTime = (ts: number | undefined) => {
    if (!ts) return "";
    return new Date(ts).toLocaleTimeString([], {
      hour12: false,
      minute: "2-digit",
      second: "2-digit",
    });
  };

  return (
    <div className="rounded-xl border border-slate-800/80 bg-[#0e131d] p-4">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="text-sm font-semibold text-slate-100">{title}</h3>
          {subtitle && <p className="text-xs text-slate-400">{subtitle}</p>}
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {series.map((s) => {
            const isOff = Boolean(hidden[s.key]);
            return (
              <button
                key={s.key}
                type="button"
                onClick={() => setHidden((prev) => ({ ...prev, [s.key]: !prev[s.key] }))}
                className={`inline-flex items-center gap-1.5 rounded-md border px-2 py-0.5 text-xs transition ${
                  isOff
                    ? "border-slate-800 bg-slate-900/50 text-slate-500"
                    : "border-slate-700/80 bg-slate-800/70 text-slate-200 hover:border-slate-600"
                }`}
              >
                <span
                  className="h-2 w-2 rounded-full"
                  style={{ backgroundColor: isOff ? "#475569" : s.color }}
                />
                {s.label}
              </button>
            );
          })}
        </div>
      </div>

      <div className="relative">
        <svg
          viewBox={`0 0 ${svgW} ${svgH}`}
          className="w-full select-none"
          style={{ height }}
          onMouseMove={handleMouseMove}
          onMouseLeave={() => setHoverIdx(null)}
        >
          {yTicks.map((t) => {
            const y = padTop + plotH * (1 - t);
            const labelVal = Math.round(computedMax * t);
            return (
              <g key={t}>
                <line
                  x1={padLeft}
                  y1={y}
                  x2={svgW - padRight}
                  y2={y}
                  stroke="rgba(51, 65, 85, 0.45)"
                  strokeDasharray={t === 0 ? undefined : "3 4"}
                />
                <text
                  x={padLeft - 6}
                  y={y + 3}
                  textAnchor="end"
                  className="fill-slate-500 text-[10px] tabular-nums"
                >
                  {labelVal}
                  {yUnit}
                </text>
              </g>
            );
          })}

          {visibleSeries.map((s) => {
            const pts: string[] = [];
            for (let i = 0; i < s.values.length; i++) {
              const v = s.values[i] ?? 0;
              const x = padLeft + (i / Math.max(1, len - 1)) * plotW;
              const clamped = Math.max(0, Math.min(computedMax, v));
              const y = padTop + plotH * (1 - clamped / Math.max(1, computedMax));
              pts.push(`${x.toFixed(1)},${y.toFixed(1)}`);
            }
            if (pts.length < 2) return null;
            const d = `M ${pts.join(" L ")}`;
            return (
              <g key={s.key}>
                <path
                  d={d}
                  fill="none"
                  stroke={s.color}
                  strokeWidth="2"
                  strokeLinejoin="round"
                  strokeLinecap="round"
                />
              </g>
            );
          })}

          {hoverIdx !== null && (
            <g>
              <line
                x1={padLeft + (hoverIdx / Math.max(1, len - 1)) * plotW}
                y1={padTop}
                x2={padLeft + (hoverIdx / Math.max(1, len - 1)) * plotW}
                y2={padTop + plotH}
                stroke="rgba(226, 232, 240, 0.35)"
                strokeDasharray="3 3"
              />
              {visibleSeries.map((s) => {
                const v = s.values[hoverIdx];
                if (v === null || v === undefined) return null;
                const x = padLeft + (hoverIdx / Math.max(1, len - 1)) * plotW;
                const clamped = Math.max(0, Math.min(computedMax, v));
                const y = padTop + plotH * (1 - clamped / Math.max(1, computedMax));
                return (
                  <circle
                    key={s.key}
                    cx={x}
                    cy={y}
                    r="3.5"
                    fill={s.color}
                    stroke="#080a0f"
                    strokeWidth="1.5"
                  />
                );
              })}
            </g>
          )}

          {/* X axis labels */}
          {timestamps.length >= 2 && (
            <>
              <text x={padLeft} y={svgH - 4} className="fill-slate-500 text-[10px] tabular-nums">
                {formatTime(timestamps[0])}
              </text>
              <text
                x={padLeft + plotW / 2}
                y={svgH - 4}
                textAnchor="middle"
                className="fill-slate-500 text-[10px] tabular-nums"
              >
                {formatTime(timestamps[Math.floor(timestamps.length / 2)])}
              </text>
              <text
                x={svgW - padRight}
                y={svgH - 4}
                textAnchor="end"
                className="fill-slate-500 text-[10px] tabular-nums"
              >
                {formatTime(timestamps[timestamps.length - 1])}
              </text>
            </>
          )}
        </svg>

        {hoverIdx !== null && timestamps[hoverIdx] && (
          <div className="pointer-events-none absolute top-2 right-3 rounded-lg border border-slate-700/80 bg-[#0b0f18]/95 px-2.5 py-1.5 text-xs shadow-xl backdrop-blur">
            <div className="mb-1 font-mono text-[10px] text-slate-400">
              {formatTime(timestamps[hoverIdx])}
            </div>
            {visibleSeries.map((s) => {
              const v = s.values[hoverIdx];
              return (
                <div key={s.key} className="flex items-center justify-between gap-4 tabular-nums">
                  <span className="flex items-center gap-1.5 text-slate-300">
                    <span className="h-2 w-2 rounded-full" style={{ backgroundColor: s.color }} />
                    {s.label}
                  </span>
                  <span className="font-mono font-semibold text-slate-100">
                    {v === null || v === undefined ? "—" : `${v.toFixed(1)}${s.unit ?? yUnit}`}
                  </span>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}

export function StackedVramBar({ vram }: { vram: VramBreakdown }) {
  const denom = Math.max(1, vram.availableVramMiB, vram.totalEstimatedMiB);
  const segs = [
    { label: "Weights", mib: vram.weightsMiB, color: "bg-pink-500" },
    { label: "KV Cache", mib: vram.kvCacheMiB, color: "bg-cyan-400" },
    { label: "MTP Head", mib: vram.mtpHeadMiB, color: "bg-amber-400" },
    { label: "Compute", mib: vram.computeBufferMiB, color: "bg-violet-400" },
    { label: "Headroom", mib: vram.headroomMiB, color: "bg-slate-600" },
  ].filter((s) => s.mib > 0);

  return (
    <div className="space-y-2">
      <div className="flex items-center justify-between text-xs">
        <span className="text-slate-300">
          Estimated VRAM Footprint:{" "}
          <strong className="font-mono text-slate-100">
            {(vram.totalEstimatedMiB / 1024).toFixed(2)} GB
          </strong>{" "}
          / {(vram.availableVramMiB / 1024).toFixed(2)} GB budget
        </span>
        <span
          className={`font-mono font-semibold ${
            vram.totalEstimatedMiB <= vram.availableVramMiB ? "text-emerald-400" : "text-amber-400"
          }`}
        >
          {vram.utilizationPct.toFixed(1)}%
        </span>
      </div>

      <div className="flex h-3.5 w-full overflow-hidden rounded-full bg-slate-900 ring-1 ring-slate-800">
        {segs.map((s) => {
          const pct = (s.mib / denom) * 100;
          return (
            <div
              key={s.label}
              style={{ width: `${pct}%` }}
              className={`${s.color} h-full border-r border-slate-950/40 transition-all`}
              title={`${s.label}: ${s.mib} MiB (${(s.mib / 1024).toFixed(2)} GB)`}
            />
          );
        })}
      </div>

      <div className="flex flex-wrap gap-3 text-[11px] text-slate-400">
        {segs.map((s) => (
          <span key={s.label} className="inline-flex items-center gap-1.5 tabular-nums">
            <span className={`h-2 w-2 rounded-sm ${s.color}`} />
            <span>{s.label}:</span>
            <span className="font-mono text-slate-200">{(s.mib / 1024).toFixed(2)} GB</span>
          </span>
        ))}
        {vram.pleDiskStreamedMiB > 0 && (
          <span
            className="inline-flex items-center gap-1.5 rounded bg-emerald-500/10 px-1.5 py-0.5 text-emerald-300 ring-1 ring-emerald-500/25 tabular-nums"
            title="Streamed on-demand from disk via --lazy-mode on and -ot per_layer_token_embd=CPU"
          >
            <span>PLE N-gram (disk-streamed):</span>
            <span className="font-mono font-semibold">
              {(vram.pleDiskStreamedMiB / 1024).toFixed(2)} GB (0.00 GB VRAM/RAM)
            </span>
          </span>
        )}
      </div>
    </div>
  );
}

export function CoreHeatmap({ perCorePct }: { perCorePct: number[] }) {
  return (
    <div className="grid grid-cols-6 gap-1.5 sm:grid-cols-8 md:grid-cols-12">
      {perCorePct.map((pct, i) => {
        const bg =
          pct >= 80
            ? "bg-rose-500/80 text-white"
            : pct >= 50
            ? "bg-amber-500/75 text-slate-950"
            : pct >= 20
            ? "bg-cyan-500/50 text-cyan-50"
            : "bg-slate-800/80 text-slate-400";
        return (
          <div
            key={i}
            title={`Thread ${i}: ${pct.toFixed(1)}%`}
            className={`flex flex-col items-center justify-center rounded-md px-1 py-1.5 text-[10px] font-mono tabular-nums ${bg}`}
          >
            <span className="opacity-70">T{i}</span>
            <span className="font-semibold">{Math.round(pct)}%</span>
          </div>
        );
      })}
    </div>
  );
}
