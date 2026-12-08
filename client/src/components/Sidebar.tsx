import React from "react";
import { Activity, Cpu, MessageSquare, SlidersHorizontal, Wifi, WifiOff } from "lucide-react";
import type { CudaEnvironmentInfo, RuntimeStatus } from "@shared/types.ts";

export type AppTab = "monitor" | "models" | "playground" | "runtime";

const NAV_ITEMS: Array<{ id: AppTab; label: string; icon: React.ComponentType<{ className?: string }> }> = [
  { id: "monitor", label: "Performance", icon: Activity },
  { id: "models", label: "Models & Tuner", icon: SlidersHorizontal },
  { id: "playground", label: "Playground", icon: MessageSquare },
  { id: "runtime", label: "Runtime & CUDA 13", icon: Cpu },
];

export function Sidebar({
  activeTab,
  onSelectTab,
  connected,
  cuda,
  runtime,
}: {
  activeTab: AppTab;
  onSelectTab: (tab: AppTab) => void;
  connected: boolean;
  cuda: CudaEnvironmentInfo | null;
  runtime: RuntimeStatus | null;
}) {
  const gpu = cuda?.gpus?.[0];

  return (
    <aside className="flex w-64 shrink-0 flex-col border-r border-slate-800/80 bg-[#0b0f17] px-3 py-4">
      <div className="mb-6 flex items-center gap-3 px-2">
        <img src="/favicon.svg" alt="llama host" className="h-9 w-9 rounded-lg shadow-sm" />
        <div>
          <div className="flex items-center gap-2">
            <span className="text-base font-semibold tracking-tight text-white">llama host</span>
            <span className="rounded bg-pink-500/15 px-1.5 py-0.5 text-[10px] font-semibold text-pink-400 ring-1 ring-pink-500/30">
              CUDA 13
            </span>
          </div>
          <p className="text-[11px] text-slate-400">OpenAI API & MTP Host</p>
        </div>
      </div>

      <nav className="flex-1 space-y-1">
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          const active = activeTab === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => onSelectTab(item.id)}
              className={`flex w-full items-center gap-3 rounded-lg px-3 py-2.5 text-sm font-medium transition ${
                active
                  ? "bg-pink-500/15 text-pink-300 ring-1 ring-pink-500/30"
                  : "text-slate-400 hover:bg-slate-800/60 hover:text-slate-200"
              }`}
            >
              <Icon className={`h-4 w-4 ${active ? "text-pink-400" : "text-slate-500"}`} />
              <span>{item.label}</span>
            </button>
          );
        })}
      </nav>

      <div className="mt-4 space-y-2.5 rounded-xl border border-slate-800/80 bg-[#0e1420] p-3 text-xs">
        <div className="flex items-center justify-between">
          <span className="text-slate-400">Telemetry Stream</span>
          <span
            className={`inline-flex items-center gap-1 font-medium ${
              connected ? "text-emerald-400" : "text-amber-400"
            }`}
          >
            {connected ? <Wifi className="h-3 w-3" /> : <WifiOff className="h-3 w-3" />}
            {connected ? "1Hz Live" : "Reconnecting"}
          </span>
        </div>

        <div className="border-t border-slate-800/70 pt-2">
          <div className="text-[11px] font-medium text-slate-200 truncate">
            {gpu ? gpu.name : "No NVIDIA GPU"}
          </div>
          <div className="mt-0.5 flex items-center justify-between text-[11px] text-slate-400">
            <span>{gpu ? gpu.architecture : "CPU Fallback"}</span>
            <span className={cuda?.cuda13Ready ? "text-emerald-400" : "text-amber-400"}>
              {cuda?.driverCudaVersion ? `CUDA ${cuda.driverCudaVersion}` : "No CUDA"}
            </span>
          </div>
        </div>

        <div className="flex items-center justify-between border-t border-slate-800/70 pt-2 text-[11px]">
          <span className="text-slate-400">llama-server</span>
          <span className={runtime?.binaryFound ? "text-emerald-400" : "text-amber-400"}>
            {runtime?.binaryFound ? "Installed" : "Needs Setup"}
          </span>
        </div>
      </div>
    </aside>
  );
}
