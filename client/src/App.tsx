import React, { useState } from "react";
import { useTelemetry } from "./hooks/useTelemetry.ts";
import { Sidebar, type AppTab } from "./components/Sidebar.tsx";
import { TopBar } from "./components/TopBar.tsx";
import { MonitorView } from "./components/MonitorView.tsx";
import { ModelsView } from "./components/ModelsView.tsx";
import { PlaygroundView } from "./components/PlaygroundView.tsx";
import { RuntimeView } from "./components/RuntimeView.tsx";

export function App() {
  const [activeTab, setActiveTab] = useState<AppTab>("monitor");
  const store = useTelemetry();

  return (
    <div className="flex min-h-screen bg-[#080a0f] text-slate-100">
      <Sidebar
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        connected={store.connected}
        cuda={store.status?.cuda ?? null}
        runtime={store.status?.runtime ?? null}
      />

      <div className="flex min-w-0 flex-1 flex-col">
        <TopBar
          host={store.status?.host ?? null}
          latest={store.latest}
          onNavigateModels={() => setActiveTab("models")}
          onRefresh={() => void store.refreshAll()}
        />

        <main className="flex-1 overflow-y-auto p-5">
          <div className={activeTab === "monitor" ? undefined : "hidden"}>
            <MonitorView
              samples={store.samples}
              latest={store.latest}
              recentRequests={store.recentRequests}
              totals={store.totals}
              cuda={store.status?.cuda ?? null}
            />
          </div>

          <div className={activeTab === "models" ? undefined : "hidden"}>
            <ModelsView
              models={store.models}
              ngramFiles={store.ngramFiles}
              host={store.status?.host ?? null}
              settings={store.status?.settings ?? null}
              runtime={store.status?.runtime ?? null}
              benchmark={store.benchmark}
              downloads={store.downloads}
              logs={store.logs}
              onRefreshModels={store.refreshModels}
              onRefreshAll={store.refreshAll}
            />
          </div>

          <div className={activeTab === "playground" ? undefined : "hidden"}>
            <PlaygroundView
              host={store.status?.host ?? null}
              settings={store.status?.settings ?? null}
            />
          </div>

          <div className={activeTab === "runtime" ? undefined : "hidden"}>
            <RuntimeView
              cuda={store.status?.cuda ?? null}
              runtime={store.status?.runtime ?? null}
              settings={store.status?.settings ?? null}
              downloads={store.downloads}
              onRefreshAll={store.refreshAll}
            />
          </div>
        </main>
      </div>
    </div>
  );
}

export default App;
