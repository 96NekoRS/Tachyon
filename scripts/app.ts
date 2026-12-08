import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { getAssetsDir, getDataDir, getEnvHostPort, PROJECT_ROOT } from "../server/src/config.ts";
import { ensureAppIcons } from "./generate-icon.ts";

function newestMtimeMs(targetPath: string): number {
  if (!fs.existsSync(targetPath)) return 0;
  const stat = fs.statSync(targetPath);
  if (!stat.isDirectory()) return stat.mtimeMs;

  let maxMtime = 0;
  for (const entry of fs.readdirSync(targetPath, { withFileTypes: true })) {
    if (
      entry.name === "bin" ||
      entry.name === "obj" ||
      entry.name === "dist" ||
      entry.name === "node_modules"
    ) {
      continue;
    }
    const full = path.join(targetPath, entry.name);
    const childMax = entry.isDirectory() ? newestMtimeMs(full) : fs.statSync(full).mtimeMs;
    if (childMax > maxMtime) maxMtime = childMax;
  }
  return maxMtime;
}

/**
 * Returns true when artifactPath does not exist or is older than any source file in sourcePaths.
 */
export function isPathOlderThanSources(artifactPath: string, sourcePaths: string[]): boolean {
  if (!fs.existsSync(artifactPath)) return true;
  const artifactMtime = fs.statSync(artifactPath).mtimeMs;
  for (const src of sourcePaths) {
    if (newestMtimeMs(src) > artifactMtime) {
      return true;
    }
  }
  return false;
}

/**
 * Finds an installed Chromium-based browser supporting `--app=<url>` standalone windows.
 */
export function detectStandaloneBrowser(
  platform: string = process.platform,
  existsFn: (p: string) => boolean = (p) => fs.existsSync(p)
): string | null {
  const candidates: string[] = [];

  if (platform === "win32") {
    const pf86 = process.env["ProgramFiles(x86)"] ?? "C:\\Program Files (x86)";
    const pf = process.env["ProgramFiles"] ?? "C:\\Program Files";
    const local = process.env["LOCALAPPDATA"] ?? "";
    candidates.push(
      path.join(pf86, "Microsoft", "Edge", "Application", "msedge.exe"),
      path.join(pf, "Microsoft", "Edge", "Application", "msedge.exe"),
      path.join(pf, "Google", "Chrome", "Application", "chrome.exe"),
      path.join(pf86, "Google", "Chrome", "Application", "chrome.exe"),
      ...(local
        ? [
            path.join(local, "Google", "Chrome", "Application", "chrome.exe"),
            path.join(local, "BraveSoftware", "Brave-Browser", "Application", "brave.exe"),
          ]
        : []),
      path.join(pf, "BraveSoftware", "Brave-Browser", "Application", "brave.exe")
    );
  } else if (platform === "darwin") {
    candidates.push(
      "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
      "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
      "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
      "/Applications/Chromium.app/Contents/MacOS/Chromium"
    );
  } else {
    for (const bin of [
      "google-chrome",
      "google-chrome-stable",
      "chromium",
      "chromium-browser",
      "microsoft-edge",
      "brave-browser",
    ]) {
      const resolved = Bun.which(bin);
      if (resolved) candidates.push(resolved);
    }
  }

  for (const candidate of candidates) {
    if (candidate && existsFn(candidate)) {
      return candidate;
    }
  }
  return null;
}

function runChecked(cmd: string[], cwd: string): void {
  const proc = Bun.spawnSync(cmd, {
    cwd,
    stdout: "inherit",
    stderr: "inherit",
  });
  if (proc.exitCode !== 0) {
    throw new Error(`Command failed (${proc.exitCode}): ${cmd.join(" ")}`);
  }
}

export interface DetachedLaunchResult {
  pid: number | undefined;
  exitedCode: number | null;
}

/**
 * Spawns a detached child process that survives after the launcher exits,
 * waiting briefly to catch immediate startup failures or single-instance handoffs.
 */
export async function launchDetached(
  command: string,
  args: string[],
  options: {
    cwd?: string;
    env?: NodeJS.ProcessEnv;
    windowsHide?: boolean;
    settleMs?: number;
  } = {}
): Promise<DetachedLaunchResult> {
  const settleMs = options.settleMs ?? 250;
  const child = spawn(command, args, {
    cwd: options.cwd,
    env: options.env,
    detached: true,
    stdio: "ignore",
    windowsHide: options.windowsHide ?? false,
  });

  return await new Promise<DetachedLaunchResult>((resolve, reject) => {
    let settled = false;

    const cleanup = () => {
      clearTimeout(timer);
      child.removeListener("error", onError);
      child.removeListener("exit", onExit);
    };

    const onError = (err: Error) => {
      if (settled) return;
      settled = true;
      cleanup();
      reject(err);
    };

    const onExit = (code: number | null) => {
      if (settled) return;
      settled = true;
      cleanup();
      resolve({ pid: child.pid, exitedCode: code ?? 1 });
    };

    const timer = setTimeout(() => {
      if (settled) return;
      settled = true;
      cleanup();
      child.unref();
      resolve({ pid: child.pid, exitedCode: null });
    }, settleMs);

    child.once("error", onError);
    child.once("exit", onExit);
  });
}

async function waitForHttpOk(url: string, timeoutMs = 15_000): Promise<boolean> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    try {
      const res = await fetch(url, { signal: AbortSignal.timeout(700) });
      if (res.ok) return true;
    } catch {
      // waiting for server startup
    }
    await Bun.sleep(200);
  }
  return false;
}

function parseCliArgs(argv: string[]) {
  let buildOnly = false;
  let rebuild = false;
  let dev = false;
  let minimized = false;
  let port: number | null = getEnvHostPort();

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === "--build-only") buildOnly = true;
    else if (arg === "--rebuild") rebuild = true;
    else if (arg === "--dev") dev = true;
    else if (arg === "--minimized") minimized = true;
    else if (arg === "--port" && i + 1 < argv.length) {
      const parsed = Number.parseInt(argv[++i], 10);
      if (Number.isFinite(parsed) && parsed > 0 && parsed <= 65535) {
        port = parsed;
      }
    }
  }

  return { buildOnly, rebuild, dev, minimized, port };
}

async function main() {
  const opts = parseCliArgs(process.argv.slice(2));
  const assetsDir = getAssetsDir();

  // Always ensure multi-size .ico + PNGs exist before Vite / dotnet builds
  ensureAppIcons(assetsDir, opts.rebuild || opts.buildOnly);

  const clientIndex = path.join(PROJECT_ROOT, "client", "dist", "index.html");
  const clientNeedBuild =
    opts.buildOnly ||
    opts.rebuild ||
    isPathOlderThanSources(clientIndex, [
      path.join(PROJECT_ROOT, "client", "src"),
      path.join(PROJECT_ROOT, "client", "public"),
      path.join(PROJECT_ROOT, "client", "index.html"),
      path.join(PROJECT_ROOT, "shared"),
    ]);

  if (clientNeedBuild && !opts.dev) {
    console.log("[app] Building web UI bundle...");
    runChecked([process.execPath, "run", "build"], PROJECT_ROOT);
  }

  const desktopExe = path.join(PROJECT_ROOT, "desktop", "dist", "tachyon", "Tachyon.exe");
  const desktopCsproj = path.join(PROJECT_ROOT, "desktop", "Tachyon.csproj");
  const dotnetBin = Bun.which("dotnet");

  if (process.platform === "win32" && fs.existsSync(desktopCsproj)) {
    const needDesktopBuild =
      opts.buildOnly ||
      opts.rebuild ||
      isPathOlderThanSources(desktopExe, [
        desktopCsproj,
        path.join(PROJECT_ROOT, "desktop", "Program.cs"),
        path.join(PROJECT_ROOT, "desktop", "MainForm.cs"),
        path.join(assetsDir, "icon.ico"),
      ]);

    if (needDesktopBuild) {
      if (!dotnetBin) {
        if (opts.buildOnly) {
          throw new Error("dotnet SDK is required to build desktop/Tachyon.csproj");
        }
        console.warn("[app] dotnet not found; falling back to standalone browser window.");
      } else {
        console.log("[app] Publishing native Windows app (desktop/dist/tachyon/Tachyon.exe)...");
        runChecked(
          [
            dotnetBin,
            "publish",
            desktopCsproj,
            "-c",
            "Release",
            "-o",
            path.join(PROJECT_ROOT, "desktop", "dist", "tachyon"),
            "--no-self-contained",
          ],
          PROJECT_ROOT
        );
      }
    }
  }

  if (opts.buildOnly) {
    console.log("[app] Build complete.");
    if (fs.existsSync(desktopExe)) {
      console.log(`[app] Desktop binary: ${desktopExe}`);
    }
    return;
  }

  const effectivePort = opts.port ?? 8080;

  if (opts.dev) {
    const devChild = Bun.spawn([process.execPath, "run", "scripts/dev.ts"], {
      cwd: PROJECT_ROOT,
      stdout: "inherit",
      stderr: "inherit",
      stdin: "inherit",
    });

    const devUrl = "http://127.0.0.1:5173";
    const ready = await waitForHttpOk(devUrl, 25_000);
    if (!ready) {
      devChild.kill();
      throw new Error("Timed out waiting for Vite dev server on http://127.0.0.1:5173");
    }

    if (process.platform === "win32" && fs.existsSync(desktopExe)) {
      await launchDetached(
        desktopExe,
        ["--project-dir", PROJECT_ROOT, "--url", devUrl, "--port", String(effectivePort)],
        { cwd: PROJECT_ROOT, windowsHide: false }
      );
    } else {
      const browser = detectStandaloneBrowser();
      if (browser) {
        const profileDir = path.join(getDataDir(), "app-profile");
        await launchDetached(
          browser,
          [
            `--app=${devUrl}`,
            `--user-data-dir=${profileDir}`,
            "--no-first-run",
            "--no-default-browser-check",
          ],
          { windowsHide: false }
        );
      }
    }

    await devChild.exited;
    return;
  }

  // Production standalone app launch
  if (process.platform === "win32" && fs.existsSync(desktopExe)) {
    const appArgs = ["--project-dir", PROJECT_ROOT, "--port", String(effectivePort)];
    if (opts.minimized) appArgs.push("--minimized");
    const res = await launchDetached(desktopExe, appArgs, {
      cwd: PROJECT_ROOT,
      windowsHide: false,
    });
    if (res.exitedCode !== null && res.exitedCode !== 0) {
      throw new Error(`Desktop app exited immediately with code ${res.exitedCode} (${desktopExe})`);
    }
    if (res.exitedCode === 0) {
      console.log("[app] Focused existing Tachyon desktop window.");
    } else {
      console.log(
        `[app] Launched Tachyon desktop app (${desktopExe}${res.pid ? `, pid ${res.pid}` : ""})`
      );
    }
    return;
  }

  // Non-Windows or fallback standalone browser app window
  const baseUrl = `http://127.0.0.1:${effectivePort}`;
  if (!(await waitForHttpOk(`${baseUrl}/health`, 600))) {
    const serverRes = await launchDetached(
      process.execPath,
      ["run", "server/src/index.ts"],
      {
        cwd: PROJECT_ROOT,
        env: {
          ...process.env,
          TACHYON_PORT: String(effectivePort),
          LLAMA_HOST_PORT: String(effectivePort),
        },
        windowsHide: true,
      }
    );
    if (serverRes.exitedCode !== null && serverRes.exitedCode !== 0) {
      throw new Error(`Tachyon backend exited immediately with code ${serverRes.exitedCode}`);
    }
    const ok = await waitForHttpOk(`${baseUrl}/health`, 15_000);
    if (!ok) {
      throw new Error(`Timed out waiting for Tachyon backend at ${baseUrl}/health`);
    }
  }

  const browser = detectStandaloneBrowser();
  if (browser) {
    const profileDir = path.join(getDataDir(), "app-profile");
    fs.mkdirSync(profileDir, { recursive: true });
    await launchDetached(
      browser,
      [
        `--app=${baseUrl}`,
        `--user-data-dir=${profileDir}`,
        "--no-first-run",
        "--no-default-browser-check",
      ],
      { windowsHide: false }
    );
    console.log(`[app] Launched standalone window (${path.basename(browser)}) at ${baseUrl}`);
    return;
  }

  const opener = process.platform === "darwin" ? "open" : "xdg-open";
  await launchDetached(opener, [baseUrl], { windowsHide: false });
  console.log(`[app] Opened ${baseUrl}`);
}

if (import.meta.main) {
  await main();
}
