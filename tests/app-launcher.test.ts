import { afterAll, describe, expect, test } from "bun:test";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { getAssetsDir } from "../server/src/config.ts";
import { closeDatabaseForTests, initDatabase } from "../server/src/db/database.ts";
import { createAppServer, type AppServerInstance } from "../server/src/index.ts";
import {
  detectStandaloneBrowser,
  isPathOlderThanSources,
  launchDetached,
} from "../scripts/app.ts";
import {
  ensureAppIcons,
  generateIcoBuffer,
  generatePngBuffer,
} from "../scripts/generate-icon.ts";

const tempDirs: string[] = [];
let server: AppServerInstance | null = null;

afterAll(async () => {
  if (server) {
    await server.stop();
    closeDatabaseForTests();
  }
  for (const d of tempDirs) {
    fs.rmSync(d, { recursive: true, force: true });
  }
});

describe("Desktop app launcher, icons, and PWA manifest", () => {
  test("generates valid multi-size PNG and Windows ICO binaries", () => {
    const png = generatePngBuffer(64);
    expect(png.subarray(0, 8)).toEqual(Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]));
    expect(png.readUInt32BE(16)).toBe(64);
    expect(png.readUInt32BE(20)).toBe(64);

    const ico = generateIcoBuffer([16, 32, 48, 64, 128, 256]);
    expect(ico.readUInt16LE(0)).toBe(0);
    expect(ico.readUInt16LE(2)).toBe(1);
    expect(ico.readUInt16LE(4)).toBe(6);

    const tmpAssets = fs.mkdtempSync(path.join(os.tmpdir(), "tachyon-assets-"));
    tempDirs.push(tmpAssets);
    const paths = ensureAppIcons(tmpAssets);
    expect(fs.existsSync(paths.icoPath)).toBe(true);
    expect(fs.existsSync(paths.png192Path)).toBe(true);
    expect(fs.existsSync(paths.png512Path)).toBe(true);

    // Verify legacy llama-host.db preservation when tachyon.db does not yet exist
    const tmpLegacyData = fs.mkdtempSync(path.join(os.tmpdir(), "tachyon-legacy-db-"));
    tempDirs.push(tmpLegacyData);
    fs.writeFileSync(path.join(tmpLegacyData, "llama-host.db"), "");
    initDatabase(tmpLegacyData);
    expect(fs.existsSync(path.join(tmpLegacyData, "llama-host.db"))).toBe(true);
    expect(fs.existsSync(path.join(tmpLegacyData, "tachyon.db"))).toBe(false);
    closeDatabaseForTests();
  });

  test("serves standalone web app manifest and generated app icons over HTTP", async () => {
    ensureAppIcons(getAssetsDir());

    const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "tachyon-manifest-"));
    tempDirs.push(tmpRoot);
    const dataDir = path.join(tmpRoot, "data");
    const modelsDir = path.join(tmpRoot, "models");
    fs.mkdirSync(modelsDir, { recursive: true });

    server = createAppServer({
      port: 0,
      dataDir,
      modelDirs: [modelsDir],
      disableTelemetry: true,
    });

    const manifestRes = await fetch(`${server.url}/manifest.webmanifest`);
    expect(manifestRes.status).toBe(200);
    expect(manifestRes.headers.get("content-type")).toContain("application/manifest+json");
    const manifest = (await manifestRes.json()) as {
      name: string;
      display: string;
      icons: Array<{ src: string }>;
    };
    expect(manifest.name).toBe("Tachyon");
    expect(manifest.display).toBe("standalone");
    expect(manifest.icons.some((i) => i.src === "/assets/icon-192.png")).toBe(true);

    const icoRes = await fetch(`${server.url}/assets/icon.ico`);
    expect(icoRes.status).toBe(200);
    expect(icoRes.headers.get("content-type")).toContain("image/x-icon");

    const pngRes = await fetch(`${server.url}/assets/icon-192.png`);
    expect(pngRes.status).toBe(200);
    expect(pngRes.headers.get("content-type")).toContain("image/png");
  });

  test("detects standalone Chromium browsers and tracks source staleness", async () => {
    const winBrowser = detectStandaloneBrowser("win32", (p) => p.endsWith("msedge.exe"));
    expect(winBrowser?.toLowerCase()).toContain("msedge.exe");

    const macBrowser = detectStandaloneBrowser("darwin", (p) =>
      p.includes("Google Chrome.app")
    );
    expect(macBrowser).toBe("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome");

    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "tachyon-stale-"));
    tempDirs.push(tmpDir);
    const srcFile = path.join(tmpDir, "source.cs");
    const artifact = path.join(tmpDir, "app.exe");

    fs.writeFileSync(srcFile, "v1");
    expect(isPathOlderThanSources(artifact, [srcFile])).toBe(true);

    await Bun.sleep(25);
    fs.writeFileSync(artifact, "exe");
    expect(isPathOlderThanSources(artifact, [srcFile])).toBe(false);

    await Bun.sleep(25);
    fs.writeFileSync(srcFile, "v2");
    expect(isPathOlderThanSources(artifact, [srcFile])).toBe(true);
  });

  test("launchDetached reports immediate exits and survives parent exit", async () => {
    const quickZero = await launchDetached(process.execPath, ["-e", "process.exit(0)"], {
      settleMs: 1000,
      windowsHide: true,
    });
    expect(quickZero.exitedCode).toBe(0);

    const quickFail = await launchDetached(process.execPath, ["-e", "process.exit(42)"], {
      settleMs: 1000,
      windowsHide: true,
    });
    expect(quickFail.exitedCode).toBe(42);

    const appScriptUrl = new URL("../scripts/app.ts", import.meta.url).href;
    const launcher = Bun.spawnSync(
      [
        process.execPath,
        "-e",
        [
          `import { launchDetached } from ${JSON.stringify(appScriptUrl)};`,
          `const res = await launchDetached(process.execPath, ["-e", "await Bun.sleep(5000)"], { settleMs: 120, windowsHide: true });`,
          `console.log(JSON.stringify(res));`,
        ].join(" "),
      ],
      { stdout: "pipe", stderr: "pipe" }
    );

    expect(launcher.exitCode).toBe(0);
    const parsed = JSON.parse(launcher.stdout.toString().trim()) as {
      pid?: number;
      exitedCode: number | null;
    };
    expect(parsed.exitedCode).toBeNull();
    expect(typeof parsed.pid).toBe("number");
    const pid = parsed.pid!;

    try {
      await Bun.sleep(300);
      expect(() => process.kill(pid, 0)).not.toThrow();
    } finally {
      try {
        process.kill(pid);
      } catch {
        // already exited
      }
    }
  });
});
