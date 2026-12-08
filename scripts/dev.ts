const children = [
  Bun.spawn(["bun", "--watch", "server/src/index.ts"], {
    stdout: "inherit",
    stderr: "inherit",
    stdin: "inherit",
  }),
  Bun.spawn(["bunx", "--bun", "vite", "--config", "client/vite.config.ts"], {
    stdout: "inherit",
    stderr: "inherit",
    stdin: "inherit",
  }),
];

let shuttingDown = false;
function shutdown(signal: string) {
  if (shuttingDown) return;
  shuttingDown = true;
  console.log(`\n[dev] Received ${signal}, stopping child processes...`);
  for (const child of children) {
    try {
      child.kill();
    } catch {
      // ignore if already exited
    }
  }
  process.exit(0);
}

process.on("SIGINT", () => shutdown("SIGINT"));
process.on("SIGTERM", () => shutdown("SIGTERM"));

await Promise.race(children.map((c) => c.exited));
shutdown("child_exit");

export {};
