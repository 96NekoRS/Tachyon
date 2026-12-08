using System.Text.Json;

namespace Tachyon.Desktop;

internal sealed record LaunchOptions(
    string ProjectRoot,
    string BunPath,
    int Port,
    string? ExplicitUrl,
    bool StartMinimized,
    bool CheckConfig
);

internal static class Program
{
    private const string SingleInstanceMutexName = @"Local\TachyonDesktopSingleInstance";
    internal const string ShowWindowEventName = @"Local\TachyonDesktopShowWindow";

    [STAThread]
    private static int Main(string[] args)
    {
        string? explicitProjectDir = null;
        string? explicitUrl = null;
        var startMinimized = false;
        var checkConfig = false;
        var port = ParseEnvPort() ?? 8080;

        for (var i = 0; i < args.Length; i++)
        {
            var arg = args[i];
            if (arg.Equals("--project-dir", StringComparison.OrdinalIgnoreCase) && i + 1 < args.Length)
            {
                explicitProjectDir = args[++i];
            }
            else if (arg.Equals("--url", StringComparison.OrdinalIgnoreCase) && i + 1 < args.Length)
            {
                explicitUrl = args[++i];
            }
            else if (arg.Equals("--port", StringComparison.OrdinalIgnoreCase) && i + 1 < args.Length)
            {
                if (int.TryParse(args[++i], out var parsedPort) && parsedPort > 0 && parsedPort <= 65535)
                {
                    port = parsedPort;
                }
            }
            else if (arg.Equals("--minimized", StringComparison.OrdinalIgnoreCase))
            {
                startMinimized = true;
            }
            else if (arg.Equals("--check-config", StringComparison.OrdinalIgnoreCase))
            {
                checkConfig = true;
            }
        }

        var projectRoot = FindProjectRoot(explicitProjectDir);
        var bunPath = FindBunExecutable();

        if (checkConfig)
        {
            var valid = !string.IsNullOrEmpty(projectRoot) && !string.IsNullOrEmpty(bunPath);
            try
            {
                Console.WriteLine(JsonSerializer.Serialize(new
                {
                    ok = valid,
                    projectRoot,
                    bunPath,
                    port,
                    explicitUrl,
                }));
            }
            catch
            {
                // WinExe may not have an attached console handle
            }
            return valid ? 0 : 2;
        }

        if (string.IsNullOrEmpty(projectRoot))
        {
            MessageBox.Show(
                "Unable to locate the Tachyon project directory (expected package.json and server/src/index.ts).\n\nPass --project-dir <path> or run 'bun run app' inside the repository.",
                "Tachyon",
                MessageBoxButtons.OK,
                MessageBoxIcon.Error);
            return 1;
        }

        if (string.IsNullOrEmpty(bunPath) && string.IsNullOrEmpty(explicitUrl))
        {
            MessageBox.Show(
                "Could not find bun.exe in PATH or %USERPROFILE%\\.bun\\bin\\bun.exe.",
                "Tachyon",
                MessageBoxButtons.OK,
                MessageBoxIcon.Error);
            return 1;
        }

        using var instanceMutex = new Mutex(true, SingleInstanceMutexName, out var createdNew);
        using var showWindowEvent = new EventWaitHandle(false, EventResetMode.AutoReset, ShowWindowEventName);

        if (!createdNew)
        {
            try
            {
                showWindowEvent.Set();
            }
            catch
            {
                // ignore signaling error
            }
            return 0;
        }

        Application.SetHighDpiMode(HighDpiMode.PerMonitorV2);
        Application.EnableVisualStyles();
        Application.SetCompatibleTextRenderingDefault(false);
        Application.SetUnhandledExceptionMode(UnhandledExceptionMode.CatchException);
        Application.ThreadException += (_, exArgs) => ReportFatalError(projectRoot, exArgs.Exception);
        AppDomain.CurrentDomain.UnhandledException += (_, exArgs) =>
        {
            if (exArgs.ExceptionObject is Exception ex)
            {
                ReportFatalError(projectRoot, ex);
            }
        };

        var options = new LaunchOptions(
            ProjectRoot: projectRoot,
            BunPath: bunPath ?? "bun.exe",
            Port: port,
            ExplicitUrl: explicitUrl,
            StartMinimized: startMinimized,
            CheckConfig: false
        );

        try
        {
            using var form = new MainForm(options, showWindowEvent);
            Application.Run(form);
            GC.KeepAlive(instanceMutex);
            return 0;
        }
        catch (Exception ex)
        {
            ReportFatalError(projectRoot, ex);
            return 1;
        }
    }

    private static void ReportFatalError(string? projectRoot, Exception ex)
    {
        var logPath = !string.IsNullOrWhiteSpace(projectRoot)
            ? Path.Combine(projectRoot, "data", "desktop-crash.log")
            : Path.Combine(Path.GetTempPath(), "tachyon-desktop-crash.log");

        try
        {
            var dir = Path.GetDirectoryName(logPath);
            if (!string.IsNullOrWhiteSpace(dir))
            {
                Directory.CreateDirectory(dir);
            }
            File.AppendAllText(
                logPath,
                $"[{DateTimeOffset.Now:O}] {ex}{Environment.NewLine}{Environment.NewLine}");
        }
        catch
        {
            // ignore crash log write failure
        }

        try
        {
            MessageBox.Show(
                $"Tachyon failed to start:\n\n{ex.Message}\n\nDetails logged to:\n{logPath}",
                "Tachyon",
                MessageBoxButtons.OK,
                MessageBoxIcon.Error);
        }
        catch
        {
            // ignore dialog failure
        }
    }

    private static int? ParseEnvPort()
    {
        var raw =
            Environment.GetEnvironmentVariable("TACHYON_PORT")
            ?? Environment.GetEnvironmentVariable("LLAMA_HOST_PORT");
        return int.TryParse(raw, out var port) && port > 0 && port <= 65535 ? port : null;
    }

    private static bool IsValidProjectRoot(string dir)
    {
        return Directory.Exists(dir)
            && File.Exists(Path.Combine(dir, "package.json"))
            && File.Exists(Path.Combine(dir, "server", "src", "index.ts"));
    }

    private static string? FindProjectRoot(string? explicitDir)
    {
        var candidates = new List<string>();
        if (!string.IsNullOrWhiteSpace(explicitDir))
        {
            candidates.Add(Path.GetFullPath(explicitDir));
        }

        var envDir =
            Environment.GetEnvironmentVariable("TACHYON_PROJECT_DIR")
            ?? Environment.GetEnvironmentVariable("LLAMA_HOST_PROJECT_DIR");
        if (!string.IsNullOrWhiteSpace(envDir))
        {
            candidates.Add(Path.GetFullPath(envDir));
        }

        foreach (var start in new[] { AppContext.BaseDirectory, Environment.CurrentDirectory })
        {
            var cur = new DirectoryInfo(start);
            for (var depth = 0; depth < 7 && cur is not null; depth++)
            {
                candidates.Add(cur.FullName);
                cur = cur.Parent;
            }
        }

        foreach (var candidate in candidates.Distinct(StringComparer.OrdinalIgnoreCase))
        {
            if (IsValidProjectRoot(candidate))
            {
                return candidate;
            }
        }

        return null;
    }

    private static string? FindBunExecutable()
    {
        var envBun =
            Environment.GetEnvironmentVariable("TACHYON_BUN_PATH")
            ?? Environment.GetEnvironmentVariable("LLAMA_HOST_BUN_PATH");
        if (!string.IsNullOrWhiteSpace(envBun) && File.Exists(envBun))
        {
            return Path.GetFullPath(envBun);
        }

        var pathEnv = Environment.GetEnvironmentVariable("PATH") ?? string.Empty;
        foreach (var entry in pathEnv.Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries))
        {
            var candidate = Path.Combine(entry.Trim(), "bun.exe");
            if (File.Exists(candidate))
            {
                return candidate;
            }
        }

        var userProfile = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        if (!string.IsNullOrWhiteSpace(userProfile))
        {
            var homeBun = Path.Combine(userProfile, ".bun", "bin", "bun.exe");
            if (File.Exists(homeBun))
            {
                return homeBun;
            }
        }

        return null;
    }
}
