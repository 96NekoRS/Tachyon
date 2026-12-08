using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text;
using Microsoft.Web.WebView2.Core;
using Microsoft.Web.WebView2.WinForms;

namespace Tachyon.Desktop;

internal sealed class MainForm : Form
{
    private const int DwmwaUseImmersiveDarkMode = 20;
    private const int DwmwaUseImmersiveDarkModeLegacy = 19;

    [DllImport("dwmapi.dll")]
    private static extern int DwmSetWindowAttribute(IntPtr hwnd, int attr, ref int attrValue, int attrSize);

    private readonly LaunchOptions _options;
    private readonly EventWaitHandle _showWindowEvent;
    private readonly CancellationTokenSource _shutdownCts = new();
    private readonly HttpClient _http = new() { Timeout = TimeSpan.FromMilliseconds(800) };
    private readonly WebView2 _webView;
    private readonly Panel _overlayPanel;
    private readonly Label _statusLabel;
    private readonly Label _detailLabel;
    private readonly Button _retryButton;
    private readonly NotifyIcon _trayIcon;
    private readonly ToolStripMenuItem _restartServerMenuItem;

    private readonly Queue<string> _backendLogs = new();
    private readonly object _logLock = new();
    private Process? _backendProc;
    private bool _ownsBackend;
    private bool _isExiting;
    private bool _shownTrayBalloon;
    private Icon? _appIcon;

    public MainForm(LaunchOptions options, EventWaitHandle showWindowEvent)
    {
        _options = options;
        _showWindowEvent = showWindowEvent;

        Text = "Tachyon";
        Size = new Size(1440, 900);
        MinimumSize = new Size(960, 620);
        StartPosition = FormStartPosition.CenterScreen;
        BackColor = Color.FromArgb(8, 10, 15);
        ForeColor = Color.FromArgb(241, 245, 249);

        _appIcon = LoadAppIcon();
        if (_appIcon is not null)
        {
            Icon = _appIcon;
        }

        _webView = new WebView2
        {
            Dock = DockStyle.Fill,
            DefaultBackgroundColor = Color.FromArgb(8, 10, 15),
        };

        _overlayPanel = new Panel
        {
            Dock = DockStyle.Fill,
            BackColor = Color.FromArgb(8, 10, 15),
        };

        var stack = new TableLayoutPanel
        {
            AutoSize = true,
            AutoSizeMode = AutoSizeMode.GrowAndShrink,
            ColumnCount = 1,
            RowCount = 4,
            BackColor = Color.Transparent,
        };

        var badgeLabel = new Label
        {
            Text = "T",
            Width = 56,
            Height = 56,
            TextAlign = ContentAlignment.MiddleCenter,
            BackColor = Color.FromArgb(219, 39, 119),
            ForeColor = Color.White,
            Font = new Font("Segoe UI", 18, FontStyle.Bold),
            Anchor = AnchorStyles.None,
            Margin = new Padding(0, 0, 0, 14),
        };

        _statusLabel = new Label
        {
            Text = "Starting Tachyon...",
            AutoSize = true,
            ForeColor = Color.White,
            Font = new Font("Segoe UI", 13, FontStyle.Bold),
            Anchor = AnchorStyles.None,
            Margin = new Padding(0, 0, 0, 6),
        };

        _detailLabel = new Label
        {
            Text = "Initializing CUDA 13 runtime & WebView2",
            AutoSize = true,
            MaximumSize = new Size(760, 260),
            ForeColor = Color.FromArgb(148, 163, 184),
            Font = new Font("Consolas", 9.5f),
            TextAlign = ContentAlignment.MiddleCenter,
            Anchor = AnchorStyles.None,
            Margin = new Padding(0, 0, 0, 14),
        };

        _retryButton = new Button
        {
            Text = "Retry Startup",
            AutoSize = true,
            Visible = false,
            FlatStyle = FlatStyle.Flat,
            BackColor = Color.FromArgb(219, 39, 119),
            ForeColor = Color.White,
            Font = new Font("Segoe UI", 9.5f, FontStyle.Bold),
            Padding = new Padding(12, 6, 12, 6),
            Anchor = AnchorStyles.None,
            Cursor = Cursors.Hand,
        };
        _retryButton.FlatAppearance.BorderSize = 0;
        _retryButton.Click += async (_, _) => await InitializeAppAsync();

        stack.Controls.Add(badgeLabel, 0, 0);
        stack.Controls.Add(_statusLabel, 0, 1);
        stack.Controls.Add(_detailLabel, 0, 2);
        stack.Controls.Add(_retryButton, 0, 3);
        _overlayPanel.Controls.Add(stack);

        void CenterStack()
        {
            stack.Location = new Point(
                Math.Max(16, (_overlayPanel.ClientSize.Width - stack.Width) / 2),
                Math.Max(16, (_overlayPanel.ClientSize.Height - stack.Height) / 2));
        }
        _overlayPanel.Resize += (_, _) => CenterStack();

        Controls.Add(_webView);
        Controls.Add(_overlayPanel);
        _overlayPanel.BringToFront();

        // System tray menu & icon
        var menu = new ContextMenuStrip();
        var openItem = new ToolStripMenuItem("Open Tachyon", null, (_, _) => RestoreFromTray())
        {
            Font = new Font(Font, FontStyle.Bold),
        };
        var copyEndpointItem = new ToolStripMenuItem(
            $"Copy OpenAI Endpoint (http://localhost:{_options.Port}/v1)",
            null,
            (_, _) => CopyOpenAiEndpoint());
        var openBrowserItem = new ToolStripMenuItem("Open in Default Browser", null, (_, _) => OpenInBrowser());
        var reloadUiItem = new ToolStripMenuItem("Reload UI", null, (_, _) => _webView.Reload());
        _restartServerMenuItem = new ToolStripMenuItem(
            "Restart Backend Server",
            null,
            async (_, _) => await RestartBackendAsync())
        {
            Enabled = false,
        };
        var quitItem = new ToolStripMenuItem("Quit Tachyon", null, (_, _) => QuitApplication());

        menu.Items.Add(openItem);
        menu.Items.Add(new ToolStripSeparator());
        menu.Items.Add(copyEndpointItem);
        menu.Items.Add(openBrowserItem);
        menu.Items.Add(reloadUiItem);
        menu.Items.Add(_restartServerMenuItem);
        menu.Items.Add(new ToolStripSeparator());
        menu.Items.Add(quitItem);

        _trayIcon = new NotifyIcon
        {
            Text = "Tachyon",
            Icon = _appIcon ?? SystemIcons.Application,
            ContextMenuStrip = menu,
            Visible = true,
        };
        _trayIcon.DoubleClick += (_, _) => RestoreFromTray();
        _trayIcon.MouseClick += (_, e) =>
        {
            if (e.Button == MouseButtons.Left)
            {
                RestoreFromTray();
            }
        };

        if (_options.StartMinimized)
        {
            WindowState = FormWindowState.Minimized;
            ShowInTaskbar = false;
        }

        Shown += async (_, _) =>
        {
            CenterStack();
            if (_options.StartMinimized)
            {
                Hide();
            }
            else
            {
                BringToForeground();
            }
            StartSingleInstanceListener();
            await InitializeAppAsync();
        };
    }

    protected override void OnHandleCreated(EventArgs e)
    {
        base.OnHandleCreated(e);
        var enabled = 1;
        if (DwmSetWindowAttribute(Handle, DwmwaUseImmersiveDarkMode, ref enabled, sizeof(int)) != 0)
        {
            DwmSetWindowAttribute(Handle, DwmwaUseImmersiveDarkModeLegacy, ref enabled, sizeof(int));
        }
    }

    private Icon? LoadAppIcon()
    {
        try
        {
            var exeIcon = Icon.ExtractAssociatedIcon(Application.ExecutablePath);
            if (exeIcon is not null)
            {
                return exeIcon;
            }
        }
        catch
        {
            // fallback to assets/icon.ico
        }

        var icoPath = Path.Combine(_options.ProjectRoot, "assets", "icon.ico");
        if (File.Exists(icoPath))
        {
            try
            {
                return new Icon(icoPath);
            }
            catch
            {
                // ignore invalid icon file
            }
        }
        return null;
    }

    private void StartSingleInstanceListener()
    {
        var token = _shutdownCts.Token;
        Task.Run(() =>
        {
            while (!token.IsCancellationRequested)
            {
                if (_showWindowEvent.WaitOne(350))
                {
                    if (token.IsCancellationRequested) break;
                    try
                    {
                        BeginInvoke(RestoreFromTray);
                    }
                    catch
                    {
                        // form already disposed
                    }
                }
            }
        }, token);
    }

    private void BringToForeground()
    {
        ShowInTaskbar = true;
        if (!Visible)
        {
            Show();
        }
        if (WindowState == FormWindowState.Minimized)
        {
            WindowState = FormWindowState.Normal;
        }
        TopMost = true;
        TopMost = false;
        Activate();
        BringToFront();
    }

    private void RestoreFromTray()
    {
        BringToForeground();
    }

    private void CopyOpenAiEndpoint()
    {
        try
        {
            Clipboard.SetText($"http://localhost:{_options.Port}/v1");
            _trayIcon.ShowBalloonTip(1800, "Tachyon", $"Copied http://localhost:{_options.Port}/v1", ToolTipIcon.Info);
        }
        catch
        {
            // ignore clipboard contention
        }
    }

    private void OpenInBrowser()
    {
        var target = _options.ExplicitUrl ?? $"http://127.0.0.1:{_options.Port}";
        try
        {
            Process.Start(new ProcessStartInfo(target) { UseShellExecute = true });
        }
        catch
        {
            // ignore shell launch errors
        }
    }

    private async Task InitializeAppAsync()
    {
        _retryButton.Visible = false;
        _overlayPanel.Visible = true;
        _overlayPanel.BringToFront();

        try
        {
            _statusLabel.Text = "Starting Tachyon...";
            _detailLabel.Text = "Preparing Edge WebView2 runtime...";

            if (_webView.CoreWebView2 is null)
            {
                var webViewDataDir = Path.Combine(_options.ProjectRoot, "data", "webview2");
                Directory.CreateDirectory(webViewDataDir);
                var env = await CoreWebView2Environment.CreateAsync(null, webViewDataDir);
                await _webView.EnsureCoreWebView2Async(env);

                _webView.DefaultBackgroundColor = Color.FromArgb(8, 10, 15);
                var core = _webView.CoreWebView2!;
                core.Settings.IsStatusBarEnabled = false;
                core.Settings.AreDefaultContextMenusEnabled = true;
                core.Settings.IsBuiltInErrorPageEnabled = true;

                core.NewWindowRequested += (_, args) =>
                {
                    if (Uri.TryCreate(args.Uri, UriKind.Absolute, out var uri) &&
                        (uri.Scheme == Uri.UriSchemeHttp || uri.Scheme == Uri.UriSchemeHttps))
                    {
                        args.Handled = true;
                        try
                        {
                            Process.Start(new ProcessStartInfo(uri.ToString()) { UseShellExecute = true });
                        }
                        catch
                        {
                            // ignore external browser failure
                        }
                    }
                };

                core.PermissionRequested += (_, args) =>
                {
                    if (args.PermissionKind == CoreWebView2PermissionKind.ClipboardRead)
                    {
                        args.State = CoreWebView2PermissionState.Allow;
                    }
                };

                core.NavigationCompleted += (_, args) =>
                {
                    if (args.IsSuccess)
                    {
                        _overlayPanel.Visible = false;
                    }
                    else
                    {
                        _statusLabel.Text = "Unable to connect to UI";
                        _detailLabel.Text = $"WebView2 navigation status: {args.WebErrorStatus}";
                        _retryButton.Visible = true;
                        _overlayPanel.Visible = true;
                        _overlayPanel.BringToFront();
                    }
                };
            }

            var targetUrl = _options.ExplicitUrl ?? $"http://127.0.0.1:{_options.Port}";

            if (string.IsNullOrEmpty(_options.ExplicitUrl))
            {
                _detailLabel.Text = $"Checking server on 127.0.0.1:{_options.Port}...";
                var healthy = await IsBackendHealthyAsync(targetUrl);
                if (!healthy)
                {
                    _detailLabel.Text = $"Launching Tachyon backend on port {_options.Port}...";
                    var started = await StartManagedBackendAsync(targetUrl);
                    if (!started)
                    {
                        _statusLabel.Text = "Backend Failed to Start";
                        _detailLabel.Text = GetRecentLogTail();
                        _retryButton.Visible = true;
                        return;
                    }
                }
                else
                {
                    _ownsBackend = false;
                    _restartServerMenuItem.Enabled = false;
                }
            }

            _detailLabel.Text = $"Opening {targetUrl}...";
            _webView.CoreWebView2!.Navigate(targetUrl);
        }
        catch (Exception ex)
        {
            _statusLabel.Text = "Desktop Initialization Error";
            _detailLabel.Text = ex.Message;
            _retryButton.Visible = true;
        }
    }

    private async Task<bool> IsBackendHealthyAsync(string baseUrl)
    {
        try
        {
            using var res = await _http.GetAsync($"{baseUrl.TrimEnd('/')}/health");
            return res.IsSuccessStatusCode;
        }
        catch
        {
            return false;
        }
    }

    private async Task<bool> StartManagedBackendAsync(string baseUrl)
    {
        ShutdownOwnedBackend();
        lock (_logLock)
        {
            _backendLogs.Clear();
        }

        var psi = new ProcessStartInfo
        {
            FileName = _options.BunPath,
            Arguments = "run server/src/index.ts",
            WorkingDirectory = _options.ProjectRoot,
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            StandardOutputEncoding = Encoding.UTF8,
            StandardErrorEncoding = Encoding.UTF8,
        };
        psi.Environment["TACHYON_PORT"] = _options.Port.ToString();
        psi.Environment["LLAMA_HOST_PORT"] = _options.Port.ToString();

        var proc = new Process { StartInfo = psi, EnableRaisingEvents = true };
        proc.OutputDataReceived += (_, ev) => RecordLog(ev.Data);
        proc.ErrorDataReceived += (_, ev) => RecordLog(ev.Data);

        if (!proc.Start())
        {
            RecordLog("Failed to spawn bun.exe.");
            return false;
        }

        proc.BeginOutputReadLine();
        proc.BeginErrorReadLine();
        _backendProc = proc;
        _ownsBackend = true;
        _restartServerMenuItem.Enabled = true;

        var deadline = DateTime.UtcNow.AddSeconds(15);
        while (DateTime.UtcNow < deadline)
        {
            if (proc.HasExited)
            {
                RecordLog($"Backend exited unexpectedly (code {proc.ExitCode}).");
                return false;
            }
            if (await IsBackendHealthyAsync(baseUrl))
            {
                return true;
            }
            await Task.Delay(200);
        }

        RecordLog("Timed out waiting for /health on Tachyon backend.");
        return false;
    }

    private async Task RestartBackendAsync()
    {
        if (!_ownsBackend) return;
        _overlayPanel.Visible = true;
        _overlayPanel.BringToFront();
        _statusLabel.Text = "Restarting backend...";
        _detailLabel.Text = "Unloading active model & restarting server...";
        ShutdownOwnedBackend();
        await InitializeAppAsync();
    }

    private void RecordLog(string? line)
    {
        if (string.IsNullOrWhiteSpace(line)) return;
        lock (_logLock)
        {
            _backendLogs.Enqueue(line);
            while (_backendLogs.Count > 15)
            {
                _backendLogs.Dequeue();
            }
        }
    }

    private string GetRecentLogTail()
    {
        lock (_logLock)
        {
            return _backendLogs.Count > 0
                ? string.Join(Environment.NewLine, _backendLogs)
                : "No output captured from bun run server/src/index.ts.";
        }
    }

    private void ShutdownOwnedBackend()
    {
        if (!_ownsBackend || _backendProc is null) return;
        var proc = _backendProc;
        _backendProc = null;
        _ownsBackend = false;

        try
        {
            if (!proc.HasExited)
            {
                try
                {
                    using var stopClient = new HttpClient { Timeout = TimeSpan.FromSeconds(3) };
                    stopClient.PostAsync($"http://127.0.0.1:{_options.Port}/api/host/stop", null)
                        .GetAwaiter()
                        .GetResult();
                }
                catch
                {
                    // proceed directly to tree termination
                }

                if (!proc.HasExited)
                {
                    proc.Kill(entireProcessTree: true);
                    proc.WaitForExit(3000);
                }
            }
        }
        catch
        {
            // ignore cleanup errors
        }
        finally
        {
            proc.Dispose();
        }
    }

    private void QuitApplication()
    {
        _isExiting = true;
        Close();
    }

    protected override void OnFormClosing(FormClosingEventArgs e)
    {
        if (!_isExiting && e.CloseReason == CloseReason.UserClosing)
        {
            e.Cancel = true;
            ShowInTaskbar = false;
            Hide();
            if (!_shownTrayBalloon)
            {
                _shownTrayBalloon = true;
                _trayIcon.ShowBalloonTip(
                    2500,
                    "Tachyon is running in the tray",
                    $"OpenAI API remains active on http://localhost:{_options.Port}/v1",
                    ToolTipIcon.Info);
            }
            return;
        }

        _shutdownCts.Cancel();
        _trayIcon.Visible = false;
        ShutdownOwnedBackend();
        _http.Dispose();
        _webView.Dispose();
        _trayIcon.Dispose();
        _appIcon?.Dispose();
        base.OnFormClosing(e);
    }
}
