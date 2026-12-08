param(
  [switch]$Desktop,
  [switch]$Rebuild
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$ExePath = Join-Path $ProjectRoot "desktop\dist\LlamaHost.exe"
$IconPath = Join-Path $ProjectRoot "assets\icon.ico"

if ($Rebuild -or -not (Test-Path $ExePath)) {
  Write-Host "[shortcut] Building desktop app binary first..."
  & bun run app:build
  if ($LASTEXITCODE -ne 0) {
    throw "bun run app:build failed with exit code $LASTEXITCODE"
  }
}

$WshShell = New-Object -ComObject WScript.Shell

$StartMenuDir = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs"
New-Item -ItemType Directory -Force -Path $StartMenuDir | Out-Null
$StartMenuLink = Join-Path $StartMenuDir "llama host.lnk"

$Shortcut = $WshShell.CreateShortcut($StartMenuLink)
$Shortcut.TargetPath = $ExePath
$Shortcut.Arguments = "--project-dir `"$ProjectRoot`""
$Shortcut.WorkingDirectory = $ProjectRoot
if (Test-Path $IconPath) {
  $Shortcut.IconLocation = $IconPath
}
$Shortcut.Description = "llama host - Local CUDA 13 LLM Server"
$Shortcut.Save()
Write-Host "[shortcut] Created Start Menu shortcut: $StartMenuLink"

if ($Desktop) {
  $DesktopDir = [Environment]::GetFolderPath("Desktop")
  $DesktopLink = Join-Path $DesktopDir "llama host.lnk"
  $DShortcut = $WshShell.CreateShortcut($DesktopLink)
  $DShortcut.TargetPath = $ExePath
  $DShortcut.Arguments = "--project-dir `"$ProjectRoot`""
  $DShortcut.WorkingDirectory = $ProjectRoot
  if (Test-Path $IconPath) {
    $DShortcut.IconLocation = $IconPath
  }
  $DShortcut.Description = "llama host - Local CUDA 13 LLM Server"
  $DShortcut.Save()
  Write-Host "[shortcut] Created Desktop shortcut: $DesktopLink"
}
