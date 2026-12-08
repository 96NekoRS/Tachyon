param(
  [string]$SourceDir = "$PSScriptRoot\..\runtime\llama.cpp-src",
  [string]$OutputDir = "$PSScriptRoot\..\runtime\llama-cpp",
  [string]$CudaArch = "native"
)

$ErrorActionPreference = "Stop"

if (-not (Get-Command cmake -ErrorAction SilentlyContinue)) {
  throw "CMake is required to build llama.cpp from source."
}
if (-not (Get-Command nvcc -ErrorAction SilentlyContinue)) {
  throw "NVIDIA CUDA 13 Toolkit (nvcc) was not found on PATH."
}

Write-Host "Building llama.cpp with CUDA 13 (GGML_CUDA=ON, arch=$CudaArch)..." -ForegroundColor Cyan

if (-not (Test-Path $SourceDir)) {
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git $SourceDir
} else {
  git -C $SourceDir pull --ff-only
}

$buildDir = Join-Path $SourceDir "build-cuda13"
cmake -S $SourceDir -B $buildDir `
  -DGGML_CUDA=ON `
  -DLLAMA_BUILD_SERVER=ON `
  -DCMAKE_CUDA_ARCHITECTURES=$CudaArch `
  -DCMAKE_BUILD_TYPE=Release

cmake --build $buildDir --config Release --target llama-server -j

New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null
$binCandidates = @(
  (Join-Path $buildDir "bin\Release\llama-server.exe"),
  (Join-Path $buildDir "bin\llama-server.exe")
)

$found = $binCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $found) {
  throw "Build succeeded but llama-server.exe was not found in $buildDir"
}

Copy-Item -Path (Join-Path (Split-Path $found) "*") -Destination $OutputDir -Force
Write-Host "Installed CUDA 13 llama-server to $OutputDir" -ForegroundColor Green
