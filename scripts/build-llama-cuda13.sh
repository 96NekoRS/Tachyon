#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="${1:-$SCRIPT_DIR/../runtime/llama.cpp-src}"
OUT_DIR="${2:-$SCRIPT_DIR/../runtime/llama-cpp}"
CUDA_ARCH="${3:-native}"

if ! command -v cmake >/dev/null 2>&1; then
  echo "Error: cmake is required to build llama.cpp from source." >&2
  exit 1
fi
if ! command -v nvcc >/dev/null 2>&1; then
  echo "Error: nvcc (CUDA 13 Toolkit) not found on PATH." >&2
  exit 1
fi

if [ ! -d "$SRC_DIR" ]; then
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$SRC_DIR"
else
  git -C "$SRC_DIR" pull --ff-only
fi

BUILD_DIR="$SRC_DIR/build-cuda13"
cmake -S "$SRC_DIR" -B "$BUILD_DIR" \
  -DGGML_CUDA=ON \
  -DLLAMA_BUILD_SERVER=ON \
  -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
  -DCMAKE_BUILD_TYPE=Release

cmake --build "$BUILD_DIR" --config Release --target llama-server -j"$(nproc)"

mkdir -p "$OUT_DIR"
cp -f "$BUILD_DIR/bin/llama-server" "$OUT_DIR/"
echo "Installed CUDA 13 llama-server to $OUT_DIR"
