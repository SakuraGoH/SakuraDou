#!/usr/bin/env bash
# Build the C++ engine and its rules self-test, then materialise the canonical
# action table used by both C++ and Python.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-/root/miniconda3/bin/python}"
if [ ! -x "$PYTHON_BIN" ]; then
  echo "build: PYTHON_BIN is not executable: $PYTHON_BIN" >&2
  exit 1
fi

# Torch CMake probes CUDA even when the C++ inference code only runs on CPU.
if [ -z "${CUDACXX:-}" ]; then
  for candidate in /usr/local/cuda/bin/nvcc "$(command -v nvcc 2>/dev/null || true)"; do
    if [ -n "$candidate" ] && [ -x "$candidate" ]; then
      export CUDACXX="$candidate"
      break
    fi
  done
fi

TORCH_PREFIX="$("$PYTHON_BIN" -c 'from torch.utils import cmake_prefix_path; print(cmake_prefix_path)')"
CMAKE_ARGS=(
  -S "$ROOT/cpp"
  -B "$ROOT/build/cpp"
  -DCMAKE_BUILD_TYPE=Release
  -DCMAKE_PREFIX_PATH="$TORCH_PREFIX"
)
if [ -n "${CUDACXX:-}" ]; then
  CMAKE_ARGS+=("-DCMAKE_CUDA_COMPILER=$CUDACXX")
fi

echo "build: configuring C++ engine (torch prefix: $TORCH_PREFIX)"
cmake "${CMAKE_ARGS[@]}"
echo "build: compiling C++ engine with ${BUILD_JOBS:-4} jobs"
cmake --build "$ROOT/build/cpp" -j "${BUILD_JOBS:-4}"

ENGINE="$ROOT/build/cpp/sakuradou_engine"
echo "build: running C++ rules tests"
"$ROOT/build/cpp/sakuradou_rules_test"
echo "build: running C++ auction tests"
"$ROOT/build/cpp/sakuradou_auction_test"
echo "build: writing canonical action table"
"$ENGINE" action-table --output "$ROOT/build/action_table.bin"
echo "build: engine ready at $ENGINE"
