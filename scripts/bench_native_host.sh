#!/bin/bash
# Build and run rn_bench: speed, CPU time per token (heat) and memory of the bridge on this computer.
# Usage: RN_TEST_MODEL=/abs/path/model.gguf scripts/bench_native_host.sh [rn_bench options]
# With no options it runs the CPU and GPU cases side by side. Runs one case at a time: parallel runs
# would slow each other down. Close other heavy programs first.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Not the test build folder: this one has the GPU backend turned on.
BUILD_DIR="${RN_BENCH_BUILD_DIR:-$ROOT_DIR/build/native-bench}"
JOBS="${RN_BENCH_JOBS:-$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)}"

EXTRA_ARGS=()
if [ "$(uname)" = "Darwin" ]; then
    EXTRA_ARGS+=(
        "-DGGML_METAL=ON"
        "-DGGML_METAL_EMBED_LIBRARY=ON"
        "-DCMAKE_C_COMPILER=$(xcrun --find clang)"
        "-DCMAKE_CXX_COMPILER=$(xcrun --find clang++)"
        "-DCMAKE_OSX_SYSROOT=$(xcrun --sdk macosx --show-sdk-path)"
    )
fi
cmake -S "$ROOT_DIR/cpp/tests" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} > /dev/null
cmake --build "$BUILD_DIR" --target rn_bench -j "$JOBS" > /dev/null

BENCH="$BUILD_DIR/rn_bench"
if [ "$#" -gt 0 ]; then
    exec "$BENCH" "$@"
fi
"$BENCH" --ngl 0 --threads 4 --chunk 32 --cpu-only
"$BENCH" --ngl 0 --threads 4 --chunk 128 --cpu-only
if [ "$(uname)" = "Darwin" ]; then
    "$BENCH" --ngl -1
fi
