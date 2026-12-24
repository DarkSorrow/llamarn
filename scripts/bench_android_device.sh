#!/bin/bash
# Build rn_bench for arm64 against the libraries in jniLibs and copy it to a connected phone.
# It runs from /data/local/tmp/rn-bench: no app is installed or changed. Remove that folder when done.
# Usage: RN_TEST_MODEL=/abs/path/model.gguf scripts/bench_android_device.sh <adb serial> [rn_bench options]
# With no options it only builds and copies.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
. "$ROOT_DIR/scripts/used_version.sh"
SERIAL="${1:?usage: $0 <adb serial> [rn_bench options]}"
shift
: "${RN_TEST_MODEL:?set RN_TEST_MODEL to a .gguf file}"

SDK="${ANDROID_HOME:-$HOME/Library/Android/sdk}"
NDK="${NDK_PATH:-$SDK/ndk/$NDK_VERSION}"
ADB="$SDK/platform-tools/adb"
BUILD_DIR="$ROOT_DIR/build/android-bench"
LIBS="$ROOT_DIR/android/src/main/jniLibs/arm64-v8a"
REMOTE=/data/local/tmp/rn-bench

cmake -S "$ROOT_DIR/cpp/tests" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" \
    -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM="android-$ANDROID_MIN_SDK" -DANDROID_STL=c++_shared > /dev/null
cmake --build "$BUILD_DIR" --target rn_bench -j "$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)" > /dev/null

STAGE="$BUILD_DIR/stage"
mkdir -p "$STAGE"
STRIP="$(ls "$NDK"/toolchains/llvm/prebuilt/*/bin/llvm-strip)"
"$STRIP" -o "$STAGE/rn_bench" "$BUILD_DIR/rn_bench"
for lib in "$LIBS"/*.so; do "$STRIP" -o "$STAGE/$(basename "$lib")" "$lib"; done
cp "$(ls "$NDK"/toolchains/llvm/prebuilt/*/sysroot/usr/lib/aarch64-linux-android/libc++_shared.so)" "$STAGE/"
"$ADB" -s "$SERIAL" shell mkdir -p "$REMOTE"
"$ADB" -s "$SERIAL" push --sync "$STAGE"/* "$REMOTE/" > /dev/null
"$ADB" -s "$SERIAL" push --sync "$RN_TEST_MODEL" "$REMOTE/model.gguf" > /dev/null

if [ "$#" -gt 0 ]; then
    "$ADB" -s "$SERIAL" shell "cd $REMOTE && LD_LIBRARY_PATH=. RN_TEST_MODEL=model.gguf ./rn_bench $*"
fi
