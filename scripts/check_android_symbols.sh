#!/bin/bash
# Fails when a prebuilt Android library needs a function that an app may not have at run time:
#   - a C++ function missing from the runtime of NDK 27.1. That is React Native's default NDK, and
#     the app's NDK decides which libc++_shared.so is packaged, not the NDK that built our libraries.
#   - a system function newer than ANDROID_MIN_SDK.
# or a processor instruction that older arm64 phones lack (Cortex-A53, A57, A72, A73: Snapdragon 4xx
# and 6xx, Helio, Exynos). Each makes the library fail to load or the app close, on the user's phone only.
# Also fails on a 64-bit library that Android 15 cannot load on phones with 16 KB memory pages.
# Also fails on debug info: apps strip it, but it made the npm package more than three times as heavy.
# Usage: scripts/check_android_symbols.sh [jniLibs folder]
#
# ndk-27.1-libcxx-symbols.txt.gz lists what libc++_shared.so of NDK 27.1.12297006 exports, for all
# ABIs together (llvm-nm -D --defined-only --format=just-symbols). Regenerate it when the oldest NDK
# we support changes.
set -euo pipefail
export LC_ALL=C

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$SCRIPT_DIR/used_version.sh"
LIBS_DIR="${1:-$SCRIPT_DIR/../android/src/main/jniLibs}"

SDK="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-$HOME/Library/Android/sdk}}"
TOOLCHAIN="$(ls -d "${NDK_PATH:-$SDK/ndk/$NDK_VERSION}"/toolchains/llvm/prebuilt/* 2>/dev/null | head -1)"
if [ -z "$TOOLCHAIN" ]; then
    echo "NDK $NDK_VERSION not found in $SDK/ndk (set NDK_PATH)" >&2
    exit 2
fi
NM="$TOOLCHAIN/bin/llvm-nm"
READELF="$TOOLCHAIN/bin/llvm-readelf"
OBJDUMP="$TOOLCHAIN/bin/llvm-objdump"

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

exports() { "$NM" -D --defined-only --format=just-symbols "$@" 2>/dev/null | grep -v ':$' | sed 's/@.*//' | grep . || true; }

# Counts ldapr (armv8.3) and the atomics of armv8.1. The compiler puts them everywhere when it may
# assume a newer processor. Its helpers for armv8.0 use them too, after asking the processor, and
# return right after, so an atomic followed by "ret" is fine.
newer_instructions() {
    "$OBJDUMP" -d --no-show-raw-insn --mattr=+all "$1" | awk '
        atomic && $2 != "ret" { n++ }
        { atomic = $2 ~ /^(ldadd|ldset|ldclr|ldeor|swp|cas)/ }
        $2 ~ /^ldapu?r/ { n++ }
        END { print n + 0 }'
}

gunzip -c "$SCRIPT_DIR/ndk-27.1-libcxx-symbols.txt.gz" > "$WORK/libcxx"

failed=0
checked=0
for abi_dir in "$LIBS_DIR"/*/; do
    abi="$(basename "$abi_dir")"
    case "$abi" in
        arm64-v8a)   triple=aarch64-linux-android ;;
        armeabi-v7a) triple=arm-linux-androideabi ;;
        x86)         triple=i686-linux-android ;;
        x86_64)      triple=x86_64-linux-android ;;
        *) continue ;;
    esac
    ls "$abi_dir"*.so > /dev/null 2>&1 || continue
    system="$TOOLCHAIN/sysroot/usr/lib/$triple/$ANDROID_MIN_SDK"
    if [ ! -d "$system" ]; then
        echo "no API $ANDROID_MIN_SDK system libraries for $triple in the NDK" >&2
        exit 2
    fi
    # Libraries on the phone, the C++ runtime, and our own libraries next to each other.
    { exports "$system"/lib{c,m,dl,log,android,vulkan}.so; exports "$abi_dir"*.so; cat "$WORK/libcxx"; } \
        | sort -u > "$WORK/available"

    for lib in "$abi_dir"*.so; do
        # libggml-htp-*.so run on the Hexagon DSP, not on Android. No "| grep -q" here: it closes the pipe
        # early, and with pipefail that counts as a failure from time to time.
        case "$("$READELF" -h "$lib")" in *Hexagon*) continue ;; esac
        checked=$((checked + 1))
        case "$("$READELF" -S "$lib")" in *.debug_info*)
            failed=1
            echo "$abi/$(basename "$lib") carries debug info (built without -Wl,--strip-debug?)" ;;
        esac
        case "$abi" in arm64-v8a | x86_64)
            # The last column of a LOAD line is the alignment.
            align="$("$READELF" -lW "$lib" | awk '$1 == "LOAD" { print $NF }' | sort -u)"
            for bytes in $align; do
                if [ $((bytes)) -lt 16384 ]; then
                    failed=1
                    echo "$abi/$(basename "$lib") is aligned to $((bytes)) bytes, phones with 16 KB pages need 16384 (built without -Wl,-z,max-page-size=16384?)"
                fi
            done ;;
        esac
        needed="$("$READELF" -d "$lib" | grep NEEDED || true)"
        # Phone vendor libraries that are not in the NDK.
        vendor='^$'
        case "$needed" in *libOpenCL.so*)   vendor="$vendor|^cl[A-Z]" ;; esac
        case "$needed" in *libcdsprpc.so*)  vendor="$vendor|^(remote_|rpcmem_|dspqueue_|fastrpc_)" ;; esac
        # "U" = required; weak references ("w") may stay unresolved.
        missing="$("$NM" -D --undefined-only "$lib" | awk '$1 == "U" { sub(/@.*/, "", $2); print $2 }' \
            | sort -u | comm -23 - "$WORK/available" | grep -Ev "$vendor" || true)"
        if [ -n "$missing" ]; then
            failed=1
            echo "$abi/$(basename "$lib") needs functions that some phones or apps do not have:"
            echo "$missing" | "$TOOLCHAIN/bin/llvm-cxxfilt" | sed 's/^/    /'
        fi
        # cpp/rn-device.cpp closes the NPU with these two. Without them no phone would use it.
        if [ "$(basename "$lib")" = libggml-hexagon.so ]; then
            for symbol in _ZN21ggml_hexagon_registryD1Ev _ZN21ggml_hexagon_registryC1EP16ggml_backend_reg; do
                if [ -z "$(exports "$lib" | awk -v s="$symbol" '$0 == s')" ]; then
                    failed=1
                    echo "$abi/libggml-hexagon.so has no $symbol: see npu_library in cpp/rn-device.cpp"
                fi
            done
        fi
        # The CPU variants above armv8.0 are only used after asking the processor.
        case "$abi/$(basename "$lib")" in
            arm64-v8a/libggml-cpu-android_armv8.0*) ;;
            arm64-v8a/libggml-cpu-android_armv*) continue ;;
            arm64-v8a/*) ;;
            *) continue ;;
        esac
        newer="$(newer_instructions "$lib")"
        if [ "$newer" -gt 0 ]; then
            failed=1
            echo "$abi/$(basename "$lib") has $newer instructions that armv8.0 phones do not have (built with a newer -march?)"
        fi
    done
done

if [ "$checked" -eq 0 ]; then
    echo "no libraries found in $LIBS_DIR" >&2
    exit 2
fi
[ "$failed" -eq 0 ] && echo "$checked libraries checked: all load with the NDK 27.1 C++ runtime on Android API $ANDROID_MIN_SDK, with 16 KB pages, and on armv8.0 processors."
exit "$failed"
