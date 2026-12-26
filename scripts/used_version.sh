#!/bin/bash
# Central location for all build tool version information
# This file should be sourced by other build scripts

# The specific llama.cpp commit hash we want to use
# Using a specific commit hash ensures a consistent build
LLAMA_CPP_COMMIT="db5c03862e5d07b5e29f439287cf682f4a926af2"  # Commit as specified by user

# The tag to use for prebuilt binaries
# This might differ from the commit hash format
LLAMA_CPP_TAG="b13713"  # Tag format for binary downloads

# Vulkan and OpenCL versions
# Note: Vulkan loader ships with the NDK, but ggml-vulkan needs the C++ headers (vulkan.hpp)
VULKAN_SDK_VERSION="1.4.309"  # Reference only (Android uses NDK loader)
VULKAN_HEADERS_TAG="v1.3.292"  # Same version CI installs inside the NDK sysroot
# SPIRV-Headers are installed via system package (apt install spirv-headers on Linux,
# brew install spirv-headers on macOS) per llama.cpp build.md recommendation.
OPENCL_VERSION="3.0"
# OpenCL Headers: Use stable tag compatible with OpenCL 3.0
# v2025.07.22 aligns with OpenCL 3.0.19 spec (includes CL_ENABLE_BETA_EXTENSIONS)
# This is the version used in llama.cpp CI builds
# Check: https://github.com/KhronosGroup/OpenCL-Headers/releases
OPENCL_HEADERS_TAG="v2025.07.22"  # Matches llama.cpp CI, supports OpenCL 3.0.19
# OpenCL ICD Loader: pin to the same date tag as the headers so the loader and headers
# stay in sync.  Cloning unpinned HEAD risks pulling in OpenCL 3.1+ changes that are
# ahead of the 3.0 headers, causing build failures with pfn_clDeinitLayer etc.
OPENCL_ICD_LOADER_TAG="v2025.07.22"

# Android SDK/NDK configuration
# r29 is the version llama.cpp releases its Android builds with, and ggml-hexagon refuses to configure
# with any other major version (ggml/src/ggml-hexagon/toolchain.json, ndk_major).
# Do not move to r30 without checking the apps: its libc++ adds std::__hash_memory, so libs built with
# it can fail to load in an app that packages an older libc++_shared.so (React Native defaults to
# NDK 27.1). scripts/check_android_symbols.sh catches that.
# Keep android/gradle.properties and example/android/build.gradle on the same version.
NDK_VERSION="29.0.14206865"  # NDK r29 (stable)
# API level every native .so is built for. Must equal RNLlamaCpp_minSdkVersion in
# android/gradle.properties so the libs load on every device the library installs on.
ANDROID_MIN_SDK="30"
ANDROID_TARGET_SDK="36"
ANDROID_PLATFORM="android-$ANDROID_MIN_SDK"

# Hexagon SDK (Snapdragon NPU), Intel Linux only, so only the CI builds it. Must match the SDK llama.cpp targets:
# ggml-hexagon's CMake expects the toolv21 prebuilts and the v85 HVX intrinsics,
# which older SDKs (6.4.x, tools 19) do not provide.
HEXAGON_SDK_VERSION="6.7.0.0"
HEXAGON_SDK_SHA256="00725fc449916d7b9af2c2a3c6b54d61f3c872d5dbc1d3ca3fd2f839b1d5dc70"

# Export all variables
export VULKAN_SDK_VERSION
export VULKAN_HEADERS_TAG
export OPENCL_VERSION
export OPENCL_HEADERS_TAG
export OPENCL_ICD_LOADER_TAG
export NDK_VERSION
export ANDROID_MIN_SDK
export ANDROID_TARGET_SDK
export ANDROID_PLATFORM
export HEXAGON_SDK_VERSION
export HEXAGON_SDK_SHA256
export LLAMA_CPP_COMMIT
export LLAMA_CPP_TAG
