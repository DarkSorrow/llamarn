#!/bin/bash
set -e

# Script to build GGML GPU backend libraries (libggml-opencl.so and libggml-vulkan.so)
# This script is used in CI/build pipeline to build GPU backends separately
# from the main llama.cpp libraries. The backends are built as dynamic libraries
# that will be loaded at runtime if GPU support is available on the device.

# Get the absolute path of the script
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
# Get project root directory (one level up from script dir)
PROJECT_ROOT="$( cd "$SCRIPT_DIR/.." && pwd )"

# Source the version information
. "$SCRIPT_DIR/used_version.sh"

# Use ANDROID_MIN_SDK from used_version.sh for consistent API level
if [ -z "$ANDROID_MIN_SDK" ]; then
  ANDROID_MIN_SDK=30  # Default from used_version.sh
fi

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[0;33m'
NC='\033[0m' # No Color

# Print usage information
print_usage() {
  echo "Usage: $0 [options]"
  echo "Options:"
  echo "  --help                 Print this help message"
  echo "  --abi=[all|arm64-v8a|x86_64|armeabi-v7a|x86]  Specify which ABI to build for (default: all)"
  echo "  --no-opencl            Disable OpenCL GPU backend"
  echo "  --no-vulkan            Disable Vulkan GPU backend"
  echo "  --debug                Build in debug mode"
  echo "  --clean                Clean previous builds before building"
  echo "  --ndk-path=[path]      Specify a custom path to the Android NDK"
}

# Default values
BUILD_ABI="all"
BUILD_OPENCL=true
BUILD_VULKAN=true
BUILD_TYPE="Release"
CLEAN_BUILD=false
CUSTOM_NDK_PATH=""

# Parse arguments
for arg in "$@"; do
  case $arg in
    --help)
      print_usage
      exit 0
      ;;
    --abi=*)
      BUILD_ABI="${arg#*=}"
      ;;
    --no-opencl)
      BUILD_OPENCL=false
      ;;
    --no-vulkan)
      BUILD_VULKAN=false
      ;;
    --debug)
      BUILD_TYPE="Debug"
      ;;
    --clean)
      CLEAN_BUILD=true
      ;;
    --ndk-path=*)
      CUSTOM_NDK_PATH="${arg#*=}"
      ;;
    *)
      echo -e "${RED}Unknown option: $arg${NC}"
      print_usage
      exit 1
      ;;
  esac
done

# Set up paths
LLAMA_CPP_DIR="$PROJECT_ROOT/cpp/llama.cpp"
PREBUILT_DIR="$PROJECT_ROOT/prebuilt"
PREBUILT_BUILD_DIR="$PREBUILT_DIR/build"
PREBUILT_GPU_DIR="$PREBUILT_DIR/gpu"
PREBUILT_EXTERNAL_DIR="$PREBUILT_DIR/libs/external"
OPENCL_INCLUDE_DIR="$PREBUILT_EXTERNAL_DIR/opencl/include"
THIRD_PARTY_DIR="$PREBUILT_DIR/third_party"
VULKAN_HEADERS_DIR="$THIRD_PARTY_DIR/Vulkan-Headers"

# Try to use the user-provided NDK path first
if [ -n "$CUSTOM_NDK_PATH" ]; then
  NDK_PATH="$CUSTOM_NDK_PATH"
  echo -e "${GREEN}Using custom NDK path: $NDK_PATH${NC}"
  
  if [ ! -d "$NDK_PATH" ]; then
    echo -e "${RED}Custom NDK path not found at $NDK_PATH${NC}"
    exit 1
  fi
else
  if [ -z "$ANDROID_HOME" ]; then
    echo -e "${RED}ANDROID_HOME is not set${NC}"
    exit 1
  fi
  NDK_PATH="$ANDROID_HOME/ndk/$NDK_VERSION"
  if [ ! -d "$NDK_PATH" ]; then
    echo -e "${RED}NDK version $NDK_VERSION not found at $NDK_PATH${NC}"
    echo -e "${YELLOW}Install it with:${NC}"
    echo -e "${YELLOW}  \$ANDROID_HOME/cmdline-tools/latest/bin/sdkmanager \"ndk;$NDK_VERSION\"${NC}"
    exit 1
  fi
fi

echo -e "${GREEN}Using NDK at: $NDK_PATH${NC}"

# Detect host platform
HOST_OS=$(uname -s | tr '[:upper:]' '[:lower:]')
HOST_ARCH=$(uname -m)
# The macOS NDK is a universal binary that always lives under darwin-x86_64, also on Apple silicon.
if [ "$HOST_ARCH" = "x86_64" ] || [ "$HOST_OS" = "darwin" ]; then
  HOST_TAG="${HOST_OS}-x86_64"
else
  HOST_TAG="${HOST_OS}-${HOST_ARCH}"
fi

HOST_PLATFORM_DIR="$NDK_PATH/toolchains/llvm/prebuilt/$HOST_TAG"

# Extract Android platform version
# Same API level as the main libs (ANDROID_MIN_SDK in used_version.sh)
ANDROID_PLATFORM="android-$ANDROID_MIN_SDK"

# Verify the platform exists in NDK
if [ -d "$NDK_PATH/platforms" ] && [ ! -d "$NDK_PATH/platforms/$ANDROID_PLATFORM" ]; then
  # Fallback to highest available if our target doesn't exist
  echo -e "${YELLOW}Platform $ANDROID_PLATFORM not found, checking available platforms...${NC}"
  HIGHEST_PLATFORM=$(ls -1 "$NDK_PATH/platforms" | sort -V | tail -n 1)
  if [ -n "$HIGHEST_PLATFORM" ]; then
    ANDROID_PLATFORM="$HIGHEST_PLATFORM"
    ANDROID_MIN_SDK=${ANDROID_PLATFORM#android-}
    echo -e "${YELLOW}Using highest available platform: $ANDROID_PLATFORM${NC}"
  fi
fi

# Ensure minimum API 24 for Vulkan 1.1+ features
if [ "$ANDROID_MIN_SDK" -lt 24 ]; then
  ANDROID_MIN_SDK=24
  ANDROID_PLATFORM="android-$ANDROID_MIN_SDK"
  echo -e "${YELLOW}Warning: Minimum API level 24 required for Vulkan, using $ANDROID_PLATFORM${NC}"
fi

echo -e "${GREEN}Using Android platform: $ANDROID_PLATFORM (API level $ANDROID_MIN_SDK)${NC}"

# Check if llama.cpp exists
if [ ! -d "$LLAMA_CPP_DIR" ]; then
  echo -e "${RED}llama.cpp repository not found at: $LLAMA_CPP_DIR${NC}"
  exit 1
fi

# Check for OpenCL headers
OPENCL_AVAILABLE=false
if [ "$BUILD_OPENCL" = true ]; then
  if [ -d "$OPENCL_INCLUDE_DIR/CL" ] && [ "$(ls -A $OPENCL_INCLUDE_DIR/CL 2>/dev/null)" ]; then
    OPENCL_AVAILABLE=true
    echo -e "${GREEN}OpenCL headers found${NC}"
  else
    echo -e "${YELLOW}OpenCL headers not found at $OPENCL_INCLUDE_DIR/CL${NC}"
    echo -e "${YELLOW}Run build_android_gpu_backend.sh first to prepare headers${NC}"
  fi
fi

# Check for Vulkan headers
VULKAN_AVAILABLE=false
VULKAN_INCLUDE_LOCAL="$VULKAN_HEADERS_DIR/include"
# SPIRV-Headers: stage only the spirv/ subdirectory into an isolated directory so we
# can pass it to the NDK cross-compiler without leaking host system headers (/usr/include
# contains Linux-specific headers like bits/wordsize.h that break Android builds).
SPIRV_STAGED_DIR="$PREBUILT_DIR/third_party/spirv-staged-include"
# Directory that will contain SPIRV-HeadersConfig.cmake for find_package(SPIRV-Headers CONFIG REQUIRED).
# apt install spirv-headers provides the header files but no CMake package config; we generate one.
SPIRV_CMAKE_DIR="$PREBUILT_DIR/third_party/spirv-cmake"
if [ "$BUILD_VULKAN" = true ]; then
  if [ -f "$VULKAN_INCLUDE_LOCAL/vulkan/vulkan.hpp" ]; then
    VULKAN_AVAILABLE=true
    echo -e "${GREEN}Vulkan headers found at $VULKAN_INCLUDE_LOCAL${NC}"
  else
    echo -e "${YELLOW}Vulkan headers not found at $VULKAN_INCLUDE_LOCAL${NC}"
    echo -e "${YELLOW}Run build_android_gpu_backend.sh first to prepare headers${NC}"
  fi

  # Find system SPIRV headers and copy only the spirv/ tree into an isolated dir
  SPIRV_SRC=""
  for candidate in "/usr/include" "/usr/local/include" "${VULKAN_SDK:-}/include"; do
    if [ -f "$candidate/spirv/unified1/spirv.hpp" ]; then
      SPIRV_SRC="$candidate/spirv"
      break
    fi
  done
  if [ -n "$SPIRV_SRC" ]; then
    mkdir -p "$SPIRV_STAGED_DIR/spirv"
    cp -r "$SPIRV_SRC/." "$SPIRV_STAGED_DIR/spirv/"
    echo -e "${GREEN}SPIRV headers staged at $SPIRV_STAGED_DIR (source: $SPIRV_SRC)${NC}"

    # Generate a minimal SPIRV-HeadersConfig.cmake so that
    # find_package(SPIRV-Headers CONFIG REQUIRED) in ggml-vulkan/CMakeLists.txt succeeds.
    # The apt package installs headers but not CMake config files, so we create one here.
    mkdir -p "$SPIRV_CMAKE_DIR"
    cat > "$SPIRV_CMAKE_DIR/SPIRV-HeadersConfig.cmake" << SPIRVCMAKE
set(SPIRV-Headers_FOUND TRUE)
if(NOT TARGET SPIRV-Headers::SPIRV-Headers)
  add_library(SPIRV-Headers::SPIRV-Headers INTERFACE IMPORTED)
  set_target_properties(SPIRV-Headers::SPIRV-Headers PROPERTIES
    INTERFACE_INCLUDE_DIRECTORIES "${SPIRV_STAGED_DIR}")
endif()
SPIRVCMAKE
    echo -e "${GREEN}SPIRV-Headers CMake config generated at $SPIRV_CMAKE_DIR${NC}"
  else
    echo -e "${RED}SPIRV headers not found. Install with: sudo apt-get install spirv-headers${NC}"
    VULKAN_AVAILABLE=false
  fi
fi

# Define ABIs to build
if [ "$BUILD_ABI" = "all" ]; then
  ABIS=("arm64-v8a" "x86_64" "armeabi-v7a" "x86")
elif [ "$BUILD_ABI" = "arm64-v8a" ] || [ "$BUILD_ABI" = "x86_64" ] || [ "$BUILD_ABI" = "armeabi-v7a" ] || [ "$BUILD_ABI" = "x86" ]; then
  ABIS=("$BUILD_ABI")
else
  echo -e "${RED}Invalid ABI: $BUILD_ABI${NC}"
  exit 1
fi

# Build function for each ABI
build_for_abi() {
  local ABI=$1
  echo -e "${GREEN}Building GGML GPU backends for $ABI${NC}"
  
  # Set ABI-specific flags
  if [ "$ABI" = "arm64-v8a" ]; then
    ANDROID_ABI="arm64-v8a"
  elif [ "$ABI" = "x86_64" ]; then
    ANDROID_ABI="x86_64"
  elif [ "$ABI" = "armeabi-v7a" ]; then
    ANDROID_ABI="armeabi-v7a"
  elif [ "$ABI" = "x86" ]; then
    ANDROID_ABI="x86"
  fi
  
  # Skip GPU backend build for 32-bit ABIs (no reliable OpenCL/Vulkan support)
  if [ "$ANDROID_ABI" = "armeabi-v7a" ] || [ "$ANDROID_ABI" = "x86" ]; then
    echo -e "${YELLOW}Skipping GPU backend build for 32-bit ABI $ANDROID_ABI${NC}"
    mkdir -p "$PREBUILT_GPU_DIR/$ABI"
    touch "$PREBUILT_GPU_DIR/$ABI/.gpu_skipped"
    return 0
  fi
  
  # Create build directory
  BUILD_DIR="$PREBUILT_BUILD_DIR/gpu-backends-$ABI"
  if [ "$CLEAN_BUILD" = true ]; then
    rm -rf "$BUILD_DIR"
  fi
  mkdir -p "$BUILD_DIR"
  
  pushd "$BUILD_DIR"
  
  # Configure CMake for GPU backends only
  CMAKE_ARGS=(
    -DCMAKE_TOOLCHAIN_FILE="$NDK_PATH/build/cmake/android.toolchain.cmake"
    -DANDROID_ABI="$ANDROID_ABI"
    -DANDROID_PLATFORM="$ANDROID_PLATFORM"
    -DANDROID_STL=c++_shared
    -DCMAKE_BUILD_TYPE="$BUILD_TYPE"
    -DCMAKE_INSTALL_PREFIX="$BUILD_DIR/install"
    -DCMAKE_LIBRARY_OUTPUT_DIRECTORY="$BUILD_DIR/lib"
    -DBUILD_SHARED_LIBS=ON
    # No debug info, see build_android_external.sh
    -DCMAKE_SHARED_LINKER_FLAGS_RELEASE="-Wl,--strip-debug"
    -DCMAKE_MODULE_LINKER_FLAGS_RELEASE="-Wl,--strip-debug"
    -DLLAMA_BUILD_TESTS=OFF
    -DLLAMA_BUILD_EXAMPLES=OFF
    -DLLAMA_BUILD_SERVER=OFF
    -DLLAMA_BUILD_TOOLS=OFF
    -DLLAMA_BUILD_APP=OFF
    -DLLAMA_CURL=OFF
    -DGGML_BACKEND_DL=ON          # Enable dynamic loading - backends as separate .so files
    -DGGML_CPU=OFF                # Don't build CPU backend here (built in main libs)
    -DGGML_METAL=OFF
    -DGGML_CUDA=OFF
    -DGGML_HIP=OFF
    -DGGML_OPENCL=OFF             # Will be enabled conditionally
    -DGGML_VULKAN=OFF              # Will be enabled conditionally
    # Help CMake find libraries in NDK sysroot
    -DCMAKE_FIND_ROOT_PATH="$HOST_PLATFORM_DIR/sysroot"
    -DCMAKE_FIND_ROOT_PATH_MODE_LIBRARY=BOTH
    -DCMAKE_FIND_ROOT_PATH_MODE_INCLUDE=BOTH
  )
  
  # Add OpenCL if available and enabled
  GPU_CMAKE_FLAGS=()
  if [ "$BUILD_OPENCL" = true ] && [ "$OPENCL_AVAILABLE" = true ]; then
    CMAKE_ARGS+=(-DGGML_OPENCL=ON)
    # Adreno precompiled-kernel library: defaults ON. Since b13665 upstream can also fetch one for
    # Android arm64 (libadreno-opencl-kernels.so, Qualcomm license). It stays off until it is tested
    # on a phone and its license is cleared for redistribution. The source kernels
    # (GGML_OPENCL_USE_ADRENO_KERNELS, default ON) are what we ship.
    CMAKE_ARGS+=(-DGGML_OPENCL_USE_ADRENO_BIN_KERNELS=OFF)
    CMAKE_ARGS+=(-DGGML_OPENCL_ADRENO_BIN_KERNELS_FETCH=OFF)
    GPU_CMAKE_FLAGS+=(-DCL_INCLUDE_DIR="$OPENCL_INCLUDE_DIR")
    
    # Help CMake find OpenCL library in NDK sysroot (installed by build_android_gpu_backend.sh)
    # Set architecture-specific library path
    if [ "$ABI" = "arm64-v8a" ]; then
      ARCH="aarch64"
    elif [ "$ABI" = "x86_64" ]; then
      ARCH="x86_64"
    elif [ "$ABI" = "armeabi-v7a" ]; then
      ARCH="arm"
    elif [ "$ABI" = "x86" ]; then
      ARCH="i686"
    fi
    
    # Prefer the staged ICD loader in prebuilt/gpu
    OPENCL_LIB_PATH="$PREBUILT_GPU_DIR/$ABI/libOpenCL.so"
    
    if [ ! -f "$OPENCL_LIB_PATH" ]; then
      echo -e "${YELLOW}Staged libOpenCL.so missing, falling back to NDK sysroot lookup${NC}"
      OPENCL_LIB_PATH=""
      
      # First try: Direct in arch directory (older NDK structure)
      TRY_PATH="$HOST_PLATFORM_DIR/sysroot/usr/lib/$ARCH-linux-android/libOpenCL.so"
      if [ -f "$TRY_PATH" ]; then
        OPENCL_LIB_PATH="$TRY_PATH"
        echo -e "${GREEN}Found OpenCL library at: $OPENCL_LIB_PATH${NC}"
      fi
      
      # Second try: API level subdirectory (newer NDK structure)
      if [ -z "$OPENCL_LIB_PATH" ]; then
        TRY_PATH="$HOST_PLATFORM_DIR/sysroot/usr/lib/$ARCH-linux-android/$ANDROID_MIN_SDK/libOpenCL.so"
        if [ -f "$TRY_PATH" ]; then
          OPENCL_LIB_PATH="$TRY_PATH"
          echo -e "${GREEN}Found OpenCL library at: $OPENCL_LIB_PATH${NC}"
        fi
      fi
      
      # Third try: Search for any libOpenCL.so in the arch directory
      if [ -z "$OPENCL_LIB_PATH" ]; then
        FOUND_LIB=$(find "$HOST_PLATFORM_DIR/sysroot/usr/lib/$ARCH-linux-android" -name "libOpenCL.so" 2>/dev/null | head -1)
        if [ -n "$FOUND_LIB" ] && [ -f "$FOUND_LIB" ]; then
          OPENCL_LIB_PATH="$FOUND_LIB"
          echo -e "${GREEN}Found OpenCL library at: $OPENCL_LIB_PATH${NC}"
        fi
      fi
    else
      echo -e "${GREEN}Using staged libOpenCL.so for $ABI: $OPENCL_LIB_PATH${NC}"
    fi
    
    if [ -n "$OPENCL_LIB_PATH" ] && [ -f "$OPENCL_LIB_PATH" ]; then
      # Set all possible CMake variables that FindOpenCL might look for
      # FindOpenCL.cmake looks for OpenCL_LIBRARY specifically
      GPU_CMAKE_FLAGS+=(-DOpenCL_LIBRARY="$OPENCL_LIB_PATH")
      GPU_CMAKE_FLAGS+=(-DCL_LIBRARY="$OPENCL_LIB_PATH")
      GPU_CMAKE_FLAGS+=(-DOpenCL_INCLUDE_DIR="$OPENCL_INCLUDE_DIR")
      GPU_CMAKE_FLAGS+=(-DCL_INCLUDE_DIR="$OPENCL_INCLUDE_DIR")
      # Also set as cache variable to help FindOpenCL
      GPU_CMAKE_FLAGS+=(-DOpenCL_LIBRARY:FILEPATH="$OPENCL_LIB_PATH")
      echo -e "${GREEN}Configured OpenCL library: $OPENCL_LIB_PATH${NC}"
      echo -e "${GREEN}Configured OpenCL headers: $OPENCL_INCLUDE_DIR${NC}"
    else
      echo -e "${RED}ERROR: OpenCL library not found${NC}"
      echo -e "${YELLOW}Make sure build_android_gpu_backend.sh was run first to build the ICD loader${NC}"
      echo -e "${YELLOW}Searched locations:${NC}"
      echo -e "${YELLOW}  1. $PREBUILT_GPU_DIR/$ABI/libOpenCL.so${NC}"
      echo -e "${YELLOW}  2. $HOST_PLATFORM_DIR/sysroot/usr/lib/$ARCH-linux-android/libOpenCL.so${NC}"
      echo -e "${YELLOW}  3. $HOST_PLATFORM_DIR/sysroot/usr/lib/$ARCH-linux-android/$ANDROID_MIN_SDK/libOpenCL.so${NC}"
      # List what's actually in the directory
      if [ -d "$HOST_PLATFORM_DIR/sysroot/usr/lib/$ARCH-linux-android" ]; then
        echo -e "${YELLOW}Files in arch directory:${NC}"
        ls -la "$HOST_PLATFORM_DIR/sysroot/usr/lib/$ARCH-linux-android/" | head -10
      fi
      return 1
    fi
    
    echo -e "${GREEN}OpenCL backend enabled for $ABI${NC}"
  fi
  
  # Add Vulkan if available and enabled
  if [ "$BUILD_VULKAN" = true ] && [ "$VULKAN_AVAILABLE" = true ]; then
    CMAKE_ARGS+=(-DGGML_VULKAN=ON)
    CMAKE_ARGS+=(-DGGML_VULKAN_CHECK_RESULTS=OFF)
    CMAKE_ARGS+=(-DGGML_VULKAN_DEBUG=OFF)
    CMAKE_ARGS+=(-DVK_USE_PLATFORM_ANDROID_KHR=ON)
    
    # Use the headers prepared by build_android_gpu_backend.sh
    GPU_CMAKE_FLAGS+=(-DVulkan_INCLUDE_DIR="$VULKAN_INCLUDE_LOCAL")
    # Pass only the isolated spirv/ tree — never /usr/include which leaks host headers
    # into the NDK cross-compiler and breaks bits/wordsize.h resolution.
    GPU_CMAKE_FLAGS+=(-DCMAKE_CXX_FLAGS="-I${SPIRV_STAGED_DIR}")
    # Point CMake at the generated SPIRV-HeadersConfig.cmake so that
    # find_package(SPIRV-Headers CONFIG REQUIRED) in ggml-vulkan/CMakeLists.txt succeeds.
    GPU_CMAKE_FLAGS+=(-DSPIRV-Headers_DIR="$SPIRV_CMAKE_DIR")
    
    # Explicitly set Vulkan library path to use the correct API level
    # Use the highest available API level for Vulkan (vkGetPhysicalDeviceFeatures2 requires Vulkan 1.1+)
    VULKAN_LIB_PATH="$HOST_PLATFORM_DIR/sysroot/usr/lib/$ARCH-linux-android/$ANDROID_MIN_SDK/libvulkan.so"
    if [ -f "$VULKAN_LIB_PATH" ]; then
      GPU_CMAKE_FLAGS+=(-DVulkan_LIBRARY="$VULKAN_LIB_PATH")
      echo -e "${GREEN}Using Vulkan library from NDK sysroot: $VULKAN_LIB_PATH${NC}"
    else
      # Fallback: try to find any libvulkan.so in the sysroot
      VULKAN_LIB_FALLBACK=$(find "$HOST_PLATFORM_DIR/sysroot/usr/lib/$ARCH-linux-android" -name "libvulkan.so" 2>/dev/null | sort -V | tail -1)
      if [ -n "$VULKAN_LIB_FALLBACK" ] && [ -f "$VULKAN_LIB_FALLBACK" ]; then
        GPU_CMAKE_FLAGS+=(-DVulkan_LIBRARY="$VULKAN_LIB_FALLBACK")
        echo -e "${GREEN}Using Vulkan library (fallback): $VULKAN_LIB_FALLBACK${NC}"
      else
        echo -e "${YELLOW}Warning: Vulkan library not found, CMake will try to find it${NC}"
        echo -e "${YELLOW}  Searched: $VULKAN_LIB_PATH${NC}"
      fi
    fi
    
    # Find glslc
    GLSLC_PATH="$NDK_PATH/shader-tools/$HOST_TAG/glslc"
    if [ -f "$GLSLC_PATH" ] && [ -x "$GLSLC_PATH" ]; then
      GPU_CMAKE_FLAGS+=(-DVulkan_GLSLC_EXECUTABLE="$GLSLC_PATH")
    fi
    
    echo -e "${GREEN}Vulkan backend enabled for $ABI${NC}"
  fi
  
  # Configure
  echo -e "${YELLOW}Configuring CMake for $ABI...${NC}"
  cmake "$LLAMA_CPP_DIR" "${CMAKE_ARGS[@]}" "${GPU_CMAKE_FLAGS[@]}" || {
    echo -e "${RED}CMake configuration failed for $ABI${NC}"
    popd
    return 1
  }
  
  # Build only the GPU backend targets
  echo -e "${YELLOW}Building GPU backends for $ABI...${NC}"
  TARGETS=()
  if [ "$BUILD_OPENCL" = true ] && [ "$OPENCL_AVAILABLE" = true ]; then
    TARGETS+=(ggml-opencl)
  fi
  if [ "$BUILD_VULKAN" = true ] && [ "$VULKAN_AVAILABLE" = true ]; then
    TARGETS+=(ggml-vulkan)
  fi
  
  if [ ${#TARGETS[@]} -eq 0 ]; then
    echo -e "${YELLOW}No GPU backends to build for $ABI${NC}"
    popd
    return 0
  fi
  
  cmake --build . --target "${TARGETS[@]}" --config "$BUILD_TYPE" -j$(nproc) || {
    echo -e "${RED}Build failed for $ABI${NC}"
    popd
    return 1
  }
  
  # Copy built libraries to prebuilt/gpu directory
  mkdir -p "$PREBUILT_GPU_DIR/$ABI"
  
  for backend_lib in libggml-opencl.so libggml-vulkan.so; do
    if [ -f "$BUILD_DIR/bin/$backend_lib" ]; then
      cp "$BUILD_DIR/bin/$backend_lib" "$PREBUILT_GPU_DIR/$ABI/"
      echo -e "${GREEN}Copied $backend_lib to prebuilt/gpu/$ABI/${NC}"
      # Create flag files
      if [[ "$backend_lib" == "libggml-opencl.so" ]]; then
        touch "$PREBUILT_GPU_DIR/$ABI/.opencl_enabled"
      elif [[ "$backend_lib" == "libggml-vulkan.so" ]]; then
        touch "$PREBUILT_GPU_DIR/$ABI/.vulkan_enabled"
      fi
    elif [ -f "$BUILD_DIR/lib/$backend_lib" ]; then
      cp "$BUILD_DIR/lib/$backend_lib" "$PREBUILT_GPU_DIR/$ABI/"
      echo -e "${GREEN}Copied $backend_lib to prebuilt/gpu/$ABI/${NC}"
      # Create flag files
      if [[ "$backend_lib" == "libggml-opencl.so" ]]; then
        touch "$PREBUILT_GPU_DIR/$ABI/.opencl_enabled"
      elif [[ "$backend_lib" == "libggml-vulkan.so" ]]; then
        touch "$PREBUILT_GPU_DIR/$ABI/.vulkan_enabled"
      fi
    fi
  done
  
  popd
  
  echo -e "${GREEN}Successfully built GPU backends for $ABI${NC}"
  return 0
}

# Build for each ABI
BUILD_SUCCESS=true
FAILED_ABIS=()

for ABI in "${ABIS[@]}"; do
  build_for_abi "$ABI"
  if [ $? -ne 0 ]; then
    BUILD_SUCCESS=false
    FAILED_ABIS+=("$ABI")
  fi
done

# Final status
if [ "$BUILD_SUCCESS" = true ]; then
  echo -e "${GREEN}=== GGML GPU backend build complete ===${NC}"
  echo -e "${GREEN}Libraries are available in $PREBUILT_GPU_DIR${NC}"
  
  # List built libraries
  for ABI in "${ABIS[@]}"; do
    if [ -d "$PREBUILT_GPU_DIR/$ABI" ]; then
      echo -e "${GREEN}$ABI libraries:${NC}"
      ls -la "$PREBUILT_GPU_DIR/$ABI/" | grep -E "libggml-.*\.so" || echo "  (none)"
    fi
  done
  
  exit 0
else
  echo -e "${RED}Build failed for ABIs: ${FAILED_ABIS[*]}${NC}"
  exit 1
fi

