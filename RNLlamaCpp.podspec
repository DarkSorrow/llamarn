require "json"

package = JSON.parse(File.read(File.join(__dir__, "package.json")))

Pod::Spec.new do |s|
  s.name         = "RNLlamaCpp"
  s.version      = package["version"]
  s.summary      = package["description"]
  s.homepage     = package["homepage"]
  s.license      = package["license"]
  s.authors      = package["author"]

  s.platforms    = { :ios => "16.4" } # what the prebuilt llama.xcframework is built for
  s.source       = { :git => "https://github.com/novastera/llamacpp-rn.git", :tag => "#{s.version}" }
  
  # Mark as static framework to resolve CocoaPods error about mixed static/dynamic frameworks
  s.static_framework = true

  # Core React Native module files - keep iOS-specific files separate
  s.source_files = "ios/**/*.{h,m,mm}",  # iOS-specific Obj-C++ files
                   "ios/generated/*.{h,cpp,mm}",
                   # Core C++ module implementation (keep as .cpp)
                   # THIS SECTION WILL BE ADJUSTED IN THE NEXT STEP IF NEEDED BASED ON ACTUAL FILE LOCATIONS
                   "cpp/build-info.cpp", # Assuming build-info.cpp is in cpp/
                   "cpp/PureCppImpl.{h,cpp}", # Changed from LlamaCppRnModule to PureCppImpl, assuming this is current
                   "cpp/LlamaCppModel.{h,cpp}",
                   "cpp/SystemUtils.{h,cpp}", # Assuming SystemUtils is in cpp/
                   "cpp/rn-*.{hpp,cpp}", # Assuming rn-*.hpp/cpp are in cpp/
                   # llama.cpp common utilities - Assuming these are vendored or part of the XCFramework
                   # If these are compiled directly, their paths need to be relative to the podspec (e.g., "cpp/llama.cpp/common/common.{h,cpp}")
                   "cpp/llama.cpp/common/common.{h,cpp}",
                   "cpp/llama.cpp/common/fit.{h,cpp}",
                   "cpp/llama.cpp/common/log.{h,cpp}",
                   "cpp/llama.cpp/common/sampling.{h,cpp}",
                   "cpp/llama.cpp/common/chat.{h,cpp}",
                   "cpp/llama.cpp/common/chat-tts-norm.{h,cpp}",
                   "cpp/llama.cpp/common/chat-auto-parser.h",
                   "cpp/llama.cpp/common/chat-auto-parser-generator.cpp",
                   "cpp/llama.cpp/common/chat-auto-parser-helpers.{h,cpp}",
                   "cpp/llama.cpp/common/chat-diff-analyzer.cpp",
                   "cpp/llama.cpp/common/chat-peg-parser.{h,cpp}",
                   "cpp/llama.cpp/common/peg-parser.{h,cpp}",
                   "cpp/llama.cpp/common/reasoning-budget.{h,cpp}",
                   "cpp/llama.cpp/common/debug.{h,cpp}",
                   "cpp/llama.cpp/common/unicode.{h,cpp}",
                   "cpp/llama.cpp/common/json.{h,cpp}",
                   "cpp/llama.cpp/common/trie.{h,cpp}",
                   "cpp/llama.cpp/common/ngram-cache.{h,cpp}",
                   "cpp/llama.cpp/common/ngram-map.{h,cpp}",
                   "cpp/llama.cpp/common/ngram-mod.{h,cpp}",
                   "cpp/llama.cpp/common/json-schema.{h,cpp}",
                   "cpp/llama.cpp/common/json-schema-to-grammar.{h,cpp}",
                   "cpp/llama.cpp/common/parsers/*.{h,cpp}",
                   "cpp/llama.cpp/common/speculative.{h,cpp}",
                   "cpp/llama.cpp/common/llguidance.{h,cpp}",
                   "cpp/llama.cpp/common/*.hpp",
                   "cpp/llama.cpp/common/jinja/*.cpp",
                   "cpp/llama.cpp/vendor/nlohmann/*.hpp",
                   "cpp/llama.cpp/vendor/hash/hash.cpp",
                   "cpp/llama.cpp/vendor/hash/sha256/sha256.c",
                   # Image decoding for mtmd-helper.cpp. wuffs-v0.4-impl.c includes wuffs-v0.4.c,
                   # so that file must not be listed (it stays available through preserve_paths).
                   "cpp/llama.cpp/vendor/wuffs/wuffs-image.{h,c}",
                   "cpp/llama.cpp/vendor/wuffs/wuffs-config.h",
                   "cpp/llama.cpp/vendor/wuffs/wuffs-v0.4-impl.c",
                   # MTMD Multimodal Toolkit
                   "cpp/llama.cpp/tools/mtmd/mtmd.{h,cpp}",
                   "cpp/llama.cpp/tools/mtmd/mtmd-graph.{h,cpp}",
                   "cpp/llama.cpp/tools/mtmd/mtmd-model.{h,cpp}",
                   "cpp/llama.cpp/tools/mtmd/mtmd-subcontext.{h,cpp}",
                   "cpp/llama.cpp/tools/mtmd/mtmd-impl.h",
                   "cpp/llama.cpp/tools/mtmd/mtmd-helper.{h,cpp}",
                   "cpp/llama.cpp/tools/mtmd/mtmd-audio.h",
                   # mtmd-audio.cpp uses `constexpr bool DEBUG = false;` which conflicts with
                   # Xcode's -DDEBUG=1 macro. Use a wrapper that #undef's DEBUG first.
                   "cpp/rn-mtmd-audio-wrap.cpp",
                   "cpp/llama.cpp/tools/mtmd/mtmd-image.{h,cpp}",
                   "cpp/llama.cpp/tools/mtmd/mtmd-helper-common.h",
                   "cpp/llama.cpp/tools/mtmd/mtmd-helper-impl.h",
                   "cpp/llama.cpp/tools/mtmd/mtmd-internal.h",
                   "cpp/llama.cpp/tools/mtmd/models/*.{h,cpp}",
                   # Our multimodal bridge helpers
                   "cpp/rn-multimodal.{h,cpp}"
  
  # Include all necessary headers for compilation
  s.preserve_paths = "ios/include/**/*.h",
                     "ios/libs/**/*", 
                     "cpp/**/*"
  
  # Use the prebuilt framework
  # Note: If framework is not present, it should be downloaded via setup script
  # The framework URL: https://github.com/ggerganov/llama.cpp/releases/download/{TAG}/llama-{TAG}-xcframework.zip
  s.vendored_frameworks = "ios/libs/llama.xcframework"

  # Compiler settings
  s.pod_target_xcconfig = {
    "HEADER_SEARCH_PATHS" => "\"$(PODS_TARGET_SRCROOT)/ios/include\" \"$(PODS_TARGET_SRCROOT)/cpp\" \"$(PODS_TARGET_SRCROOT)/ios/generated/RNLlamaCppSpec\" \"$(PODS_TARGET_SRCROOT)/ios/generated\" \"$(PODS_TARGET_SRCROOT)/cpp/llama.cpp\" \"$(PODS_TARGET_SRCROOT)/cpp/llama.cpp/include\" \"$(PODS_TARGET_SRCROOT)/cpp/llama.cpp/ggml/include\" \"$(PODS_TARGET_SRCROOT)/cpp/llama.cpp/common\" \"$(PODS_TARGET_SRCROOT)/cpp/llama.cpp/vendor\" \"$(PODS_TARGET_SRCROOT)/cpp/llama.cpp/vendor/hash\" \"$(PODS_TARGET_SRCROOT)/cpp/llama.cpp/tools/mtmd\" \"$(PODS_ROOT)/Headers/Public/React-bridging\" \"$(PODS_ROOT)/Headers/Public/React\"",
    "CLANG_ENABLE_MODULES" => "NO",
    # USE_HEADERMAP=NO: Xcode's hmap system maps "ggml.h" to the xcframework Headers path (since the
    # xcframework is a vendored_framework and its headers land in all-target-headers.hmap). But
    # ggml-cpp.h finds ggml.h via current-directory search (same directory as ggml-cpp.h itself),
    # resolving to the source-tree path. Two different physical paths → #pragma once cannot
    # deduplicate → "redefinition of ggml_status" errors. Disabling hmaps forces ALL includes
    # through HEADER_SEARCH_PATHS with consistent current-dir-first resolution.
    "USE_HEADERMAP" => "NO",
    # -fno-implicit-module-maps: The xcframework ships with a module.modulemap that exports ggml.h.
    # Clang finds this map via the -F framework search path (implicit module map discovery), redirecting
    # "#include ggml.h" to the xcframework Headers path. But ggml-cpp.h then re-includes ggml.h via
    # HEADER_SEARCH_PATHS at the source-tree path — two different physical paths, so #pragma once
    # cannot deduplicate → "redefinition of ggml_status/ggml_type/..." errors.
    # This flag prevents implicit discovery of module maps from -F directories, leaving all ggml.h
    # includes to resolve through HEADER_SEARCH_PATHS only (one canonical path, #pragma once works).
    # Explicit -fmodule-map-file= flags from React Native pods are unaffected.
    "OTHER_CPLUSPLUSFLAGS" => "-DFOLLY_NO_CONFIG -DFOLLY_MOBILE=1 -DFOLLY_USE_LIBCPP=1 -DFOLLY_CFG_NO_COROUTINES=1 -DLLAMA_METAL -DRCT_NEW_ARCH_ENABLED=1 -DFBJSRT_EXPORTED=1 -fno-implicit-module-maps",
    "CLANG_CXX_LANGUAGE_STANDARD" => "c++20",
    "GCC_OPTIMIZATION_LEVEL" => "3", # Maximum optimization
    "SWIFT_OPTIMIZATION_LEVEL" => "-O",
    "ENABLE_BITCODE" => "NO",
    "DEFINES_MODULE" => "YES",
    "OTHER_LDFLAGS" => "$(inherited) -framework Accelerate -framework Foundation -framework Metal -framework MetalKit -framework CoreGraphics -framework ImageIO",
    # These preprocessor macros ensure TurboModule registration works correctly
    "GCC_PREPROCESSOR_DEFINITIONS" => ["$(inherited)", "RCT_NEW_ARCH_ENABLED=1", 
                                       "__STDC_FORMAT_MACROS=1", # For format macros in C++
                                       "LLAMA_SHARED=1"]         # For llama shared symbols
  }

  # Add user_target_xcconfig to propagate linker flags and fix framework issues
  s.user_target_xcconfig = {
    "OTHER_LDFLAGS" => "$(inherited) -framework Accelerate -framework Foundation -framework Metal -framework MetalKit -framework CoreGraphics -framework ImageIO",
    "FRAMEWORK_SEARCH_PATHS" => "$(inherited) $(PLATFORM_DIR)/Developer/Library/Frameworks"
  }

  # Install dependencies for Turbo Modules
  install_modules_dependencies(s)
end
