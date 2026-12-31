cmake_minimum_required(VERSION 3.20)
project(rn_bridge_tests CXX C)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(RN_CPP_DIR   "${CMAKE_CURRENT_SOURCE_DIR}/..")
set(RN_LLAMA_DIR "${RN_CPP_DIR}/llama.cpp")

set(LLAMA_BUILD_COMMON   OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_MTMD     OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS    OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS    OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER   OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP      OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL        OFF CACHE BOOL "" FORCE)
set(GGML_METAL           OFF CACHE BOOL "Turn on for rn_bench with GPU layers")
set(GGML_NATIVE          ON  CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS    OFF CACHE BOOL "" FORCE)

if (ANDROID)
    # On a phone, measure the libraries we ship. The program loads the backends from its own folder.
    set(RN_JNI_LIBS "${RN_CPP_DIR}/../android/src/main/jniLibs/${ANDROID_ABI}")
    foreach(lib ggml-base ggml llama)
        add_library(${lib} SHARED IMPORTED GLOBAL)
        set_target_properties(${lib} PROPERTIES
            IMPORTED_LOCATION "${RN_JNI_LIBS}/lib${lib}.so"
            INTERFACE_INCLUDE_DIRECTORIES "${RN_LLAMA_DIR}/include;${RN_LLAMA_DIR}/ggml/include"
        )
    endforeach()
    target_link_libraries(llama INTERFACE ggml ggml-base)
    add_compile_definitions(GGML_BACKEND_DL=1)
else()
    add_subdirectory(${RN_LLAMA_DIR} llama.cpp-build EXCLUDE_FROM_ALL)
endif()

# Same common/mtmd source list as the Android build, so a missing source fails here first.
set(LLAMA_CPP_DIR ${RN_LLAMA_DIR})
include(${RN_CPP_DIR}/rn-common-sources.cmake)

add_library(rn_common STATIC ${RN_COMMON_SOURCES} ${RN_CPP_DIR}/build-info.cpp)
target_include_directories(rn_common PUBLIC
    ${RN_LLAMA_DIR}/common
    ${RN_LLAMA_DIR}/vendor
)
target_link_libraries(rn_common PUBLIC llama)

add_library(rn_mtmd STATIC ${RN_MTMD_SOURCES})
target_include_directories(rn_mtmd PUBLIC ${RN_LLAMA_DIR}/tools/mtmd)
target_include_directories(rn_mtmd PRIVATE
    ${RN_LLAMA_DIR}/vendor/hash
    ${RN_LLAMA_DIR}/src
)
target_link_libraries(rn_mtmd PUBLIC rn_common llama)

option(RN_TESTS_WITH_BRIDGE "compile rn-completion.cpp into the tests" ON)

set(RN_TEST_SOURCES
    main.cpp
    fixtures.cpp
    test-smoke.cpp
    test-tokenize.cpp
    test-kv.cpp
)

if (RN_TESTS_WITH_BRIDGE)
    list(APPEND RN_TEST_SOURCES
        test-chat-session.cpp
        test-completion.cpp
        test-device.cpp
        test-file.cpp
        test-camera.cpp
        test-image.cpp
        test-speculative.cpp
        ${RN_CPP_DIR}/rn-completion.cpp
        ${RN_CPP_DIR}/rn-device.cpp
        ${RN_CPP_DIR}/rn-file.cpp
        ${RN_CPP_DIR}/rn-multimodal.cpp
        ${RN_CPP_DIR}/rn-photo.cpp
        ${RN_CPP_DIR}/rn-speculative.cpp
        ${RN_CPP_DIR}/rn-transcribe.cpp
    )
endif()

add_executable(rn_bridge_tests ${RN_TEST_SOURCES})
target_include_directories(rn_bridge_tests PRIVATE
    ${RN_CPP_DIR}
    ${RN_LLAMA_DIR}/common
    ${RN_LLAMA_DIR}/vendor
    ${RN_LLAMA_DIR}/tools/mtmd
)
target_compile_definitions(rn_bridge_tests PRIVATE
    RN_TEST_ROOT="${RN_LLAMA_DIR}"
    $<$<BOOL:${RN_TESTS_WITH_BRIDGE}>:RN_TESTS_WITH_BRIDGE=1>
)
if (GGML_METAL)
    # Run the iPhone check of the GPU on this Mac too.
    target_compile_definitions(rn_bridge_tests PRIVATE RN_HOST_METAL=1)
endif()
target_link_libraries(rn_bridge_tests PRIVATE rn_mtmd rn_common llama)
if (APPLE)
    target_link_libraries(rn_bridge_tests PRIVATE "-framework CoreVideo" "-framework CoreFoundation"
        "-framework CoreGraphics" "-framework ImageIO")
endif()

# The Turbo Module itself, called from JavaScript. React Native's sources come from node_modules, the JS
# engine and folly's headers from the example app's pods; without them these tests are left out.
set(RN_REACT_COMMON "${RN_CPP_DIR}/../node_modules/react-native/ReactCommon")
set(RN_PODS         "${RN_CPP_DIR}/../example/ios/Pods")
set(RN_CODEGEN      "${RN_CPP_DIR}/../ios/generated/ReactCodegen")
set(RN_HERMES       "${RN_PODS}/hermes-engine/destroot")
set(RN_HERMES_LIB   "${RN_HERMES}/Library/Frameworks/macosx")
if (APPLE AND RN_TESTS_WITH_BRIDGE AND EXISTS "${RN_HERMES_LIB}/hermesvm.framework"
        AND EXISTS "${RN_CODEGEN}/RNLlamaCppSpecJSI.h" AND EXISTS "${RN_REACT_COMMON}/react/bridging")
    set(RN_TESTS_WITH_JS ON)
else()
    set(RN_TESTS_WITH_JS OFF)
endif()
message(STATUS "Turbo Module tests: ${RN_TESTS_WITH_JS} (need `pod install` in example/ios)")

if (RN_TESTS_WITH_JS)
    target_sources(rn_bridge_tests PRIVATE
        js-host.cpp
        test-js-model.cpp
        test-js-perf.cpp
        test-js-transcribe.cpp
        ${RN_CPP_DIR}/PureCppImpl.cpp
        ${RN_CPP_DIR}/LlamaCppModel.cpp
        ${RN_CPP_DIR}/SystemUtils.cpp
        ${RN_REACT_COMMON}/react/nativemodule/core/ReactCommon/TurboModule.cpp
        ${RN_REACT_COMMON}/react/bridging/LongLivedObject.cpp
    )
    target_include_directories(rn_bridge_tests SYSTEM PRIVATE
        ${RN_HERMES}/include
        ${RN_REACT_COMMON}
        ${RN_REACT_COMMON}/callinvoker
        ${RN_REACT_COMMON}/react/nativemodule/core
        ${RN_PODS}/ReactNativeDependencies/Headers
        ${RN_CODEGEN}
    )
    target_compile_definitions(rn_bridge_tests PRIVATE FOLLY_NO_CONFIG=1 FOLLY_MOBILE=1 FOLLY_USE_LIBCPP=1
        FOLLY_CFG_NO_COROUTINES=1 FOLLY_HAVE_CLOCK_GETTIME=1)
    target_link_libraries(rn_bridge_tests PRIVATE "${RN_HERMES_LIB}/hermesvm.framework")
    target_link_options(rn_bridge_tests PRIVATE -Wl,-dead_strip)
    set_target_properties(rn_bridge_tests PROPERTIES BUILD_RPATH "${RN_HERMES_LIB}")
endif()

# Speed, CPU time and memory of the bridge on a real model. See scripts/bench_native_host.sh.
if (RN_TESTS_WITH_BRIDGE)
    add_executable(rn_bench EXCLUDE_FROM_ALL
        bench.cpp
        fixtures.cpp
        ${RN_CPP_DIR}/rn-completion.cpp
        ${RN_CPP_DIR}/rn-device.cpp
        ${RN_CPP_DIR}/rn-file.cpp
        ${RN_CPP_DIR}/rn-multimodal.cpp
        ${RN_CPP_DIR}/rn-photo.cpp
        ${RN_CPP_DIR}/rn-speculative.cpp
        ${RN_CPP_DIR}/rn-transcribe.cpp
    )
    target_include_directories(rn_bench PRIVATE
        $<TARGET_PROPERTY:rn_bridge_tests,INCLUDE_DIRECTORIES>)
    target_compile_definitions(rn_bench PRIVATE
        $<TARGET_PROPERTY:rn_bridge_tests,COMPILE_DEFINITIONS>)
    target_link_libraries(rn_bench PRIVATE rn_mtmd rn_common llama)
    if (APPLE)
        target_link_libraries(rn_bench PRIVATE "-framework CoreVideo" "-framework CoreFoundation"
        "-framework CoreGraphics" "-framework ImageIO")
    endif()
endif()

enable_testing()
add_test(NAME rn_bridge_tests COMMAND rn_bridge_tests)
