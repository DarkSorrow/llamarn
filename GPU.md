# GPU guide

Which processor a phone uses, why, and what to do when it is not the one you expect. Your app has nothing to choose: pass `optimalGpuLayers` from `loadLlamaModelInfo` on to `initLlama` as `n_gpu_layers`, or use `n_gpu_layers: -1`.

All numbers are for llama.cpp b13665 and Qwen3.5-0.8B Q4_K_M, in tokens per second, unless they say otherwise.

## What runs on which phone

### Android

| GPU | Runs on | Why |
| --- | --- | --- |
| Adreno 830, 840, 850 (Snapdragon 8 Elite and newer) | OpenCL | Reads prompts more than twice as fast as the CPU and writes as fast |
| Adreno 740, 750 | CPU | OpenCL writes slower than the CPU here, and on some of these phones it closes the app |
| Adreno 730 | CPU | [OpenCL is slower](https://github.com/donfuldauer/kggml/issues/245) |
| Adreno 6xx and older | CPU | On some of them the driver cannot compile the kernels, and that closes the app |
| Adreno 710, 720, 722, 732, 735, 810, … | CPU | No published numbers yet |
| Mali, all | CPU | Vulkan is slower and takes twice the memory, also with [the Mali workaround](https://github.com/ggml-org/llama.cpp/issues/30006). It saves 15 to 20 % battery on a long first prompt, but follow-up turns start 4 times later (Pixel 8 Pro, G715) |
| PowerVR, Xclipse, unknown, emulator | CPU | Wrong results or no numbers |
| Any phone with a 32-bit app | CPU | GPU libraries are built for 64-bit only |

The table is `rn_pick_gpu_backends()` in [cpp/rn-device.cpp](cpp/rn-device.cpp). Measured on real phones, prompt / reply:

| Phone | GPU | CPU | OpenCL |
| --- | --- | --- | --- |
| Galaxy S26 Ultra | Adreno 840 | 390 / 66 | 1074 / 71 |
| Galaxy S25 | Adreno 830 | 454 / 66 | 961 / 64 |
| OnePlus 13R | Adreno 750 | 294 / 55 | 450 / 28 |
| OnePlus 12R | Adreno 740 | 219 / 37 | 151 / 24 |
| Galaxy S24 Ultra | Adreno 750 | 358 / 48 | closes the app |

### iPhone

| iPhone | Runs on |
| --- | --- |
| A14 and newer (iPhone 12, SE 3 and later) | Metal, every layer that fits in memory |
| A11 to A13 (iPhone 8 to 11, SE 2) | The two fast CPU cores: llama.cpp's fast Metal kernels need an A14 |
| Simulator | CPU |

Measured on real iPhones, prompt / reply: iPhone 12 240 / 39, iPhone 13 363 / 41, iPhone 16 401 / 65, iPhone 17 Pro Max 586 / 99. iOS below 16.4 is not supported.

## What happens at the first start

**Android with OpenCL.** The phone compiles the GPU kernels once, which takes 21 to 26 s. The library does that in the background. Until it is done, `loadLlamaModelInfo` returns `gpuSupported: true` with `optimalGpuLayers: 0`, and a model loaded meanwhile runs on the CPU. After that a load takes about 2 s, and 4 to 5 s the first time a model runs on the GPU. So call `loadLlamaModelInfo` before every load and do not store its GPU values.

**iPhone.** Nothing to wait for. The Metal kernels are compiled when the framework is built. They are built for iOS 16.4, which has no BF16: BF16 tensors run on the CPU, so use Q8_0 or F16 image parts.

**Each phone is examined once, not on every load.** The GPU's name, what a model file contains and how much GPU memory it needs are kept in `rnllama-notes`, a small text file in the app's cache folder. A system update or a new library version clears it, and a changed model file is measured again. Free memory is never remembered. `loadLlamaModelInfo` and `initLlama` together:

| | First load | Every later load |
| --- | --- | --- |
| Pixel 8 Pro, CPU | about 2.6 s | about 1.9 s |
| Mac M1 Pro, Metal | about 0.9 s | about 0.4 s |

Most of the 1.9 s is llama.cpp rearranging the weights for the CPU. Without it the model loads in 0.5 s, but reads prompts half as fast.

## When something goes wrong

| What | What the app gets |
| --- | --- |
| The model does not fit in GPU memory | Fewer layers on the GPU, or 0. It runs on the CPU for the rest |
| The GPU library or driver is missing | The CPU, `gpuSupported: false` |
| Loading on the GPU fails | Another try with half the layers, then the CPU |
| The GPU gives unusable numbers (Android) | The CPU. The first time a model runs on a GPU, it has to decode one full prompt chunk correctly |
| The GPU driver closes the app | No code can catch that. After two such starts in a row the phone uses the CPU, until the system or the library is updated or a week has passed |
| The model file is missing, damaged or cut off | `loadLlamaModelInfo` and `initLlama` reject with the reason, for example `Failed to load model from file: …: invalid magic characters: '<htm', expected 'GGUF'` |

A phone that runs out of memory closes the app without a message, on every platform. The library therefore plans with the memory that is free at that moment and keeps a reserve. Free the previous model with `release()` before loading another.

To see which GPU was refused and why on Android: `adb logcat -s RNLlamaCpp`.

To rule the GPU out, load with `n_gpu_layers: 0`. It then uses no GPU memory at all.

## Why the Snapdragon NPU is not used

llama.cpp can use the NPU through its Hexagon library. We neither use nor ship it yet. It is by far the fastest, and four of five phones worked reliably, with slightly more wrong answers than the CPU (16 against 10 of 192). Each phone got 48 short questions, ten times over five loads:

| Phone | NPU | CPU: prompt / reply | NPU: prompt / reply | Wrong of 48: CPU, NPU |
| --- | --- | --- | --- | --- |
| Galaxy S26 Ultra | v81 | 323 / 60 | 3360 / 87 | 3, 3 |
| Galaxy S25 Ultra | v79 | 337 / 65 | 3000 / 90 | 2, 4 |
| Galaxy S24 Ultra | v75 | 281 / 48 | 2310 / 70 | 2, 5 |
| Galaxy S23 | v73 | 199 / 39 | 1880 / 66 | 3, 4 |
| OnePlus 12R | v73 | 217 / 47 | 570 / 48, then 123 | 3, 4. Did not finish: the second load took 17 s |

The four Galaxy phones gave the same answers every time, without a hang. The wrong ones were ordinary mistakes of a small model, such as "2 + 3 = 1", not nonsense. What is still missing:

- **The OnePlus 12R.** It got slower and slower here, and in an earlier test it gave a nonsense answer. v73 chips have [several](https://github.com/ggml-org/llama.cpp/issues/31645) [open](https://github.com/ggml-org/llama.cpp/issues/33009) [reports](https://github.com/ggml-org/llama.cpp/issues/29473) of wrong answers.
- **Battery.** It [keeps the NPU awake](https://github.com/ggml-org/llama.cpp/issues/35320) for as long as a model is loaded. Not measured yet.
- **Pictures, speech, long prompts and larger models** were not tested on it. Qwen3.5 can hit [a bug in ggml's scheduler](https://github.com/ggml-org/llama.cpp/issues/32994) on newer chips; the fix, [PR #33496](https://github.com/ggml-org/llama.cpp/pull/33496), is still open.

To try it: add `"hexagon"` in `rn_pick_gpu_backends()`, build the libraries on Intel Linux with `scripts/build_android_external.sh --abi=arm64-v8a --hexagon`, and compare the answers with the CPU's over many runs, not only the speed. To ship it, put the SDK download back in `ci.yml` (it was there until b13665) and remove the check that refuses the NPU libraries. It also needs [extracted libraries](docs/CONFIGURATION.md#hexagon-packaging).

## OpenCL kernels that close the app

Three kernels of b13665 end the process on some Snapdragon phones. We do not change llama.cpp, so the library avoids them:

| Kernel | Phone | What happens | What we do |
| --- | --- | --- | --- |
| `kernel_gemv_noshuffle_q6_K_f32_tiled` | Adreno 830 | Starts 256 work items where the driver allows 192 (error -54). [PR #31485](https://github.com/ggml-org/llama.cpp/pull/31485) fixes the same mistake in the kernel next to it | `GGML_OPENCL_Q6K_GEMV_TILED=0`, set by `rn_opencl_switches()` |
| `kernel_gemv_noshuffle_q4_k_f32` | Adreno 750, OnePlus 13R | The GPU stops responding and Qualcomm's driver exits the app | No OpenCL. `GGML_OPENCL_Q4K_GEMV_WIDE=0` avoids it, but replies stay slower than on the CPU |
| `kernel_conv_3d` | Adreno 750 with compiler E031.42, Galaxy S24 Ultra on Android 14 | Does not compile (error -6). New in b13665, no language model uses it, but all kernels are compiled at the start | No OpenCL |

Check them again after every llama.cpp update.

## Your app's manifest and packaging

Since Android 12 an app can only open a system library that its manifest asks for. The library's own manifest does that and your build merges it, so there is nothing to add. To check a built APK: `aapt2 dump xmltree --file AndroidManifest.xml app.apk | grep -A2 uses-native-library`. It has to list these three, inside `<application>`:

```xml
<uses-native-library android:name="libcdsprpc.so" android:required="false" />
<uses-native-library android:name="libOpenCL.so" android:required="false" />
<uses-native-library android:name="libvulkan.so" android:required="false" />
```

## What the package contains

Prebuilt libraries in `android/src/main/jniLibs/<abi>/`, loaded when the app runs:

| Library | For |
| --- | --- |
| `libllama.so`, `libggml.so`, `libggml-base.so` | Every phone |
| `libggml-cpu-android_armv8.0_1.so` to `armv9.2_2.so` (arm64), `libggml-cpu.so` (others) | The CPU. The best one for the processor is picked |
| `libggml-opencl.so` | Adreno GPUs, 64-bit only |
| `libggml-vulkan.so` | Never loaded by the library. Kept for measuring phones |

`libOpenCL.so`, `libvulkan.so` and `libcdsprpc.so` belong to the phone. We never ship them, and the CI fails if one gets in. The same goes for the NPU libraries (`libggml-hexagon.so`, `libggml-htp-v*.so`).

How they are built, in this order (the CI does the same, see [ci.yml](.github/workflows/ci.yml)):

1. `scripts/build_android_gpu_backend.sh` fetches the OpenCL and Vulkan headers and builds an OpenCL loader that is used for linking only.
2. `scripts/build_android_ggml_gpu_backends.sh` builds the OpenCL and Vulkan libraries.
3. `scripts/build_android_external.sh` builds everything else and copies all of it to `jniLibs`. `--hexagon` adds the NPU libraries, which the CI does not do. Qualcomm's SDK is for Intel Linux only, so a Mac cannot build them.
4. `scripts/check_android_symbols.sh` fails when a library needs a processor, a C++ runtime or an Android version that some phones do not have. It also fails when a library carries debug info.

For iOS, `scripts/build_apple_external.sh` builds `llama.xcframework` with the compiled Metal kernels. It needs Apple's Metal compiler: `xcodebuild -downloadComponent MetalToolchain`.

WebGPU is not built. On Android it runs on top of Vulkan, and on a Pixel 8 Pro it did not finish in 200 s a task the CPU does in 30 to 45 s.

## Measuring a phone

Emulators and simulators only show that the CPU path works. To add a phone to the table, measure it on the real one.

**Connected by USB:** `scripts/bench_android_device.sh <adb serial> --device GPUOpenCL --ngl 25`, then the same with `--ngl 0 --threads 0 --cpu-only`.

**At BrowserStack:**

1. Put `bs_username=` and `bs_key=` in `.env`, and a model in `example/android/app/src/main/assets`.
2. In `example/android`, build with `./gradlew app:assembleRelease -PreactNativeArchitectures=arm64-v8a`.
3. Upload the APK to App Automate and run `perf/run.py browserstack <app id> "Samsung Galaxy S25:15.0"`.

What is measured before every release, and the other ways to run it: [perf/README.md](perf/README.md).

## References

- [llama.cpp OpenCL](https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/OPENCL.md)
- [llama.cpp on Snapdragon](https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/snapdragon/README.md)
- [llama.cpp on Android](https://github.com/ggml-org/llama.cpp/blob/master/docs/android.md)
- [Published iPhone results](https://github.com/ggml-org/llama.cpp/discussions/4508)
