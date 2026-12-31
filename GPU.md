# GPU guide

Which processor a phone uses, why, and what to do when it is not the one you expect. Your app has nothing to choose: pass `optimalGpuLayers` from `loadLlamaModelInfo` on to `initLlama` as `n_gpu_layers`, or use `n_gpu_layers: -1`.

All numbers are for Qwen3.5-0.8B, in tokens per second. The tables say which llama.cpp version they were measured with.

## What runs on which phone

### Android

| GPU | Runs on | Why |
| --- | --- | --- |
| Adreno 830, 840, 850 (Snapdragon 8 Elite and newer) | NPU, else OpenCL | The NPU is the fastest at everything. OpenCL is used when the NPU does not open: it reads prompts more than twice as fast as the CPU and writes as fast |
| Adreno 750 (Snapdragon 8 Gen 3) | NPU, else CPU | OpenCL writes slower than the CPU here, and on some of these phones it closes the app |
| Adreno 740 (Snapdragon 8 Gen 2) | CPU | OpenCL writes slower than the CPU, and [the NPU](#the-snapdragon-npu) was not reliable on every phone |
| Adreno 730 | CPU | [OpenCL is slower](https://github.com/donfuldauer/kggml/issues/245) |
| Adreno 6xx and older | CPU | On some of them the driver cannot compile the kernels, and that closes the app |
| Adreno 710, 720, 722, 732, 735, 810, … | CPU | No published numbers yet |
| Mali, all | CPU | Vulkan is slower and takes twice the memory, also with [the Mali workaround](https://github.com/ggml-org/llama.cpp/issues/30006). It saves 15 to 20 % battery on a long first prompt, but follow-up turns start 4 times later (Pixel 8 Pro, G715) |
| PowerVR, Xclipse, unknown, emulator | CPU | Wrong results or no numbers |
| Any phone with a 32-bit app | CPU | GPU libraries are built for 64-bit only |

The table is `rn_pick_gpu_backends()` in [cpp/rn-device.cpp](cpp/rn-device.cpp). Measured on real phones with b13665 and Q4_K_M, prompt / reply:

| Phone | GPU | CPU | OpenCL |
| --- | --- | --- | --- |
| Galaxy S26 Ultra | Adreno 840 | 390 / 66 | 1074 / 71 |
| Galaxy S25 | Adreno 830 | 454 / 66 | 961 / 64 |
| OnePlus 13R | Adreno 750 | 294 / 55 | 450 / 28 |
| OnePlus 12R | Adreno 740 | 219 / 37 | 151 / 24 |
| Galaxy S24 Ultra | Adreno 750 | 358 / 48 | closes the app |

Cheaper phones run on the CPU. Phone check with Q4_0, the first four with b13713, the other two with b13710, before the limit of 256 tokens for a picture:

| Phone | Reads / writes | First word about a picture | Speech, times real time |
| --- | --- | --- | --- |
| Galaxy A53 (Exynos 1280) | 78 / 16 | 7.8 s | 3.2 |
| Galaxy A15 | 71 / 15 | 9.0 s | 3.1 |
| Galaxy M32 5G (Dimensity 720) | 66 / 15 | 9.4 s | 2.9 |
| Galaxy A06 | 55 / 10 | 16.2 s | 1.7 |
| Moto G71 5G (Snapdragon 695) | 84 / 18 | 9.2 s | 3.6 |
| Huawei Nova 11 SE (Snapdragon 680) | 51 / 10 | 15.1 s | 1.6 |

### iPhone

| iPhone | Runs on |
| --- | --- |
| A14 and newer (iPhone 12, SE 3 and later) | Metal, every layer that fits in memory |
| A11 to A13 (iPhone 8 to 11, SE 2) | The two fast CPU cores: llama.cpp's fast Metal kernels need an A14 |
| Simulator | CPU |

Measured on real iPhones with b13710 and Q4_0, prompt / reply: iPhone 12 429 / 43, iPhone 15 842 / 61. The first answer after the app starts reads at about half that speed, while Metal gets ready: the first word comes after 1.7 instead of 0.9 s on an iPhone 12, and after 1.2 instead of 0.5 s on an iPhone 15. Older numbers, with b13665 and Q4_K_M: iPhone 13 363 / 41, iPhone 16 401 / 65, iPhone 17 Pro Max 586 / 99. iOS below 16.4 is not supported.

## What happens at the first start

**Android with the NPU.** Nothing to wait for.

**Android with OpenCL** (Snapdragon 8 Elite and newer when the NPU does not open). The phone compiles the GPU kernels once, which takes 21 to 26 s. The library does that in the background. Until it is done, `loadLlamaModelInfo` returns `gpuSupported: true` with `optimalGpuLayers: 0`, and a model loaded meanwhile runs on the CPU. After that a load takes about 2 s, and 4 to 5 s the first time a model runs on the GPU. So call `loadLlamaModelInfo` before every load and do not store its GPU values.

**iPhone.** Nothing to wait for. The Metal kernels are compiled when the framework is built. They are built for iOS 16.4, which has no BF16: BF16 tensors run on the CPU, so use Q8_0 or F16 image parts.

**Each phone is examined once, not on every load.** The GPU's name, what a model file contains and how much GPU memory it needs are kept in `rnllama-notes`, a small text file in the app's cache folder. A system update or a new library version clears it, and a changed model file is measured again. Free memory is never remembered. `loadLlamaModelInfo` and `initLlama` together:

| | First load | Every later load |
| --- | --- | --- |
| Pixel 8 Pro, CPU | about 2.6 s | about 1.9 s |
| Mac M1 Pro, Metal | about 0.9 s | about 0.4 s |

Most of the 1.9 s is llama.cpp rearranging the weights for the CPU. Without it the model loads in 0.5 s, but reads prompts half as fast.

**Phones with 4 GB and the CPU.** The rearranged weights are a copy that the system cannot drop, so the library only makes it when 512 MB stay free besides the model, or 12 % of the phone's memory when that is more: about 1 GB for Qwen3.5-0.8B. With less, the model runs from its file, about 40 % slower. The log then says `little free memory`. On a Galaxy Tab A9 Plus with 4 GB the copy fits, and a chat of 17 messages takes 166 s instead of 239 s. So release a model you do not need, and wait for `await model.release()` before you load the next one.

## When something goes wrong

| What | What the app gets |
| --- | --- |
| The model does not fit in GPU memory | Fewer layers on the GPU, or 0. It runs on the CPU for the rest |
| The NPU does not open | OpenCL on Adreno 830 and newer, otherwise the CPU |
| The GPU library or driver is missing | The CPU, `gpuSupported: false` |
| Loading on the GPU fails | Another try with half the layers, then the CPU |
| The GPU gives unusable numbers (Android) | The CPU. The first time a model runs on a GPU, it has to decode a full prompt chunk and one of 3 tokens correctly |
| Metal cannot decode after loading (iPhone), mostly for lack of memory | Another try with half the layers, then the CPU. Checked with one token at every load |
| The GPU driver closes the app | No code can catch that. After two such starts in a row the phone uses the CPU, until the system or the library is updated or a week has passed |
| The model file is missing, damaged or cut off | `loadLlamaModelInfo` and `initLlama` reject with the reason, for example `Failed to load model from file: …: invalid magic characters: '<htm', expected 'GGUF'` |

A phone that runs out of memory closes the app without a message, on every platform. The library therefore plans with the memory that is free at that moment and keeps a reserve. Free the previous model with `release()` before loading another.

What a model really runs on after all this is in `model.backend`, `model.n_gpu_layers` and `model.n_threads`.

To see which GPU was refused and why on Android: `adb logcat -s RNLlamaCpp`.

To rule the GPU out, load with `n_gpu_layers: 0`. It then uses no GPU memory at all.

## The Snapdragon NPU

The NPU is a separate chip for AI work. llama.cpp uses it through its Hexagon library. Phone check with b13710 and Qwen3.5-0.8B Q4_0, CPU against NPU:

| Phone | NPU | Reads | Writes | First word about a picture | Speech, times real time | CPU cores busy |
| --- | --- | --- | --- | --- | --- | --- |
| Galaxy S26 Ultra | v81 | 653 → 6253 | 77 → 94 | 1.4 → 0.3 s | 19 → 63 | 4.7 → 1.0 |
| Galaxy S25 | v79 | 561 → 5015 | 77 → 100 | 1.6 → 0.3 s | 16 → 56 | 4.8 → 1.1 |
| Galaxy S24 Ultra | v75 | 446 → 3241 | 56 → 89 | 2.1 → 0.4 s | 12 → 46 | 4.7 → 1.1 |
| OnePlus 13R | v75 | 384 → 2963 | 60 → 86 | 2.5 → 0.5 s | 11 → 43 | 4.8 → 1.1 |

**Are the answers right?** Checked in two ways on real phones, with b13665. With b13710 we read every answer of the phone check on the four phones above, and they made sense:

- Qwen3.5-2B Q4_0 on a Galaxy S26 Ultra, a Galaxy S25 Ultra and a OnePlus 13R: 24 short questions, asked over two loads. The CPU got 2 wrong on each phone, the NPU 1, 1 and 2. A sentence hidden in a prompt of 2,700 tokens was found every time.
- Qwen3.5-0.8B Q4_K_M: 48 questions, ten times over five loads. The CPU got 3, 2 and 2 wrong on the Galaxy S26, S25 and S24 Ultra, the NPU 3, 4 and 5, the same ones every time. These were ordinary mistakes of a small model, not nonsense.

The Adreno 850 (NPU v85) is included but has not been measured: no phone with it was available.

**Snapdragon 8 Gen 2 (v73) stays on the CPU.** A Galaxy S23 worked, but a OnePlus 12R got slower and slower, needed 17 s for the second load and in an earlier test wrote nonsense. There are [several](https://github.com/ggml-org/llama.cpp/issues/31645) [open](https://github.com/ggml-org/llama.cpp/issues/33009) [reports](https://github.com/ggml-org/llama.cpp/issues/29473) for this generation.

What the library takes care of:

- **Wrong answers.** With llama.cpp's default setting Qwen3.5 writes nonsense on the NPU, because of [a bug in ggml's scheduler](https://github.com/ggml-org/llama.cpp/issues/32994). `GGML_HEXAGON_HOSTBUF=0` avoids it and costs about 5 % of the speed. It can go when [PR #33496](https://github.com/ggml-org/llama.cpp/pull/33496) is in.
- **Battery without a model.** llama.cpp [keeps the NPU awake](https://github.com/ggml-org/llama.cpp/issues/35320) until the app ends. The library closes it with the last model.
- **Packaging.** The NPU's driver only opens files, and Android keeps libraries inside the APK. The library copies its four NPU files (8 MB) to the app's cache folder once.

What it cannot take care of: **a loaded model keeps the NPU awake, also when nothing runs.** A llama.cpp developer [measured about 0.6 W](https://github.com/ggml-org/llama.cpp/pull/35557) on a Snapdragon 8 Elite, around 3 % of the battery per hour. So call `release()` when your app goes to the background. The linked pull request lets the NPU sleep between answers; we take it with a later llama.cpp.

The NPU runs in llama.cpp's fastest power mode, `burst`. The four modes below it read 11 to 31 % slower and write up to 22 % slower. What each of them uses could not be measured: a hosted phone is always on a charger.

Check the answers again after every llama.cpp update, not only the speed.

## OpenCL kernels we avoid

Four OpenCL kernels of llama.cpp give wrong answers or end the process on some Snapdragon phones. b13852 has not changed any of them. We do not change llama.cpp, so the library avoids them:

| Kernel | Phone | What happens | What we do |
| --- | --- | --- | --- |
| `gemm_coopk_q4_k_q8_1_dp4a` | Adreno 830 and newer | Q4_K models answer "888888…" when the last piece of a prompt has 2 to 4 tokens ([report](https://github.com/mybigday/llama.rn/issues/429)). Seen on a Galaxy S25, and gone with the switch, at the same speed | `GGML_OPENCL_COOPK_DP4A=0`, set by `rn_opencl_switches()` |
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
| `libggml-cpu-android_armv8.0_1.so` to `armv8.6_1.so` (arm64), `libggml-cpu.so` (others) | The CPU. The best one for the processor is picked. llama.cpp also has three for armv9; we leave them out because they are [slower on phones](#why-no-armv9-library) |
| `libggml-hexagon.so`, `libggml-htp-v75.so`, `-v79`, `-v81`, `-v85` | The Snapdragon NPU, arm64 only: 10.5 MB, about 5 MB of a download |
| `libggml-opencl.so` | Adreno GPUs, 64-bit only |
| `libggml-vulkan.so` | Never loaded by the library. Kept for measuring phones |

`libOpenCL.so`, `libvulkan.so` and `libcdsprpc.so` belong to the phone. We never ship them, and the CI fails if one gets in.

How they are built, in this order (the CI does the same, see [ci.yml](.github/workflows/ci.yml)):

1. `scripts/build_android_gpu_backend.sh` fetches the OpenCL and Vulkan headers and builds an OpenCL loader that is used for linking only.
2. `scripts/build_android_ggml_gpu_backends.sh` builds the OpenCL and Vulkan libraries.
3. `scripts/build_android_external.sh` builds everything else and copies all of it to `jniLibs`. `--hexagon` adds the NPU libraries, as the CI does. Qualcomm's SDK is for Intel Linux only, so a Mac cannot build them: a local build runs these phones on OpenCL or the CPU.
4. `scripts/check_android_symbols.sh` fails when a library needs a processor, a C++ runtime or an Android version that some phones do not have. It also fails when a library carries debug info.

For iOS, `scripts/build_apple_external.sh` builds `llama.xcframework` with the compiled Metal kernels. It needs Apple's Metal compiler: `xcodebuild -downloadComponent MetalToolchain`.

### Why no armv9 library

llama.cpp picks its armv9 libraries (SVE2, SME) on newer phones. With b13710 the armv8.6 one was better on all three phones that used them:

| Phone | Was | Reads | Writes | First word about a picture | Speech, times real time |
| --- | --- | --- | --- | --- | --- |
| Pixel 9 | armv9.0 | 211 → 265 | 37 → 39 | 7.4 → 3.2 s | 6.7 → 8.6 |
| Galaxy S24, Exynos | armv9.0 | 207 → 271 | 41 → 30 | 7.0 → 3.1 s | 6.3 → 7.8 |
| Galaxy S26 Ultra | armv9.2 | 468 → 653 | 68 → 77 | 4.2 → 1.4 s | 14 → 19 |

The writing speed of the Galaxy S24 goes up and down between 29 and 41 with either library.

WebGPU is not built. On Android it runs on top of Vulkan, and on a Pixel 8 Pro it did not finish in 200 s a task the CPU does in 30 to 45 s.

## Measuring a phone

Emulators and simulators only show that the CPU path works. To add a phone to the table, measure it on the real one.

**Connected by USB:** `scripts/bench_android_device.sh <adb serial> --device GPUOpenCL --ngl 25`, then the same with `--ngl 0 --threads 0 --cpu-only`.

**At BrowserStack:**

1. Put `bs_username=` and `bs_key=` in `.env`.
2. Build with `perf/build_app.py android`. It checks that the app has the current code in it, and prints the file.
3. `perf/run.py browserstack <that file> "Samsung Galaxy S25:15.0"`.

What is measured before every release, and the other ways to run it: [perf/README.md](perf/README.md).

## References

- [llama.cpp OpenCL](https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/OPENCL.md)
- [llama.cpp on Snapdragon](https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/snapdragon/README.md)
- [llama.cpp on Android](https://github.com/ggml-org/llama.cpp/blob/master/docs/android.md)
- [Published iPhone results](https://github.com/ggml-org/llama.cpp/discussions/4508)
