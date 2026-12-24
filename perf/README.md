# Performance checks

Numbers from real phones for every version, so that an update of llama.cpp or a release cannot make things slower, hotter or wrong without anybody noticing.

- `cases.js`: what is measured. The example app runs it on phones (the **Phone Check** button) and the native tests run it on a Mac.
- `run.py`: runs it somewhere and saves the numbers in `results/next.json`.
- `compare.py`: compares two versions.
- `audio/`: seven recordings and what is said in them.

Apps that install the library do not download this folder.

## Before a release

1. Build the example app the way apps get it. Take the Android libraries from the CI run of the commit, not from a local build, and put them in `android/src/main/jniLibs`. Then, in `example/android`: `./gradlew app:assembleRelease -PreactNativeArchitectures=arm64-v8a`.
2. Run it on at least these: a Galaxy S26 Ultra and S24 Ultra (NPU, two generations), a Pixel 8 Pro (CPU, warms up quickly), a Galaxy A36 (6 GB of memory) and an iPhone.
3. `perf/compare.py <last version> next`. It fails when something got more than 15 % slower or a text changed.
4. Rename `results/next.json` to the version, and commit it with the release.

```sh
perf/run.py usb                                                # a phone on this computer
perf/run.py firebase <project> husky:35 a36xq:35               # Firebase Test Lab
perf/run.py browserstack <app id> "Samsung Galaxy S26 Ultra:16.0"    # BrowserStack App Automate, also iPhones
perf/run.py mac --as try                                       # only to check that the cases run, needs RN_TEST_MODEL, RN_TEST_ASR_MODEL and RN_TEST_ASR_MMPROJ
```

- **Firebase:** the free plan runs five real phones a day. The script does not start when the project has billing switched on. Google shuts Test Lab down on September 30, 2027.
- **BrowserStack:** upload the app first and put `bs_username=` and `bs_key=` in `.env`.
- **Time:** one to five minutes for each phone. The first run also downloads the speech model and the image part, 590 MB.
- **By USB:** close other apps and let the phone cool down between runs: a warm one is up to 40 % slower. `start_c` in the results is the battery temperature at the start, and below 26 is good. The app replaces an example app that is already there.

## What the numbers mean

| Name | Meaning |
| --- | --- |
| `first_word_s` | From sending the question to the first word of the answer. What a person notices most |
| `read_per_s`, `write_per_s` | Tokens read and written per second |
| `times_real_time` | Seconds of speech written down per second, second round. `first_round` is the first one: a GPU is slower there, and a phone that gets warm is slower later |
| `cpu_load` | Cores kept busy, 1 = one core all the time. It stands in for the battery on the CPU. It does not count what a GPU or NPU uses. Empty on iPhones |
| `joules` | Energy the processor, GPU and memory used for the case: the whole chat, or all recordings once. Only on a Pixel by USB, because other phones do not tell. A full Pixel 8 Pro battery holds about 70,000 |
| `free_mb` | Memory left while the model is loaded |
| `chat-warm` | The chat again at the end, when the phone has worked for some minutes |
| `cpu_library` | Which of our Android CPU libraries the phone picked |

`image` asks two questions about a picture of a newspaper, with the picture in each. `both` loads the speech and the chat model together, as a voice assistant does.

The same version gives the same texts every time, with one exception: with little free memory the library leaves out a faster arrangement of the model, and an answer can then be worded differently. So look at `free_mb` first when a text changed.

An emulator, a simulator or a Mac only shows that everything runs. Their speed says nothing about phones, so do not keep it in `results/`.

## Which phone tests which library

An arm64 app carries seven CPU libraries, and each phone uses the best one it can. `cpu_library` in the results says which one that was. To test all we ship, pick phones until every name is there.

| Library | Expected on |
| --- | --- |
| `android_armv8.0_1` | Phones from before 2018 |
| `android_armv8.2_1` | Phones with DOTPROD but no FP16, rare |
| `android_armv8.2_2` | Most phones from 2018 to 2021, and the emulator on a Mac |
| `android_armv8.6_1` | Snapdragon 8 Gen 1 to 8 Gen 3 and 7 series, where SVE is switched off |
| `android_armv9.0_1` | Pixel 8 and later, other phones with SVE2 |
| `android_armv9.2_1`, `android_armv9.2_2` | Phones with SME |
| `libggml-opencl` | Snapdragon 8 Elite and newer: the `-gpu` cases |

## The recordings

From [FLEURS](https://huggingface.co/datasets/google/fleurs) by Google, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Converted to FLAC. `long-en` is several of them joined together.
