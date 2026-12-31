# Performance checks

Numbers from real phones for every version, so that an update of llama.cpp or a release cannot make things slower, hotter or wrong without anybody noticing.

- `cases.js`: what is measured. The example app runs it on phones (the **Phone Check** button) and the native tests run it on a Mac.
- `build_app.py`: builds the app for the phones, from zero, and checks what is inside.
- `run.py`: runs it somewhere and saves the numbers in `results/next.json`.
- `dialogs.js`: whole conversations, the **Phone Dialogs** button. An agent with tools of an app and of MCP servers, a long chat, an interpreter (speech to text, then a translation), text in photos, and an agent that gets a photo. Each turn says what was read (`read_n`), how long it took, and whether the answer was `right`. Run it with `--dialogs`; the results go to `results/next-dialogs.json`, and `compare.py` takes them too.
  Measured on 25 December 2026 (Galaxy S24 Ultra, Pixel 9, iPhone 12, iPhone 15): all tool questions of the agent, all recordings and all photo texts right on every phone. The 0.8B model translates poorly and forgets facts in the long chat, so 8 of 11 and 3 of 6 are normal there.
  The **Phone Talk** button (`--talk`, results in `results/next-talk.json`) runs one chat of 17 turns with tools: `after`, the way we recommend, then `after-load`, where the model loads groups of tools during the chat, then `after` with Qwen3.5-2B, which it downloads (1.2 GB). With the 0.8B model `photo` comes second: the same chat with a camera photo in the middle, the image part loaded and a window of 8192, for the memory it takes. A slow phone leaves out the later ones. `before`, the way an app might do it at first, is still in the file. A tool that is asked for again gets a note, and after two notes the turn ends with one call with `tool_choice: 'none'`. `cpu_s` is the processor time of the whole chat, the best hint about the battery that BrowserStack can give.
  Measured on 26 December 2026 (Galaxy S24 Ultra and S25, Pixel 9, iPhone 12 and 15): `before` 4 to 7 of 17 right, `after` 14 or 15, with 2B 15 or 16. The middle answer of `after` took 0.9 to 3.1 s, with 2B 1.9 to 6.5 s. One or two right answers more or less is chance.
  Later that day, on 13 phones: `after` 14 to 16 right on every one, also on a Galaxy Tab A9 Plus with 4 GB; `after-load` 10 to 15 and slower. `after` uses `preserve_reasoning: true` for both models. 2B needs the notes for that: without them it once called tools without end.
- `models.js`: the common small models one after the other, the **Phone Models** button (`--models`, results in `results/next-models.json`). For each: loading, two questions, one tool call, and for models that see the sign and the receipt of `pictures/`. It takes the models that fit in the free memory, downloads one at a time and deletes it. Larger ones come first only on phones with more than 4 GB free. Links are in the file.
- `tuning.js`: measurements for choosing the library's defaults, the **Phone Tuning** button (`--tuning` with `firebase` or `browserstack`, results in `build/tuning`). `WHAT` at the top of the file says what runs: guessing ahead, number of cores, size of photos. Not part of a release check.
- `compare.py`: compares two versions.
- `audio/`: seven recordings and what is said in them.
- `pictures/`: made-up pictures with text, as a camera saves them: 12 megapixels, one lying on its side, one HEIC (`.photo`, because Android's build does not take `.heic`).

Apps that install the library do not download this folder.

## Before a release

1. Take the Android libraries from the CI run of the commit, not from a local build, and put them in `android/src/main/jniLibs`. Then build both apps: `perf/build_app.py android` and `perf/build_app.py ios`.
2. Run it on at least these: a Galaxy S26 Ultra and S24 Ultra (NPU, two generations), a Pixel 8 Pro (CPU, warms up quickly), a cheap one (Galaxy A36, A53 or A06) and an iPhone.
3. `perf/compare.py <last version> next`. It fails when something got more than 15 % slower or a text changed.
4. Rename `results/next.json` to the version, and commit it with the release.

```sh
perf/run.py usb                                                # a phone on this computer
perf/run.py firebase <project> husky:35 a36xq:35 a06:35        # Firebase Test Lab
perf/run.py browserstack build/apps/<id>-Q4_0.apk "Samsung Galaxy S26 Ultra:16.0"    # BrowserStack App Automate, also iPhones
perf/run.py mac --as try                                       # only to check that the cases run, needs RN_TEST_MODEL, RN_TEST_ASR_MODEL and RN_TEST_ASR_MMPROJ
```

On a Mac, these variables change a run: `RN_PERF_TALK=after` plays one long conversation only, `RN_PERF_MODELS=LFM3-1.7B` one model of `models.js`, `RN_PERF_OPTIONS='{…}'` adds options to every `initLlama`, `RN_PERF_SETTINGS='{…}'` to every completion, `RN_PERF_SCRIPT=<file>` runs a script of your own (test `js_script`), and `RN_JS_SECONDS` is how long it may take. It tells whether the answers are right, never how fast a phone is.

- **Firebase:** the free plan runs five real phones a day. The script does not start when the project has billing switched on. Google shuts Test Lab down on September 30, 2027.
- **BrowserStack:** put `bs_username=` and `bs_key=` in `.env`. The script uploads the app and runs five phones at a time.
- **Time:** one to five minutes for each phone. The first run also downloads the speech model and the image part, 590 MB.
- **By USB:** close other apps and let the phone cool down between runs: a warm one is up to 40 % slower. `start_c` in the results is the battery temperature at the start, and below 26 is good. The app replaces an example app that is already there.

## Never test old code

An old library, an old upload or an old build folder looks just like the current one, and then the numbers are about code that is gone. So:

- `build_app.py` deletes every build folder first. It gives the app an ID made from the content of every file that goes into it, and opens the finished app to compare each library with the file it came from.
- `run.py` refuses an app when the code has changed since it was built, uploads that very file, and does not save a result when the phone reports another ID. `app` in the results is that ID.
- Do not start a check in any other way. `python3 -m unittest discover perf` tests these rules.

The app carries Qwen3.5-0.8B Q4_0, the format we recommend. `--model Q4_K_M` packs the other common one, `--model MTP` the one with the part that guesses ahead, and `--without 'libggml-h*'` leaves libraries out, for example to see OpenCL on a phone that has an NPU. `compare.py` does not compare two different models.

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

What is in `results/`:

- `next*.json`: llama.cpp b13852, measured on 31 December 2026, for 0.14.1. The Android libraries came from a local Docker build. Repeat a few phones with the libraries of the CI before the release.
- `0.14.0*.json`: measured on 25 and 26 December 2026, while 0.14.0 was being written, so not every phone ran the same code: `app` says which. A difference in a text or a time can come from that and not from llama.cpp. For `--dialogs` it does: that app is the oldest one.
- `b13710.json`, `b13713*.json`: older ones.

## Which phone tests which library

An arm64 app carries four CPU libraries, and each phone uses the best one it can. `cpu_library` in the results says which one that was. To test all we ship, pick phones until every name is there.

| Library | Expected on |
| --- | --- |
| `android_armv8.0_1` | Phones from before 2018, and cheap ones since, such as the Huawei Nova 11 SE (Snapdragon 680) |
| `android_armv8.2_1` | Phones with DOTPROD but no FP16, rare |
| `android_armv8.2_2` | Most phones from 2018 to 2021 and cheap ones since, such as the Galaxy M32 and Moto G71, and the emulator on a Mac |
| `android_armv8.6_1` | Most phones since 2022: Snapdragon 8 Gen 1 and 7 series, Pixel 8, Galaxy S24 and later |
| `libggml-opencl` | Snapdragon 8 Elite and newer: the `-gpu` cases |

## The recordings

From [FLEURS](https://huggingface.co/datasets/google/fleurs) by Google, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Converted to FLAC. `long-en` is several of them joined together.
