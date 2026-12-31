# Breaking changes

The last versions. Coming from 0.11.3 or older, also read the [notes of 0.12.0](https://github.com/DarkSorrow/llamarn/blob/0.12.0/BREAKING.md), which go back further.

## 0.15.0: models straight from the picker

- **A model and its `mmproj` open from a `content://` address on Android**, as a file picker gives it, in `initLlama` and `loadLlamaModelInfo`. The file is not copied, so it takes its space only once. An address that cannot be used is refused before loading, with an `Error` that has a `code`. See [A model the person chose](docs/CONFIGURATION.md#a-model-the-person-chose-android). Paths and `file://` work as before.
- **The types of `tokenize` and `detokenize` are right now:** they give their result directly. They always did, and only the type said Promise. `await` still works. `.then()` never did, and TypeScript now says so. `count` is in the type too.

## 0.14.1: llama.cpp b13852, files straight from the picker

Nothing to change in your app.

- **Sounds and photos open from `content://` addresses on Android**, as a file picker gives them, without copying the file first. Models still have to be files of the app. See [Speech to text](docs/CONFIGURATION.md#34-speech-to-text).
- **Fixed:** an address with one slash, `file:/data/…`, as `expo-audio` gives a recording on Android, could not be opened.
- **Fixed:** `stopCompletion()` gave `true` and not the Promise its type promises, so `model.stopCompletion().catch(…)` closed the app.
- **The error says why a photo or sound could not be opened**: not there, no permission, or empty.

## 0.14.0: good with every common model, live camera

**What to change in your app**

- **`runOnFrame(buffer, capability, options)`** no longer takes `width` and `height`: the buffer knows them. It takes the native buffer of VisionCamera 5, and gives an error for any other object. It resolves to `null` for a frame that comes while the last one is running.
- **A photo takes at most 280 tokens on the CPU and 512 on a GPU or NPU with every vision model**, not only Qwen. LFM2.5-VL took up to 1,770 for a photo of 12 megapixels, and the user waited for all of them. Pass `image_max_tokens: -1` for the model's own limit.
- The types `DetectionResult` and `DetectedObject` are gone. Nothing returned them.
- **A reply stopped with `stopCompletion()` has `success: true`** and the text written so far. Before, it was mostly `success: false` without a token count, depending on the moment of the stop. A stop before the first word is still `success: false`, with `Generation aborted`. If your app has to know that the user stopped it, remember that when you call `stopCompletion()`.

**What is different**

- **Live camera.** `runOnFrame` reads the camera's own formats (YUV and RGB), turns the frame upright, and answers a question about it with `'vision-reasoning'`. See [Vision](docs/CONFIGURATION.md#33-vision-chat).
- **Agents on LFM2, LFM2.5 and a few others are quicker.** A tool round read the whole chat again, 643 tokens in our test, and now reads what is new: 31.
- **`tool_choice: 'none'` reads only what is new.** llama.cpp adds a sentence to the last question, and everything after it was read again. The library blocks the start of a tool call instead. Models such as Llama, Qwen3 and Gemma also get a sentence at the end of the newest message, which has to be read anyway.
- **New options `cache_type_k` and `cache_type_v`.** `'q8_0'` halves the memory of a long chat with models such as Llama and Qwen3.
- **A turn with a photo after a turn without one** no longer reads the instructions again when the model joins two words differently.
- **Every tool call has an `id`.** Models that write none get one of nine letters and digits.
- **Fixed: speech to text on some Android phones that use the CPU** was up to 6 times slower in 0.13.0: 1.4 instead of 8 times real time on a Pixel 9, and 0.5 instead of 1.4 on a Huawei Nova 11 SE. The threads for sound all ended up on one core.
- **Fixed: half a tool call.** A reply that ended in the middle of a tool call, by `max_tokens` or by a stop, could give the app a call with unfinished arguments, such as `{`. Now `tool_calls` only holds whole ones, and `finish_reason` is `'length'` or `'stop'`.
- **Fixed:** with thinking off, Qwen3.5 and LFM3 sometimes wrote a thought into the answer.
- **Phones with 4 GB** can use the faster arrangement of a model on the CPU more often: it now needs 512 MB of free memory besides the model, not 768. A chat on a Galaxy Tab A9 Plus takes 30 % less time and processor work.
- **`stopCompletion()` while a prompt is read** keeps what was read, also with Qwen3.5 and LFM.
- **`preserve_reasoning` also helps Qwen3.5-2B**, when the app ends a turn in which a tool is called again and again. See [how](docs/CONFIGURATION.md#when-a-model-repeats-a-tool-call).
- **Fixed:** guessing ahead (`speculative`) could close the app when a message had a tool call without an `id`.
- **Clear errors** when a model has to read a picture in one step and `n_ubatch` is too small.

## 0.13.0: llama.cpp b13713, faster on many Android phones

**What to change in your app**

- **Check `success` before you use the text.** `completion` and `completionSync` do not reject when the model fails: they give `success: false`, with the reason in `error`. That is not new, but it was missing in the types, and chat answers had no `success` at all.
- **Leave `chunk_size` out, or pass `suggestedChunkSize`.** Your own number still wins, but the best size is now different for each processor.

**What is different**

- **A picture no longer clears what was read.** A question with a picture keeps the system message, the tools and the chat before it. A tool round or a second question about the same picture does not read the picture again. `kv_cleared_reason` is no longer `'media'` on these turns, and `timings.prompt_n` counts what was really read.
- **Agents on Qwen3.5 are quicker.** A tool round reads the tool call and its result, not the whole question again. After `stopCompletion()` the next message continues the chat instead of reading all of it.
- **New option `preserve_reasoning`, for long Qwen3.5-0.8B chats without thinking.** The model's template takes a mark out of earlier replies, so each question also reads the last reply and its tool results again. With `preserve_reasoning: true` a question reads only itself: half as much reading over a chat of 17 messages. Leave it off for Qwen3.5-2B, which then calls tools again and again instead of answering.
- **Changing `tool_choice` or the grammar no longer reads the chat again.** Only the words of the prompt count. llama.cpp adds a sentence to the last user message for `'none'` and for named tools, so reading starts again at that message; the system prompt and the tools stay. When a model repeats a tool call, the cheapest answer is a tool message that says the result is already there. `kv_cleared_reason` can no longer be `'render_identity'`.
- **Newer Android phones that run on the CPU read pictures more than twice as fast**, 3.2 instead of 7.4 s on a Pixel 9. Prompts and speech are about a quarter faster (Pixel 9 and Galaxy S24 with Exynos). See [GPU.md](GPU.md#why-no-armv9-library).
- **iPhones that run on the CPU read long prompts faster**, 20 to 30 % on an iPhone 12 and 15 with the GPU switched off.
- **Photos can be sent as the camera saved them.** HEIC and WebP work where the phone can open them, a photo lying on its side is turned upright, and a large one is made smaller while it is opened. Before, HEIC and WebP failed, and the model saw many photos sideways. With Qwen models a photo now takes at most 256 tokens on the CPU and 512 on a GPU or NPU, instead of 2,116: a Pixel 9 answers after 2.6 s. The new option `image_max_tokens` changes that, for a page of small print.
- **New option `speculative`: tool calls written faster**, 10 to 12 % on a Pixel 9 and a Galaxy M32 (CPU) and up to 30 % on an iPhone 15. Words that were already in the conversation, such as names, numbers and the fields of a tool result, are copied several at a time, and the model still checks each one. Other text is mostly a little slower, so it is off unless you turn it on. See [Guessing ahead](docs/CONFIGURATION.md#27-guessing-ahead).
- **Replies are written with 3 CPU threads at most** (was 4), also when you set `n_threads` higher. On a Pixel 9 the same text takes 20 % less processor time and is as fast. They now always get the fastest cores, and the threads that only read stay asleep while the reply is written.
- **A model takes about 450 MB less memory** (Qwen3.5). llama.cpp keeps room for the scores of a whole batch unless it is told that one token at a time is enough. Phones with little memory can now put more layers on the GPU.
- **The log says `little free memory`** when a phone has no room for the faster arrangement of a model on the CPU. The model then runs about 40 % slower, see [GPU.md](GPU.md#what-happens-at-the-first-start).
- **A photo that does not fit into `n_ctx` says so**, instead of "mtmd eval failed".
- **`chunk_size` has a new default**: 256 on an iPhone CPU, 64 on an Android CPU, 128 on Metal and OpenCL, 512 on the Snapdragon NPU. It was 128 everywhere when left out. On the NPU this can change the wording of an answer.
- **`model.backend`, `model.n_gpu_layers` and `model.n_threads`** say what the model really runs on.
- **`addModelLoadProgressListener` and the missing types** can be imported from the package.
- **Fixed:** Q4_K models answered "888888…" to some prompts on Snapdragon 8 Elite phones that use OpenCL instead of the NPU.
- **Fixed:** speech to text no longer makes up sentences over complete silence, as from a muted microphone. Silent parts are skipped.
- **Fixed:** reloading the app could close it when a result was on its way to JavaScript at that moment.
- **Fixed:** when an iPhone's GPU cannot work after loading, mostly for lack of memory, the model now loads with fewer layers on it, or on the CPU. Before, every answer failed.

## 0.12.1: speech to text, several models at once

**What to change in your app**

- **`await model.release()` before you load the next model.** It now resolves when the memory is really free. A call that is still running is stopped first.
- **Release the model when your app goes to the background.** On those phones a loaded model keeps the NPU awake, about 3 % of the battery per hour.
- **Release a model you replace.** A second `initLlama` no longer ends the first model, so both stay in memory. That also means you can now keep a speech and a chat model loaded together.

**What is different**

- **Snapdragon 8 Gen 3 and newer use the NPU.** Reading is 6 to 10 times faster than on the CPU, writing 1.4 to 1.5 times, pictures 4 to 14 times and speech 4 times, with one CPU core busy instead of five. `gpuSupported` and `optimalGpuLayers` count it as the GPU. The Android package grows by about 5 MB to download, arm64 only. See [The Snapdragon NPU](GPU.md#the-snapdragon-npu).
- **`transcribeAudio` works with speech models** such as Cohere Transcribe 2.0. It reads `language`, keeps every part of a long recording and reports each part. The result has `text`, `segments` and `stopped`. See [Speech to text](docs/CONFIGURATION.md#34-speech-to-text).
- **The default `n_threads` leaves two CPU cores free**, or one on a phone with 2 or 3 cores.
- **Replies are written with 4 threads at most**, also when you set `n_threads` higher. A chat on a Pixel 8 Pro takes 14 % less energy at the same speed. A Galaxy S25 writes 72 instead of 76 tokens per second on the CPU.
- **`embedding` runs in the background** and waits for a running reply.
- **Results have the fields the types promise.** `completion` returns `text` and `tokens_predicted`, `tokenize` returns `piece`, `detokenize` returns `content`, and `embedding` takes a list of texts. The old names still work.
- **The log shows warnings and errors only**, on iOS too. `verbose: 1` or `2` in `initLlama` shows more.
- **`usage` counts pictures.** `prompt_tokens` was 0 for a question with a picture.
- **Fixed:** `stopCompletion()` right after the start of a reply was lost, an embedding could fail after a stop, and reloading the app during a reply closed it.

## 0.12.0: llama.cpp b13665, the right processor for each phone

**What to change in your app**

- **iOS 16.4 is the minimum** (was 15.1). Set `platform :ios, '16.4'` in the Podfile, or `ios.deploymentTarget` in `expo-build-properties`.
- **Call `loadLlamaModelInfo` before every load** and do not store its values. `optimalGpuLayers` is now what fits in the free memory: every layer, some, or 0. Use `isCpuOnly` to know whether the GPU is used, not `gpuSupported`.
- **Keep the system message and tools the same between turns.** Then Qwen3.5 answers a follow-up question after 2.2 s instead of 15 s (Pixel 8 Pro). See [Getting the most from the KV cache](README.md#getting-the-most-from-the-kv-cache).
- **Use Q8_0 image parts (`mmproj`), or F16, but not BF16.** BF16 runs on the CPU on iPhones. Q8_0 answers twice as fast as F16 on many Android phones.
- **`useLegacyPackaging` is not needed any more** for this library.

**What is different**

- **`n_gpu_layers` above 0 is an upper limit.** It is lowered when the layers do not fit. `-1` means as many as fit, and `0` uses no GPU memory at all.
- **Android phones with an Adreno 830 or newer use the GPU, all others the CPU.** Vulkan and the Snapdragon NPU are no longer used (the NPU is back in 0.12.1). Why: [GPU.md](GPU.md).
- **The first start on such an Android phone uses the CPU** for 21 to 26 s, while the GPU is prepared in the background.
- **iPhones 8 to 11 and SE 2 use the CPU.** The GPU code needs an A14.
- **`n_threads` defaults to the fast cores**, 2 to 6, instead of all cores but two.
- **`setNThreads` also works while the prompt is read.**
- **A damaged or missing model file gives the reason** in the error.
- **Changing `tool_choice` between turns can mean more is read again**, because llama.cpp adds a hint to the last user message for some values.
- **The Android libraries need Android 11 (API 30)**, before API 31. Your app can stay on React Native's default NDK.

## 0.11.4: message `id` removed

**What to change in your app**

- **Stop sending an `id` on messages.** `LlamaMessage.id` is gone: it is a TypeScript error, and ignored at runtime. Send the whole history each turn, and what did not change is reused.

**What is different**

- **What was already read is found by comparing the prompt itself**, as llama-server does, not by message `id`. Before, a chat with Qwen3 or Qwen3.5 could continue from text that no longer matched, without an error.
- **`kv_cleared_reason: 'no_prefix'`** now means that the new prompt starts differently from the last one.
- **`n_keep: 0` keeps the system message** when a chat gets too long for `n_ctx` and the system message comes first. Otherwise it keeps half the context.
- **Fixed:** a chat could go wrong after a call to `embedding`.
