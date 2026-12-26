# Breaking changes

The last four versions. Coming from 0.11.3 or older, also read the [notes of 0.12.0](https://github.com/DarkSorrow/llamarn/blob/0.12.0/BREAKING.md), which go back further.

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
