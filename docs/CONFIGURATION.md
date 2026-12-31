# Configuring models: text, thinking, vision, audio, and devices

This guide is for app developers who load GGUF models with `@novastera-oss/llamarn`. It covers what each option actually does in the native bridge (llama.cpp `b13852`), recipes for each model type, and per-device settings.

Every default below comes from the bridge source (`cpp/PureCppImpl.cpp`, `cpp/rn-completion.cpp`, `cpp/LlamaCppModel.cpp`). Where the TypeScript types allow more than native reads, this guide says so.

- [1. Load flow](#1-load-flow)
- [2. `initLlama` parameters](#2-initllama-parameters)
- [3. Recipes](#3-recipes)
- [4. Device presets](#4-device-presets)
- [5. Prompt pacing and thermal control](#5-prompt-pacing-and-thermal-control)
- [6. Completion parameters](#6-completion-parameters)
- [7. Streaming](#7-streaming)
- [8. Troubleshooting](#8-troubleshooting)

---

## 1. Load flow

1. Call `loadLlamaModelInfo(modelPath, mmprojPath?)` first. It reads the GGUF header, not the weights, and returns sizing hints. For a file it already knows this is instant, so call it before every load: the hints depend on free memory.
2. Build the `initLlama` options from those hints, the model card, and the device.
3. Keep the returned context for the session. Call `release()` when you are done. An unreleased model keeps its RAM/VRAM until the process dies.

```ts
import { loadLlamaModelInfo, initLlama } from '@novastera-oss/llamarn';

const info = await loadLlamaModelInfo(modelPath);

const ctx = await initLlama({
  model: modelPath,
  n_ctx: 8192,
  n_gpu_layers: info.optimalGpuLayers,
  chunk_size: info.suggestedChunkSize,
  is_cpu_only: info.isCpuOnly,
  use_jinja: true,
});
```

**What to add for your use.** Everything not named here has a default that was measured on phones, so leave it out.

| Use | `initLlama` | `completion` |
| --- | --- | --- |
| Chat | as above | the values of the model's maker |
| Agent with tools | `n_ctx: 8192`; Qwen3.5: `preserve_reasoning: true` ([2B only with a way out](#when-a-model-repeats-a-tool-call)) | `temperature: 0.2`, `top_p: 0.8`, `top_k: 20`, `repeat_penalty: 1.05`; the same `tools` in every call |
| Photos | `mmproj`, `capabilities: ['vision-chat']` | `temperature: 0` for text in a photo |
| Speech to text | `mmproj`, `capabilities: ['audio-transcribe']`, `n_ctx: 1024` | `transcribeAudio(path, { language })` |
| Long chat, little memory | `cache_type_k: 'q8_0'`, `cache_type_v: 'q8_0'` (Llama, Qwen3, MiniCPM) | |

What `loadLlamaModelInfo` returns that matters for configuration:

| Field | Meaning |
| --- | --- |
| `optimalGpuLayers` | How many layers fit on the GPU right now: all of them, some, or 0. It measures what the model needs (weights, context cache for `n_ctx` 4096 and work buffers, plus the mmproj file when you pass `mmprojPath`) and compares that with the free memory, minus a margin of 768 MB or 12 % of RAM, whichever is larger. 0 when there is no usable GPU, when memory is short, while an Android phone prepares its GPU after an install or update, and always on the iOS Simulator and Android emulator. Ask before every load, do not store it. |
| `suggestedChunkSize` | The `chunk_size` measured best for the processor the model will run on, see [section 5](#5-prompt-pacing-and-thermal-control). `initLlama` uses the same one when you leave `chunk_size` out. |
| `isCpuOnly` | `optimalGpuLayers == 0`. Pass it as `is_cpu_only`. |
| `n_context` | The model's training context. `n_ctx` above this needs RoPE scaling the model was built for. |
| `kvBytesPerToken` | f16 K+V bytes for one token (absent for hybrid / MLA models). `n_ctx × kvBytesPerToken` is the KV cache size. `initLlama` does not clamp `n_ctx` for you. |
| `totalMemoryBytes`, `availableMemoryMB` | Device memory, for your own `n_ctx` ceiling. |
| `samplingDefaults` | Sampling values the model author stored in the GGUF (`general.sampling.*`), when present. Native uses them automatically when a completion omits that field (see [section 6](#6-completion-parameters)). |
| `architecture` | e.g. `qwen3`, `qwen35`, `gemma3`. Useful for per-family presets. |

---

## 2. `initLlama` parameters

### 2.1 Model, context, and memory

| Key | Default | What it does |
| --- | --- | --- |
| `model` | required | Path to the `.gguf`. `file://` prefixes are stripped. |
| `n_ctx` | `2048` | Context window in tokens (prompt plus reply). llama.cpp rounds it **up** to a multiple of 256 (ask for 3000, get 3072), and the KV cache is allocated for the rounded size. With `n_ctx: 0`, llama.cpp picks the largest size that fits. A change is logged as `n_ctx changed from A to B`. |
| `cache_type_k` / `cache_type_v` | `'f16'` | How the chat is kept in memory. `'q8_0'` takes about half, for a long chat on a phone with little memory. It helps models such as Llama and Qwen3. Qwen3.5 and LFM keep little of this kind, so they gain almost nothing. Set both. |
| `n_batch` | `512` | Logical batch for prompt processing. One prompt chunk never exceeds it. |
| `n_ubatch` | `512` | Physical micro-batch. Lower it (128–256) on low-memory GPUs. Some vision models (Gemma 3) read a whole picture in one step and need at least that many: the reply then says how many. |
| `n_threads` | Fast cores only, 2 to 6 | CPU threads. On an iPhone that is 2. On Android, cores with less than half the speed of the fastest one are left out: one slow core holds up all the others. Two cores are left free for the rest of the phone, so a phone with 4 cores uses 2. With 3 cores it uses 2, and with 2 cores 1. The reply is written with 3 threads at most: more are not faster, and use more battery. Can be changed at runtime with `setNThreads`. |
| `n_gpu_layers` | `0` | Layers to run on the GPU. `0`: CPU only, no GPU memory used. `-1`: as many as fit in free memory with your `n_ctx`. `> 0`: at most this many; lowered when they do not fit, with a log line. If a GPU load still fails, the bridge tries half the layers, then the CPU. One GPU is used per model: Metal on iOS, OpenCL on Android. |
| `use_mmap` / `use_mlock` | unset | Leave both unset for `LLAMA_LOAD_MODE_AUTO`, which falls back on its own where the backend cannot mmap (Android OpenCL and Hexagon always). Setting either selects an explicit mode. |
| `n_keep` | `0` | Init-time keep. Prefer the per-completion `n_keep` ([section 6](#6-completion-parameters)). |
| `embedding` | `false` | Embedding mode ([recipe 3.6](#36-embeddings)). |
| `seed` | random | Default RNG seed. A completion can override it. |
| `lora_adapters` | none | `[{ path, scale? }]`, applied at load. |
| `verbose` | `0` | What llama.cpp writes to the log. `0`: warnings and errors only. `1`: also information about the model and its memory. `2`: everything, close to 1,000 lines per load. The last model loaded decides for all. Read it in logcat (tag `RNLlamaCpp`) or in the Xcode console. |

### A model the person chose (Android)

`model` and `mmproj` also take the `content://` address of a file picker. The model is then loaded from where it is, for example from Downloads, and does not take its space a second time.

```ts
try {
  const model = await initLlama({ model: address, n_ctx: 4096 });
} catch (error) {
  switch ((error as { code?: ModelFileErrorCode }).code) {
    case 'needsCopy': // not a file on this phone (Google Drive), or a model in several parts: copy it into the app first
    case 'noPermission': // ask the person to choose the file again
    case 'notFound': // moved or deleted
    case 'notAModel': // not a GGUF file
    default: // no code: anything else, as with a path
  }
}
```

- **Keep the permission.** It ends some time after the app closes, unless the app calls Android's `takePersistableUriPermission` right after the person chose the file. Without it the address is worth nothing the next day. A file that was deleted mostly gives `noPermission` too, because Android withdraws the permission with the file.
- **`message` is Android's own text**, for logs and not for people.
- **LoRA adapters** still need a path.
- **On an iPhone** the file picker already gives the app a file of its own, so use its path.
- **Speed:** the same words at the same speed as from the app's own files, and as much free memory. Loading takes 0.1 to 0.5 s longer, and the first `loadLlamaModelInfo` about 1 s. Measured with Qwen3.5-0.8B (Q4_0) in Downloads, on a Galaxy S24 Ultra (CPU and NPU) and on a Galaxy Tab A9 Plus with 4 GB (CPU).

### 2.2 RoPE and YaRN: leave them unset

| Key | Default | Meaning of the default |
| --- | --- | --- |
| `rope_freq_base` | `0` | Use the GGUF's trained base |
| `rope_freq_scale` | `0` | Use the GGUF's scaling |
| `yarn_ext_factor`, `yarn_attn_factor`, `yarn_beta_fast`, `yarn_beta_slow` | `-1` | Use the GGUF values |

> Values that do not match the model give plausible text for a few hundred tokens, then it drifts, repeats, or forgets the prompt. Set these keys only to extend the context of a model whose card gives exact values.

### 2.3 Chat template and thinking

| Key | Default | What it does |
| --- | --- | --- |
| `use_jinja` | `false` | Render the model's Jinja chat template. **Required for tool calls and for the reasoning parser.** Turn it on for every modern chat model. |
| `chat_template` | GGUF template | Override with Jinja template source (the full template text). Yours is used as it is; without one, `preserve_reasoning` changes the template of Qwen3.5 in one place. If the template throws, the bridge falls back to plain-content rendering, then to the non-Jinja path. |
| `reasoning_budget` | `0` | `0` (or omitted) renders the template with `enable_thinking = false`. `-1` turns thinking on with no limit. `> 0` turns it on and caps thinking tokens with the reasoning-budget sampler. Thinking can only be turned on at init. |
| `preserve_reasoning` | `false` | Keeps the thinking part of earlier replies in the prompt. Meant for Qwen3.5 without thinking: its template takes an empty mark out of the last reply when the next question comes, so that reply and its tool results are read a second time. With `true` a question reads only itself. In a chat of 17 messages with tools, Qwen3.5-0.8B and 2B read half as much and answered as well. **Qwen3.5-2B needs one thing for it**: with `true` it sometimes calls the same tool again and again. So end such a turn yourself, see [When a model repeats a tool call](#when-a-model-repeats-a-tool-call). Without that, leave it off for 2B. |
| `reasoning_format` | `'auto'` | `'auto'` (same as `'deepseek'`): thinking goes to `message.reasoning_content` and `content` holds only the answer. `'deepseek-legacy'`: the same split in the final message. It differs only in how llama-server streams, so use `'auto'`. `'none'`: no split, so the raw `…</think>` ends up in `content`. Any other string makes `initLlama` throw. |
| `parallel_tool_calls` | template | Allow more than one tool call per reply. Omitted = what the chat template supports (llama-server's default). `false` limits the grammar to one call. |

### 2.4 Multimodal

| Key | Default | What it does |
| --- | --- | --- |
| `mmproj` | none | Path to the projector `.gguf` that matches the text model. A load failure does not fail `initLlama`: check `isMultimodalEnabled()`. It runs on the GPU when `n_gpu_layers != 0`. Take the Q8_0 file, or F16, but not BF16: BF16 runs on the CPU on iPhones. See [recipe 3.3](#33-vision-chat). |
| `image_max_tokens` | 280 on the CPU, 512 on a GPU or NPU | The most tokens one whole photo may take, for every vision model. A larger photo is made smaller first. More reads smaller print, and the first word comes later ([recipe 3.3](#33-vision-chat)). `-1`: the model's own limit, up to 2,800 tokens for some. |
| `image_marker` | `<__media__>` | Media placeholder used inside the rendered prompt. Change it only if your prompts contain that literal. |
| `capabilities` | `[]` | Gates the dedicated methods: `image-encode` → `embedImage`, `audio-transcribe` → `transcribeAudio`, `vision-reasoning` → `visionReasoning`, and the matching `runOnFrame` capability. `completion` with `image_url` / `audio_url` parts only needs a loaded `mmproj`. `vision-chat` is accepted and gates nothing today. |

### 2.5 Prompt pacing

`chunk_size`, `is_cpu_only`, `prompt_chunk_gap_ms`: see [section 5](#5-prompt-pacing-and-thermal-control).

### 2.6 Grammar

`grammar` (GBNF) is a per-completion option, not an init option ([section 6](#6-completion-parameters)).

### 2.7 Guessing ahead

The model can write several tokens in one step: the next ones are guessed cheaply, the model checks them all at once, and only the right ones are kept. The answer is the one the model would have given anyway. Only where two words are equally likely, rounding can choose the other one.

```ts
await initLlama({ model, speculative: { types: ['ngram'] } });
```

It is off unless you ask for it: tool calls get faster, but most other text a little slower.

| Kind | How it guesses | Worth it? |
| --- | --- | --- |
| `'ngram'` | Copies what followed the same words earlier in the conversation. Works with every model. | For apps that mostly call tools, and answer with names and numbers from the results |
| `'mtp'` | Uses the MTP part that some model files have (Qwen3.5: files with `MTP` in the repository name). Without that part it is left out, with a line in the log. | Not so far: it was not faster than `'ngram'` on any of five phones, and made other text slower |

`speculative.n_max` is the longest guess in tokens. Leave it out. With guessing on, a result has `draft_tokens` (guessed) and `draft_tokens_accepted` (how many were right).

Time per token with `'ngram'` against without, Qwen3.5 `Q4_0`, less is better:

| Phone, model | Tool calls and their answers | Other text |
| --- | --- | --- |
| Pixel 9 (CPU), 0.8B / 2B | -12 / -7 % | +3 / +5 % |
| Galaxy M32 (CPU), 0.8B | -10 % | +2 % |
| iPhone 15, 0.8B / 2B | -30 / -22 % | -3 / +3 % |
| iPhone 12, 0.8B / 2B | -24 / -17 % | -3 / +12 % |
| Galaxy S25 (NPU), 0.8B / 2B | -7 / -15 % | +5 / +6 % |
| Galaxy S24 Ultra (NPU), 0.8B / 2B | -1 / -8 % | +4 / +1 % |

An app that mostly calls tools gains most from it on iPhones. The rows for the iPhones and the NPU were measured with 3 matching tokens instead of today's 5, which guesses a little more often.

---

## 3. Recipes

### 3.1 Text chat (non-thinking model)

```ts
const ctx = await initLlama({
  model,
  n_ctx: 4096,
  n_gpu_layers: info.optimalGpuLayers,
  chunk_size: info.suggestedChunkSize,
  is_cpu_only: info.isCpuOnly,
  use_jinja: true,
});

const r = await ctx.completion({
  messages: [
    { role: 'system', content: 'You are concise.' },
    { role: 'user', content: 'Hi' },
  ],
  n_predict: 512,
});
const answer = r.choices?.[0]?.message.content;
```

Send the whole history on the next turn: what was already read is reused ([section 6](#6-completion-parameters)).

**Translating.** Put the sentence inside the request. Small models answer a bare sentence instead of translating it, even when the system message asks for a translation: "Where is the nearest pharmacy?" gets "I don't have access to your location".

```ts
await model.completion({
  messages: [{ role: 'user', content: `Translate this from English to French. Reply with the translation only, do not answer it.\n\n"${sentence}"` }],
  temperature: 0, repeat_penalty: 1,
});
```

Of 48 travel sentences in six languages, LFM3-1.7B then got 42 right instead of 23. The best small one was LFM2.5-1.2B with 46.

### 3.2 Thinking models (Qwen3, Qwen3.5, QwQ, DeepSeek-R1 distills)

```ts
const ctx = await initLlama({
  model,
  n_ctx: 8192,              // thinking replies are long: 8k minimum, 16k+ if memory allows
  n_gpu_layers: info.optimalGpuLayers,
  chunk_size: info.suggestedChunkSize,
  is_cpu_only: info.isCpuOnly,
  use_jinja: true,          // required: the reasoning parser comes from the template
  reasoning_budget: -1,     // thinking on; or e.g. 1024 to cap it
  reasoning_format: 'auto', // the default; shown for clarity
  // no rope_* / yarn_* keys
});

const r = await ctx.completion({
  messages,
  // Qwen3 model card, thinking mode. Do not use greedy decoding with thinking on.
  temperature: 0.6, top_p: 0.95, top_k: 20, min_p: 0,
  n_predict: 4096,
});
const { content, reasoning_content } = r.choices![0].message;
```

Notes:

- **Hybrid models** (Qwen3, Qwen3.5) switch thinking on or off through the template's `enable_thinking`, which comes from `reasoning_budget` at init. For a thinking-off session, use `reasoning_budget: 0` and the card's non-thinking sampling (Qwen3: `0.7 / 0.8 / 20 / 0`). Switching modes means a new `initLlama`.
- **Thinking-only models** (e.g. Qwen3-*-Thinking-2507, R1 distills) open `<think>` in the template whatever `enable_thinking` says. Use `reasoning_budget: -1` or a cap, never `0`. With `0` there is no budget sampler and nothing to stop a long think.
- **Forced-open thinking.** The template's generation prompt already ends with `<think>`, so the model's output begins with the reasoning text and contains only `</think>`. The parser accounts for this. Do not look for an opening `<think>` in the stream. Use the `reasoning_content` stream field ([section 7](#7-streaming)).
- **Budget per call.** With thinking on at init, a completion may pass `reasoning_budget: N` (> 0) to replace the cap for that call. `0` or `-1` on a completion cannot turn thinking off or on. `reasoning_budget_active` in the result says whether a cap was installed.
- **Repetition.** If a quantized model loops while thinking, the Qwen card suggests `presence_penalty` between 0 and 2 (try 1.0–1.5). Raise `n_ctx` before raising penalties.
- **History.** When you send an assistant turn back, send its `content`. You may also send `reasoning_content`, and the template decides whether to render it. The cache compares tokens, so a template that renders an earlier turn differently is handled: reuse stops where the tokens differ.

### 3.3 Vision chat

```ts
const info = await loadLlamaModelInfo(model, mmprojPath); // VRAM hint includes the projector
const ctx = await initLlama({
  model,
  mmproj: mmprojPath,
  n_ctx: 4096,              // a photo takes up to 280 (CPU) or 512 tokens
  n_gpu_layers: info.optimalGpuLayers,
  chunk_size: info.suggestedChunkSize,
  is_cpu_only: info.isCpuOnly,
  use_jinja: true,
  capabilities: ['vision-chat'],
});

const r = await ctx.completion({
  messages: [{
    role: 'user',
    content: [
      { type: 'text', text: 'What is in this picture?' },
      { type: 'image_url', image_url: { url: 'file:///…/photo.jpg' } },
    ],
  }],
});
```

- **Take a `Q8_0` image part (`mmproj`).** It is half the size of F16, and on Android phones, which mostly read pictures on the CPU, the answer starts in half the time. We found no difference in the quality of the answers. First word after a question with a 640 x 488 picture, Qwen3.5-0.8B, text model Q4_K_M with the F16 part, Q4_0 with the Q8_0 part:

  | Phone | F16 | Q8_0 |
  | --- | --- | --- |
  | Galaxy S24 (Exynos), CPU | 13.0 s | 6.7 s |
  | Galaxy S25, CPU | 3.9 s | 1.8 s |
  | Pixel 9, CPU | not measured | 7.5 s |

- **The size of a photo is chosen for the phone.** A larger photo takes more tokens, and the wait grows at least as fast. A photo of 12 megapixels would take 2,116 tokens with Qwen3.5 and 1,770 with LFM2.5-VL, so the library limits it to 280 on the CPU and 512 on a GPU or NPU, for every model. For a page of small print, or when the user asks for a second try, load the model with a larger `image_max_tokens`. First word after a question with a photo of 12 megapixels, Qwen3.5-0.8B `Q4_0`, in seconds:

  | At most | Galaxy S24 Ultra (NPU) | iPhone 12 | Pixel 9 (CPU) | Galaxy M32 (CPU) |
  | --- | --- | --- | --- | --- |
  | 256 tokens | 0.3 | 1.4 | 2.6 | 10 |
  | 512 tokens | 0.5 | 2.5 | 6.5 | 24 |
  | 1,024 tokens | 1.0 | 5.7 | 17 | 57 |

  All of them read a sign without a mistake, also from HEIC and lying on its side. A receipt was complete on every phone with 512. With 256, one of four phones left out the last line. These were made-up photos: sharp, evenly lit, and filling the frame.
- **Send a photo as the camera saved it.** The phone's own decoder opens it, HEIC and WebP included, turns it upright as the camera noted, and makes it smaller. No other image library is needed.
- **A picture is read once.** As long as a picture stays at the same place in `messages`, the next calls continue after it: a tool round, or a second question about it. The file's content counts, not its name. A picture you replace by text once its turn is over costs only the messages from there on.
- **Live camera.** `runOnFrame` takes a frame of [VisionCamera](https://github.com/mrousavy/react-native-vision-camera) 5 without saving it, for `capabilities: ['vision-reasoning']` (a question) or `['image-encode']` (an embedding). Set the camera's pixel format to `yuv` or `rgb`. The pixels are copied before the call returns, so release the buffer right after it:

  ```js
  // on the JS thread
  const look = async (buffer, orientation, isMirrored) => {
    let running;
    try {
      running = model.runOnFrame(buffer, 'vision-reasoning', { orientation, isMirrored, prompt: 'What does the sign say?' });
    } finally {
      buffer.release(); // at once, or the camera stops
    }
    const answer = await running;
    if (answer) setText(answer.raw_text); // null: the last frame is still running
  };
  // in the frame's worklet, for one frame every few seconds
  scheduleOnRN(look, frame.getNativeBuffer(), frame.orientation, frame.isMirrored);
  frame.dispose();
  ```

  An answer takes as long as one about a photo, so send a frame when the user asks or every few seconds, not every frame. The question goes through the same model as the chat: the chat before it is read again afterwards.
- The context window does not shift on a turn with media. Budget `n_ctx` for the image tokens plus the reply.
- `mmproj` must come from the same model release as the text weights. A mismatched projector fails to load, and `isMultimodalEnabled()` returns `false`.
- Vision with thinking (e.g. Qwen3.5 VL thinking): combine this recipe with 3.2.

### 3.4 Speech to text

Tested with Cohere Transcribe 2.0 (Apache 2.0). A model is two files, the text part and the audio part (`mmproj`):

| Model | Files | Memory | 71 s of speech on the CPU |
| --- | --- | --- | --- |
| [Nano](https://huggingface.co/ggml-org/cohere-transcribe-2.0-nano-GGUF), the one to start with | Q8_0 | small enough for a 6 GB phone | Galaxy S25: 5 s. Pixel 8 Pro and Galaxy A36: 10 s |
| [2B](https://huggingface.co/ggml-org/cohere-transcribe-2.0-GGUF) | Q8_0 | about 2 GB, take a phone with 12 GB | Pixel 8 Pro: 39 s, and 54 s once it is warm. Galaxy A36: 47 s |

On 48 recordings in several languages Nano got 5.6 % of the words wrong and 2B 5.0 %, so 2B is rarely worth its battery.

```ts
const speech = await initLlama({
  model: nano, mmproj: nanoAudio,
  n_ctx: 1024,
  n_gpu_layers: 0,
  capabilities: ['audio-transcribe'],
});
const { text, segments, stopped } = await speech.transcribeAudio(
  '/path/clip.wav',
  { language: 'fr' },
  (segment) => show(segment.text), // each part of a long recording as soon as it is done
);
```

- **Files:** WAV, MP3 or FLAC. Phones record M4A by default, so record WAV, 16 kHz, one channel.
- **Where the file is:** a path, a `file://` address, or on Android the `content://` address a file picker gives, without copying the file first. The same goes for photos and sounds in `completion`. Use a `content://` address while the app may read it: the permission mostly ends when the app closes, and the error then says so. Models open this way too, see [A model the person chose](#a-model-the-person-chose-android).
- **`language`:** may be left out. On our recordings in French, Spanish, German and Japanese the text was the same with it, without it, and with the wrong one. The result does not say which language it was. `fr-FR` works too.
- **Languages of Cohere Transcribe 2.0:** Arabic, Chinese, Dutch, English, French, German, Greek, Italian, Japanese, Korean, Polish, Portuguese, Spanish and Vietnamese. Check the user's choice against this list: some other codes give no error.
- **Long recordings** are read in parts. Each part is reported with its place in the recording, and `stopCompletion()` ends after the current word: you get what is done so far, with `stopped: true`.
- **Heat:** the audio part of the model always uses all its threads. When the phone gets hot, call `setNThreads` with a lower number: the library then rests between the parts.
- **Battery:** keep the default number of threads. On a Pixel 8 Pro 71 s of speech take about 75 J, a thousandth of a full battery. Two threads keep the phone cooler, but take twice as long and a quarter more energy.
- **CPU or GPU:** pass `n_gpu_layers: -1`. It is 2 times faster on iPhones (iPhone 12: 8 against 4 times real time) and 4 times faster on the Snapdragon NPU (Galaxy S26 Ultra: 61 against 13), with one CPU core busy instead of five. Other Android phones use the CPU anyway.
- **A voice assistant** loads two models, this one and the chat model, and sends `text` to the chat model as the user's message. Release the speech model when the user stops talking to the app, or keep both when `availableMemoryMB` of `loadLlamaModelInfo` allows it.
- For chat *about* a sound, send an `{ type: 'audio_url', audio_url: { url } }` part to `completion` instead, with a model made for it.

### 3.5 Multimodal (image and audio) on one model

Declare every capability you will call, and give the projector VRAM headroom:

```ts
const info = await loadLlamaModelInfo(model, mmprojPath);
const ctx = await initLlama({
  model, mmproj: mmprojPath,
  n_ctx: 8192,
  n_gpu_layers: info.optimalGpuLayers, // already reduced by the mmproj size
  use_jinja: true,
  capabilities: ['vision-chat', 'image-encode', 'audio-transcribe', 'vision-reasoning'],
});
```

### 3.6 Embeddings

```ts
const ctx = await initLlama({ model: embedModel, embedding: true, n_ctx: 2048, n_batch: 2048, n_ubatch: 2048 });
const e = await ctx.embedding({ input: ['first text', 'second text'] });
const [first, second] = e.data.map((item) => item.embedding);
```

Make `n_batch` / `n_ubatch` at least as large as your longest input. Most embedding models need the whole input in one batch.

---

## 4. Device presets

These are starting points. Measure on your target devices.

| Device class | Settings |
| --- | --- |
| **iOS (Metal), A14 and newer / M-series** | `n_gpu_layers: info.optimalGpuLayers`. Up to 4B Q4 at `n_ctx` 8192 is comfortable on 8 GB devices. |
| **iPhone 8 to 11, SE 2 (A11 to A13)** | Runs on the CPU: llama.cpp's fast Metal kernels need an A14. `optimalGpuLayers` is 0. Use `is_cpu_only: true` and models up to 1B Q4. Not measured on a device: the oldest one measured is the iPhone 12. |
| **iOS Simulator** | Always CPU (`optimalGpuLayers` is 0). Use a small model and `n_ctx` ≤ 2048. |
| **Android Snapdragon 8 Gen 3, 8 Elite and newer (NPU)** | `n_gpu_layers: info.optimalGpuLayers`, leave `use_mmap` unset. The NPU counts as the GPU in every option and result. Take Q4_0 models. Release the model when the app goes to the background: a loaded one keeps the NPU awake. |
| **The same from Adreno 830, when the NPU does not open (OpenCL)** | Same settings. On the first start after an install or update the GPU is prepared in the background for 21 to 26 s. `optimalGpuLayers` is 0 until then, so call `loadLlamaModelInfo` before every load. |
| **Android Mali, PowerVR, Xclipse, Adreno 8xx below 830, 740 and older** | Runs on the fast CPU cores, the best choice measured or published for them; the table is at the top of [GPU.md](../GPU.md). Use `is_cpu_only: true` and small models (≤ 2B Q4). |
| **Low RAM (< 6 GB)** | Keep `n_ctx` ≤ 4096, prefer 0.5–2B models, `n_ubatch: 256`. `optimalGpuLayers` is often 0 here. When memory is that short, the bridge also skips llama.cpp's second, CPU-optimized copy of the weights. They are then only memory-mapped, so the system can drop and reload them instead of closing the app. Replies are somewhat slower. |
| **Android emulator** | CPU, baseline `armv8.0` / x86_64 library. Use for functional tests only. |

**CPU variants (Android arm64):** the loader scores `armv8.6_1`, `armv8.2_2`, `armv8.2_1` and `armv8.0_1`, and keeps the best one the CPU supports. Arm v9 phones use `armv8.6_1` too: llama.cpp's v9 libraries were slower on the three phones that picked them, 2.2 to 3 times slower for pictures, so they are not shipped.

### Snapdragon NPU

Nothing to set up, `useLegacyPackaging` included. Which phones use it and how it was checked: [GPU.md](../GPU.md#the-snapdragon-npu). For looking into a problem, llama.cpp reads switches from the environment before the NPU opens, among them `GGML_HEXAGON_POWER_MODE` (default `burst`), see `cpp/llama.cpp/docs/backend/snapdragon/README.md`.

---

## 5. Prompt pacing and thermal control

The prompt is encoded in chunks of `chunk_size` tokens. This pacing was added after app crashes on real Android devices (GPU fence timeouts). The sizes were measured on phones with b13710 and a prompt of 1,200 tokens; the numbers are at `rn_pick_chunk_size` in `cpp/rn-device.cpp`. Here is exactly what it does:

| Key | Default | Behavior |
| --- | --- | --- |
| `chunk_size` | By processor: 256 on an iPhone CPU, 64 on an Android CPU, 128 on Metal and OpenCL, 512 on the Snapdragon NPU | Tokens per `llama_process` call while encoding the prompt. Clamped to 8–512 and to `n_batch`. Smaller chunks mean shorter GPU submissions, and that is the setting that matters for fence timeouts. A different size can change the wording of an answer on a GPU or NPU, not its quality. |
| `is_cpu_only` | `false` | Your declaration, not a detection. When `true`, a fixed **2 ms sleep follows every chunk** and the GPU rule below is skipped. It does not change `n_gpu_layers`. |
| `prompt_chunk_gap_ms` | `5` | GPU path only. A minimum time per chunk, measured from the chunk's start, plus 1 ms for every 2048 prompt tokens. The loop sleeps only for the part of the minimum the chunk did not already use. A chunk that takes longer gets no sleep. |

Pacing applies only to prompt encoding, not to token generation. None of these settings lowers sustained heat. To respond to heat, use:

- `setNThreads(n)`: non-blocking, applies before the next prompt chunk or reply token. Drive it from `ProcessInfo.thermalState` (iOS) or `PowerManager.getCurrentThermalStatus()` (Android). React Native has no call for these two, so your app needs a small native module. In both, 2 and more means the phone is hot:

  ```js
  const usual = model.n_threads;
  onThermalLevel((level) => { // from your native module
    model.setNThreads(level >= 2 ? Math.max(1, usual - 2) : usual);
  });
  ```
- Fewer `n_gpu_layers`, a smaller model, or a smaller `n_ctx`.

On Android, CPU-only models give each thread a fast core of its own, because on a warm phone two threads on one core stall each other. Asking for more threads than there are fast cores turns this off, so leave `n_threads` unset unless you have measured.

Idle CPU threads sleep almost at once instead of spinning, so a model that runs on the GPU leaves the CPU nearly idle, and lowering the thread count saves power.

---

## 6. Completion parameters

| Key | Default | Notes |
| --- | --- | --- |
| `messages` | none | OpenAI format. Content can be a string or parts (`text`, `image_url`, `audio_url`). `prompt` is the raw-text alternative (no template). |
| `temperature`, `top_p`, `top_k`, `min_p`, `repeat_penalty`, `repeat_last_n`, `presence_penalty`, `frequency_penalty` | the model's | Omitted = the GGUF's `samplingDefaults` if present, else llama.cpp's (`0.8 / 0.95 / 40 / 0.05`, repeat 1.0 over 64, presence 0, frequency 0). A small model remembers a chat and fills in tool calls better with calm values: for Qwen3.5 0.8B and 2B without thinking we measured `0.2 / 0.8 / 20 / 0`, `repeat_penalty: 1.05` over 64, `presence_penalty: 0`. A strong penalty makes it avoid names and numbers that were already said. For translations and reading text, leave penalties off. Sampling is not part of the cache key. |
| `n_predict` / `max_tokens` | `-1` | `-1` = until EOS or a stop string. Capped to the free context. |
| `stop` | template stops | Added to the template's own stop strings. |
| `seed` | init seed | |
| `grammar` | none | GBNF. Cannot be combined with `tools` unless `tool_choice` is `'none'` (that combination is an invalid-parameter error). |
| `tools` | none | OpenAI function tools. Needs `use_jinja: true` at init. |
| `tool_choice` | `'auto'` | `'auto'`, `'none'`, `'required'`, `{ type: 'function', function: { name } }`, or `{ type: 'allowed_tools', allowed_tools: { mode: 'auto' \| 'required', tools: [{ type: 'function', function: { name } }] } }`. A name that does not match exactly one tool fails the call with an invalid-parameter error and leaves the cache untouched. `'none'` keeps the tools in the prompt and blocks the start of a tool call, so only what is new is read. Models such as Llama, Qwen3 and Gemma also get a sentence about it at the end of the newest message. Required mode is always enforced. Whether the grammar also excludes the other tools depends on the model's template handler upstream (at b12780 Qwen3.5 still allows every listed tool), so pass only the tools you want when it matters. |
| `reasoning_budget` | init cap | See [recipe 3.2](#32-thinking-models-qwen3-qwen35-qwq-deepseek-r1-distills). |
| `n_keep` | `0` | Context shift: `0` keeps the system message when it is first and its render is a token prefix of the prompt, else half the context. `> 0` keeps that many tokens. `-1` stops instead of shifting. |
| `prompt_id` | `''` | A change from the previous non-empty value clears the KV cache. |
| `reset_kv_cache` | `false` | Force a full clear. |
| `ignore_eos` | `false` | Ignore end-of-generation tokens. |

`timings.prompt_n` is llama.cpp's own counter of tokens evaluated into KV this call. It can read one token high, because upstream counts per sync and the first generated token can land in it. Treat a hit as "small `prompt_n` next to a large `usage.prompt_tokens`", not an exact difference. Outputs can also differ slightly between `chunk_size` values and between a cache hit and a full encode: llama.cpp does not promise identical logits across batch sizes (`tools/server/README.md`, `cache_prompt`).

KV reuse is by tokens, as llama-server's `cache_prompt`: the cache keeps the longest common prefix of what it holds (the previous prompt and its reply) and the new prompt's tokens, and encodes the rest. There is no message key to manage. Hybrid / recurrent models (Qwen3.5) and sliding-window models (Gemma) cannot roll back to any position. For them the library keeps two snapshots of that part of the memory, as llama-server's context checkpoints: where the first user message starts (after the system message and tools) and where the last one starts. A changed prompt continues from the nearest one before the change; without one, everything is read again (`seq_rm`). For Qwen3.5-0.8B a snapshot takes 19 MB. One above 64 MB is not taken.

**Preparing a chat.** To have the first answer start at once, let the model read the system message and the tools before the user has typed anything: call `completion` with them, a short user message and `n_predict: 1`. When the user is quicker, call `stopCompletion()`: what was read so far stays, and the next call goes on from there.

### When a model repeats a tool call

Small models sometimes ask for the same thing twice. Do not run it again, and do not take the tools away: that changes the start of the prompt, and all of it is read again. Instead:

1. Answer the repeated call with a tool message such as `You already have this result, see above. Answer the user now.`
2. After the second such note, make one last call with the same `messages` and `tools` and `tool_choice: 'none'`. The model then has to answer in words.

This matters most with thinking off, the default: Qwen3.5's template then rewrites the end of the previous turn, so no follow-up question continues the old prompt exactly. On a Pixel 8 Pro the second question of a chat with a 1,840-token prompt starts after 2.2 s; reading everything takes 15 s. What an app has to do for it: [Getting the most from the KV cache](../README.md#getting-the-most-from-the-kv-cache).

**A failed call does not reject.** `completion` and `completionSync` give a result with `success: false`, and `error` says why, for example `Prompt too long`. `errorType` is 0 for an invalid parameter and 3 for a problem while the model was running. A call that `stopCompletion()` ends before the first word counts as failed too, with `Generation aborted`. A stop later gives a normal result with the text written so far, and never half a tool call. So check `success` before you use the text:

```ts
const r = await ctx.completion({ messages });
if (!r.success) throw new Error(r.error);
```

The result's `kv_cleared_reason` says why a call re-encoded from the start: `none`, `reset`, `media`, `prompt_id`, `no_prefix`, or `seq_rm`.

---

## 7. Streaming

Pass a callback as the second argument to `completion` / `completionSync`. `completion` batches chunks to about one call every 33 ms, with back-pressure toward the JS thread. `completionSync` calls back for each chunk:

```ts
let answer = '', thinking = '';
const r = await ctx.completion({ messages }, (chunk) => {
  // chunk.token: raw text (always present)
  if (chunk.reasoning_content) thinking += chunk.reasoning_content;
  if (chunk.content) answer += chunk.content;
  render(thinking, answer);
});
// r.choices[0].message.{content, reasoning_content} is authoritative
```

- `token` is the raw text, including `</think>` and tool-call markup, exactly as before.
- `content` and `reasoning_content` (chat calls only) are the parser's deltas, computed the same way llama-server streams them. They can trail `token` by a few tokens. By the time the promise resolves, their concatenation equals the final message.
- Tool calls are not streamed as deltas. Read them from the result.
- If the parser fails mid-stream, the deltas stop. `token` keeps flowing, and the final result is still parsed in full.

---

## 8. Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| `</think>` or thinking text inside `content` | `reasoning_format: 'none'`, or `use_jinja` off. Use `use_jinja: true` with the default `'auto'`. |
| Fine for a few hundred tokens, then repetition, drift, or forgotten instructions (Qwen, Llama 3) | RoPE overridden. Remove every `rope_*` / `yarn_*` key from your config. |
| A chat with tools fails with a template error such as `Callee is not a function` | The chat template inside an old GGUF does not run in llama.cpp. Download a newer GGUF of the model, or pass a working template as `chat_template`. |
| Thinking never ends | Thinking-only model with `reasoning_budget: 0`, or `n_ctx` too small. Set a positive budget (e.g. 2048), raise `n_ctx`, use the card's sampling (no greedy), and try `presence_penalty` ~1.5. |
| Thinking does not appear | Hybrid model with `reasoning_budget: 0` (thinking is off by design). Set `-1` or a cap at init. |
| Tool calls come back as text | `use_jinja` is off, or the template has no tool support. Check `finish_reason`: `tool_call_parse_error` carries the parser message. |
| `Invalid tool_choice: …` | The named function is not in `tools`, or the name is empty. |
| `initLlama` throws on `reasoning_format` | The value must be `'none'`, `'auto'`, `'deepseek'`, or `'deepseek-legacy'`. |
| Android: GPU or NPU never used | Only Snapdragon 8 Gen 3 and newer use them, see the table in [GPU.md](../GPU.md). The loaded model's `backend` says what it runs on. If it stays on the CPU, `adb logcat -s RNLlamaCpp` says why the library was not loaded. |
| The answer is empty | Look at `success` and `error` in the result: a failed call does not reject. |
| Long prompts crash or freeze the display on Android GPU | Lower `chunk_size` (64 or 32). Keep `prompt_chunk_gap_ms` at 5 or higher. |
