# Breaking changes

This file lists **breaking changes and migration notes** so they are easy to find outside the main README.

---

## llama.cpp b13665: GPU layers by free memory, NDK r29

- **`optimalGpuLayers` can now be every layer, or 0.** It used to be a fixed share of the total RAM, never more than 75 % of the layers and never less than 1. Now it is what fits in free memory. Expect more GPU memory use on phones with room, and 0 on phones without. **Migration:** none if you pass it on as `n_gpu_layers`. Do not assume it is above 0 when `gpuSupported` is true; use `isCpuOnly`.
- **`n_gpu_layers` above 0 is an upper limit.** It is lowered when the layers do not fit, instead of risking that the system closes the app. `-1` means as many as fit. `0` now uses no GPU memory at all.
- **`n_threads` defaults to the fast cores** (2 to 6; 2 on an iPhone) instead of cores − 2. Pass `n_threads` to choose yourself.
- **The Snapdragon NPU (Hexagon) is no longer used, and its libraries are no longer in the package.** That saves about 10 MB in each arm64 app. It can give wrong answers with this llama.cpp version, see [GPU.md](GPU.md#why-the-snapdragon-npu-is-not-used). Before, layers were split between OpenCL and Hexagon. **Migration:** none. `useLegacyPackaging` is not needed any more for this library.
- **A damaged or missing model file gives the reason.** `loadLlamaModelInfo` and `initLlama` reject with it, for example `invalid magic characters: '<htm', expected 'GGUF'` for a download that saved an error page. It used to be `no details`.
- **The Android GPU is chosen by model.** OpenCL runs on the Adreno 830 and newer (Snapdragon 8 Elite), where it reads prompts more than twice as fast as the CPU: 961 instead of 454 tok/s on a Galaxy S25, 1074 instead of 390 on a Galaxy S26 Ultra. All other phones use the CPU, and Vulkan is no longer used. On a Pixel 8 Pro the same agent task takes 20 s and about 160 J of battery, instead of 127 s and 393 J with the old Vulkan split. `gpuSupported` is now false on those phones. The full table is at the top of [GPU.md](GPU.md).
- **OpenCL works again on Android.** The entry that lets an app open the system's OpenCL library was missing from the manifest since November 2025, so every phone used the CPU. Your app gets it with the next build.
- **The first start on such a phone uses the CPU.** OpenCL compiles its kernels once, 21 to 26 s, now in the background. Until then `loadLlamaModelInfo` returns `gpuSupported: true` with `optimalGpuLayers: 0`. **Migration:** call `loadLlamaModelInfo` before every load and do not store its GPU values.
- **iPhones start at once.** The first start used to compile the Metal kernels on the phone (35 s on an iPhone 12, 18 s on an iPhone 16). They are now compiled in the package. In exchange, BF16 tensors run on the CPU on iPhones. **Migration:** use F16 instead of BF16 image projectors.
- **The iOS minimum is now `16.4`** (was 15.1). The prebuilt llama.cpp framework has needed it for some time; the podspec now says so. **Migration:** set `platform :ios, '16.4'` or higher in your Podfile. With Expo, set `ios.deploymentTarget` in `expo-build-properties`.
- **iPhones older than A14 (iPhone 8 to 11, SE 2) use the CPU**, because llama.cpp's fast Metal kernels need an A14.
- **A GPU that crashes the app twice in a row is no longer used** until the system or the library is updated, or a week has passed.
- **`loadLlamaModelInfo` reads only the metadata**, so it no longer loads the whole model into memory.
- **What the library learns about a phone and a model is remembered** in `rnllama-notes`, in the app's cache folder, so later loads skip the lookups and checks. A system or library update clears it. Deleting the file is safe.
- **Each CPU thread gets a fast core of its own on Android.** Once a phone is warm, Android could put two threads on one core, and replies stalled for seconds. On a warm Pixel 8 Pro this reads prompts at 114 instead of 66 tok/s, with no stalls. Not used when you ask for more threads than there are fast cores, or when a GPU is used.
- **Follow-up questions on Qwen3.5 no longer read the whole chat again.** With thinking off (the default) every new question did, with `kv_cleared_reason: 'seq_rm'`. Now the library continues from a snapshot: 2.2 s instead of 15 s to the first word on a Pixel 8 Pro, with an 1,840-token prompt. It takes up to two snapshots of 19 MB each for Qwen3.5-0.8B. **To profit from it, the app has to keep the system message and tools unchanged between turns.** Move text that changes (date, memory of recent records) from the system message to the last user message. See [Getting the most from the KV cache](README.md#getting-the-most-from-the-kv-cache).
- **Sliding-window models (Gemma) read the prompt again when the window before the change is gone.** Before, they continued without it.
- **`setNThreads` also applies while the prompt is read**, and lowering the count now lowers CPU use.
- **`tool_choice` can add a hint to the last user message.** llama.cpp now does this for some values, as llama-server does. Changing `tool_choice` between turns can therefore reduce how much of the prompt is reused.
- **Android libraries are built with NDK r29 (`29.0.14206865`) for API 30 and later** (was r28c and API 31). Your app can stay on React Native's default NDK 27.1.
- **The Android libraries no longer carry debug info**, about 70 MB instead of 580 MB unpacked. The code and the function names in crash reports are the same.

---

## 0.11.4: KV reuse by tokens, message `id` removed

- **The KV cache is reused by token prefix**, as llama-server's `cache_prompt`. The native side keeps the tokens it holds (the last prompt and every decoded reply token) and, on the next chat call, keeps the longest common prefix with the new prompt's tokens. Up to 0.11.3, reuse went by message `id` and each message's boundary came from rendering the messages up to it on their own. A template that renders a turn differently once more messages follow (Qwen3 / Qwen3.5 drop an earlier turn's think block) then made the next call reuse KV that did not match the prompt, with no error. Token reuse cannot do that: a position is reused only when its token is the same.
- **`LlamaMessage.id` is removed.** Passing it is a TypeScript error; at runtime it is ignored. **Migration:** stop sending ids. Send the same history each turn; reuse stops where the tokens differ.
- `kv_cleared_reason` keeps its values. `no_prefix` now means no common token prefix. `seq_rm` also covers hybrid / recurrent models (Qwen3.5) asked to roll back into an earlier prompt (an edited earlier message): they can drop the previous reply, not more.
- `n_keep: 0` keeps the system message when it is first and its own render is a token prefix of the prompt, else half the context.
- **Fixed:** an embedding call cleared the cache but left the chat's reuse state, so the next chat call could reuse the embedding's KV.

---

## llama.cpp b12780: model defaults, reasoning, tool_choice, streaming

Configuration guide: [docs/CONFIGURATION.md](docs/CONFIGURATION.md).

- **RoPE / YaRN now come from the model.** `rope_freq_base`, `rope_freq_scale`, and `yarn_*` used to default to fixed numbers (`10000`, `1.0`, …) that overrode every GGUF. Qwen2.5/3 (base 1e6) and Llama 3 (5e5) degraded after a few hundred tokens. The defaults are now llama.cpp's "use the model" sentinels. **Migration:** delete any `rope_*` / `yarn_*` values your app copied from the old docs.
- **`reasoning_format` defaults to `'auto'`** (was `'none'`). Thinking text moves from `message.content` to `message.reasoning_content`, the same as llama-server. **Migration:** read `reasoning_content`, or pass `reasoning_format: 'none'` to keep the old output. An unknown value now makes `initLlama` throw.
- **`tool_choice` accepts the OpenAI objects.** `{ type: 'function', function: { name } }` and `{ type: 'allowed_tools', … }` are passed to llama.cpp's parser instead of being collapsed to `'required'`. A name that matches no supplied tool now fails the call with an invalid-parameter error (`Invalid tool_choice: …`).
- **`parallel_tool_calls` is honored.** Chat calls with tools always allowed parallel calls before, whatever the flag said. Now an explicit `true` / `false` at init decides. When omitted, it follows the template's capability, as llama-server does, so templates that support parallel calls (Qwen3.5 does) behave as before.
- **Streaming adds `content` and `reasoning_content` deltas** next to `token` on chat calls (additive). The callback type is `LlamaStreamChunk`.
- **Fixed:** `transcribeAudio` and `visionReasoning` stopped after the first generated token.
- **Fixed:** a context shift failed the completion (error `vector`) once the reply was longer than the prompt. That's typical for long thinking with `n_predict: -1` on models that can shift (attention models such as Qwen2.5/3, Llama, Gemma). `usage.prompt_tokens` is also no longer reduced after a shift.
- **Fixed:** the last streamed batch could be dropped when the JS thread was busy at the end of a completion.
- **Removed from the API** (none of them did anything natively): `initLlama` options `thinking_forced_open`, `parse_tool_calls`, `vocab_only`, `logits_all`, `grammar` (pass `grammar` per completion); the completion option `chat_template` (set it on `initLlama`); the context methods `detectTemplate`, `loadSession`, `saveSession`, which were typed but never implemented. Passing a removed option is now a TypeScript error. At runtime it is still ignored.
- **Android:** the library manifest no longer lists our own `libggml-*` / `libggml-htp-*` files as `<uses-native-library>`; only the system `libOpenCL.so`, `libvulkan.so`, `libcdsprpc.so` remain. Hexagon needs extracted native libs: `useLegacyPackaging true` (bare) or `expo-build-properties` `android.useLegacyPackaging: true` (Expo). The arm64 CPU loader now also tries the `armv9.*` variants.

---

## React Native 0.88.1 and llama.cpp b12651

- The library is built and tested against React Native `0.88.1` and React `19.3.0`, the versions used by Expo SDK 58.
- The iOS minimum is now `15.1` (`RNLlamaCpp.podspec`), matching React Native 0.88.
- Apps built with Xcode 27 (iOS 27 SDK) must use the UIScene lifecycle, or UIKit traps at launch. The example app shows the React Native 0.88 `SceneDelegate` setup.
- The jest preset moved: use `"preset": "@react-native/jest-preset"` instead of `"react-native"`.

### Dev dependency advisories

`npm audit --omit=dev` on the library reports nothing that reaches consumers, because the library has only `peerDependencies`. The remaining advisories come from dev tooling and have no fixed upstream release:

- `deepmerge` 4.3.1 (GHSA-gcqx-w48m-w2h4, low), via `jest` → `jest-config`, and via `@react-native-community/cli` → `cli-config` in the example app. 4.3.1 is the latest release. `npm audit fix --force` would downgrade the CLI to 11.4.1.
- `glob` 13 and `minimatch` 10 (moderate), via `react-native-builder-bob` 0.44.1, which pins `glob@^13`. They only run at build time to compile `lib/`.

---

## Streaming API simplification

### Removed: `token_rate_cap` and `token_buffer_size`

Both fields are **removed** from `LlamaCompletionParams`. Passing them is now a TypeScript type error.

- **`token_rate_cap`** — the sleep-based rate cap did not reduce GPU thermal load (the GPU finishes its compute before the sleep fires). It only delayed the display, not the heat. Removed entirely. Use `setNThreads()` for actual thermal control.
- **`token_buffer_size`** — display cadence is now controlled internally by a 33ms time-based flush (~30fps). No caller configuration needed or accepted.

**Migration**: remove any `token_rate_cap` or `token_buffer_size` from your `completion()` call sites.

### New: `model.setNThreads(n: number)`

Reduces inference thread count at runtime — the correct lever for thermal management.

```typescript
// On iOS thermal state change (NSProcessInfo.processInfo.thermalState):
// On Android thermal event (PowerManager.getThermalStatus()):
const factors = { nominal: 1.0, fair: 0.75, serious: 0.5, critical: 0.25 };
model.setNThreads(Math.max(1, Math.round(baseThreads * factors[thermalState])));
```

**Non-blocking**: `setNThreads` returns immediately — the JS/UI thread is never stalled. The new thread count takes effect on the next `llama_decode` call inside the inference thread. Safe to call during active generation.

### Streaming correctness fix

Partial stop-word characters (e.g. the `<` in `<|im_end|>`) are now correctly held until the full stop word is confirmed before deciding to discard or display them. Apps that filtered control-token fragments from streaming output can remove that workaround.

---

## Recommended model loading pattern

**Always call `loadLlamaModelInfo` before `initLlama`.** The function returns three fields specifically designed to be passed directly to `initLlama`:

| Field | Pass as | What it does |
|-------|---------|--------------|
| `optimalGpuLayers` | `n_gpu_layers` | Layers that fit on the GPU in free memory: all, some or 0. See the b13665 entry. |
| `suggestedChunkSize` | `chunk_size` | Prompt-ingestion chunk size: 32 for CPU-only devices, 128 for GPU devices |
| `isCpuOnly` | `is_cpu_only` | Enables CPU pacing path during prompt encoding (`true` = 2 ms sleep/chunk) |

`loadLlamaModelInfo` also returns `totalMemoryBytes` and, for a plain attention cache, `kvBytesPerToken` (f16 K and V for one token). Hybrid and MLA models omit `kvBytesPerToken`. `initLlama` does not clamp `n_ctx`. The app applies the ceiling.

```typescript
// Text-only model
const info = await loadLlamaModelInfo(modelPath);

const model = await initLlama({
  model:        modelPath,
  n_ctx:        4096,
  n_gpu_layers: info.optimalGpuLayers,
  chunk_size:   info.suggestedChunkSize,
  is_cpu_only:  info.isCpuOnly,
  prompt_chunk_gap_ms: 5, // new: deterministic GPU inter-chunk gap
  use_jinja:    true,
});
```

```typescript
// Vision model — pass mmprojPath so VRAM is split between LLM layers and projection model
const info = await loadLlamaModelInfo(modelPath, mmprojPath);

const model = await initLlama({
  model:        modelPath,
  mmproj:       mmprojPath,
  capabilities: ['vision-chat'],
  n_ctx:        4096,
  n_gpu_layers: info.optimalGpuLayers,  // already accounts for mmproj VRAM reservation
  chunk_size:   info.suggestedChunkSize,
  is_cpu_only:  info.isCpuOnly,
  prompt_chunk_gap_ms: 5,
  use_jinja:    true,
});
// info.mmprojSizeMB tells you how many MB were reserved for the projection model
```

**All `initLlama` parameters remain fully overridable.** The values from `loadLlamaModelInfo` are starting points; explicit values in `initLlama` always win:

```typescript
// Override chunk_size for a specific use case, keep the rest from info
const model = await initLlama({
  ...baseParams,
  chunk_size:   64,          // override suggested 128
  n_gpu_layers: info.optimalGpuLayers,
  is_cpu_only:  info.isCpuOnly,
});
```

**Why `chunk_size` and `n_batch` are different:**
- `n_batch` is the maximum batch allocation size passed to `llama_batch_init` — it controls the internal buffer.
- `chunk_size` is the number of tokens actually sent to `llama_decode` per call during **prompt ingestion only** (generation is unaffected). Smaller chunks let the OS scheduler run between GPU submits, preventing SurfaceFlinger fence timeouts on Android (`mLastRetireFence not released during 40ms`) and keeping the UI runloop alive on CPU-only devices.

## Completion cache keys

`config_id`, `token_rate_cap`, and `token_buffer_size` are removed. Do not send them.

Reuse uses the message `id` and an optional `prompt_id`. Sampling changes do not clear KV. Tools and `enable_thinking` are already in the render identity. A chat result includes `timings.prompt_n` (tokens evaluated this call), `context_shifted`, `kv_cleared_reason`, and `reasoning_budget_active`. `usage.prompt_tokens` stays the full prompt length. A context shift keeps the leading message ids that still sit inside the kept head.

### Completion request naming (snake_case only)

Completion parameters are consumed as snake_case keys. If your app sends camelCase aliases, migrate to canonical names.

- Use `reset_kv_cache` (not `resetKvCache`).
- Use canonical sampling keys like `top_p`, `top_k`, `min_p`, `repeat_penalty`, `frequency_penalty`, `presence_penalty`.

### What app teams must know

- Pass a stable `id` on each message that should be reused. Change the id when that message's content changes.
- `prompt_id` is optional. A change from the previous non-empty value clears KV. An empty value does not.
- Do not hash tools or sampling into a second cache key.
- Update finish-reason handling to include `tool_call_parse_error`.

### Behavioral updates in this release

- Cache-hit path renders with full tool and template inputs.
- Tool-call parse failures are surfaced as:
  - `finish_reason: "tool_call_parse_error"`
  - `tool_call_parse_error: "<parser message>"`
- Prompt ingestion pacing uses deterministic sleeps:
  - CPU: fixed 2 ms per chunk
  - GPU: `prompt_chunk_gap_ms` minimum inter-chunk gap

### Compatibility note

If your client only accepts `finish_reason` in `stop | length | tool_calls`, add support for `tool_call_parse_error` before rolling out this version.

---

## llama.cpp b12651 chat parse

Tool-call and thinking splits follow llama.cpp `tools/server`: the native side passes the sampled token ids into the chat parser. Callers do not pass token ids. No completion field was added or removed for this.

---

## Multi-turn conversations with thinking models

**Breaking change**: The bridge returns the model's raw output in `content`, which for thinking models (Qwen3, DeepSeek-R1, etc.) includes `<think>…</think>` blocks. You **must** strip these and store the thinking separately in `reasoning_content` before feeding the message back as history. If you pass the raw content back unchanged, the chat template receives malformed input and the app crashes on the second turn.

**Native behavior (KV cache):** The same `llama_context` is reused. A leading run of messages with the same non-empty `id` is not re-encoded. The first empty id, a `prompt_id` change, a render-identity change (Jinja, reasoning format, template, tool choice, grammar, or tools), media, or `reset_kv_cache: true` clears and encodes again. A context shift keeps the first message boundary (with `n_keep: 0`) and the ids inside it, so the next turn can still hit on the system message. Ids after it are dropped. Do not assume every call clears the cache.

**Example app:** `example/src/ModelChatTestScreen.tsx` shows the full pattern: `reasoning_content` on the `Message` type, an `extractThinking()` helper, `messageToApiPayload` forwarding `reasoning_content` to native, and assistant messages built with clean `content` + optional `reasoning_content` for normal replies, tool-call turns, and the final reply after tools.

```js
/**
 * Strip <think>…</think> from the start of model output.
 * Returns clean content for history and the raw thinking text separately.
 */
function extractThinking(content) {
  const match = content.match(/^<think>([\s\S]*?)<\/think>\s*/);
  if (!match) return { thinking: null, content };
  return { thinking: (match[1] ?? '').trim(), content: content.slice(match[0].length) };
}

// After receiving a completion:
const raw = result.choices[0].message.content;
const { thinking, content } = extractThinking(raw);

// Add the assistant message to history with clean content:
messages.push({
  role: 'assistant',
  content,                                          // response text only, no <think> tags
  ...(thinking ? { reasoning_content: thinking } : {}), // thinking in its own field
});

// On the next turn, send the full messages array as-is.
// The native bridge passes reasoning_content through to the chat template,
// which renders it correctly (e.g. Qwen3's jinja wraps it back in <think> tags
// during prompt construction without corrupting the conversation structure).
const nextResult = await context.completion({ messages, temperature: 0.6 });
```

---

## GGUF chat templates vs llama.cpp Jinja (tools / early Qwen3)

**What’s going on:** This is often a **version mismatch**, not a random React Native or Android bug.

* **Current LlamaRN** ships with a **recent llama.cpp**, which runs the model’s embedded chat template via **llama.cpp’s C++ Jinja-lite engine** (not full Python Jinja).
* Some **early Qwen3 (and similar) GGUFs** ship with templates that assume **Python-like Jinja**, e.g. calling `lstrip` as a **function** in places where the C++ engine only exposes **`lstrip` as a string method** (or similar).
* When that happens, the native runtime can throw (e.g. `Callee is not a function … (hint: 'lstrip')`) and **abort during template application** (often with **tools + `use_jinja: true`**), **before** your JS payload is the real issue.

**Why newer llama.cpp can “make it worse”:** Older stacks sometimes **didn’t execute** templates the same way; newer llama.cpp **parses and runs** them more strictly, so **old template + new parser/runtime** can surface **native crashes** that didn’t show up before.

**Fixes (ranked):**

1. **Prefer a newer GGUF** — Re-download / use a **recently re-exported** model for your family (Qwen3, etc.). Templates are often fixed or aligned with the runtime.
2. **Override or bypass the embedded template** — If your API supports it, supply a **custom chat template** or **disable** the embedded one and **build the prompt yourself** (system / user / history / tools as plain text). This removes dependence on broken metadata.
3. **Patch the GGUF metadata** (advanced) — Inspect the template (e.g. via `llama-cli --dump-metadata` or equivalent), replace unsupported patterns (e.g. problematic `lstrip` usage) with simpler equivalents, repack.
4. **Workarounds** — Where the binding allows, **turning off Jinja / autoparser-style paths** for that flow can avoid executing the broken template (often at the cost of **losing** automatic tool grammar / template integration).

**What usually does *not* help alone:** Tweaking only `messages` in JS (e.g. `content: null` vs `''`) when the crash is already in **Jinja execution** of the embedded template.

**Quick check:** If a **plain `prompt`** completion works but **chat + tools + Jinja** crashes, treat it as **template/runtime compatibility**, not app logic.

**Production note:** For mobile apps, **owning your prompt format** (assemble system, history, tools, and user text in one place) is often more **predictable** than relying on every vendor GGUF template across versions.

---

## Version 0.7.0

Use this section as the basis for release notes when publishing **v0.7.0**.

### Breaking / migration

- **Thinking models (multi-turn):** Same as [Multi-turn conversations with thinking models](#multi-turn-conversations-with-thinking-models) above: assistant `content` may include embedded thinking tags; strip them and pass **`reasoning_content`** when updating history, or the chat template can break and the app may crash on later turns.
- **KV cache:** A matching message-id prefix is reused. See the KV paragraph in [Multi-turn conversations with thinking models](#multi-turn-conversations-with-thinking-models). The older "every completion clears the cache" note does not describe this tree.

### Compatibility / operational

- **Old GGUF chat templates + new llama.cpp Jinja:** Some early Qwen3 (and similar) GGUFs embed templates that assume Python Jinja behavior; llama.cpp’s C++ Jinja runtime may **native-crash** on patterns such as `lstrip` used as a global call. Prefer updated GGUFs, override the template, or avoid Jinja for that path—see **GGUF chat templates vs llama.cpp Jinja** above.

### Docs / example

- **`BREAKING.md`** added so breaking changes are discoverable without reading the full README.
- Example app (`example/src/ModelChatTestScreen.tsx`) demonstrates `extractThinking`, `reasoning_content`, and `messageToApiPayload` for thinking + tools flows.

---

## Sampling defaults now come from the model, not llama.cpp hardcodes

**This is a behavioral breaking change.** `initLlama` now reads GGUF-embedded sampling parameters at load time and uses them as the default for every `completion()` call on that context.

**Before:** Omitting `temperature` (or any sampling param) from `completion()` fell back to llama.cpp hardcoded values (e.g. `temperature: 0.8`).

**After:** Omitting a sampling param falls back to whatever the model author embedded in the GGUF. Qwen3 thinking models embed `temperature: 0.6`, `top_k: 20` — those are now active by default without you passing them.

**If you see different output after upgrading**, either pass your preferred values explicitly or use `samplingDefaults` from `loadLlamaModelInfo` as your baseline:

```typescript
const info = await loadLlamaModelInfo(modelPath);
const sd = info.samplingDefaults ?? {};

const result = await model.completion({
  messages,
  temperature:    userTemp ?? sd.temperature    ?? 0.8,
  top_p:          sd.top_p          ?? 0.9,
  top_k:          sd.top_k          ?? 40,
  min_p:          sd.min_p          ?? 0.05,
  repeat_penalty: sd.repeat_penalty ?? 1.1,
});
```

### Sampling override priority chain

1. **JS explicitly sends a value** → used as-is
2. **JS omits the field** → GGUF-embedded defaults (loaded at `initLlama` time) apply
3. **GGUF has no metadata** → llama.cpp hardcoded defaults apply

Omitting a field is now safe and intentional — you only need to pass a value when overriding the model's recommendation.

### What's in `samplingDefaults`

Only fields the model actually specifies are present (never `null` or `0` as a placeholder):

| Key | Type | Description |
|-----|------|-------------|
| `temperature` | `number` | Sampling temperature |
| `top_p` | `number` | Top-p (nucleus) sampling |
| `top_k` | `number` | Top-k sampling |
| `min_p` | `number` | Min-p filtering |
| `repeat_penalty` | `number` | Repetition penalty |
| `repeat_last_n` | `number` | Window size for repeat penalty |
| `mirostat` | `number` | Mirostat mode (0 = off) |
| `mirostat_tau` | `number` | Mirostat target entropy |
| `mirostat_eta` | `number` | Mirostat learning rate |
