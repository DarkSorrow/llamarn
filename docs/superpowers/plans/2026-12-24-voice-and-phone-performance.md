# Voice to text, two models at once, and performance files

Status: waiting for approval. Nothing below is built yet. Library 0.12.0, llama.cpp b13665.

## Goal

An app records speech, gets the text on the phone, and gives that text to an LLM, on the phone or in the cloud. It works offline, for recordings of any length, without draining the battery. Every release is measured the same way, so a slowdown is seen before publishing.

**Not included:** recording (the app does it: `expo-audio` writes 16 kHz WAV), chat history, text to speech, live text while speaking, word timestamps. llama.cpp does not support word timestamps or live text for Cohere Transcribe 2.

## What was measured

48 FLEURS recordings in 8 languages (English, French, Spanish, German, Arabic, Japanese, Chinese, Korean), 553 s of speech, Q8 files from [ggml-org](https://huggingface.co/ggml-org/cohere-transcribe-2.0-nano-GGUF), on the M1 Pro. A small sample: good for comparing, not a benchmark.

| | Nano (450M) | 2B |
| --- | --- | --- |
| Download | 473 MB | 2266 MB |
| Memory, CPU | 0.9 GB | 2.8 GB |
| Wrong words, all languages | 5.6 % | 5.0 % |
| Mac CPU, 4 threads | 21x real time | 6x |
| Mac GPU | 41x | 19x |

Korean is the weakest: 13 % of its letters are wrong with both models. Without Korean it is 3.9 % for Nano and 3.3 % for 2B. Leaving the language out was as accurate as naming it (Nano).

On real phones, 71 s of speech on the CPU:

| Phone | Nano | 2B |
| --- | --- | --- |
| Galaxy S25 | 4.6 to 5.2 s (GPU: 2.7 s, first time 4.1 s) | not measured, the test time ran out during the download |
| Pixel 8 Pro | 9.2 to 10.8 s | 39 s, then 54 s when warm. Uses about 2 GB |
| Galaxy A36, 6 GB | 9.5 to 10.7 s | 46 to 47 s, with 0.7 GB of memory left |

## What is wrong today

| Where | Problem | Seen or read |
| --- | --- | --- |
| `mtmd_eval_chunks_batched`, `cpp/rn-completion.cpp` | llama.cpp cuts recordings over about 30 s into parts. This model reads one part at a time, and we keep only the last. A 47 s recording lost its first half, with no error. | Seen |
| `transcribeAudioJsi`, `cpp/LlamaCppModel.cpp` | `language` is ignored. | Read |
| same | No temperature is set, so words are picked with some chance. Transcription has to be exact. | Read |
| `PureCppImpl::rn_ctx_` | One slot for one model. A second `initLlama` deletes the first model while its JS object still points to it: a crash when it is used again. | Read |
| `LlamaCppModel::release()` | Frees the audio or image part, but not the model itself. That stays until the next model has loaded, so both are in memory for a while. | Read |
| `LlamaCppModel.cpp` | The same 50 lines of promise and thread code, five times. | Read |

An unknown language code gives no error either: the model just guesses the language.

## Approaches

1. **Its own file, same method (chosen).** `transcribeAudio` stays on the model object. New `cpp/rn-transcribe.{h,cpp}` does the work in plain C++, with no JSI. Testable on the Mac, and the chat code stays as it is.
2. *A separate `initTranscriber`.* Cleaner types, but it would copy the loading, memory and GPU decisions of `initLlama`.
3. *Fix it inside `run_chat_completion`.* Fewest lines, but that function already serves text, tools, images and the prompt cache. Speech needs none of these.

## API

```ts
transcribeAudio(
  path: string,                          // WAV, MP3 or FLAC
  options?: { language?: string },       // 'fr' or 'fr-FR'. Left out = detected
  onSegment?: (s: TranscriptSegment) => void,
): Promise<TranscriptResult>             // { text, segments: [{ start_s, end_s, text }], stopped }
```

Existing calls keep working. `segments` was always empty and now has one entry per part of up to 35 s. The app joins voice and LLM:

```ts
const { text } = await voice.transcribeAudio(path);
await chat.completion({ messages: [...messages, { role: 'user', content: text }] });
```

## Steps

Each step starts with a failing test and ends with the whole native suite.

### 1. Every model object owns its model

- Move `rn_ctx_` and `init_result_` out of `PureCppImpl` into one owner struct. `LlamaCppModel` holds it. `PureCppImpl` keeps weak references, only to stop running work when the app reloads.
- `release()` stops the running work, waits for it off the JS thread, then frees model, context and audio part, and only then resolves.
- Tests: load A, load B, use A. Load, release, and compare the memory before and after.

### 2. One helper for background work

- Replace the five copies with one helper on React Native's `AsyncPromise` (`react/bridging/Promise.h`): run on a thread, resolve or reject on the JS thread, never leave a promise open.
- Move `transcribeAudio` and `visionReasoning` first, `completion` last. No change in behaviour.

### 3. `rn-transcribe.{h,cpp}`

- `run_transcription(rn_llama_context *, const rn_transcribe_options &, on_segment)` returns the existing `TranscriptResult`.
- Prompt from llama.cpp's own `common_chat_get_asr_prompt`, as its server does. So Qwen3-ASR and the others it knows get the right prompt too.
- Encoder-decoder models: for each part clear the cache, encode, decode, append, report. Other audio models: as today.
- Always the most likely word (temperature 0), with a limit on words per part, so a model that repeats itself stops.
- `language`: accept `fr-FR`, and reject a code the model does not have, with a message.
- `stopCompletion` works between words and between parts, and returns what is done with `stopped: true`.
- Segment times come from each part's share of the recording.
- Tests with Nano: the 47 s recording keeps every sentence; two runs give the same text; a wrong language is an error; stopping after the first part returns it; silence and a damaged file do not crash.

### 4. Battery

- The audio part does most of the work and has a fixed number of threads: `setNThreads` does not reach it, and llama.cpp has no call to change it. For long recordings, keep a pause between parts, longer after `setNThreads` was lowered.
- Start on the CPU. Use the GPU for speech only on phones where step 5 shows the same text and less CPU time.

### 5. Performance files, in `perf/`

```
perf/
  README.md         how to run, what the numbers mean
  audio/            6 short FLEURS recordings and their text (CC-BY, credited)
  run.py            mac | firebase | browserstack
  compare.py        this run against the last release
  results/0.12.0.json, ...
```

- One line per phone and case: load time, reading and writing speed, seconds of speech per second, wrong words, free memory, and **CPU time per second of work**, which stands in for battery. Phones in a test lab are plugged in, so they cannot measure the battery itself. That needs your Pixel, unplugged, for 10 minutes.
- Cases: chat on the CPU, chat on the GPU, chat again after 5 minutes of work (heat), speech with Nano, speech with 2B where it fits, both models at once.
- **Every library we ship gets one phone that uses it:** the 7 CPU builds, OpenCL, and Metal. Each result names the library that was really loaded. Vulkan is shipped but not chosen on any phone: measure it once more, then decide whether to keep shipping it (23 MB).
- `compare.py` fails when speed drops by more than 15 %, or when an answer or transcript changes.
- `PhoneCheckScreen` gets the cases. `scripts/phone_check_browserstack.py` moves into `run.py`. `perf/` is not in `package.json` `files`, so apps never download it.
- Firebase: the billing check stays, five phones a day.

### 6. Documentation

`README.md`, `INTERFACE.md`, `docs/CONFIGURATION.md` (voice recipe: which model on which phone), and `BREAKING.md` for `release()` and `segments`.

## Which model on which phone

- **Nano by default.** It fits next to a chat model.
- **2B only when asked for,** and only on phones with about 12 GB of memory or more. Its audio part is 2.1 GB and is loaded completely. The app should compare `availableMemoryMB` with the file sizes first.

## How we know it works

Native suite, TypeScript, Jest, iOS simulator and Android emulator, then `perf/run.py` on phones: the example app transcribes a recording, gives the text to the chat model while both are loaded, and releases both. Real iPhones need BrowserStack app testing, which is not active on the account yet.
