# LlamaRN

Run language models on the phone itself, in React Native. A thin Turbo Module around [llama.cpp](https://github.com/ggml-org/llama.cpp) for iOS and Android: offline, and nothing leaves the device.

- **Chat and text**, streamed, with tool calling and thinking models
- **Speech to text**, also for long recordings
- **Images** in a chat, and image and text embeddings
- **Picks the fastest safe setup for each phone:** GPU or CPU, how much of the model fits in memory, how many cores
- **Reuses what it already read**, so the next question in a chat starts quickly

What to expect from a small model (Qwen3.5-0.8B Q4_K_M), in tokens per second:

| Phone | Runs on | Reads | Writes |
| --- | --- | --- | --- |
| Galaxy S25 | GPU | 961 | 64 |
| iPhone 16 | GPU | 401 | 65 |
| iPhone 12 | GPU | 240 | 39 |
| Pixel 8 Pro | CPU | 206 | 39 |
| Galaxy A36 | CPU | 162 | 19 |

## Install

```sh
npm install @novastera-oss/llamarn
```

You need:

- React Native with the New Architecture. Tested with 0.88.
- iOS 16.4 or newer: `platform :ios, '16.4'` in the Podfile, then `pod install`.
- Android 11 (API 30) or newer: `minSdkVersion = 30`.
- With Expo: a development build, not Expo Go. Set `ios.deploymentTarget` and `android.minSdkVersion` with `expo-build-properties`.

Upgrading? See [BREAKING.md](BREAKING.md).

## Quick start

Models are `.gguf` files. Download one to the phone, then:

```js
import { initLlama, loadLlamaModelInfo } from '@novastera-oss/llamarn';

const info = await loadLlamaModelInfo(path); // what fits on this phone right now

const model = await initLlama({
  model: path,
  n_ctx: 4096,
  n_gpu_layers: info.optimalGpuLayers,
  chunk_size: info.suggestedChunkSize,
  is_cpu_only: info.isCpuOnly,
  use_jinja: true, // the model's own chat format, needed for tools and thinking
});

const messages = [
  { role: 'system', content: 'You are a helpful assistant.' },
  { role: 'user', content: 'Tell me about quantum computing.' },
];
const result = await model.completion({ messages }, (chunk) => {
  if (chunk.content) show(chunk.content); // the reply as it is written
});
const reply = result.choices[0].message.content;

await model.release(); // when you are done with the model
```

- **Call `loadLlamaModelInfo` before every load** and do not store its values: they depend on the free memory. It reads only the start of the file.
- **Leave out `temperature` and the other sampling options** unless you have a reason. The model's own recommended values are used.
- **Option names are written with underscores** (`top_p`, `max_tokens`). Other spellings are ignored.
- **Always `release()`.** An unreleased model can keep its memory, and the system may close the app. Wait for it before you load the next model.
- **To stop a reply**, call `model.stopCompletion()`.

Without a chat, for plain text: `const { text } = await model.completion({ prompt: 'Once upon a time', n_predict: 100 })`.

## A chat with several questions

Send the whole history each time. The library compares it with what it already read and only reads what is new.

```js
messages.push(result.choices[0].message);
messages.push({ role: 'user', content: 'Tell me more.' });
const next = await model.completion({ messages });
```

### Getting the most from the KV cache

Reading is the slowest part of a chat on a phone, and it costs battery. What was read is only reused up to the first change. For an agent with a long system message this decides whether an answer starts in 2 seconds or in 15 (Pixel 8 Pro).

| Do | Why |
| --- | --- |
| Keep the system message identical from turn to turn | Everything after a changed word is read again. With Qwen3.5 the whole prompt is |
| Put what changes (date, place, recent records, the open page) in the **last user message** | It is new text there anyway |
| Send the same `tools` in the same order, with the same `tool_choice` | A change there clears the cache |
| Send replies back exactly as they came | A shortened reply is read again, and everything after it |
| When the history gets too long, drop many old messages at once | After every drop, everything behind the system message is read again |
| Keep the model loaded between chats | A new chat with the same system message and tools only reads its first question |

To check it, log `timings.prompt_n` and `kv_cleared_reason` of each result. From the second question on, `prompt_n` should be about as long as the last turn, and `kv_cleared_reason` should be `none`. All reasons: [Completion parameters](docs/CONFIGURATION.md#6-completion-parameters).

## Tools

```js
const result = await model.completion({
  messages: [{ role: 'user', content: "What's the weather in Paris?" }],
  tools: [{
    type: 'function',
    function: {
      name: 'get_weather',
      description: 'Get the current weather in a place',
      parameters: {
        type: 'object',
        properties: { place: { type: 'string' } },
        required: ['place'],
      },
    },
  }],
});

const { finish_reason, message } = result.choices[0];
if (finish_reason === 'tool_calls') {
  for (const call of message.tool_calls) {
    run(call.function.name, JSON.parse(call.function.arguments));
  }
}
```

Needs `use_jinja: true` and a model made for tools. Small models sometimes answer in words instead, or make an answer up. `temperature: 0` helps, and `tool_choice: 'required'` forces a call. `finish_reason` is `tool_call_parse_error` when the model wrote a call that cannot be read.

## Thinking

Off by default. Turn it on when you load the model:

```js
const model = await initLlama({ ...options, n_ctx: 8192, reasoning_budget: -1 }); // or a limit in tokens, e.g. 1024

const { content, reasoning_content } = (await model.completion({ messages })).choices[0].message;
```

Sampling values and what to do when it never stops: [Thinking models](docs/CONFIGURATION.md#32-thinking-models-qwen3-qwen35-qwq-deepseek-r1-distills).

## Speech to text

```js
const speech = await initLlama({
  model: '/path/to/cohere-transcribe-2.0-nano-Q8_0.gguf',
  mmproj: '/path/to/mmproj-cohere-transcribe-2.0-nano-Q8_0.gguf',
  capabilities: ['audio-transcribe'],
  n_ctx: 1024,
});

const { text } = await speech.transcribeAudio('/path/to/recording.wav', { language: 'en' });
```

It reads a finished recording: WAV, MP3 or FLAC. On the CPU, a minute of speech takes a Galaxy S25 about 5 seconds and a Pixel 8 Pro about 9. The speech model fits next to a small chat model. Which model to take, long recordings and battery: [Speech to text](docs/CONFIGURATION.md#34-speech-to-text).

## Images

Vision models come as two files, the model and its image part (`mmproj`). Pass both to `loadLlamaModelInfo` too, so that there is memory left for the image part.

```js
const info = await loadLlamaModelInfo(path, mmprojPath);
const model = await initLlama({ ...options, mmproj: mmprojPath, capabilities: ['vision-chat'] });

const result = await model.completion({
  messages: [{
    role: 'user',
    content: [
      { type: 'text', text: 'What is in this picture?' },
      { type: 'image_url', image_url: { url: 'file:///path/to/photo.jpg' } }, // or data:image/…;base64,…
    ],
  }],
});
```

A message with an image is always read completely, together with the history. Two things make the answer start much sooner: a `Q8_0` image part, and a small picture, about 640 pixels wide. See [Vision](docs/CONFIGURATION.md#33-vision-chat).

Three more calls work on images. Each needs its own entry in `capabilities`:

| Call | Capability | Gives |
| --- | --- | --- |
| `model.visionReasoning(path, { prompt })` | `vision-reasoning` | `raw_text`, the answer about one image |
| `model.embedImage(path, { normalize: true })` | `image-encode` | `embedding`, `n_tokens`, `n_embd` |
| `model.runOnFrame(frame, width, height, 'image-encode', { maxSize: 336 })` | `image-encode` | The same for a [VisionCamera](https://github.com/mrousavy/react-native-vision-camera) frame, or `null` while the last one is still running. Experimental |

## Text embeddings

```js
const model = await initLlama({ model: '/path/to/embedding-model.gguf', embedding: true, n_ctx: 2048 });
const { data } = await model.embedding({ input: 'Text to embed' }); // or a list of texts
const vector = data[0].embedding;
```

## Heat and battery

- **The defaults are chosen for both.** They use the fast cores only and leave two free for the rest of the phone.
- **When the phone gets hot**, call `model.setNThreads(2)`. It works during a reply. The phone stays cooler, and the reply takes longer.
- **Do not lower it to save battery.** On a Pixel 8 Pro, 2 threads used more energy than the default, because the work took twice as long.

## Where to put the model file

| | Path |
| --- | --- |
| Downloaded, both systems | The full path, for example in the app's documents folder |
| iOS, in the Xcode project | `${RNFS.MainBundlePath}/model.gguf` |
| Android, in the assets | Copy it out first: `RNFS.copyFileAssets('model.gguf', path)` |

`RNFS` is a file system package such as `@dr.pogodin/react-native-fs`.

## Documentation

- [Configuration](docs/CONFIGURATION.md): every option, recipes for each kind of model, settings by device, troubleshooting
- [Interface](INTERFACE.md): all types
- [GPU guide](GPU.md): which phone uses its GPU, and why
- [Breaking changes](BREAKING.md)
- [Performance checks](perf/README.md): how we measure phones before a release

## Working on the library

```sh
npm install
npm run setup-llama-cpp                              # gets llama.cpp

# iOS
scripts/build_apple_external.sh init
cd example/ios && bundle exec pod install && cd .. && npm run ios

# Android
scripts/build_android_gpu_backend.sh --abi=all --clean
scripts/build_android_ggml_gpu_backends.sh --abi=all --clean
scripts/build_android_external.sh --abi=all
cd example && npm run android
```

## Testing

This project is tested with BrowserStack

- On a computer: `npm run test:native`, `npm test`, `npm run test:e2e:ios`, `npm run test:e2e:android`. Simulators and emulators always run on the CPU.
- On real phones, before a release: [Performance checks](perf/README.md).

## About

LlamaRN is part of [Novastera](https://novastera.com)'s open-source work and runs the on-device models in its mobile apps. More at [novastera.com/resources](https://novastera.com/resources).

License: Apache 2.0. Built on [llama.cpp](https://github.com/ggml-org/llama.cpp).
