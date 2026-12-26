# Interface Documentation

For what each option does, recipes per model type (text, thinking, vision, audio, multimodal), and per-device settings, see [docs/CONFIGURATION.md](docs/CONFIGURATION.md).

This document describes the TypeScript interfaces and API for `@novastera-oss/llamarn`.

## Core Functions

### `initLlama(params: LlamaModelParams): Promise<LlamaModel>`

Initialize a Llama context with the given model parameters.

**Parameters:**
- `params`: Configuration object of type `LlamaModelParams`

**Returns:** Promise that resolves to a `LlamaModel` instance

### `loadLlamaModelInfo(modelPath: string, mmprojPath?: string): Promise<ModelInfo>`

Get information about a model without loading it fully. The returned values (`optimalGpuLayers`, `suggestedChunkSize`, `isCpuOnly`) are designed to be passed directly to `initLlama`.

**Parameters:**
- `modelPath`: Path to the model file
- `mmprojPath` *(optional)*: Path to a multimodal projection `.gguf`. When provided, its file size is read via `stat()` (no load) and deducted from the VRAM budget before computing `optimalGpuLayers`, preventing VRAM oversubscription when both models run concurrently.

**Returns:** Promise that resolves to:

```typescript
{
  // Model metadata
  description: string;         // human-readable name + quant (e.g. "llama 7B Q4_K_M")
  n_params: number;            // parameter count
  n_vocab: number;             // vocabulary size
  n_context: number;           // model's maximum training context length
  n_embd: number;              // embedding dimension
  n_layers: number;            // total layer count
  model_size_bytes: number;    // quantized on-disk size in bytes
  architecture: string;        // e.g. "llama", "qwen2", "mistral"
  quant_type: string;          // e.g. "Q4_K", "Q8_0"

  // Device capability
  gpuSupported: boolean;       // true if GPU offload is available on this device
  availableMemoryMB: number;   // current free device RAM in MB

  // Recommended initLlama values, pass these directly
  optimalGpuLayers: number;    // layers that fit on the GPU in free memory: all, some or 0. Ask before every load: it is
                              // also 0 while an Android phone prepares its GPU after an install or update
  totalMemoryBytes: number;   // physical device memory
  kvBytesPerToken?: number;   // f16 K+V per token. Absent for hybrid and MLA models. n_ctx is not clamped.
  estimatedVramMB: number;     // GPU memory for optimalGpuLayers, context and work buffers included
  suggestedChunkSize: number;  // pass as chunk_size to initLlama, or leave that out: it is the default
  isCpuOnly: boolean;          // true when optimalGpuLayers == 0, pass as is_cpu_only to initLlama

  // Present only when mmprojPath was supplied
  mmprojSizeMB?: number;       // file size of the projection model in MB

  // GGUF-embedded sampling recommendations, only fields the model author set are present
  samplingDefaults?: {
    temperature?: number;      // e.g. 0.6 for Qwen3 thinking models
    top_p?: number;
    top_k?: number;
    min_p?: number;
    repeat_penalty?: number;
    repeat_last_n?: number;
    mirostat?: number;         // 0 = off, 1, 2
    mirostat_tau?: number;
    mirostat_eta?: number;
  };
}
```

## Type Definitions

### `LlamaModelParams`

Configuration parameters for initializing a Llama model.

```typescript
interface LlamaModelParams {
  // Model loading parameters
  model: string;               // path to the model file
  n_ctx?: number;             // context size (default: 2048)
  n_batch?: number;           // batch allocation size for llama_decode (default: 512)
  n_ubatch?: number;          // micro batch size for prompt processing
  n_threads?: number;         // number of threads (default: the fast cores, 2 to 6, with two cores left free)
  n_keep?: number;            // number of tokens to keep from initial prompt

  // GPU acceleration parameters
  n_gpu_layers?: number;      // layers to run on the GPU (default: 0). -1 = as many as fit in memory,
                              // > 0 = at most this many. optimalGpuLayers from loadLlamaModelInfo works too

  // Memory management parameters
  // Omit both for LLAMA_LOAD_MODE_AUTO (recommended). use_mmap alone -> MMAP/NONE,
  // use_mlock alone -> MLOCK (no mmap), both true -> MMAP_MLOCK.
  use_mmap?: boolean;         // force memory-mapped loading on/off
  use_mlock?: boolean;        // lock model pages in RAM (prevents swapping)

  // Write several tokens per step: guess the next ones and keep the right ones.
  // Off unless you ask: 'ngram' makes tool calls faster and other text a little slower.
  speculative?: { types?: ('ngram' | 'mtp')[]; n_max?: number };

  // Model behavior parameters
  embedding?: boolean;        // use embedding mode (default: false)
  seed?: number;              // RNG seed for reproducibility

  // RoPE parameters. Omit them: default 0 = the GGUF's trained value.
  rope_freq_base?: number;    // RoPE base frequency (default: from the model)
  rope_freq_scale?: number;   // RoPE frequency scaling factor (default: from the model)

  // YaRN parameters (RoPE scaling for longer contexts). Default -1 = from the model.
  yarn_ext_factor?: number;   // YaRN extrapolation mix factor
  yarn_attn_factor?: number;  // YaRN magnitude scaling factor
  yarn_beta_fast?: number;    // YaRN low correction dim
  yarn_beta_slow?: number;    // YaRN high correction dim

  // Additional options
  chat_template?: string;     // override the GGUF chat template (Jinja source)
  use_jinja?: boolean;        // use Jinja template parser
  verbose?: number;           // 0 = warnings and errors only (default), 1 = info, 2 = everything

  // Thinking and reasoning options
  reasoning_budget?: number;      // 0/omitted = thinking off, -1 = unlimited, >0 = token cap
  // Keep what earlier replies were thinking in the prompt (default: false). Qwen3.5 without thinking: a new question then
  // reads only itself. Good with 0.8B, not with 2B, which then repeats tool calls instead of answering.
  preserve_reasoning?: boolean;
  reasoning_format?: string;      // 'none' | 'auto' (default) | 'deepseek' | 'deepseek-legacy'
  parallel_tool_calls?: boolean;  // multiple tool calls per response (omitted = template capability)

  // LoRA adapters
  lora_adapters?: Array<{
    path: string;             // path to LoRA adapter file
    scale?: number;           // scaling factor for the adapter (default: 1.0)
  }>;

  // Multimodal
  mmproj?: string;            // path to multimodal projection model (.gguf)
  image_max_tokens?: number;  // most tokens one photo may take: more reads smaller print, and takes longer
                              // (default for Qwen: 256 on the CPU, 512 on a GPU or NPU; others: the model's own limit)
  capabilities?: Array<'vision-chat' | 'image-encode' | 'audio-transcribe' | 'vision-reasoning'>;

  // Cooperative prompt-ingestion loop
  // Use the values from loadLlamaModelInfo.suggestedChunkSize / isCpuOnly directly.
  chunk_size?: number;        // tokens per decode call during prompt encoding (default: suggestedChunkSize)
                              // independent of n_batch; clamped to [8, 512]
  is_cpu_only?: boolean;      // true  → fixed 2 ms sleep after every chunk
                              // false → GPU rule: per-chunk floor of prompt_chunk_gap_ms (+1 ms per
                              //         2048 prompt tokens) from the chunk start; no sleep past it
  prompt_chunk_gap_ms?: number; // GPU per-chunk floor in ms (default: 5)
}
```

### `LlamaModel`

Represents a loaded model instance with available methods.

```typescript
type LlamaModel = LlamaContextType & LlamaContextMethods;

interface LlamaContextType {
  readonly backend: 'cpu' | 'metal' | 'opencl' | 'hexagon'; // what it runs on, after any fallback. 'hexagon' = Snapdragon NPU
  readonly n_gpu_layers: number;  // layers on that GPU or NPU, 0 on the CPU
  readonly n_threads: number;     // CPU threads that read prompts. A reply uses at most 3 of them
  readonly n_ctx: number;         // context size in tokens
  readonly n_vocab: number;       // tokens the model knows
  readonly n_embd: number;        // length of an embedding
}
```

### `LlamaContextMethods`

Available methods on a loaded model instance.

```typescript
interface LlamaContextMethods {
  completion(params: LlamaCompletionParams, partialCallback?: (data: LlamaStreamChunk) => void): Promise<LlamaCompletionResult>;
  // LlamaStreamChunk = { token: string; content?: string; reasoning_content?: string }
  tokenize(options: TokenizeOptions): Promise<TokenizeResult>;
  detokenize(options: DetokenizeOptions): Promise<DetokenizeResult>;
  embedding(options: EmbeddingOptions): Promise<EmbeddingResponse>;
  transcribeAudio(audioPath: string, options?: { language?: string }, onSegment?: (segment: TranscriptSegment) => void): Promise<TranscriptResult>;
  // TranscriptResult = { text: string; segments: TranscriptSegment[]; stopped: boolean }
  stopCompletion(): Promise<void>;  // also ends transcribeAudio, which then returns what is done
  release(): Promise<void>;         // resolves when the memory is free
}
```

Speech to text needs `capabilities: ['audio-transcribe']` and an audio `mmproj`: [Speech to text](docs/CONFIGURATION.md#34-speech-to-text).

### `LlamaCompletionParams`

Parameters for text/chat completion.

```typescript
interface LlamaCompletionParams {
  // Basic completion parameters
  prompt?: string;            // text prompt
  messages?: LlamaMessage[];  // chat messages, system text first. The KV cache reuses the longest common token prefix.
  temperature?: number;       // sampling temperature (default: 0.8)
  top_p?: number;             // top-p sampling (default: 0.95)
  top_k?: number;             // top-k sampling (default: 40)
  n_predict?: number;         // max tokens to predict (default: -1, infinite)
  max_tokens?: number;        // alias for n_predict
  stop?: string[];            // stop sequences
  stream?: boolean;           // stream tokens as they're generated (default: true)


  // Tool calling parameters
  tool_choice?: LlamaToolChoice; // 'auto' (default) | 'none' | 'required'
                                 // | { type: 'function', function: { name } }
                                 // | { type: 'allowed_tools', allowed_tools: { mode, tools } }
  tools?: LlamaTool[];        // Available tools

  // Advanced parameters
  repeat_penalty?: number;    // repetition penalty (default: the model's own, else 1.0 = off)
  repeat_last_n?: number;     // last n tokens to consider for repetition penalty (default: 64)
  frequency_penalty?: number; // frequency penalty (default: 0.0)
  presence_penalty?: number;  // presence penalty (default: 0.0)
  seed?: number;              // RNG seed (default: -1, random)
  grammar?: string;           // GBNF grammar for structured output
}
```

### `LlamaMessage`

Chat message format.

```typescript
interface LlamaMessage {
  role: 'system' | 'user' | 'assistant' | 'tool';
  content: string;
  tool_call_id?: string;
  name?: string;
}
```

### `LlamaCompletionResult`

Result from completion operations.

```typescript
interface LlamaCompletionResult {
  success: boolean;                      // completion() does not reject when it fails: check this first
  error?: string;                        // what went wrong, only when success is false
  errorType?: number;                    // 0 invalid parameter, 1 model load, 2 context, 3 inference, 4 other
  text: string;                          // The generated completion text
  tokens_predicted: number;              // Number of tokens generated
  timings: {
    predicted_n: number;                 // Number of tokens predicted
    predicted_ms: number;                // Time spent generating tokens (ms)
    prompt_n: number;                    // Tokens evaluated into KV this call
    prompt_ms: number;                   // Time spent processing prompt (ms)
    total_ms: number;                    // Total time spent (ms)
  };

  // OpenAI-compatible response fields
  choices?: Array<{
    index: number;
    message: {
      role: string;
      content: string;
      reasoning_content?: string;  // thinking text when reasoning_format is not 'none'
      tool_calls?: Array<{
        id: string;
        type: string;
        function: {
          name: string;
          arguments: string;
        }
      }>
    };
    finish_reason: 'stop' | 'length' | 'tool_calls';
  }>;

  // Tool calls may appear at different levels based on model response
  tool_calls?: Array<{
    id: string;                          // Unique identifier for the tool call
    type: string;                        // Type of tool call (e.g. 'function')
    function: {
      name: string;                      // Name of the function to call
      arguments: string;                 // JSON string of arguments for the function
    };
  }>;
}
```

### `LlamaTool`

Tool definition for function calling.

```typescript
interface LlamaTool {
  type: 'function';
  function: {
    name: string;
    description?: string;
    parameters: JsonSchemaObject;
  };
}
```

### `EmbeddingOptions`

Options for generating embeddings.

```typescript
interface EmbeddingOptions {
  input?: string | string[];      // Text input to embed (OpenAI format)
  content?: string | string[];    // Alternative text input (custom format)
  add_bos_token?: boolean;        // Whether to add a beginning of sequence token (default: true)
  encoding_format?: 'float' | 'base64'; // Output encoding format
  model?: string;                 // Model identifier (ignored, included for OpenAI compatibility)
}
```

### `EmbeddingResponse`

Response from embedding operations.

```typescript
interface EmbeddingResponse {
  data: Array<{
    embedding: number[] | string; // Can be array of numbers or base64 string
    index: number;
    object: 'embedding';
    encoding_format?: 'base64';   // Present only when base64 encoding is used
  }>;
  model: string;
  object: 'list';
  usage: {
    prompt_tokens: number;
    total_tokens: number;
  };
}
```

## Usage Examples

### Basic Model Initialization

Always call `loadLlamaModelInfo` first so the device-safe values flow into `initLlama`:

```typescript
import { loadLlamaModelInfo, initLlama } from '@novastera-oss/llamarn';

const info = await loadLlamaModelInfo('path/to/model.gguf');

const context = await initLlama({
  model:        'path/to/model.gguf',
  n_ctx:        4096,
  n_gpu_layers: info.optimalGpuLayers,   // device-safe GPU layer count
  chunk_size:   info.suggestedChunkSize,  // cooperative ingestion granularity
  is_cpu_only:  info.isCpuOnly,          // OS-yield mode for prompt encoding
  use_jinja:    true,
});
```

Use `samplingDefaults` as the baseline for completion calls: the model author's recommended values, with your overrides on top:

```typescript
const sd = info.samplingDefaults ?? {};

const result = await context.completion({
  messages,
  temperature:    sd.temperature    ?? 0.8,
  top_p:          sd.top_p          ?? 0.9,
  top_k:          sd.top_k          ?? 40,
  min_p:          sd.min_p          ?? 0.05,
  repeat_penalty: sd.repeat_penalty ?? 1.05,
});
```

Omitting a sampling param from `completion()` falls back to the GGUF-embedded defaults loaded at `initLlama` time, so you only need to pass a value when overriding.

For vision models, pass `mmprojPath` so the VRAM budget is split correctly:

```typescript
const info = await loadLlamaModelInfo('path/to/model.gguf', 'path/to/mmproj.gguf');

const context = await initLlama({
  model:        'path/to/model.gguf',
  mmproj:       'path/to/mmproj.gguf',
  capabilities: ['vision-chat'],
  n_ctx:        4096,
  n_gpu_layers: info.optimalGpuLayers,  // already accounts for mmproj VRAM
  chunk_size:   info.suggestedChunkSize,
  is_cpu_only:  info.isCpuOnly,
  use_jinja:    true,
});
```

### Text Completion

```typescript
const result = await context.completion({
  prompt: 'What is artificial intelligence?',
  temperature: 0.7,
  n_predict: 100
});

console.log(result.text);
```

### Chat Completion

```typescript
const result = await context.completion({
  messages: [
    { role: 'system', content: 'You are a helpful assistant.' },
    { role: 'user', content: 'Hello!' }
  ],
  temperature: 0.7,
  n_predict: 100
});

console.log(result.choices[0].message.content);
```

### Streaming Completion

```typescript
const result = await context.completion({
  prompt: 'Tell me a story',
  temperature: 0.7,
  n_predict: 200
}, (data) => {
  // ~every 33 ms. data.token is raw text. On chat (messages) calls,
  // data.content / data.reasoning_content are the parsed deltas.
  console.log('Token:', data.token);
});
```

### Embeddings

```typescript
// Initialize model in embedding mode
const embeddingContext = await initLlama({
  model: 'path/to/embedding-model.gguf',
  embedding: true
});

const response = await embeddingContext.embedding({
  input: "Text to embed"
});

console.log(response.data[0].embedding);
```

### Tool Calling

```typescript
const response = await context.completion({
  messages: [
    { role: 'user', content: 'What\'s the weather like?' }
  ],
  tools: [
    {
      type: 'function',
      function: {
        name: 'get_weather',
        description: 'Get current weather',
        parameters: {
          type: 'object',
          properties: {
            location: { type: 'string' }
          },
          required: ['location']
        }
      }
    }
  ],
  tool_choice: 'auto'
});

if (response.tool_calls) {
  console.log('Tool calls:', response.tool_calls);
}
```

## Platform-Specific Considerations

`model` is always a full path to a file. Where to put it: [Where to put the model file](README.md#where-to-put-the-model-file). Which phone uses its GPU: [GPU.md](GPU.md).

## Error Handling

All async methods can throw errors. Wrap calls in try-catch blocks:

```typescript
try {
  const context = await initLlama({
    model: 'path/to/model.gguf'
  });
  
  const result = await context.completion({
    prompt: 'Hello'
  });
} catch (error) {
  console.error('Error:', error.message);
}
```

## Memory Management

Always call `release()` when done with a model to free memory:

```typescript
// When done with the model
await context.release();
``` 