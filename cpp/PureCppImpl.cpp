#include "PureCppImpl.h"

#include <jsi/jsi.h>
#include <algorithm>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <mutex>
#include <cstdio>
#include <cinttypes>
#include <cstring>
#include <cstdlib>
#include <unistd.h>
#include "SystemUtils.h"
// Include our custom headers - this was missing!
#include "rn-llama.h"
#include "rn-device.h"
#include "rn-file.h"
#include "rn-speculative.h"
#include "LlamaCppModel.h"
#include "rn-async.h"
// Include the llama.cpp common headers
#include "chat.h"

#if defined(__ANDROID__) || defined(__linux__)
// #include <android/log.h>
// #ifndef LOG_TAG
// #define LOG_TAG "RNLlamaCpp"
// #endif
// #define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
// #define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)
// #define LOGW(...) __android_log_print(ANDROID_LOG_WARN, LOG_TAG, __VA_ARGS__)
// #define LOGD(...) __android_log_print(ANDROID_LOG_DEBUG, LOG_TAG, __VA_ARGS__)
#else
// #define LOGI(...) fprintf(stderr, __VA_ARGS__)
// #define LOGE(...) fprintf(stderr, __VA_ARGS__)
// #define LOGW(...) fprintf(stderr, __VA_ARGS__)
// #define LOGD(...) fprintf(stderr, __VA_ARGS__)
#endif

// Include the llama.cpp headers directly
#include "llama.h"

#if defined(__APPLE__)
#include <TargetConditionals.h>
#include <sys/sysctl.h>
#endif

namespace facebook::react {

// One-time backend initialization — safe to call from multiple threads concurrently.
// Uses std::call_once so backends are loaded and llama_backend_init() is called exactly once,
// even if loadLlamaModelInfo and initLlama race on startup.
static void ensure_backends_loaded() {
  static std::once_flag flag;
  std::call_once(flag, []() {
    rn_set_log_verbosity(0); // before the backends: they log too
#ifdef __ANDROID__
    rn_load_android_backends();
#elif defined(__APPLE__) && TARGET_OS_IPHONE
    // The GPU kernels we ship are compiled for iOS 16.4, which has no bfloat16. ggml would still pick
    // those kernels on an A13 or newer and stop the app; with this it runs such tensors on the CPU.
    setenv("GGML_METAL_BF16_DISABLE", "1", 1);
#endif
    ggml_backend_load_all();
    if (ggml_backend_reg_count() == 0) {
      throw std::runtime_error("No backends registered — CPU backend library not found");
    }
    llama_backend_init();
  });
}

// Factory method implementation
std::shared_ptr<TurboModule> PureCppImpl::create(std::shared_ptr<CallInvoker> jsInvoker) {
  return std::make_shared<PureCppImpl>(std::move(jsInvoker));
}

PureCppImpl::PureCppImpl(std::shared_ptr<CallInvoker> jsInvoker)
    : NativeRNLlamaCppCxxSpec(jsInvoker), jsInvoker_(jsInvoker) {
}

PureCppImpl::~PureCppImpl() {
  for (const auto& weak : models_) {
    if (const auto model = weak.lock()) {
      model->cancel();
    }
  }
}

// null = the CPU
static int default_chunk_size(ggml_backend_dev_t dev) {
#if defined(__APPLE__)
  constexpr bool iphone = true;
#else
  constexpr bool iphone = false;
#endif
  return rn_pick_chunk_size(rn_backend_name(dev), iphone);
}

jsi::Value PureCppImpl::loadLlamaModelInfo(jsi::Runtime &runtime, jsi::String modelPath,
                                            std::optional<jsi::String> mmprojPath) {
  std::string path = modelPath.utf8(runtime);
  SystemUtils::normalizeFilePath(path);
  std::string mmproj_path;
  if (mmprojPath.has_value()) {
    mmproj_path = mmprojPath->utf8(runtime);
    SystemUtils::normalizeFilePath(mmproj_path);
  }

  return rn_run_async(
      runtime, jsInvoker_,
      [path, mmproj_path]() {
        ensure_backends_loaded();

        // The size is enough to keep room for it, so it is not loaded.
        rn_check_model_address(path);
        rn_check_model_address(mmproj_path);
        const auto mmproj_facts = mmproj_path.empty() ? std::nullopt : rn_get_file_facts(mmproj_path);
        const int64_t mmproj_bytes = mmproj_facts ? mmproj_facts->size : 0;

        json info = rn_model_facts(path);

        // GPU layers that fit in memory right now, with room left for mmproj if provided.
        // The context size is not known yet, so assume a common one; initLlama checks again
        // with the real size.
        const int64_t available_bytes = SystemUtils::getAvailableMemoryBytes();
        const int64_t total_bytes     = SystemUtils::getTotalPhysicalMemory();
        common_params plan_params;
        plan_params.model.path = path;
        plan_params.n_ctx      = std::min(4096, info.at("n_context").get<int>());
        plan_params.n_batch    = 512;
        plan_params.n_ubatch   = 512;
        rn_request_speculative(plan_params, {}); // as initLlama does without options
        const rn_gpu_plan plan = rn_plan_gpu(plan_params, mmproj_bytes, available_bytes, total_bytes);
        const bool is_cpu_only = plan.n_gpu_layers == 0;

        constexpr double mb = 1024.0 * 1024.0;
        info["gpuSupported"]       = rn_find_gpu() != nullptr;
        info["optimalGpuLayers"]   = plan.n_gpu_layers;
        info["availableMemoryMB"]  = available_bytes / mb;
        info["estimatedVramMB"]    = plan.need_bytes / mb;
        info["suggestedChunkSize"] = default_chunk_size(is_cpu_only ? nullptr : plan.dev);
        info["isCpuOnly"]          = is_cpu_only;
        info["totalMemoryBytes"]   = static_cast<double>(total_bytes);
        if (mmproj_bytes > 0) {
          info["mmprojSizeMB"] = mmproj_bytes / mb;
        }
        return info;
      },
      [](jsi::Runtime& rt, const json& info) { return LlamaCppModel::jsonToJsi(rt, info); });
}

// Forwards llama_progress_callback / mtmd_progress_callback ticks (signature
// is identical for both: bool(float, void*)) to the JS-facing emitter,
// throttled so we don't flood the JS thread with near-1% deltas.
struct ProgressCallbackCtx {
    std::function<void(const std::string&, double)> emit;
    std::string phase;
    float last_emitted = -1.0f;
};

static bool progress_trampoline(float progress, void* user_data) {
    auto* ctx = static_cast<ProgressCallbackCtx*>(user_data);
    if (progress < ctx->last_emitted) {
        ctx->last_emitted = -1.0f; // a second load after a failed one starts over
    }
    if (ctx->emit && (progress - ctx->last_emitted >= 0.01f || progress >= 1.0f)) {
        ctx->last_emitted = progress;
        ctx->emit(ctx->phase, static_cast<double>(progress));
    }
    return true; // returning false would abort loading
}

// Whether a model that loaded on the GPU can be used there. Upstream's warm-up does not look at its own result.
static bool gpu_decodes(const common_init_result_ptr & r, const common_params & params, int chunk_size) {
    if (params.n_gpu_layers == 0 || params.embedding || llama_model_has_encoder(r->model())) {
        return true;
    }
#if defined(__ANDROID__)
    // A driver can fail on a prompt-sized batch, or give garbage, and has its own kernels for a few tokens.
    // Remembered as the most layers that worked for a model and batch size.
    const std::string note = "decodes " + rn_model_id(params.model.path) + " batch 3 and " + std::to_string(chunk_size);
    if (std::atoi(rn_notes().get(note).value_or("0").c_str()) >= params.n_gpu_layers) {
        return true;
    }
    if (!rn_check_decode(r->context(), chunk_size) || !rn_check_decode(r->context(), 3)) {
        return false;
    }
    rn_notes().set(note, std::to_string(params.n_gpu_layers));
    return true;
#else
    // Metal can run out of memory on the first batch, and then every later one fails too, so one token shows it.
    // Not remembered: the free memory is different at each load. Decoding a full chunk here would prepare the first
    // answer, but costs more than it saves: 0.8 s for 0.3 s on an iPhone 12, 0.5 s for 0.3 s on an iPhone 15.
    return rn_check_decode(r->context(), 1);
#endif
}

// Loads the model with the planned GPU layers, then half of them, then on the CPU.
// Returns a valid init result or throws std::runtime_error. params holds what was used.
static common_init_result_ptr try_init_with_gpu_fallback(common_params & params, const rn_gpu_plan & plan,
                                                         int chunk_size, rn_crash_guard_scope & guard) {
    const rn_core_scope keep_cores(-1); // creating ggml's threads also pins this one
    const common_params requested = params;
    std::string error = "no details";
    bool gpu_works = true;
    for (const int n_gpu_layers : rn_gpu_layer_attempts(plan.n_gpu_layers)) {
        if (n_gpu_layers > 0 && !gpu_works) {
            continue; // fewer layers do not mend an Android driver
        }
        // A failed attempt leaves its own values behind (sampling defaults, context size).
        params = requested;
        rn_gpu_plan attempt = plan;
        attempt.n_gpu_layers = n_gpu_layers;
        if (n_gpu_layers == 0) {
            attempt.dev = nullptr;
        }
        rn_apply_gpu_plan(params, attempt);
        const rn_error_scope errors;
        try {
            auto r = common_init_from_params(params);
            if (r && r->model() && r->context()) {
                gpu_works = gpu_decodes(r, params, chunk_size);
                if (gpu_works) {
                    const int32_t n_ctx = llama_n_ctx(r->context());
                    if (n_ctx != requested.n_ctx) {
                        fprintf(stderr, "n_ctx changed from %" PRId32 " to %" PRId32 "\n", requested.n_ctx, n_ctx);
                    }
                    return r;
                }
#if defined(__ANDROID__)
                guard.keep();
#else
                gpu_works = true; // most likely too little memory: try with fewer layers
                error = "the GPU could not read a prompt";
#endif
            }
            if (const std::string reason = errors.reason(); !reason.empty()) {
                error = reason;
            }
        } catch (const std::exception & e) {
            error = e.what();
        }
        fprintf(stderr, "model load failed with %d GPU layers\n", n_gpu_layers);
    }
    throw std::runtime_error("model initialization failed: " + error);
}

// Without thinking, Qwen3.5 writes an empty thinking mark in front of a reply, and drops it from the prompt
// once the user asks again. Everything after it is then read a second time: the reply, and the results of tools.
// With `preserve_reasoning` the mark stays, and a chat of 17 messages with tools reads half as much. Only on request:
// Qwen3.5-0.8B stays as right, but Qwen3.5-2B sometimes calls the same tool again and again. An app that ends such a
// turn with tool_choice 'none' got 14 to 16 of 17 right with it, and without it 15 or 16.
// The template for it: the one of the model, with the variable newer Qwen templates have for it.
// Empty when the model has no such line. Qwen3 and MiniCPM5 have it too, but write no empty marks: nothing changes there.
static std::string template_that_keeps_marks(const llama_model * model) {
    const char * source = llama_model_chat_template(model, nullptr);
    if (!source || llama_model_chat_template(model, "tool_use")) {
        return "";
    }
    static const std::string line = "{%- if loop.index0 > ns.last_query_index %}";
    std::string text = source;
    const size_t at = text.find(line);
    if (at == std::string::npos || text.find(line, at + 1) != std::string::npos) {
        return "";
    }
    return text.replace(at, line.size(), "{%- if preserve_thinking or loop.index0 > ns.last_query_index %}");
}

// Initializes chat templates with automatic chatml fallback; never throws.
static void init_chat_templates_safe(rn_llama_context* ctx, const rn_common_params& params) {
    const auto keeps = params.default_template_kwargs.find("preserve_reasoning");
    if (params.chat_template.empty() && keeps != params.default_template_kwargs.end() && keeps->second == "true") {
        try {
            const std::string text = template_that_keeps_marks(ctx->model);
            if (!text.empty()) {
                ctx->chat_templates = common_chat_templates_init(ctx->model, text);
                return;
            }
        } catch (...) {}  // then the model's own
    }
    try {
        ctx->chat_templates = common_chat_templates_init(ctx->model, params.chat_template);
        try {
            common_chat_format_example(
                ctx->chat_templates.get(), params.use_jinja, params.default_template_kwargs);
        } catch (...) {}  // validation failure is non-fatal
    } catch (...) {
        try { ctx->chat_templates = common_chat_templates_init(ctx->model, "chatml"); }
        catch (...) {}  // chatml fallback failed — chat won't work but don't crash
    }
}

struct InitLlamaParams {
  std::string model_path;
  int n_ctx, n_batch, n_ubatch, n_keep;
  // nullopt = caller did not pass this key; combined into a single load_mode in do_init_llama().
  std::optional<bool> use_mmap, use_mlock;
  bool use_jinja, embedding;
  int n_threads, n_gpu_layers;
  std::string logits_file;
  float rope_freq_base, rope_freq_scale;
  uint32_t seed;
  int verbosity;
  float yarn_ext_factor, yarn_attn_factor, yarn_beta_fast, yarn_beta_slow;
  std::string chat_template;
  std::vector<std::pair<std::string, float>> lora_adapters;
  int reasoning_budget;
  bool preserve_reasoning;
  common_reasoning_format reasoning_format;
  // nullopt = caller omitted it: follow the template's supports_parallel_tool_calls (server default).
  std::optional<bool> parallel_tool_calls;
  // Multimodal
  std::string mmproj_path;
  std::string image_marker;
  int         image_max_tokens = 0; // 0 = see rn_set_image_limit(), -1 = the model's own limit
  uint32_t    declared_capabilities = 0;
  // Cooperative ingestion loop
  // nullopt = caller omitted it: default_chunk_size() of what the model runs on.
  std::optional<int> chunk_size;
  bool is_cpu_only = false;
  int  prompt_chunk_gap_ms = 5;
  rn_speculative_request speculative;
  ggml_type cache_type_k = GGML_TYPE_F16;
  ggml_type cache_type_v = GGML_TYPE_F16;
};

// Half the memory for a long chat, or as exact as before. The even smaller types cost small models their answers.
static ggml_type parse_cache_type(jsi::Runtime& rt, const jsi::Object& options, const char* key) {
  const jsi::Value value = options.getProperty(rt, key);
  if (value.isUndefined() || value.isNull()) {
    return GGML_TYPE_F16;
  }
  const std::string name = value.isString() ? value.getString(rt).utf8(rt) : "";
  if (name != "f16" && name != "q8_0") {
    throw jsi::JSError(rt, std::string(key) + " must be 'f16' or 'q8_0'");
  }
  return name == "f16" ? GGML_TYPE_F16 : GGML_TYPE_Q8_0;
}

// speculative: { types: ('ngram' | 'mtp')[]; n_max?: number }
static rn_speculative_request parse_speculative(jsi::Runtime& rt, const jsi::Value& value) {
  rn_speculative_request request;
  if (value.isObject()) {
    const jsi::Object options = value.getObject(rt);
    SystemUtils::setIfExists(rt, options, "n_max", request.n_max);
    request.n_max = std::clamp(request.n_max, 0, 32);
    const jsi::Value types = options.getProperty(rt, "types");
    if (types.isObject() && types.getObject(rt).isArray(rt)) {
      const jsi::Array list = types.getObject(rt).getArray(rt);
      for (size_t i = 0; i < list.size(rt); i++) {
        const jsi::Value item = list.getValueAtIndex(rt, i);
        const std::string type = item.isString() ? item.getString(rt).utf8(rt) : "";
        if (type == "ngram") {
          request.ngram = true;
        } else if (type == "mtp") {
          request.mtp = true;
        } else {
          throw jsi::JSError(rt, "speculative.types: only 'ngram' and 'mtp' are known");
        }
      }
    }
  }
  return request;
}

// Performs all heavy model-loading work on the background thread.
// No JSI, no Promise, no invoker — returns on success, throws on failure.
// on_progress(phase, progress) is opaque to this function; it's how the
// caller (initLlama, which owns the JSI/emitter side) finds out about
// loading progress without do_init_llama depending on JSI at all.
static std::shared_ptr<rn_llama_context> do_init_llama(
    const InitLlamaParams& p,
    const std::function<void(const std::string&, double)>& on_progress) {
    ensure_backends_loaded();
    rn_set_log_verbosity(p.verbosity);
    rn_check_model_address(p.model_path);
    rn_check_model_address(p.mmproj_path);

    // ── 1. Build rn_common_params ──────────────────────────────────────────
    rn_common_params params;
    params.sampling            = common_params_sampling();
    params.model.path          = p.model_path;
    params.n_ctx               = p.n_ctx;
    params.n_batch             = p.n_batch;
    params.n_ubatch            = p.n_ubatch;
    params.n_keep              = p.n_keep;
    params.cache_type_k        = p.cache_type_k;
    params.cache_type_v        = p.cache_type_v;

    // use_mmap / use_mlock → load_mode (upstream #20834 removed the two booleans from
    // common_params in favor of a single `enum llama_load_mode load_mode`).
    // Both unset (JS passed neither key) maps to AUTO, matching upstream's own default and
    // letting llama.cpp's device-capability check (src/llama-model.cpp) safely disable mmap on
    // backends that don't support it (OpenCL always, Hexagon always, Vulkan on integrated GPUs —
    // i.e. most Android SoCs). Any explicitly-set key overrides AUTO; an unset key paired with an
    // explicitly-set counterpart is treated as false.
    {
        const bool mmap_set  = p.use_mmap.has_value();
        const bool mlock_set = p.use_mlock.has_value();
        if (!mmap_set && !mlock_set) {
            params.load_mode = LLAMA_LOAD_MODE_AUTO;
        } else {
            const bool mmap_on  = mmap_set  && *p.use_mmap;
            const bool mlock_on = mlock_set && *p.use_mlock;
            if (mmap_on && mlock_on) {
                params.load_mode = LLAMA_LOAD_MODE_MMAP_MLOCK;
            } else if (mlock_on) {
                params.load_mode = LLAMA_LOAD_MODE_MLOCK;
            } else if (mmap_on) {
                params.load_mode = LLAMA_LOAD_MODE_MMAP;
            } else {
                params.load_mode = LLAMA_LOAD_MODE_NONE;
            }
        }
    }

    params.use_jinja           = p.use_jinja;
    params.embedding           = p.embedding;
    // How long an idle thread spins before it sleeps. The default (50) keeps every CPU thread at
    // full load while the GPU works, and makes setNThreads save nothing, because the threads it
    // drops keep spinning. 1 removes both and costs no measurable speed.
    params.cpuparams.poll      = 1;

    // Needs a real number: common_init_from_params() makes the threads, and with 0 or less that ends the process.
    rn_place_threads(params, p.n_threads, {});

    params.n_gpu_layers        = p.n_gpu_layers;
    params.logits_file         = p.logits_file;
    params.rope_freq_base      = p.rope_freq_base;
    params.rope_freq_scale     = p.rope_freq_scale;
    params.sampling.seed       = p.seed;
    params.verbosity           = rn_common_verbosity(p.verbosity);
    params.yarn_ext_factor     = p.yarn_ext_factor;
    params.yarn_attn_factor    = p.yarn_attn_factor;
    params.yarn_beta_fast      = p.yarn_beta_fast;
    params.yarn_beta_slow      = p.yarn_beta_slow;
    // reasoning_budget is stored in rn_common_params (not common_params — upstream moved it
    // to common_params_sampling.reasoning_budget_tokens). We set it on rn_params below.
    params.reasoning_format    = p.reasoning_format;
    if (!p.chat_template.empty()) params.chat_template = p.chat_template;
    for (const auto& lora : p.lora_adapters) {
        common_adapter_lora_info li;
        li.path  = lora.first;
        li.scale = lora.second;
        params.lora_adapters.push_back(li);
    }

    // Set kwargs on `params` BEFORE copying to rn_params (fixes silent data-loss bug:
    // previously kwargs were set on `params` AFTER rn_params was copy-constructed from it).
    // Only enable_thinking is a real template variable. thinking_forced_open,
    // reasoning_in_content, parse_tool_calls and parallel_tool_calls used to be pushed here
    // too, but no upstream code reads them as kwargs; they only leaked into the Jinja
    // context. parallel_tool_calls now goes to common_chat_templates_inputs on each call.
    params.default_template_kwargs["enable_thinking"] = (p.reasoning_budget != 0) ? "true" : "false";
    // Not on by itself: see template_that_keeps_marks().
    if (p.preserve_reasoning) {
        params.default_template_kwargs["preserve_reasoning"] = "true";
    }

    rn_request_speculative(params, p.speculative);

    // rn_params is now copied AFTER all kwargs are set → kwargs are preserved
    rn_common_params rn_params;
    static_cast<common_params&>(rn_params) = params;
    rn_params.use_jinja           = p.use_jinja;
    rn_params.reasoning_format    = p.reasoning_format;
    rn_params.reasoning_budget    = p.reasoning_budget;
    rn_params.parallel_tool_calls = p.parallel_tool_calls.value_or(false);
    rn_params.is_cpu_only         = p.is_cpu_only;
    rn_params.prompt_chunk_gap_ms = p.prompt_chunk_gap_ms;

    // ── 2. Choose the GPU layers, then load with a fallback ────────────────
    const auto mmproj_facts = p.mmproj_path.empty() ? std::nullopt : rn_get_file_facts(p.mmproj_path);
    const int64_t mmproj_bytes = mmproj_facts ? mmproj_facts->size : 0;
    const rn_gpu_plan gpu_plan = rn_plan_gpu(params, mmproj_bytes,
        SystemUtils::getAvailableMemoryBytes(), SystemUtils::getTotalPhysicalMemory());
    if (p.n_gpu_layers > 0 && gpu_plan.n_gpu_layers < std::min(p.n_gpu_layers, gpu_plan.n_layers_all)) {
        rn_log_warning("n_gpu_layers lowered from " + std::to_string(p.n_gpu_layers) + " to " + std::to_string(gpu_plan.n_gpu_layers) + " to fit in memory");
    }
    if (!rn_cpu_repack_fits(gpu_plan)) {
        rn_log_warning("little free memory: the model of " + std::to_string(gpu_plan.model_bytes >> 20) +
            " MB is not rearranged for this processor, and is slower. Room for a model: " + std::to_string(gpu_plan.app_budget >> 20) + " MB");
    }

    // Up to the end of this function, projector included.
    rn_crash_guard_scope guard_scope(rn_gpu_model_guard(), gpu_plan.n_gpu_layers > 0);

    ProgressCallbackCtx model_progress_ctx{on_progress, "model"};
    params.load_progress_callback           = &progress_trampoline;
    params.load_progress_callback_user_data = &model_progress_ctx;
    const int gpu_chunk_size = p.chunk_size.value_or(default_chunk_size(gpu_plan.dev));
    auto init_result = try_init_with_gpu_fallback(params, gpu_plan, gpu_chunk_size, guard_scope);

    // params.sampling was updated by common_init_sampler_from_model inside
    // common_init_result's constructor — it now contains GGUF-embedded values.
    // rn_params was copy-constructed from params BEFORE init ran, so its sampling
    // field has only hardcoded defaults. Copy the post-init sampling back so
    // rn_ctx->params.sampling reflects the model author's recommendations.
    rn_params.sampling     = params.sampling;
    rn_params.n_gpu_layers = params.n_gpu_layers;
    rn_params.chunk_size   = p.chunk_size.value_or(default_chunk_size(params.devices.front()));

    // ── 3. Build rn_llama_context ──────────────────────────────────────────
    auto rn_ctx = std::make_shared<rn_llama_context>();
    if (params.n_gpu_layers > 0) {
        rn_ctx->gpu_use = gpu_plan.use;
    }
    rn_ctx->backend      = rn_backend_name(params.devices.front());
    rn_ctx->model        = init_result->model();
    rn_ctx->ctx          = init_result->context();
    rn_ctx->init_result  = std::move(init_result);
    rn_ctx->calling_core = rn_calling_core(params);
    rn_set_threads(rn_ctx->ctx, params.cpuparams_batch.n_threads);
    rn_ctx->vocab        = llama_model_get_vocab(rn_ctx->model);
    rn_ctx->params       = rn_params;
    rn_init_batches(rn_ctx.get());
    // One check, as the server does at startup. It clears the context, which is still empty here.
    {
        // It computes a step, and that can pin this thread to one core. The threads of the image and sound encoder are
        // made below and would all inherit it: speech was 6 times slower on a Pixel 9.
        const rn_core_scope keep_cores(-1);
        rn_ctx->kv_seq_rm_type = common_context_can_seq_rm(rn_ctx->ctx);
    }
    rn_start_speculative(*rn_ctx, params);

    llama_set_abort_callback(
        rn_ctx->ctx,
        &rn_llama_context::should_abort,
        rn_ctx.get());

    // ── 4. Chat templates ──────────────────────────────────────────────────
    init_chat_templates_safe(rn_ctx.get(), rn_params);

    // Omitted parallel_tool_calls follows the template, as llama-server does
    // (server-common.cpp: json_value(body, "parallel_tool_calls", caps.supports_parallel_tool_calls)).
    if (!p.parallel_tool_calls.has_value() && rn_ctx->chat_templates) {
        try {
            // common_json is upstream's own type; read it through dump(), as elsewhere in the bridge.
            const json caps = json::parse(common_chat_templates_get_caps(rn_ctx->chat_templates.get()).dump());
            rn_ctx->params.parallel_tool_calls = caps.value("supports_parallel_tool_calls", false);
        } catch (const std::exception&) {
            rn_ctx->params.parallel_tool_calls = false;
        }
    }

    // ── 5. Multimodal (non-fatal: continue even if mmproj fails) ──────────
    rn_ctx->declared_capabilities = p.declared_capabilities;
    if (!p.mmproj_path.empty()) {
        mtmd_context_params mparams  = mtmd_context_params_default();
        // Same device as the model, and the CPU when the model had to fall back to it.
        mparams.use_gpu              = (params.n_gpu_layers != 0);
        mparams.device               = params.devices.front();
        mparams.n_threads            = p.n_threads;
        mparams.print_timings        = false;
        mparams.warmup               = false;
        rn_ctx->params.image_max_tokens = rn_set_image_limit(mparams, p.mmproj_path.c_str(), p.image_max_tokens,
            rn_backend_name(mparams.use_gpu ? mparams.device : nullptr), params.n_ubatch);
        if (!p.image_marker.empty()) mparams.media_marker = p.image_marker.c_str();
        ProgressCallbackCtx mmproj_progress_ctx{on_progress, "mmproj"};
        mparams.progress_callback             = &progress_trampoline;
        mparams.progress_callback_user_data   = &mmproj_progress_ctx;
        rn_ctx->mtmd_ctx.reset(mtmd_init_from_file(p.mmproj_path.c_str(), rn_ctx->model, mparams));
    }

    return rn_ctx;
}

jsi::Value PureCppImpl::initLlama(jsi::Runtime &runtime, jsi::Object options) {
  // Parse JSI arguments to native types on JSI thread
  if (!options.hasProperty(runtime, "model")) {
    throw jsi::JSError(runtime, "model path is required");
  }

  if (!jsInvoker_) {
    // Fallback to synchronous if no CallInvoker available - this should not happen normally
    throw jsi::JSError(runtime, "CallInvoker not available for async operation");
  }

  // Parse all options to native types on JSI thread
  std::string model_path = options.getProperty(runtime, "model").asString(runtime).utf8(runtime);
  SystemUtils::normalizeFilePath(model_path);

  // Parse all numeric/boolean options to native types
  int n_ctx = 2048;  // defaults
  int n_batch = 512;
  int n_ubatch = 512;
  int n_keep = 0;
  // nullopt = caller did not pass this key; combined into a single load_mode in do_init_llama().
  std::optional<bool> use_mmap;
  std::optional<bool> use_mlock;
  bool use_jinja = false;
  bool embedding = false;
  int n_threads = 0;
  int n_gpu_layers = 0;
  std::string logits_file;
  // 0 / -1 are llama.cpp's "use the GGUF value" sentinels (common_params, llama-context.cpp).
  // Never default these to concrete numbers: rope_freq_base = 10000 overrode every model's
  // trained base (Qwen2.5/3 use 1e6, Llama 3 5e5) and broke long-context output.
  float rope_freq_base = 0.0f;
  float rope_freq_scale = 0.0f;
  uint32_t seed = 4294967295U; // default seed
  int verbosity = 0;
  float yarn_ext_factor = -1.0f;
  float yarn_attn_factor = -1.0f;
  float yarn_beta_fast = -1.0f;
  float yarn_beta_slow = -1.0f;
  std::string chat_template;
  
  // Thinking and reasoning options
  bool preserve_reasoning = false;
  int reasoning_budget = 0;  // 0 = thinking off (template), -1 = no budget sampler, >0 = token budget
  // Omitted = "auto", the llama-server default: the template's thinking block goes to
  // message.reasoning_content, not into content. Pass "none" to keep thinking in content.
  common_reasoning_format reasoning_format = COMMON_REASONING_FORMAT_AUTO;
  std::optional<bool> parallel_tool_calls;  // omitted = the template's capability

  // Parse options to native types
  SystemUtils::setIfExists(runtime, options, "n_ctx", n_ctx);
  SystemUtils::setIfExists(runtime, options, "n_batch", n_batch);
  SystemUtils::setIfExists(runtime, options, "n_ubatch", n_ubatch);
  SystemUtils::setIfExists(runtime, options, "n_keep", n_keep);
  {
    // setIfExists returns true only when the key was present AND was a JS boolean, so an
    // absent key leaves the optional as nullopt → LLAMA_LOAD_MODE_AUTO in do_init_llama().
    bool v = false;
    if (SystemUtils::setIfExists(runtime, options, "use_mmap",  v)) use_mmap  = v;
    if (SystemUtils::setIfExists(runtime, options, "use_mlock", v)) use_mlock = v;
  }
  SystemUtils::setIfExists(runtime, options, "use_jinja", use_jinja);
  SystemUtils::setIfExists(runtime, options, "embedding", embedding);
  SystemUtils::setIfExists(runtime, options, "rope_freq_base", rope_freq_base);
  SystemUtils::setIfExists(runtime, options, "rope_freq_scale", rope_freq_scale);
  SystemUtils::setIfExists(runtime, options, "seed", seed);
  SystemUtils::setIfExists(runtime, options, "verbose", verbosity);
  SystemUtils::setIfExists(runtime, options, "logits_file", logits_file);
  SystemUtils::setIfExists(runtime, options, "chat_template", chat_template);
  
  // Parse thinking and reasoning options
  SystemUtils::setIfExists(runtime, options, "reasoning_budget", reasoning_budget);
  SystemUtils::setIfExists(runtime, options, "preserve_reasoning", preserve_reasoning);
  {
    bool v = false;
    if (SystemUtils::setIfExists(runtime, options, "parallel_tool_calls", v)) parallel_tool_calls = v;
  }
  
  // The template decides whether thinking starts open and how tool calls parse (generation
  // prompt, autoparser); there is no init switch for either.
  
  // Parse reasoning_format as string and convert to enum
  {
    std::string reasoning_format_str;
    if (SystemUtils::setIfExists(runtime, options, "reasoning_format", reasoning_format_str) &&
        !reasoning_format_str.empty()) {
      try {
        reasoning_format = common_reasoning_format_from_name(reasoning_format_str);
      } catch (const std::exception&) {
        throw jsi::JSError(runtime, "reasoning_format must be 'none', 'auto', 'deepseek' or 'deepseek-legacy', got '" +
                                    reasoning_format_str + "'");
      }
    }
  }

  SystemUtils::setIfExists(runtime, options, "n_threads", n_threads);
  if (n_threads <= 0) {
    n_threads = SystemUtils::getOptimalThreadCount();
  }

  // Whether there is a GPU is only known once the backends are loaded, on the background thread.
  SystemUtils::setIfExists(runtime, options, "n_gpu_layers", n_gpu_layers);

  if (options.hasProperty(runtime, "yarn_ext_factor")) {
    yarn_ext_factor = options.getProperty(runtime, "yarn_ext_factor").asNumber();
  }
  if (options.hasProperty(runtime, "yarn_attn_factor")) {
    yarn_attn_factor = options.getProperty(runtime, "yarn_attn_factor").asNumber();
  }
  if (options.hasProperty(runtime, "yarn_beta_fast")) {
    yarn_beta_fast = options.getProperty(runtime, "yarn_beta_fast").asNumber();
  }
  if (options.hasProperty(runtime, "yarn_beta_slow")) {
    yarn_beta_slow = options.getProperty(runtime, "yarn_beta_slow").asNumber();
  }

  // Parse LoRA adapters to native structure
  std::vector<std::pair<std::string, float>> lora_adapters;
  if (options.hasProperty(runtime, "lora_adapters") && options.getProperty(runtime, "lora_adapters").isObject()) {
    jsi::Object lora_obj = options.getProperty(runtime, "lora_adapters").asObject(runtime);
    if (lora_obj.isArray(runtime)) {
      jsi::Array lora_array = lora_obj.asArray(runtime);
      size_t n_lora = lora_array.size(runtime);

      for (size_t i = 0; i < n_lora; i++) {
        if (lora_array.getValueAtIndex(runtime, i).isObject()) {
          jsi::Object adapter = lora_array.getValueAtIndex(runtime, i).asObject(runtime);
          if (adapter.hasProperty(runtime, "path") && adapter.getProperty(runtime, "path").isString()) {
            std::string lora_path = adapter.getProperty(runtime, "path").asString(runtime).utf8(runtime);
            float lora_scale = 1.0f; // Default scale
            if (adapter.hasProperty(runtime, "scale") && adapter.getProperty(runtime, "scale").isNumber()) {
              lora_scale = adapter.getProperty(runtime, "scale").asNumber();
            }
            lora_adapters.emplace_back(lora_path, lora_scale);
          }
        }
      }
    }
  }

  std::string mmproj_path;
  std::string image_marker;
  uint32_t declared_capabilities = 0;

  if (options.hasProperty(runtime, "mmproj") &&
      options.getProperty(runtime, "mmproj").isString()) {
    mmproj_path = options.getProperty(runtime, "mmproj").asString(runtime).utf8(runtime);
    SystemUtils::normalizeFilePath(mmproj_path);
  }
  if (options.hasProperty(runtime, "image_marker") &&
      options.getProperty(runtime, "image_marker").isString()) {
    image_marker = options.getProperty(runtime, "image_marker").asString(runtime).utf8(runtime);
  }
  if (options.hasProperty(runtime, "capabilities") &&
      options.getProperty(runtime, "capabilities").isObject()) {
    jsi::Object caps_obj = options.getProperty(runtime, "capabilities").asObject(runtime);
    if (caps_obj.isArray(runtime)) {
      jsi::Array caps_arr = caps_obj.asArray(runtime);
      std::vector<std::string> cap_names;
      for (size_t i = 0; i < caps_arr.size(runtime); ++i) {
        auto v = caps_arr.getValueAtIndex(runtime, i);
        if (v.isString()) cap_names.push_back(v.asString(runtime).utf8(runtime));
      }
      declared_capabilities = capabilities_from_strings(cap_names);
    }
  }

  // Cooperative ingestion loop settings
  std::optional<int> chunk_size;
  bool is_cpu_only = false;
  int  prompt_chunk_gap_ms = 5;
  if (int v = 0; SystemUtils::setIfExists(runtime, options, "chunk_size", v)) {
    chunk_size = std::clamp(v, 8, 512);
  }
  SystemUtils::setIfExists(runtime, options, "is_cpu_only", is_cpu_only);
  SystemUtils::setIfExists(runtime, options, "prompt_chunk_gap_ms", prompt_chunk_gap_ms);

  // Pack all parsed values into a shared struct so the lambda captures stay minimal.
  auto p = std::make_shared<InitLlamaParams>();
  SystemUtils::setIfExists(runtime, options, "image_max_tokens", p->image_max_tokens);
  p->model_path           = model_path;
  p->n_ctx                = n_ctx;
  p->n_batch              = n_batch;
  p->n_ubatch             = n_ubatch;
  p->n_keep               = n_keep;
  p->use_mmap             = use_mmap;
  p->use_mlock            = use_mlock;
  p->use_jinja            = use_jinja;
  p->embedding            = embedding;
  p->n_threads            = n_threads;
  p->n_gpu_layers         = n_gpu_layers;
  p->logits_file          = logits_file;
  p->rope_freq_base       = rope_freq_base;
  p->rope_freq_scale      = rope_freq_scale;
  p->seed                 = seed;
  p->verbosity            = verbosity;
  p->yarn_ext_factor      = yarn_ext_factor;
  p->yarn_attn_factor     = yarn_attn_factor;
  p->yarn_beta_fast       = yarn_beta_fast;
  p->yarn_beta_slow       = yarn_beta_slow;
  p->chat_template        = chat_template;
  p->lora_adapters        = std::move(lora_adapters);
  p->reasoning_budget     = reasoning_budget;
  p->preserve_reasoning   = preserve_reasoning;
  p->reasoning_format     = reasoning_format;
  p->parallel_tool_calls  = parallel_tool_calls;
  p->mmproj_path           = mmproj_path;
  p->image_marker          = image_marker;
  p->declared_capabilities = declared_capabilities;
  p->chunk_size            = chunk_size;
  p->is_cpu_only           = is_cpu_only;
  p->prompt_chunk_gap_ms   = std::max(0, prompt_chunk_gap_ms);
  p->cache_type_k          = parse_cache_type(runtime, options, "cache_type_k");
  p->cache_type_v          = parse_cache_type(runtime, options, "cache_type_v");
  p->speculative           = parse_speculative(runtime, options.getProperty(runtime, "speculative"));

  return rn_run_async(
      runtime, jsInvoker_,
      [self = shared_from_this(), p]() {
        // Thread-safe: the event emitter hops to the JS thread by itself.
        return do_init_llama(*p, [&self](const std::string& phase, double progress) {
          self->emitOnModelLoadProgress(ModelLoadProgressEvent{phase, progress});
        });
      },
      [weak = weak_from_this()](jsi::Runtime& rt, std::shared_ptr<rn_llama_context>& model) {
        const auto self = weak.lock();
        if (!self) {
          throw std::runtime_error("the module is gone");
        }
        return self->createModelObject(rt, std::move(model));
      });
}

jsi::Object PureCppImpl::createModelObject(jsi::Runtime& runtime, std::shared_ptr<rn_llama_context> model) {
  auto llamaModel = std::make_shared<LlamaCppModel>(std::move(model), jsInvoker_);
  std::erase_if(models_, [](const auto& weak) { return weak.expired(); });
  models_.push_back(llamaModel);
  return jsi::Object::createFromHostObject(runtime, std::move(llamaModel));
}

} // namespace facebook::react
