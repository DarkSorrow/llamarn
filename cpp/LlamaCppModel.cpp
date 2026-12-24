#include "LlamaCppModel.h"
#include <jsi/jsi.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <chrono>
#include <thread>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <mutex>
#include <condition_variable>
#include <memory>

// Include rn-completion integration
#include "rn-utils.h"
#include "rn-llama.h"
#include "rn-device.h"
#include "rn-multimodal.h"

// Include llama.cpp headers
#include "llama.h"
#include "chat.h"
#include "common.h"
#include "json-schema-to-grammar.h"
#include "sampling.h"

// System utilities
#include "SystemUtils.h"

// Remove the global 'using namespace' to avoid namespace conflicts
// using namespace facebook::react;

namespace facebook::react {

// Streaming payload: { token, content?, reasoning_content? }. token is the raw text and is
// always present. content / reasoning_content are the chat parser deltas and are set only
// when non-empty (chat calls only).
static jsi::Object streamChunkToJsi(jsi::Runtime& rt, const std::string& text,
                                    const std::string& content, const std::string& reasoning) {
  jsi::Object data(rt);
  data.setProperty(rt, "token", jsi::String::createFromUtf8(rt, text));
  if (!content.empty()) {
    data.setProperty(rt, "content", jsi::String::createFromUtf8(rt, content));
  }
  if (!reasoning.empty()) {
    data.setProperty(rt, "reasoning_content", jsi::String::createFromUtf8(rt, reasoning));
  }
  return data;
}

// ── CC-P2: Canonical lock hierarchy ──────────────────────────────────────────
//
// Three mutexes are used in LlamaCppModel. They MUST always be acquired in the
// order listed below. Never acquire a lower-ranked mutex while holding a
// higher-ranked one in the reverse order.
//
//   1. inference_mutex_       (rank 1 — outermost)
//   2. predicting_cv_mutex_   (rank 2 — brief, only to set/clear is_predicting_)
//   3. rn_ctx_->mutex         (rank 3 — innermost, only inside release())
//
// IMPORTANT INVARIANT in release():
//   predicting_cv_mutex_ is acquired for wait_for() and then RELEASED (end of
//   its {} block) BEFORE inference_mutex_ is acquired. The two mutexes are
//   therefore never held simultaneously in release(). Do not restructure
//   release() in a way that holds both at the same time — that would create a
//   deadlock with the inference path (which holds inference_mutex_ and then
//   briefly acquires predicting_cv_mutex_ inside completion()).
//
// ─────────────────────────────────────────────────────────────────────────────

LlamaCppModel::LlamaCppModel(rn_llama_context* rn_ctx, std::shared_ptr<CallInvoker> jsInvoker)
    : rn_ctx_(rn_ctx), should_stop_completion_(false), is_predicting_(false), jsInvoker_(jsInvoker) {
}

LlamaCppModel::~LlamaCppModel() {
  // Note: We don't automatically release resources here
  // as the user should call release() explicitly
}

void LlamaCppModel::release() {
  // Signal inference to stop — abort_callback makes llama_decode exit on its next iteration
  should_stop_completion_ = true;
  if (rn_ctx_) {
    rn_ctx_->abort_generation = true;
  }

  // Wait for inference to finish using a condition variable.
  // With abort_callback set, this typically resolves within one token decode latency.
  {
    std::unique_lock<std::mutex> lock(predicting_cv_mutex_);
    predicting_cv_.wait_for(lock, std::chrono::milliseconds(500),
                            [this] { return !is_predicting_.load(); });
  }

  // MS-P1 FIX: Acquire inference_mutex_ before touching rn_ctx_ so that release()
  // cannot null rn_ctx_ while a background thread holds inference_mutex_ and is
  // inside completion(). The wait_for above is a fast path (avoids holding the mutex
  // for the full inference duration), but the mutex is the definitive safety net.
  // Lock order: inference_mutex_ > rn_ctx_->mutex (consistent with all call sites).
  std::lock_guard<std::mutex> inf_lock(inference_mutex_);

  // Clean up our resources with proper mutex protection
  // NOTE: We do NOT manually free the context or model here because they are owned
  // by common_init_result_ptr in PureCppImpl. Manual freeing would cause a double-free
  // crash when init_result_ is destroyed. Instead, we just clear the cache and reset
  // pointers - the actual freeing will be handled by init_result_'s destructor.
  if (rn_ctx_) {
    std::lock_guard<std::mutex> lock(rn_ctx_->mutex);

    rn_free_batches(rn_ctx_);

    // Clear KV cache before context is freed (following server.cpp pattern)
    // This is safe even if context will be freed later by init_result_
    if (rn_ctx_->ctx) {
      try {
        llama_memory_clear(llama_get_memory(rn_ctx_->ctx), true);
        rn_ctx_->forget_kv();
      } catch (...) {
        // Ignore errors during cache clearing
      }
      
      // DO NOT call llama_free() here - init_result_ owns the context
      rn_ctx_->ctx = nullptr;
    }

    // DO NOT call llama_model_free() here - init_result_ owns the model
    rn_ctx_->model = nullptr;

    // Clean up additional resources
    rn_ctx_->vocab = nullptr; // This is owned by the model, so just null it
    rn_ctx_->chat_templates.reset(); // Clean up chat templates
    rn_ctx_->lora_adapters.clear(); // Clear LoRA adapters

    // Free multimodal projection model if loaded
    if (rn_ctx_->mtmd_ctx) {
      mtmd_free(rn_ctx_->mtmd_ctx);
      rn_ctx_->mtmd_ctx = nullptr;
      rn_ctx_->multimodal_loaded = false;
    }

    // Reset state flags
    rn_ctx_->model_loaded = false;

    // MS-P1 FIX: Set is_released_ = true BEFORE nulling rn_ctx_ so that any background
    // thread checking is_released_ inside inference_mutex_ sees the flag set before the
    // pointer disappears. This is defense-in-depth on top of the inference_mutex_ guard.
    is_released_ = true;

    // Note: rn_ctx_ itself is owned by the module, so we don't delete it here
    rn_ctx_ = nullptr;
  }

  // Reset our internal state
  should_stop_completion_ = false;
  is_predicting_ = false;
}

int32_t LlamaCppModel::getVocabSize() const {
  if (!rn_ctx_ || !rn_ctx_->model) {
    throw std::runtime_error("Model not loaded");
  }

  return llama_vocab_n_tokens(rn_ctx_->vocab);
}

int32_t LlamaCppModel::getContextSize() const {
  if (!rn_ctx_ || !rn_ctx_->ctx) {
    throw std::runtime_error("Context not initialized");
  }

  return llama_n_ctx(rn_ctx_->ctx);
}

bool LlamaCppModel::shouldStopCompletion() const {
  return should_stop_completion_;
}

void LlamaCppModel::setShouldStopCompletion(bool value) {
  should_stop_completion_ = value;
  if (value && rn_ctx_) {
    // Signal the abort_callback — llama_decode will exit on its next graph eval
    rn_ctx_->abort_generation = true;
  }
}

// Parse the CompletionOptions from a JS object
CompletionOptions LlamaCppModel::parseCompletionOptions(jsi::Runtime& rt, const jsi::Object& obj) {
  CompletionOptions options;

  // Extract basic options
  if (obj.hasProperty(rt, "prompt") && !obj.getProperty(rt, "prompt").isUndefined()) {
    options.prompt = obj.getProperty(rt, "prompt").asString(rt).utf8(rt);
  }

  // Parse sampling parameters
  if (obj.hasProperty(rt, "temperature") && !obj.getProperty(rt, "temperature").isUndefined()) {
    options.temperature = obj.getProperty(rt, "temperature").asNumber();
  }

  if (obj.hasProperty(rt, "top_p") && !obj.getProperty(rt, "top_p").isUndefined()) {
    options.top_p = obj.getProperty(rt, "top_p").asNumber();
  }

  if (obj.hasProperty(rt, "top_k") && !obj.getProperty(rt, "top_k").isUndefined()) {
    options.top_k = obj.getProperty(rt, "top_k").asNumber();
  }

  if (obj.hasProperty(rt, "min_p") && !obj.getProperty(rt, "min_p").isUndefined()) {
    options.min_p = obj.getProperty(rt, "min_p").asNumber();
  }

  if (obj.hasProperty(rt, "presence_penalty") && !obj.getProperty(rt, "presence_penalty").isUndefined()) {
    options.presence_penalty = obj.getProperty(rt, "presence_penalty").asNumber();
  }

  if (obj.hasProperty(rt, "repeat_penalty") && !obj.getProperty(rt, "repeat_penalty").isUndefined()) {
    options.repeat_penalty = obj.getProperty(rt, "repeat_penalty").asNumber();
  }

  if (obj.hasProperty(rt, "repeat_last_n") && !obj.getProperty(rt, "repeat_last_n").isUndefined()) {
    options.repeat_last_n = static_cast<int>(obj.getProperty(rt, "repeat_last_n").asNumber());
  }

  if (obj.hasProperty(rt, "frequency_penalty") && !obj.getProperty(rt, "frequency_penalty").isUndefined()) {
    options.frequency_penalty = obj.getProperty(rt, "frequency_penalty").asNumber();
  }

  if (obj.hasProperty(rt, "n_predict") && !obj.getProperty(rt, "n_predict").isUndefined()) {
    options.n_predict = obj.getProperty(rt, "n_predict").asNumber();
  } else if (obj.hasProperty(rt, "max_tokens") && !obj.getProperty(rt, "max_tokens").isUndefined()) {
    options.n_predict = obj.getProperty(rt, "max_tokens").asNumber();
  }

  if (obj.hasProperty(rt, "n_keep") && !obj.getProperty(rt, "n_keep").isUndefined()) {
    options.n_keep = obj.getProperty(rt, "n_keep").asNumber();
  }

  // Extract seed
  if (obj.hasProperty(rt, "seed") && !obj.getProperty(rt, "seed").isUndefined()) {
    options.seed = obj.getProperty(rt, "seed").asNumber();
  }

  // KV cache control
  if (obj.hasProperty(rt, "reset_kv_cache") && !obj.getProperty(rt, "reset_kv_cache").isUndefined()) {
    options.reset_kv_cache = obj.getProperty(rt, "reset_kv_cache").asBool();
  }

  if (obj.hasProperty(rt, "prompt_id") && !obj.getProperty(rt, "prompt_id").isUndefined()) {
    options.prompt_id = obj.getProperty(rt, "prompt_id").asString(rt).utf8(rt);
  }

  if (obj.hasProperty(rt, "reasoning_budget") && !obj.getProperty(rt, "reasoning_budget").isUndefined()) {
    options.reasoning_budget = static_cast<int32_t>(obj.getProperty(rt, "reasoning_budget").asNumber());
  }

  // Extract stop sequences
  if (obj.hasProperty(rt, "stop") && !obj.getProperty(rt, "stop").isUndefined()) {
    auto stopVal = obj.getProperty(rt, "stop");
    if (stopVal.isString()) {
      options.stop.push_back(stopVal.asString(rt).utf8(rt));
    } else if (stopVal.isObject() && stopVal.getObject(rt).isArray(rt)) {
      auto stopArr = stopVal.getObject(rt).getArray(rt);
      for (size_t i = 0; i < stopArr.size(rt); i++) {
        auto item = stopArr.getValueAtIndex(rt, i);
        if (item.isString()) {
          options.stop.push_back(item.asString(rt).utf8(rt));
        }
      }
    }
  }

  // Extract grammar
  if (obj.hasProperty(rt, "grammar") && !obj.getProperty(rt, "grammar").isUndefined()) {
    options.grammar = obj.getProperty(rt, "grammar").asString(rt).utf8(rt);
  }

  if (obj.hasProperty(rt, "ignore_eos") && !obj.getProperty(rt, "ignore_eos").isUndefined()) {
    options.ignore_eos = obj.getProperty(rt, "ignore_eos").asBool();
  }

  if (obj.hasProperty(rt, "stream") && !obj.getProperty(rt, "stream").isUndefined()) {
    options.stream = obj.getProperty(rt, "stream").asBool();
  }

  // Convert messages and tools directly using jsiValueToJson — no manual field extraction.
  // This preserves all fields the model template needs (role, content, tool_calls, tool_call_id,
  // reasoning_content, name, etc.) exactly as the JS layer provides them, in the OpenAI-compatible
  // format that common_chat_msgs_parse_oaicompat and common_chat_tools_parse_oaicompat expect.
  if (obj.hasProperty(rt, "messages") && obj.getProperty(rt, "messages").isObject()) {
    auto messagesVal = obj.getProperty(rt, "messages").getObject(rt);
    if (messagesVal.isArray(rt)) {
      options.messages = jsiValueToJson(rt, jsi::Value(rt, std::move(messagesVal)));
    }
  }

  if (obj.hasProperty(rt, "tools") && obj.getProperty(rt, "tools").isObject()) {
    auto toolsVal = obj.getProperty(rt, "tools").getObject(rt);
    if (toolsVal.isArray(rt)) {
      options.tools = jsiValueToJson(rt, jsi::Value(rt, std::move(toolsVal)));
    }
  }

  // Extract tool_choice if present
  if (obj.hasProperty(rt, "tool_choice") && !obj.getProperty(rt, "tool_choice").isUndefined()) {
    // Kept as JSON: "auto" | "none" | "required" | {type:"function", function:{name}} |
    // {type:"allowed_tools", allowed_tools:{mode, tools}}. run_chat_completion parses it
    // against the supplied tools with common_chat_tool_choice_parse_oaicompat.
    auto toolChoiceVal = obj.getProperty(rt, "tool_choice");
    if (toolChoiceVal.isString() || toolChoiceVal.isObject()) {
      options.tool_choice = jsiValueToJson(rt, toolChoiceVal);
    }
  }

  return options;
}

// Modify the completion function to use this helper
CompletionResult LlamaCppModel::completion(const CompletionOptions& options, std::function<void(jsi::Runtime&, const rn_stream_chunk&)> partialCallback, jsi::Runtime* runtime) {
  if (!rn_ctx_ || !rn_ctx_->model || !rn_ctx_->ctx) {
    CompletionResult result;
    result.content = "";
    result.success = false;
    result.error_msg = "Model or context not initialized";
    result.error_type = RN_ERROR_MODEL_LOAD;
    return result;
  }

  // KV cache management is handled inside run_completion() based on promptId.
  // Sampling overrides are applied per-request inside run_completion() on a LOCAL
  // copy of the sampling params — rn_ctx_->params is never mutated here.

  // Check for a partial callback
  auto callback_adapter = [&partialCallback, runtime, this](const rn_stream_chunk& chunk, bool is_done) -> bool {
    // Check for stop condition first
    if (should_stop_completion_) {
      return false; // Signal to stop completion
    }
    
    if (partialCallback && runtime && !is_done) {
      partialCallback(*runtime, chunk);
    }
    
    // Return true to continue, false to stop
    return !should_stop_completion_;
  };

  // Run the completion based on whether we have messages or prompt
  CompletionResult result;

  try {
    // Reset stop signals BEFORE setting is_predicting, so any concurrent release()
    // that fires after this point will set abort_generation=true and be respected.
    should_stop_completion_ = false;
    if (rn_ctx_) {
      rn_ctx_->abort_generation = false;
    }

    // Set the predicting flag
    {
      std::lock_guard<std::mutex> cv_lock(predicting_cv_mutex_);
      is_predicting_ = true;
    }

    if (!options.messages.empty()) {
      // Chat completion (with messages)
      result = run_chat_completion(rn_ctx_, options, callback_adapter);
    } else {
      // Regular completion (with prompt)
      result = run_completion(rn_ctx_, options, callback_adapter);
    }

    // Notify release() (or any waiter) that inference is done
    {
      std::lock_guard<std::mutex> cv_lock(predicting_cv_mutex_);
      is_predicting_ = false;
    }
    predicting_cv_.notify_all();
  } catch (const std::exception& e) {
    {
      std::lock_guard<std::mutex> cv_lock(predicting_cv_mutex_);
      is_predicting_ = false;
    }
    predicting_cv_.notify_all();
    result.success = false;
    result.error_msg = std::string("Completion failed: ") + e.what();
    result.error_type = RN_ERROR_INFERENCE;
  }

  return result;
}

// Helper to convert from the rn-utils CompletionResult to a JSI object
jsi::Object LlamaCppModel::completionResultToJsi(jsi::Runtime& rt, const CompletionResult& result) {
  jsi::Object jsResult(rt);

  // Check if this is a chat completion
  if (!result.chat_response.empty()) {
    // For chat completions, convert the JSON response directly to JSI
    jsi::Object chatResponse = jsonToJsi(rt, result.chat_response).asObject(rt);

    // Add tool_calls as a top-level property for compatibility with clients
    // that expect tool_calls at the top level rather than under choices[0].message
    if (result.chat_response.contains("choices") &&
        !result.chat_response["choices"].empty() &&
        result.chat_response["choices"][0].contains("message") &&
        result.chat_response["choices"][0]["message"].contains("tool_calls")) {

      // Always add tool_calls to the top level (don't check if it exists)
      chatResponse.setProperty(rt, "tool_calls",
        jsonToJsi(rt, result.chat_response["choices"][0]["message"]["tool_calls"]));
    }

    return chatResponse;
  }

  // Standard completion result
  jsResult.setProperty(rt, "content", jsi::String::createFromUtf8(rt, result.content));
  {
    jsi::Object timingsObj(rt);
    timingsObj.setProperty(rt, "predicted_n",  jsi::Value(static_cast<double>(result.timings.predicted_n)));
    timingsObj.setProperty(rt, "predicted_ms", jsi::Value(result.timings.predicted_ms));
    timingsObj.setProperty(rt, "prompt_n",     jsi::Value(static_cast<double>(result.timings.prompt_n)));
    timingsObj.setProperty(rt, "prompt_ms",    jsi::Value(result.timings.prompt_ms));
    timingsObj.setProperty(rt, "total_ms",     jsi::Value(result.timings.total_ms));
    jsResult.setProperty(rt, "timings", std::move(timingsObj));
  }
  jsResult.setProperty(rt, "success", jsi::Value(result.success));
  jsResult.setProperty(rt, "promptTokens", jsi::Value(result.n_prompt_tokens));
  jsResult.setProperty(rt, "completionTokens", jsi::Value(result.n_predicted_tokens));
  jsResult.setProperty(rt, "contextShifted", jsi::Value(result.context_shifted));

  if (!result.success) {
    jsResult.setProperty(rt, "error", jsi::String::createFromUtf8(rt, result.error_msg));
    jsResult.setProperty(rt, "errorType", jsi::Value(static_cast<int>(result.error_type)));
  }

  return jsResult;
}

// Convert a JSON object to a JSI value
jsi::Value LlamaCppModel::jsonToJsi(jsi::Runtime& rt, const json& j) {
  if (j.is_null()) {
    return jsi::Value::null();
  } else if (j.is_boolean()) {
    return jsi::Value(j.get<bool>());
  } else if (j.is_number_integer()) {
    return jsi::Value(static_cast<double>(j.get<int64_t>())); // file sizes do not fit an int
  } else if (j.is_number_float()) {
    return jsi::Value(j.get<double>());
  } else if (j.is_string()) {
    return jsi::String::createFromUtf8(rt, j.get<std::string>());
  } else if (j.is_array()) {
    jsi::Array array(rt, j.size());
    for (size_t i = 0; i < j.size(); i++) {
      array.setValueAtIndex(rt, i, jsonToJsi(rt, j[i]));
    }
    return array;
  } else if (j.is_object()) {
    jsi::Object object(rt);
    for (const auto& [key, val] : j.items()) {
      object.setProperty(rt, key.c_str(), jsonToJsi(rt, val));
    }
    return object;
  }

  // Default case (shouldn't happen)
  return jsi::Value::undefined();
}

// Helper to convert JSI Value to nlohmann::json
json LlamaCppModel::jsiValueToJson(jsi::Runtime& rt, const jsi::Value& val) {
    if (val.isUndefined() || val.isNull()) {
        return nullptr;
    } else if (val.isBool()) {
        return val.getBool();
    } else if (val.isNumber()) {
        double num = val.getNumber();
        // Store whole-number doubles as int64_t so nlohmann's is_number_integer()
        // returns true and json-schema-to-grammar integer-bound checks work correctly.
        // JS has only one numeric type (double), but JSON distinguishes integers from
        // floats. Without this, schema values like { minLength: 1 } become 1.0
        // (number_float), causing is_number_integer() checks in json-schema-to-grammar
        // to silently fail (e.g. maxItems becomes INT_MAX instead of the actual limit).
        if (std::isfinite(num) && num == std::floor(num) &&
            num >= static_cast<double>(std::numeric_limits<int64_t>::min()) &&
            num <= static_cast<double>(std::numeric_limits<int64_t>::max())) {
            return static_cast<int64_t>(num);
        }
        return num;
    } else if (val.isString()) {
        return val.getString(rt).utf8(rt);
    } else if (val.isObject()) {
        jsi::Object jsiObj = val.getObject(rt);
        if (jsiObj.isArray(rt)) {
            jsi::Array jsiArr = jsiObj.getArray(rt);
            json jsonArr = json::array();
            for (size_t i = 0; i < jsiArr.size(rt); ++i) {
                jsonArr.push_back(jsiValueToJson(rt, jsiArr.getValueAtIndex(rt, i)));
            }
            return jsonArr;
        } else {
            json jsonObj = json::object();
            jsi::Array propNames = jsiObj.getPropertyNames(rt);
            for (size_t i = 0; i < propNames.size(rt); ++i) {
                jsi::String propName = propNames.getValueAtIndex(rt, i).asString(rt);
                std::string key = propName.utf8(rt);
                jsi::Value propVal = jsiObj.getProperty(rt, propName);
                // Skip undefined-valued properties — matches JSON.stringify behaviour.
                // Without this, { type: undefined } in a JSON Schema becomes
                // { "type": null }, which causes json-schema-to-grammar to push an
                // "Unrecognized schema" error and throw at check_errors().
                if (propVal.isUndefined()) {
                    continue;
                }
                jsonObj[key] = jsiValueToJson(rt, propVal);
            }
            return jsonObj;
        }
    }
    return nullptr;
}

// JSI method for completions (synchronous - kept for compatibility)
jsi::Value LlamaCppModel::completionJsi(jsi::Runtime& rt, const jsi::Value* args, size_t count) {
  if (count < 1 || !args[0].isObject()) {
    throw jsi::JSError(rt, "completion requires an options object");
  }

  // Create partial callback function for token streaming
  std::function<void(jsi::Runtime&, const rn_stream_chunk&)> partialCallback = nullptr;

  if (count > 1 && args[1].isObject() && args[1].getObject(rt).isFunction(rt)) {
    auto callbackFn = std::make_shared<jsi::Function>(args[1].getObject(rt).getFunction(rt));
    partialCallback = [callbackFn](jsi::Runtime& rt, const rn_stream_chunk& chunk) {
      callbackFn->call(rt, streamChunkToJsi(rt, chunk.text, chunk.content, chunk.reasoning_content));
    };
  }

  try {
    // Parse options from JSI object
    CompletionOptions options = parseCompletionOptions(rt, args[0].getObject(rt));

    // Set streaming flag based on callback presence
    options.stream = (partialCallback != nullptr);

    // CC-P1 FIX: Acquire inference_mutex_ before calling completion() so that
    // completionJsi (sync path) cannot race with completionAsyncJsi (async path)
    // on kv_tokens / last_prompt_id inside run_chat_completion().
    // Lock order: inference_mutex_ > rn_ctx_->mutex (consistent with all call sites).
    CompletionResult result;
    {
      std::lock_guard<std::mutex> inf_lock(inference_mutex_);
      result = completion(options, partialCallback, &rt);
    }

    // Convert the result to a JSI object using our helper
    return completionResultToJsi(rt, result);
  } catch (const std::exception& e) {
    throw jsi::JSError(rt, e.what());
  }
}

// JSI method for async completions (recommended approach)
jsi::Value LlamaCppModel::completionAsyncJsi(jsi::Runtime& rt, const jsi::Value* args, size_t count) {
  if (count < 1 || !args[0].isObject()) {
    throw jsi::JSError(rt, "completion requires an options object");
  }

  if (!jsInvoker_) {
    // Fallback to synchronous if no CallInvoker available
    return completionJsi(rt, args, count);
  }

  // Parse options and callback on the current thread
  CompletionOptions options;
  std::shared_ptr<jsi::Function> callbackFn = nullptr;
  
  try {
    options = parseCompletionOptions(rt, args[0].getObject(rt));
    
    if (count > 1 && args[1].isObject() && args[1].getObject(rt).isFunction(rt)) {
      callbackFn = std::make_shared<jsi::Function>(args[1].getObject(rt).getFunction(rt));
      options.stream = true;
    }
  } catch (const std::exception& e) {
    throw jsi::JSError(rt, e.what());
  }

  // Create Promise constructor
  auto Promise = rt.global().getPropertyAsFunction(rt, "Promise");
  
  auto executor = jsi::Function::createFromHostFunction(
    rt,
    jsi::PropNameID::forAscii(rt, "executor"),
    2,
    [this, options, callbackFn](jsi::Runtime& runtime, const jsi::Value& thisValue, const jsi::Value* args, size_t count) -> jsi::Value {
      
      auto resolve = std::make_shared<jsi::Function>(args[0].asObject(runtime).asFunction(runtime));
      auto reject = std::make_shared<jsi::Function>(args[1].asObject(runtime).asFunction(runtime));
      
      // Create shared references to runtime and invoker for thread safety
      auto runtimePtr = &runtime;
      auto invoker = jsInvoker_;
      auto selfPtr = shared_from_this(); // This requires LlamaCppModel to inherit from std::enable_shared_from_this
      
      // Launch background thread for completion
      std::thread([selfPtr, options, callbackFn, resolve, reject, runtimePtr, invoker]() {
        // Change 2: guard against model being released before the thread even starts.
        if (selfPtr->is_released_.load()) {
          try { invoker->invokeAsync([reject, runtimePtr]() {
            try { reject->call(*runtimePtr, jsi::String::createFromUtf8(*runtimePtr,
                "model was released before completion started")); } catch (...) {}
          }); } catch (...) {}
          return;
        }

        try {
          // Change 1: batch streaming tokens to avoid flooding the JS event queue.
          // In thinking mode a model can emit 500–5000 thinking tokens; one invokeAsync
          // per token accumulates closures faster than the JS event loop drains them,
          // which on real devices (where the model occupies GPU memory) triggers an iOS
          // Jetsam memory-pressure kill with no crash report.
          //
          // flushPtr is a shared_ptr<function> so both the partialCallback lambda and the
          // post-completion drain call can reach the same instance without capturing a local
          // by reference (which would dangle once the if-block ends).
          std::function<void(jsi::Runtime&, const rn_stream_chunk&)> partialCallback = nullptr;
          // flush(force): force skips the back-pressure hold. The drain after completion
          // passes true so the tail of the stream (and the last parser deltas) is never dropped.
          auto flushPtr = std::make_shared<std::function<void(bool)>>();

          if (callbackFn && invoker) {
            // text, content and reasoning_content accumulate separately between flushes.
            auto tokenBatch   = std::make_shared<rn_stream_chunk>();
            // pendingCount: back-pressure gauge for in-flight invokeAsync closures.
            // shared_ptr<atomic> so the JS-thread lambda can decrement after it fires.
            // memory_order_relaxed is correct: saturation gauge with no dependent memory.
            auto pendingCount = std::make_shared<std::atomic<int>>(0);
            auto lastFlush    = std::make_shared<std::chrono::steady_clock::time_point>(
                std::chrono::steady_clock::now());

            *flushPtr = [callbackFn, invoker, runtimePtr, tokenBatch, selfPtr,
                         pendingCount](bool force) {
              if (tokenBatch->text.empty() && tokenBatch->content.empty() &&
                  tokenBatch->reasoning_content.empty()) return;
              // Back-pressure: if ≥3 invokeAsync closures are already queued on the JS
              // thread, hold. Tokens accumulate in tokenBatch; next 33ms tick picks them up.
              if (!force && pendingCount->load(std::memory_order_relaxed) >= 3) return;
              pendingCount->fetch_add(1, std::memory_order_relaxed);
              auto batch = std::make_shared<rn_stream_chunk>(std::move(*tokenBatch));
              *tokenBatch = rn_stream_chunk{};
              try {
                invoker->invokeAsync([callbackFn, batch, runtimePtr, selfPtr,
                                      pendingCount]() {
                  pendingCount->fetch_sub(1, std::memory_order_relaxed);
                  if (selfPtr->is_released_.load()) return;
                  try {
                    callbackFn->call(*runtimePtr, streamChunkToJsi(*runtimePtr, batch->text,
                        batch->content, batch->reasoning_content));
                  } catch (...) {}
                });
              } catch (...) {
                // invokeAsync threw — undo so back-pressure does not permanently stall.
                pendingCount->fetch_sub(1, std::memory_order_relaxed);
              }
            };

            // Time-based flush: dispatch to JS at ~30fps regardless of token throughput.
            // - Slow models (5 tok/s): 200ms >> 33ms → every token dispatched immediately.
            // - Fast models (50 tok/s): ~1-2 tokens per flush → smooth display.
            // - Thinking mode (200 tok/s): ~6-7 tokens per flush → 30 invokeAsync/s, Jetsam-safe.
            partialCallback = [flushPtr, tokenBatch, lastFlush](jsi::Runtime&,
                                                                 const rn_stream_chunk& chunk) {
              tokenBatch->text              += chunk.text;
              tokenBatch->content           += chunk.content;
              tokenBatch->reasoning_content += chunk.reasoning_content;
              auto now = std::chrono::steady_clock::now();
              if (now - *lastFlush >= std::chrono::milliseconds(33)) {
                *lastFlush = now;
                (*flushPtr)(false);
              }
            };
          }

          // Change 3: serialize with multimodal functions via inference_mutex_.
          // completionAsyncJsi previously only held rn_ctx_->mutex (acquired inside
          // completion()), while runOnFrameJsi / embedImageJsi use inference_mutex_.
          // These are independent locks, so concurrent text + multimodal inference would
          // both touch rn_ctx_->ctx simultaneously — a data race on the llama context.
          CompletionResult result;
          {
            std::lock_guard<std::mutex> inf_lock(selfPtr->inference_mutex_);
            // Change 2: re-check after potentially waiting on the mutex.
            if (selfPtr->is_released_.load()) {
              try { invoker->invokeAsync([reject, runtimePtr]() {
                try { reject->call(*runtimePtr, jsi::String::createFromUtf8(*runtimePtr,
                    "model released during wait")); } catch (...) {}
              }); } catch (...) {}
              return;
            }
            result = selfPtr->completion(options, partialCallback, runtimePtr);
          }

          // Drain any tokens buffered since the last 33ms flush tick.
          if (flushPtr && *flushPtr) {
            (*flushPtr)(true);
          }

          // Schedule success callback on JS thread.
          invoker->invokeAsync([selfPtr, resolve, reject, result, runtimePtr]() {
            if (selfPtr->is_released_.load()) {
              // Model was released while this lambda was queued — reject so the
              // awaiting Promise settles and the JS state machine can continue.
              try { reject->call(*runtimePtr,
                  jsi::String::createFromUtf8(*runtimePtr, "model released")); } catch (...) {}
              return;
            }
            try {
              jsi::Object jsResult = selfPtr->completionResultToJsi(*runtimePtr, result);
              resolve->call(*runtimePtr, jsResult);
            } catch (const std::exception& e) {
              // EH-P1 FIX: JSI result construction failed — reject (not resolve) so the
              // awaiting Promise is rejected and JS catch() handlers fire correctly.
              try { reject->call(*runtimePtr, jsi::String::createFromUtf8(*runtimePtr, e.what())); } catch (...) {}
            } catch (...) {
              try { reject->call(*runtimePtr, jsi::String::createFromUtf8(*runtimePtr, "completion: JSI result construction failed")); } catch (...) {}
            }
          });

        } catch (const std::exception& e) {
          std::string errorMsg(e.what());
          try { invoker->invokeAsync([reject, errorMsg, runtimePtr]() {
            try { reject->call(*runtimePtr, jsi::String::createFromUtf8(*runtimePtr, errorMsg)); } catch (...) {}
          }); } catch (...) {}
        } catch (...) {
          // EH-P1 FIX: catch non-std exceptions (e.g. structured exceptions on Windows,
          // or llama.cpp ggml_abort) so the Promise is always settled.
          try { invoker->invokeAsync([reject, runtimePtr]() {
            try { reject->call(*runtimePtr, jsi::String::createFromUtf8(*runtimePtr, "completion failed (unknown exception)")); } catch (...) {}
          }); } catch (...) {}
        }
      }).detach();
      
      return jsi::Value::undefined();
    }
  );
  
  return Promise.callAsConstructor(rt, std::move(executor));
}

// JSI method for stopping completion
jsi::Value LlamaCppModel::stopCompletionJsi(jsi::Runtime& rt, const jsi::Value* args, size_t count) {
  try {
    setShouldStopCompletion(true);
    return jsi::Value(true);
  } catch (const std::exception& e) {
    throw jsi::JSError(rt, e.what());
  }
}

jsi::Value LlamaCppModel::tokenizeJsi(jsi::Runtime& rt, const jsi::Value* args, size_t count) {
  if (count < 1 || !args[0].isObject()) {
    throw jsi::JSError(rt, "tokenize requires an options object with 'content' field");
  }

  try {
    jsi::Object options = args[0].getObject(rt);

    // Extract required content parameter
    if (!options.hasProperty(rt, "content") || !options.getProperty(rt, "content").isString()) {
      throw jsi::JSError(rt, "tokenize requires a 'content' string field");
    }
    std::string content = options.getProperty(rt, "content").getString(rt).utf8(rt);

    // Extract optional parameters using SystemUtils helpers
    bool add_special = false;
    bool with_pieces = false;
    SystemUtils::setIfExists(rt, options, "add_special", add_special);
    SystemUtils::setIfExists(rt, options, "with_pieces", with_pieces);

    // Parameter for llama_tokenize
    bool parse_special = true;

    if (!rn_ctx_ || !rn_ctx_->model || !rn_ctx_->vocab) {
      throw std::runtime_error("Model not loaded or vocab not available");
    }

    // Use the common_token_to_piece function from llama.cpp for more consistent tokenization
    std::vector<llama_token> tokens;

    if (content.empty()) {
      // Handle empty content specially
      tokens = {};
    } else {
      // First determine how many tokens are needed
      int n_tokens = llama_tokenize(rn_ctx_->vocab, content.c_str(), content.length(), nullptr, 0, add_special, parse_special);
      if (n_tokens < 0) {
        n_tokens = -n_tokens; // Convert negative value (indicates insufficient buffer)
      }

      // Allocate buffer and do the actual tokenization
      tokens.resize(n_tokens);
      n_tokens = llama_tokenize(rn_ctx_->vocab, content.c_str(), content.length(), tokens.data(), tokens.size(), add_special, parse_special);

      if (n_tokens < 0) {
        throw std::runtime_error("Tokenization failed: insufficient buffer");
      }

      // Resize to the actual number of tokens used
      tokens.resize(n_tokens);
    }

    // Create result object with tokens array
    jsi::Object result(rt);
    jsi::Array tokensArray(rt, tokens.size());

    // Fill the tokens array with token IDs and text
    for (size_t i = 0; i < tokens.size(); i++) {
      if (with_pieces) {
        // Create an object with ID and piece text
        jsi::Object tokenObj(rt);
        tokenObj.setProperty(rt, "id", jsi::Value(static_cast<int>(tokens[i])));

        // Get the text piece for this token
        std::string piece = common_token_to_piece(rn_ctx_->vocab, tokens[i]);
        tokenObj.setProperty(rt, "text", jsi::String::createFromUtf8(rt, piece));

        tokensArray.setValueAtIndex(rt, i, tokenObj);
      } else {
        // Just add the token ID
        tokensArray.setValueAtIndex(rt, i, jsi::Value(static_cast<int>(tokens[i])));
      }
    }

    result.setProperty(rt, "tokens", tokensArray);
    result.setProperty(rt, "count", jsi::Value(static_cast<int>(tokens.size())));

    return result;
  } catch (const std::exception& e) {
    throw jsi::JSError(rt, std::string("Tokenization error: ") + e.what());
  }
}

jsi::Value LlamaCppModel::detokenizeJsi(jsi::Runtime& rt, const jsi::Value* args, size_t count) {
  if (count < 1 || !args[0].isObject()) {
    throw jsi::JSError(rt, "detokenize requires an options object with 'tokens' field");
  }

  try {
    jsi::Object options = args[0].getObject(rt);

    // Extract required tokens parameter
    if (!options.hasProperty(rt, "tokens") || !options.getProperty(rt, "tokens").isObject()) {
      throw jsi::JSError(rt, "detokenize requires a 'tokens' array field");
    }

    auto tokensVal = options.getProperty(rt, "tokens").getObject(rt);
    if (!tokensVal.isArray(rt)) {
      throw jsi::JSError(rt, "tokens must be an array");
    }

    jsi::Array tokensArr = tokensVal.getArray(rt);
    auto token_count = static_cast<int>(tokensArr.size(rt));

    if (!rn_ctx_ || !rn_ctx_->model || !rn_ctx_->vocab) {
      throw std::runtime_error("Model not loaded or vocab not available");
    }

    // Create a vector of token IDs
    std::vector<llama_token> tokens;
    tokens.reserve(token_count);

    for (int i = 0; i < token_count; i++) {
      auto val = tokensArr.getValueAtIndex(rt, i);
      if (val.isNumber()) {
        tokens.push_back(static_cast<llama_token>(val.asNumber()));
      } else if (val.isObject() && val.getObject(rt).hasProperty(rt, "id")) {
        auto id = val.getObject(rt).getProperty(rt, "id");
        if (id.isNumber()) {
          tokens.push_back(static_cast<llama_token>(id.asNumber()));
        }
      }
    }

    // Use common_token_to_piece for each token and concatenate the results
    std::string result_text;
    for (auto token : tokens) {
      result_text += common_token_to_piece(rn_ctx_->vocab, token);
    }

    // Create result object
    jsi::Object result(rt);
    result.setProperty(rt, "text", jsi::String::createFromUtf8(rt, result_text));

    return result;
  } catch (const std::exception& e) {
    throw jsi::JSError(rt, std::string("Detokenization error: ") + e.what());
  }
}

// Get embedding size for the model
int32_t LlamaCppModel::getEmbeddingSize() const {
  if (!rn_ctx_ || !rn_ctx_->model) {
    throw std::runtime_error("Model not loaded");
  }

  return llama_model_n_embd(rn_ctx_->model);
}

// Fixed embeddingJsi method with corrected API calls
jsi::Value LlamaCppModel::embeddingJsi(jsi::Runtime& rt, const jsi::Value* args, size_t count) {
  if (count < 1 || !args[0].isObject()) {
    throw jsi::JSError(rt, "embedding requires an options object with 'input' or 'content' field");
  }

  try {
    jsi::Object options = args[0].getObject(rt);

    // Extract required content parameter, support both 'input' (OpenAI) and 'content' (custom format)
    std::string content;

    if (options.hasProperty(rt, "input") && options.getProperty(rt, "input").isString()) {
      content = options.getProperty(rt, "input").getString(rt).utf8(rt);
    } else if (options.hasProperty(rt, "content") && options.getProperty(rt, "content").isString()) {
      content = options.getProperty(rt, "content").getString(rt).utf8(rt);
    } else {
      throw jsi::JSError(rt, "embedding requires either 'input' or 'content' string field");
    }

    // Check optional parameters
    std::string encoding_format = "float";
    if (options.hasProperty(rt, "encoding_format") && options.getProperty(rt, "encoding_format").isString()) {
      encoding_format = options.getProperty(rt, "encoding_format").getString(rt).utf8(rt);
      if (encoding_format != "float" && encoding_format != "base64") {
        throw jsi::JSError(rt, "encoding_format must be either 'float' or 'base64'");
      }
    }

    bool add_bos = true;
    if (options.hasProperty(rt, "add_bos_token") && options.getProperty(rt, "add_bos_token").isBool()) {
      add_bos = options.getProperty(rt, "add_bos_token").getBool();
    }

    // Check model and context
    if (!rn_ctx_ || !rn_ctx_->model || !rn_ctx_->ctx || !rn_ctx_->vocab) {
      throw std::runtime_error("Model not loaded or context not initialized");
    }

    // Tokenize the input text
    std::vector<llama_token> tokens;
    int n_tokens = llama_tokenize(rn_ctx_->vocab, content.c_str(), content.length(), nullptr, 0, add_bos, true);
    if (n_tokens < 0) {
      n_tokens = -n_tokens;
    }
    tokens.resize(n_tokens);
    n_tokens = llama_tokenize(rn_ctx_->vocab, content.c_str(), content.length(), tokens.data(), n_tokens, add_bos, true);
    if (n_tokens < 0) {
      throw std::runtime_error("Tokenization failed for embedding");
    }
    tokens.resize(n_tokens);

    if (tokens.empty()) {
      throw jsi::JSError(rt, "No tokens generated from input text");
    }

    // Clear the context KV cache to ensure clean embedding. The chat's token list goes too: the
    // cache will hold this text, and the next chat call must not reuse it as its prefix.
    llama_memory_clear(llama_get_memory(rn_ctx_->ctx), true);
    rn_ctx_->forget_kv();
    rn_ctx_->kv_render_identity.clear();

    // Enable embedding mode
    llama_set_embeddings(rn_ctx_->ctx, true);

    // Plain llama_batch + llama_decode: the llama_batch_ext embedding getters are not upstream yet.
    // Android builds this file with -Werror. Keep the deprecated batch API and silence that warning here.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    llama_batch batch = llama_batch_init(tokens.size(), 0, 1);

    rn_batch_clear(batch);
    const llama_seq_id seq_id = 0;
    // For embeddings, we need logits for the token(s) that will produce embeddings
    // For pooling models: typically only the last token needs logits (sequence-level embedding)
    // For non-pooling models: we can get token-level embeddings, but for OpenAI compatibility
    // we typically want a single embedding, so we'll use the last token
    for (int i = 0; i < (int)tokens.size(); i++) {
      // Set logits for the last token (for both pooling and non-pooling, we want the final embedding)
      bool needs_logits = (i == (int)tokens.size() - 1);
      rn_batch_add(batch, tokens[i], i, seq_id, needs_logits);
    }

    const rn_core_scope core_scope(rn_ctx_->calling_core);
    if (llama_decode(rn_ctx_->ctx, batch) != 0) {
      llama_batch_free(batch);
      throw std::runtime_error("Failed to decode tokens for embedding");
    }

    // Get embedding output size from the model (may differ from input size)
    const int n_embd_out = llama_model_n_embd_out(rn_ctx_->model);
    if (n_embd_out <= 0) {
      llama_batch_free(batch);
      throw std::runtime_error("Invalid embedding output dimension");
    }

    // Get the pooling type to determine which API to use
    const enum llama_pooling_type pooling_type = llama_pooling_type(rn_ctx_->ctx);
    
    // Get the embeddings based on pooling type (following embedding.cpp pattern)
    std::vector<float> embedding_vec(n_embd_out);
    const float* embd = nullptr;

    if (pooling_type == LLAMA_POOLING_TYPE_NONE) {
      // For non-pooling models, get the token-level embedding for the last token
      // Since we only set logits for the last token, the batch index is batch.n_tokens - 1
      // The index in llama_get_embeddings_ith refers to the batch position
      int last_token_batch_idx = batch.n_tokens - 1;
      if (last_token_batch_idx < 0 || !batch.logits[last_token_batch_idx]) {
        llama_batch_free(batch);
        throw std::runtime_error("No tokens with logits found in batch");
      }
      embd = llama_get_embeddings_ith(rn_ctx_->ctx, last_token_batch_idx);
    } else {
      // For pooling models, get the sequence-level embedding
      embd = llama_get_embeddings_seq(rn_ctx_->ctx, seq_id);
    }

    llama_batch_free(batch);
#pragma clang diagnostic pop

    if (!embd) {
      throw std::runtime_error("Failed to extract embeddings - model may not support embeddings or pooling configuration is invalid");
    }

    // Copy embeddings to our vector
    std::copy(embd, embd + n_embd_out, embedding_vec.begin());

    // Normalize only for non-pooling models. Pooling models (MEAN, CLS, LAST) already
    // return normalized embeddings — applying L2 norm again causes numerical drift.
    if (pooling_type == LLAMA_POOLING_TYPE_NONE) {
      std::vector<float> normalized_vec(n_embd_out);
      common_embd_normalize(embedding_vec.data(), normalized_vec.data(), n_embd_out, 2);
      embedding_vec = std::move(normalized_vec);
    }

    // Create OpenAI-compatible response
    jsi::Object response(rt);

    // Add embedding data
    jsi::Array dataArray(rt, 1);
    jsi::Object embeddingObj(rt);

    if (encoding_format == "base64") {
      // Base64 encode the embedding vector
      const char* data_ptr = reinterpret_cast<const char*>(embedding_vec.data());
      size_t data_size = embedding_vec.size() * sizeof(float);
      std::string base64_str = base64::encode(data_ptr, data_size);

      embeddingObj.setProperty(rt, "embedding", jsi::String::createFromUtf8(rt, base64_str));
      embeddingObj.setProperty(rt, "encoding_format", jsi::String::createFromUtf8(rt, "base64"));
    } else {
      // Create embedding array of floats
      jsi::Array embeddingArray(rt, n_embd_out);
      for (int i = 0; i < n_embd_out; i++) {
        embeddingArray.setValueAtIndex(rt, i, jsi::Value(embedding_vec[i]));
      }
      embeddingObj.setProperty(rt, "embedding", embeddingArray);
    }

    embeddingObj.setProperty(rt, "object", jsi::String::createFromUtf8(rt, "embedding"));
    embeddingObj.setProperty(rt, "index", jsi::Value(0));

    dataArray.setValueAtIndex(rt, 0, embeddingObj);

    // Create model info
    std::string model_name = "llamacpp";
    if (options.hasProperty(rt, "model") && options.getProperty(rt, "model").isString()) {
      model_name = options.getProperty(rt, "model").getString(rt).utf8(rt);
    }

    // Create usage info
    jsi::Object usage(rt);
    usage.setProperty(rt, "prompt_tokens", jsi::Value(static_cast<int>(tokens.size())));
    usage.setProperty(rt, "total_tokens", jsi::Value(static_cast<int>(tokens.size())));

    // Assemble the response
    response.setProperty(rt, "object", jsi::String::createFromUtf8(rt, "list"));
    response.setProperty(rt, "data", dataArray);
    response.setProperty(rt, "model", jsi::String::createFromUtf8(rt, model_name));
    response.setProperty(rt, "usage", usage);

    return response;
  } catch (const std::exception& e) {
    throw jsi::JSError(rt, std::string("Embedding error: ") + e.what());
  }
}

jsi::Value LlamaCppModel::runOnFrameJsi(jsi::Runtime& rt, const jsi::Value* args, size_t count) {
  if (count < 4)
    throw jsi::JSError(rt, "runOnFrame requires 4 arguments: buffer, width, height, capability");
  if (!args[0].isObject())
    throw jsi::JSError(rt, "runOnFrame arg[0] must be a NativeBuffer object");
  if (!rn_ctx_ || !rn_ctx_->mtmd_ctx)
    throw jsi::JSError(rt, "No multimodal context loaded");

  // Validate capability before touching the atomic flag so we don't leave it stuck true.
  std::string cap_str = args[3].isString() ? args[3].asString(rt).utf8(rt) : "";
  uint32_t cap_flag = capabilities_from_strings({cap_str});
  if (cap_flag == 0 || !has_capability(rn_ctx_->declared_capabilities, static_cast<ModelCapability>(cap_flag))) {
    throw jsi::JSError(rt, "Capability '" + cap_str + "' was not declared at initLlama time");
  }

  // Atomic frame drop: if still encoding the previous frame, return null immediately.
  // This avoids queuing frames behind the mutex at 30fps.
  if (is_processing_frame_.exchange(true)) {
    return jsi::Value::null();
  }

  // Extract the native pointer from the VisionCamera NativeBuffer JSI host object.
  auto bufObj = args[0].getObject(rt);
  void* nativePtr = nullptr;
  if (bufObj.hasNativeState(rt)) {
    auto state = bufObj.getNativeState(rt);
    if (state) nativePtr = reinterpret_cast<void*>(state.get());
  }
  if (!nativePtr) {
    is_processing_frame_ = false;
    throw jsi::JSError(rt, "Could not extract native buffer pointer from NativeBuffer");
  }

  uint32_t width  = static_cast<uint32_t>(args[1].asNumber());
  uint32_t height = static_cast<uint32_t>(args[2].asNumber());

  float max_size = 0.0f;
  if (count > 4 && args[4].isObject()) {
    auto opts = args[4].getObject(rt);
    if (opts.hasProperty(rt, "maxSize") && opts.getProperty(rt, "maxSize").isNumber())
      max_size = static_cast<float>(opts.getProperty(rt, "maxSize").asNumber());
  }

  // Convert platform frame to mtmd_bitmap SYNCHRONOUSLY here on the JSI thread.
  // VisionCamera recycles the hardware buffer once the frame processor returns, so
  // the pixel copy must complete before we spawn the background thread.
#if defined(__ANDROID__)
  constexpr bool is_android = true;
#else
  constexpr bool is_android = false;
#endif
  auto bm_deleter = [](mtmd_bitmap* b) { if (b) mtmd_bitmap_free(b); };
  std::unique_ptr<mtmd_bitmap, decltype(bm_deleter)> bm(
      bitmap_from_native_frame(nativePtr, width, height, is_android, max_size),
      bm_deleter);
  if (!bm) {
    is_processing_frame_ = false;
    throw jsi::JSError(rt, "Failed to convert camera frame to bitmap (unsupported platform?)");
  }

  auto Promise = rt.global().getPropertyAsFunction(rt, "Promise");
  auto invoker = jsInvoker_;
  auto selfPtr = shared_from_this();
  auto* raw_bm = bm.release(); // ownership transferred to the lambda

  auto executor = jsi::Function::createFromHostFunction(
    rt, jsi::PropNameID::forAscii(rt, "executor"), 2,
    [selfPtr, raw_bm, invoker](
        jsi::Runtime& runtime, const jsi::Value&, const jsi::Value* a, size_t) -> jsi::Value {
      auto resolve = std::make_shared<jsi::Function>(a[0].asObject(runtime).asFunction(runtime));
      auto reject  = std::make_shared<jsi::Function>(a[1].asObject(runtime).asFunction(runtime));
      auto rtPtr   = &runtime;

      std::thread([selfPtr, raw_bm, resolve, reject, invoker, rtPtr]() {
        // RAII: re-wrap raw_bm immediately so bitmap is freed on any exit path
        auto bm_del2 = [](mtmd_bitmap* b) { if (b) mtmd_bitmap_free(b); };
        std::unique_ptr<mtmd_bitmap, decltype(bm_del2)> bm2(raw_bm, bm_del2);
        // RAII: reset is_processing_frame_ unconditionally when thread exits
        struct FrameGuard {
          std::atomic<bool>& flag;
          ~FrameGuard() { flag = false; }
        } _guard{selfPtr->is_processing_frame_};

        try {
          if (selfPtr->is_released_) {
            // EH-P3 FIX: reject so the Promise settles instead of hanging.
            try { invoker->invokeAsync([reject, rtPtr]() {
              try { reject->call(*rtPtr, jsi::String::createFromUtf8(*rtPtr, "model released")); } catch (...) {}
            }); } catch (...) {}
            return;
          }

          EmbedResult emb;
          {
            std::lock_guard<std::mutex> lock(selfPtr->inference_mutex_);
            if (selfPtr->is_released_) {
              // EH-P3 FIX: reject so the Promise settles instead of hanging.
              try { invoker->invokeAsync([reject, rtPtr]() {
                try { reject->call(*rtPtr, jsi::String::createFromUtf8(*rtPtr, "model released during wait")); } catch (...) {}
              }); } catch (...) {}
              return;
            }
            emb = encode_image_to_embeddings(
                selfPtr->rn_ctx_->mtmd_ctx,
                selfPtr->rn_ctx_->ctx,
                bm2.get(),
                selfPtr->rn_ctx_->params.n_batch);
          }
          bm2.reset(); // free bitmap before invokeAsync (reduces peak memory)

          if (selfPtr->is_released_) {
            // EH-P3 FIX: reject so the Promise settles instead of hanging.
            try { invoker->invokeAsync([reject, rtPtr]() {
              try { reject->call(*rtPtr, jsi::String::createFromUtf8(*rtPtr, "model released")); } catch (...) {}
            }); } catch (...) {}
            return;
          }
          if (!emb.success) {
            std::string err = emb.error_msg;
            try { invoker->invokeAsync([reject, err, rtPtr]() {
              try { reject->call(*rtPtr, jsi::String::createFromUtf8(*rtPtr, err)); } catch (...) {}
            }); } catch (...) {}
            return;
          }

          size_t n_embd = static_cast<size_t>(
              llama_model_n_embd(llama_get_model(selfPtr->rn_ctx_->ctx)));
          size_t n_tok  = n_embd > 0 ? (emb.embedding.size() / n_embd) : 0;
          auto embCopy  = std::move(emb.embedding);
          if (selfPtr->is_released_) {
            // EH-P3 FIX: reject so the Promise settles instead of hanging.
            try { invoker->invokeAsync([reject, rtPtr]() {
              try { reject->call(*rtPtr, jsi::String::createFromUtf8(*rtPtr, "model released")); } catch (...) {}
            }); } catch (...) {}
            return;
          }
          try { invoker->invokeAsync([resolve, embCopy, n_tok, n_embd, rtPtr]() {
            try {
              jsi::Array arr(*rtPtr, embCopy.size());
              for (size_t i = 0; i < embCopy.size(); ++i)
                arr.setValueAtIndex(*rtPtr, i, jsi::Value(static_cast<double>(embCopy[i])));
              jsi::Object result(*rtPtr);
              result.setProperty(*rtPtr, "embedding", std::move(arr));
              result.setProperty(*rtPtr, "n_tokens",  jsi::Value(static_cast<int>(n_tok)));
              result.setProperty(*rtPtr, "n_embd",    jsi::Value(static_cast<int>(n_embd)));
              resolve->call(*rtPtr, std::move(result));
            } catch (...) {}
          }); } catch (...) {}
        } catch (const std::exception& e) {
          std::string msg = e.what();
          try { invoker->invokeAsync([reject, msg, rtPtr]() {
            try { reject->call(*rtPtr, jsi::String::createFromUtf8(*rtPtr, msg)); } catch (...) {}
          }); } catch (...) {}
        } catch (...) {
          try { invoker->invokeAsync([reject, rtPtr]() {
            try { reject->call(*rtPtr, jsi::String::createFromUtf8(*rtPtr, "runOnFrame failed")); } catch (...) {}
          }); } catch (...) {}
        }
        // _guard destructor resets is_processing_frame_ = false here
      }).detach();
      return jsi::Value::undefined();
    });
  return Promise.callAsConstructor(rt, std::move(executor));
}

jsi::Value LlamaCppModel::embedImageJsi(jsi::Runtime& rt, const jsi::Value* args, size_t count) {
  if (count < 1 || !args[0].isString())
    throw jsi::JSError(rt, "embedImage requires a string path argument");
  if (!rn_ctx_ || !rn_ctx_->mtmd_ctx)
    throw jsi::JSError(rt, "No multimodal context loaded");
  if (!has_capability(rn_ctx_->declared_capabilities, ModelCapability::ImageEncode))
    throw jsi::JSError(rt, "Model was not initialised with image-encode capability");

  std::string path = args[0].asString(rt).utf8(rt);
  bool normalize = false;
  if (count > 1 && args[1].isObject()) {
    auto opts = args[1].getObject(rt);
    if (opts.hasProperty(rt, "normalize") && opts.getProperty(rt, "normalize").isBool())
      normalize = opts.getProperty(rt, "normalize").asBool();
  }

  auto Promise  = rt.global().getPropertyAsFunction(rt, "Promise");
  auto invoker  = jsInvoker_;
  auto selfPtr  = shared_from_this();

  auto executor = jsi::Function::createFromHostFunction(
    rt, jsi::PropNameID::forAscii(rt, "executor"), 2,
    [selfPtr, path, normalize, invoker](
        jsi::Runtime& runtime, const jsi::Value&, const jsi::Value* a, size_t) -> jsi::Value {
      auto resolve = std::make_shared<jsi::Function>(a[0].asObject(runtime).asFunction(runtime));
      auto reject  = std::make_shared<jsi::Function>(a[1].asObject(runtime).asFunction(runtime));
      auto rtPtr   = &runtime;

      std::thread([selfPtr, path, normalize, resolve, reject, invoker, rtPtr]() {
        try {
          if (selfPtr->is_released_) {
            // EH-P3 FIX: reject so the Promise settles instead of hanging.
            try { invoker->invokeAsync([reject, rtPtr]() {
              try { reject->call(*rtPtr, jsi::String::createFromUtf8(*rtPtr, "model released")); } catch (...) {}
            }); } catch (...) {}
            return;
          }

          auto bm_deleter = [](mtmd_bitmap* b) { if (b) mtmd_bitmap_free(b); };
          std::unique_ptr<mtmd_bitmap, decltype(bm_deleter)> bm(
              load_bitmap_from_uri(selfPtr->rn_ctx_->mtmd_ctx, path), bm_deleter);
          if (!bm) {
            if (selfPtr->is_released_) {
              // EH-P3 FIX: reject so the Promise settles instead of hanging.
              try { invoker->invokeAsync([reject, rtPtr]() {
                try { reject->call(*rtPtr, jsi::String::createFromUtf8(*rtPtr, "model released")); } catch (...) {}
              }); } catch (...) {}
              return;
            }
            std::string err = "Failed to load image: " + path;
            try { invoker->invokeAsync([reject, err, rtPtr]() {
              try { reject->call(*rtPtr, jsi::String::createFromUtf8(*rtPtr, err)); } catch (...) {}
            }); } catch (...) {}
            return;
          }

          EmbedResult res;
          {
            std::lock_guard<std::mutex> lock(selfPtr->inference_mutex_);
            if (selfPtr->is_released_) {
              // EH-P3 FIX: reject so the Promise settles instead of hanging.
              try { invoker->invokeAsync([reject, rtPtr]() {
                try { reject->call(*rtPtr, jsi::String::createFromUtf8(*rtPtr, "model released during wait")); } catch (...) {}
              }); } catch (...) {}
              return;
            }
            res = encode_image_to_embeddings(
                selfPtr->rn_ctx_->mtmd_ctx,
                selfPtr->rn_ctx_->ctx,
                bm.get(),
                selfPtr->rn_ctx_->params.n_batch);
          }

          if (!res.success) {
            std::string err = res.error_msg;
            try { invoker->invokeAsync([reject, err, rtPtr]() {
              try { reject->call(*rtPtr, jsi::String::createFromUtf8(*rtPtr, err)); } catch (...) {}
            }); } catch (...) {}
            return;
          }

          if (normalize && !res.embedding.empty()) {
            float norm = 0.0f;
            for (float v : res.embedding) norm += v * v;
            norm = std::sqrt(norm);
            if (norm > 1e-6f) for (float& v : res.embedding) v /= norm;
          }

          size_t n_embd = static_cast<size_t>(
              llama_model_n_embd(llama_get_model(selfPtr->rn_ctx_->ctx)));
          size_t n_tok  = n_embd > 0 ? (res.embedding.size() / n_embd) : 0;
          auto emb      = std::move(res.embedding);
          if (selfPtr->is_released_) {
            // EH-P3 FIX: reject so the Promise settles instead of hanging.
            try { invoker->invokeAsync([reject, rtPtr]() {
              try { reject->call(*rtPtr, jsi::String::createFromUtf8(*rtPtr, "model released")); } catch (...) {}
            }); } catch (...) {}
            return;
          }
          try { invoker->invokeAsync([resolve, emb, n_tok, n_embd, rtPtr]() {
            try {
              jsi::Array arr(*rtPtr, emb.size());
              for (size_t i = 0; i < emb.size(); ++i)
                arr.setValueAtIndex(*rtPtr, i, jsi::Value(static_cast<double>(emb[i])));
              jsi::Object result(*rtPtr);
              result.setProperty(*rtPtr, "embedding", std::move(arr));
              result.setProperty(*rtPtr, "n_tokens",  jsi::Value(static_cast<int>(n_tok)));
              result.setProperty(*rtPtr, "n_embd",    jsi::Value(static_cast<int>(n_embd)));
              resolve->call(*rtPtr, std::move(result));
            } catch (...) {}
          }); } catch (...) {}
        } catch (const std::exception& e) {
          std::string msg = e.what();
          try { invoker->invokeAsync([reject, msg, rtPtr]() {
            try { reject->call(*rtPtr, jsi::String::createFromUtf8(*rtPtr, msg)); } catch (...) {}
          }); } catch (...) {}
        } catch (...) {
          try { invoker->invokeAsync([reject, rtPtr]() {
            try { reject->call(*rtPtr, jsi::String::createFromUtf8(*rtPtr, "embedImage failed")); } catch (...) {}
          }); } catch (...) {}
        }
      }).detach();
      return jsi::Value::undefined();
    });
  return Promise.callAsConstructor(rt, std::move(executor));
}

jsi::Value LlamaCppModel::transcribeAudioJsi(jsi::Runtime& rt, const jsi::Value* args, size_t count) {
  if (count < 1 || !args[0].isString())
    throw jsi::JSError(rt, "transcribeAudio requires a string path argument");
  if (!rn_ctx_ || !rn_ctx_->mtmd_ctx)
    throw jsi::JSError(rt, "No multimodal context loaded");
  if (!has_capability(rn_ctx_->declared_capabilities, ModelCapability::AudioTranscribe))
    throw jsi::JSError(rt, "Model was not initialised with audio-transcribe capability");
  if (!mtmd_support_audio(rn_ctx_->mtmd_ctx))
    throw jsi::JSError(rt, "Loaded mmproj does not support audio");

  std::string path = args[0].asString(rt).utf8(rt);

  // Use run_chat_completion with a synthetic audio_url message.
  // mtmd routes audio_url content to the audio encoder via extract_media_from_messages.
  CompletionOptions opts;
  opts.messages = json::array({{
    {"role", "user"},
    {"content", json::array({{
      {"type", "audio_url"},
      {"audio_url", {{"url", path}}}
    }})}
  }});
  opts.n_predict = 2048;  // generous default for transcription; caller can override via options

  auto Promise = rt.global().getPropertyAsFunction(rt, "Promise");
  auto invoker = jsInvoker_;
  auto selfPtr = shared_from_this();

  auto executor = jsi::Function::createFromHostFunction(
    rt, jsi::PropNameID::forAscii(rt, "executor"), 2,
    [selfPtr, opts, invoker](
        jsi::Runtime& runtime, const jsi::Value&, const jsi::Value* a, size_t) -> jsi::Value {
      auto resolve = std::make_shared<jsi::Function>(a[0].asObject(runtime).asFunction(runtime));
      auto reject  = std::make_shared<jsi::Function>(a[1].asObject(runtime).asFunction(runtime));
      auto rtPtr   = &runtime;

      std::thread([selfPtr, opts, resolve, reject, invoker, rtPtr]() {
        try {
          if (selfPtr->is_released_) {
            // EH-P3 FIX: reject so the Promise settles instead of hanging.
            try { invoker->invokeAsync([reject, rtPtr]() {
              try { reject->call(*rtPtr, jsi::String::createFromUtf8(*rtPtr, "model released")); } catch (...) {}
            }); } catch (...) {}
            return;
          }
          CompletionResult res;
          {
            std::lock_guard<std::mutex> lock(selfPtr->inference_mutex_);
            if (selfPtr->is_released_) {
              // EH-P3 FIX: reject so the Promise settles instead of hanging.
              try { invoker->invokeAsync([reject, rtPtr]() {
                try { reject->call(*rtPtr, jsi::String::createFromUtf8(*rtPtr, "model released during wait")); } catch (...) {}
              }); } catch (...) {}
              return;
            }
            res = run_chat_completion(selfPtr->rn_ctx_, opts,
                [](const rn_stream_chunk&, bool) { return true; });
          }
          if (selfPtr->is_released_) {
            // EH-P3 FIX: reject so the Promise settles instead of hanging.
            try { invoker->invokeAsync([reject, rtPtr]() {
              try { reject->call(*rtPtr, jsi::String::createFromUtf8(*rtPtr, "model released")); } catch (...) {}
            }); } catch (...) {}
            return;
          }
          try { invoker->invokeAsync([resolve, reject, res, rtPtr]() {
            try {
              if (!res.success) {
                reject->call(*rtPtr, jsi::String::createFromUtf8(*rtPtr, res.error_msg));
                return;
              }
              jsi::Object result(*rtPtr);
              result.setProperty(*rtPtr, "text",     jsi::String::createFromUtf8(*rtPtr, res.content));
              result.setProperty(*rtPtr, "segments",  jsi::Array(*rtPtr, 0));
              resolve->call(*rtPtr, std::move(result));
            } catch (...) {}
          }); } catch (...) {}
        } catch (const std::exception& e) {
          std::string msg = e.what();
          try { invoker->invokeAsync([reject, msg, rtPtr]() {
            try { reject->call(*rtPtr, jsi::String::createFromUtf8(*rtPtr, msg)); } catch (...) {}
          }); } catch (...) {}
        } catch (...) {
          try { invoker->invokeAsync([reject, rtPtr]() {
            try { reject->call(*rtPtr, jsi::String::createFromUtf8(*rtPtr, "transcribeAudio failed")); } catch (...) {}
          }); } catch (...) {}
        }
      }).detach();
      return jsi::Value::undefined();
    });
  return Promise.callAsConstructor(rt, std::move(executor));
}

jsi::Value LlamaCppModel::visionReasoningJsi(jsi::Runtime& rt, const jsi::Value* args, size_t count) {
  if (count < 1 || !args[0].isString())
    throw jsi::JSError(rt, "visionReasoning requires a string path argument");
  if (!rn_ctx_ || !rn_ctx_->mtmd_ctx)
    throw jsi::JSError(rt, "No multimodal context loaded");
  if (!has_capability(rn_ctx_->declared_capabilities, ModelCapability::VisionReasoning))
    throw jsi::JSError(rt, "Model was not initialised with vision-reasoning capability");

  std::string path = args[0].asString(rt).utf8(rt);
  std::string prompt = "Describe what you see in this image in detail.";
  if (count > 1 && args[1].isObject()) {
    auto opts = args[1].getObject(rt);
    if (opts.hasProperty(rt, "prompt") && opts.getProperty(rt, "prompt").isString())
      prompt = opts.getProperty(rt, "prompt").asString(rt).utf8(rt);
  }

  CompletionOptions cmpl_opts;
  cmpl_opts.messages = json::array({{
    {"role", "user"},
    {"content", json::array({
      {{"type", "text"}, {"text", prompt}},
      {{"type", "image_url"}, {"image_url", {{"url", path}}}}
    })}
  }});
  cmpl_opts.n_predict = 2048;  // generous default for vision reasoning; caller can override

  auto Promise = rt.global().getPropertyAsFunction(rt, "Promise");
  auto invoker = jsInvoker_;
  auto selfPtr = shared_from_this();

  auto executor = jsi::Function::createFromHostFunction(
    rt, jsi::PropNameID::forAscii(rt, "executor"), 2,
    [selfPtr, cmpl_opts, invoker](
        jsi::Runtime& runtime, const jsi::Value&, const jsi::Value* a, size_t) -> jsi::Value {
      auto resolve = std::make_shared<jsi::Function>(a[0].asObject(runtime).asFunction(runtime));
      auto reject  = std::make_shared<jsi::Function>(a[1].asObject(runtime).asFunction(runtime));
      auto rtPtr   = &runtime;

      std::thread([selfPtr, cmpl_opts, resolve, reject, invoker, rtPtr]() {
        try {
          if (selfPtr->is_released_) {
            // EH-P3 FIX: reject so the Promise settles instead of hanging.
            try { invoker->invokeAsync([reject, rtPtr]() {
              try { reject->call(*rtPtr, jsi::String::createFromUtf8(*rtPtr, "model released")); } catch (...) {}
            }); } catch (...) {}
            return;
          }
          CompletionResult res;
          {
            std::lock_guard<std::mutex> lock(selfPtr->inference_mutex_);
            if (selfPtr->is_released_) {
              // EH-P3 FIX: reject so the Promise settles instead of hanging.
              try { invoker->invokeAsync([reject, rtPtr]() {
                try { reject->call(*rtPtr, jsi::String::createFromUtf8(*rtPtr, "model released during wait")); } catch (...) {}
              }); } catch (...) {}
              return;
            }
            res = run_chat_completion(selfPtr->rn_ctx_, cmpl_opts,
                [](const rn_stream_chunk&, bool) { return true; });
          }
          if (selfPtr->is_released_) {
            // EH-P3 FIX: reject so the Promise settles instead of hanging.
            try { invoker->invokeAsync([reject, rtPtr]() {
              try { reject->call(*rtPtr, jsi::String::createFromUtf8(*rtPtr, "model released")); } catch (...) {}
            }); } catch (...) {}
            return;
          }
          try { invoker->invokeAsync([resolve, reject, res, rtPtr]() {
            try {
              if (!res.success) {
                reject->call(*rtPtr, jsi::String::createFromUtf8(*rtPtr, res.error_msg));
                return;
              }
              jsi::Object result(*rtPtr);
              result.setProperty(*rtPtr, "raw_text", jsi::String::createFromUtf8(*rtPtr, res.content));
              resolve->call(*rtPtr, std::move(result));
            } catch (...) {}
          }); } catch (...) {}
        } catch (const std::exception& e) {
          std::string msg = e.what();
          try { invoker->invokeAsync([reject, msg, rtPtr]() {
            try { reject->call(*rtPtr, jsi::String::createFromUtf8(*rtPtr, msg)); } catch (...) {}
          }); } catch (...) {}
        } catch (...) {
          try { invoker->invokeAsync([reject, rtPtr]() {
            try { reject->call(*rtPtr, jsi::String::createFromUtf8(*rtPtr, "visionReasoning failed")); } catch (...) {}
          }); } catch (...) {}
        }
      }).detach();
      return jsi::Value::undefined();
    });
  return Promise.callAsConstructor(rt, std::move(executor));
}

jsi::Value LlamaCppModel::isMultimodalEnabledJsi(jsi::Runtime& rt, const jsi::Value* args, size_t count) {
  bool enabled = rn_ctx_ && rn_ctx_->multimodal_loaded;
  auto Promise = rt.global().getPropertyAsFunction(rt, "Promise");
  auto executor = jsi::Function::createFromHostFunction(
    rt, jsi::PropNameID::forAscii(rt, "executor"), 2,
    [enabled](jsi::Runtime& runtime, const jsi::Value&, const jsi::Value* a, size_t) -> jsi::Value {
      a[0].asObject(runtime).asFunction(runtime).call(runtime, jsi::Value(enabled));
      return jsi::Value::undefined();
    });
  return Promise.callAsConstructor(rt, std::move(executor));
}

jsi::Value LlamaCppModel::getSupportedModalitiesJsi(jsi::Runtime& rt, const jsi::Value* args, size_t count) {
  bool vision = false, audio = false;
  int audio_rate = -1;
  if (rn_ctx_ && rn_ctx_->mtmd_ctx) {
    vision = mtmd_support_vision(rn_ctx_->mtmd_ctx);
    audio  = mtmd_support_audio(rn_ctx_->mtmd_ctx);
    if (audio) audio_rate = mtmd_get_audio_sample_rate(rn_ctx_->mtmd_ctx);
  }
  auto Promise = rt.global().getPropertyAsFunction(rt, "Promise");
  auto executor = jsi::Function::createFromHostFunction(
    rt, jsi::PropNameID::forAscii(rt, "executor"), 2,
    [vision, audio, audio_rate](jsi::Runtime& runtime, const jsi::Value&, const jsi::Value* a, size_t) -> jsi::Value {
      jsi::Object result(runtime);
      result.setProperty(runtime, "vision", jsi::Value(vision));
      result.setProperty(runtime, "audio",  jsi::Value(audio));
      if (audio && audio_rate > 0)
        result.setProperty(runtime, "audioSampleRate", jsi::Value(audio_rate));
      a[0].asObject(runtime).asFunction(runtime).call(runtime, std::move(result));
      return jsi::Value::undefined();
    });
  return Promise.callAsConstructor(rt, std::move(executor));
}

jsi::Value LlamaCppModel::releaseJsi(jsi::Runtime& rt, const jsi::Value* args, size_t count) {
  try {
    release();
    return jsi::Value(true);
  } catch (const std::exception& e) {
    throw jsi::JSError(rt, e.what());
  }
}

jsi::Value LlamaCppModel::setNThreadsJsi(jsi::Runtime& rt,
                                          const jsi::Value* args, size_t count) {
  if (count < 1 || !args[0].isNumber())
    throw jsi::JSError(rt, "setNThreads requires a number argument");
  const int32_t n = static_cast<int32_t>(args[0].asNumber());
  if (n < 1)
    throw jsi::JSError(rt, "setNThreads: thread count must be >= 1");
  if (!rn_ctx_)
    throw jsi::JSError(rt, "setNThreads: model not initialized");
  // Non-blocking: JS thread (= UI thread) stores the request with release ordering
  // and returns immediately. The inference loop reads with acq_rel at the top of each
  // token iteration and calls llama_set_n_threads before the next llama_decode.
  // No mutex — acquiring inference_mutex_ here would block the UI thread for the full
  // duration of any in-flight completion. Mirrors the abort_generation atomic pattern.
  rn_ctx_->requested_n_threads.store(n, std::memory_order_release);
  return jsi::Value::undefined();
}

jsi::Value LlamaCppModel::get(jsi::Runtime& rt, const jsi::PropNameID& name) {
  auto nameStr = name.utf8(rt);

  if (nameStr == "tokenize") {
    return jsi::Function::createFromHostFunction(
      rt, name, 1,
      [this](jsi::Runtime& runtime, const jsi::Value& thisValue, const jsi::Value* args, size_t count) {
        return this->tokenizeJsi(runtime, args, count);
      });
  }
  else if (nameStr == "detokenize") {
    return jsi::Function::createFromHostFunction(
      rt, name, 1,
      [this](jsi::Runtime& runtime, const jsi::Value& thisValue, const jsi::Value* args, size_t count) {
        return this->detokenizeJsi(runtime, args, count);
      });
  }
  else if (nameStr == "completion") {
    // Use async completion as the default to provide better UX
    if (jsInvoker_) {
      return jsi::Function::createFromHostFunction(
        rt, name, 2,
        [this](jsi::Runtime& runtime, const jsi::Value& thisValue, const jsi::Value* args, size_t count) {
          return this->completionAsyncJsi(runtime, args, count);
        });
    } else {
      // Fallback to sync completion if no CallInvoker
      return jsi::Function::createFromHostFunction(
        rt, name, 2,
        [this](jsi::Runtime& runtime, const jsi::Value& thisValue, const jsi::Value* args, size_t count) {
          return this->completionJsi(runtime, args, count);
        });
    }
  }
  else if (nameStr == "completionSync") {
    return jsi::Function::createFromHostFunction(
      rt, name, 2,
      [this](jsi::Runtime& runtime, const jsi::Value& thisValue, const jsi::Value* args, size_t count) {
        return this->completionJsi(runtime, args, count);
      });
  }
  else if (nameStr == "stopCompletion") {
    return jsi::Function::createFromHostFunction(
      rt, name, 0,
      [this](jsi::Runtime& runtime, const jsi::Value& thisValue, const jsi::Value* args, size_t count) {
        return this->stopCompletionJsi(runtime, args, count);
      });
  }
  else if (nameStr == "embedding") {
    return jsi::Function::createFromHostFunction(
      rt, name, 1,
      [this](jsi::Runtime& runtime, const jsi::Value& thisValue, const jsi::Value* args, size_t count) {
        return this->embeddingJsi(runtime, args, count);
      });
  }
  else if (nameStr == "release") {
    return jsi::Function::createFromHostFunction(
      rt, name, 0,
      [this](jsi::Runtime& runtime, const jsi::Value& thisValue, const jsi::Value* args, size_t count) {
        return this->releaseJsi(runtime, args, count);
      });
  }
  else if (nameStr == "isMultimodalEnabled") {
    return jsi::Function::createFromHostFunction(rt, name, 0,
      [this](jsi::Runtime& runtime, const jsi::Value&, const jsi::Value* args, size_t count) {
        return this->isMultimodalEnabledJsi(runtime, args, count);
      });
  }
  else if (nameStr == "getSupportedModalities") {
    return jsi::Function::createFromHostFunction(rt, name, 0,
      [this](jsi::Runtime& runtime, const jsi::Value&, const jsi::Value* args, size_t count) {
        return this->getSupportedModalitiesJsi(runtime, args, count);
      });
  }
  else if (nameStr == "embedImage") {
    return jsi::Function::createFromHostFunction(rt, name, 2,
      [this](jsi::Runtime& runtime, const jsi::Value&, const jsi::Value* args, size_t count) {
        return this->embedImageJsi(runtime, args, count);
      });
  }
  else if (nameStr == "transcribeAudio") {
    return jsi::Function::createFromHostFunction(rt, name, 2,
      [this](jsi::Runtime& runtime, const jsi::Value&, const jsi::Value* args, size_t count) {
        return this->transcribeAudioJsi(runtime, args, count);
      });
  }
  else if (nameStr == "visionReasoning") {
    return jsi::Function::createFromHostFunction(rt, name, 2,
      [this](jsi::Runtime& runtime, const jsi::Value&, const jsi::Value* args, size_t count) {
        return this->visionReasoningJsi(runtime, args, count);
      });
  }
  else if (nameStr == "runOnFrame") {
    return jsi::Function::createFromHostFunction(rt, name, 4,
      [this](jsi::Runtime& runtime, const jsi::Value&, const jsi::Value* args, size_t count) {
        return this->runOnFrameJsi(runtime, args, count);
      });
  }
  else if (nameStr == "setNThreads") {
    return jsi::Function::createFromHostFunction(rt, name, 1,
      [this](jsi::Runtime& runtime, const jsi::Value&, const jsi::Value* args, size_t count) {
        return this->setNThreadsJsi(runtime, args, count);
      });
  }
  else if (nameStr == "n_vocab") {
    return jsi::Value(getVocabSize());
  }
  else if (nameStr == "n_ctx") {
    return jsi::Value(getContextSize());
  }
  else if (nameStr == "n_embd") {
    return jsi::Value(getEmbeddingSize());
  }

  return jsi::Value::undefined();
}

void LlamaCppModel::set(jsi::Runtime& rt, const jsi::PropNameID& name, const jsi::Value& value) {
  // Currently we don't support setting properties
  throw jsi::JSError(rt, "Cannot modify llama model properties");
}

std::vector<jsi::PropNameID> LlamaCppModel::getPropertyNames(jsi::Runtime& rt) {
  std::vector<jsi::PropNameID> result;
  result.push_back(jsi::PropNameID::forAscii(rt, "tokenize"));
  result.push_back(jsi::PropNameID::forAscii(rt, "detokenize"));
  result.push_back(jsi::PropNameID::forAscii(rt, "completion"));
  result.push_back(jsi::PropNameID::forAscii(rt, "completionSync"));
  result.push_back(jsi::PropNameID::forAscii(rt, "stopCompletion"));
  result.push_back(jsi::PropNameID::forAscii(rt, "embedding"));
  result.push_back(jsi::PropNameID::forAscii(rt, "release"));
  result.push_back(jsi::PropNameID::forAscii(rt, "isMultimodalEnabled"));
  result.push_back(jsi::PropNameID::forAscii(rt, "getSupportedModalities"));
  result.push_back(jsi::PropNameID::forAscii(rt, "embedImage"));
  result.push_back(jsi::PropNameID::forAscii(rt, "transcribeAudio"));
  result.push_back(jsi::PropNameID::forAscii(rt, "visionReasoning"));
  result.push_back(jsi::PropNameID::forAscii(rt, "runOnFrame"));
  result.push_back(jsi::PropNameID::forAscii(rt, "n_vocab"));
  result.push_back(jsi::PropNameID::forAscii(rt, "n_ctx"));
  result.push_back(jsi::PropNameID::forAscii(rt, "n_embd"));
  result.push_back(jsi::PropNameID::forAscii(rt, "setNThreads"));
  return result;
}

} // namespace facebook::react
