#include "LlamaCppModel.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(__ANDROID__)
#include <malloc.h>
#endif

#include "SystemUtils.h"
#include "rn-async.h"
#include "rn-device.h"
#include "rn-multimodal.h"
#include "rn-photo.h"
#include "rn-transcribe.h"

namespace facebook::react {

// Streaming payload: { token, content?, reasoning_content? }. token is the raw text and is
// always present. content / reasoning_content are the chat parser deltas and are set only
// when non-empty (chat calls only).
static jsi::Object streamChunkToJsi(jsi::Runtime& rt, const rn_stream_chunk& chunk) {
  jsi::Object data(rt);
  data.setProperty(rt, "token", jsi::String::createFromUtf8(rt, chunk.text));
  if (!chunk.content.empty()) {
    data.setProperty(rt, "content", jsi::String::createFromUtf8(rt, chunk.content));
  }
  if (!chunk.reasoning_content.empty()) {
    data.setProperty(rt, "reasoning_content", jsi::String::createFromUtf8(rt, chunk.reasoning_content));
  }
  return data;
}

static jsi::Value resolvedPromise(jsi::Runtime& rt, const jsi::Value& value) {
  auto promise = rt.global().getPropertyAsObject(rt, "Promise");
  return promise.getPropertyAsFunction(rt, "resolve").callWithThis(rt, promise, value);
}

// ── Threads ─────────────────────────────────────────────────────────────────
//
// JS thread:   every method below starts here, and only here is model_ read or changed.
// Job threads: use the model through withModel(), which lets one job in at a time.
//
// release() takes model_ away on the JS thread and destroys it on a job thread, after the running
// job has stopped. Jobs that were still waiting then find no model and reject.

LlamaCppModel::LlamaCppModel(std::shared_ptr<rn_llama_context> model, std::shared_ptr<CallInvoker> jsInvoker)
    : model_(std::move(model)), shared_model_(model_), jsInvoker_(std::move(jsInvoker)) {
}

void LlamaCppModel::cancel() {
  is_released_ = true;
  if (const auto model = shared_model_.lock()) {
    model->abort_generation = true;
  }
}

rn_llama_context& LlamaCppModel::loadedModel() const {
  if (!model_) {
    throw std::runtime_error("Model not loaded");
  }
  return *model_;
}

template <typename Work>
auto LlamaCppModel::withModel(uint32_t n_stops, Work&& work) {
  std::lock_guard<std::mutex> lock(inference_mutex_);
  const auto model = shared_model_.lock();
  if (!model || is_released_) {
    throw std::runtime_error("model released");
  }
  // Clear the flag of an earlier stop, then look again: a stop or release since this job was asked for
  // must hold, also when it came before the job got here.
  model->abort_generation = false;
  if (is_released_ || n_stops_ != n_stops) {
    model->abort_generation = true;
  }
  auto result = work(*model);
  if (is_released_) {
    throw std::runtime_error("model released");
  }
  return result;
}

template <typename Work, typename ToJs>
jsi::Value LlamaCppModel::runWithModel(jsi::Runtime& rt, Work&& work, ToJs&& toJs) {
  return rn_run_async(
      rt, jsInvoker_,
      [self = shared_from_this(), n_stops = n_stops_.load(), work = std::forward<Work>(work)]() mutable {
        return self->withModel(n_stops, work);
      },
      std::forward<ToJs>(toJs));
}

jsi::Value LlamaCppModel::releaseJsi(jsi::Runtime& rt, const jsi::Value*, size_t) {
  cancel();
  return rn_run_async(
      rt, jsInvoker_,
      [self = shared_from_this(), model = std::move(model_)]() mutable {
        std::lock_guard<std::mutex> lock(self->inference_mutex_);
        model.reset();
#if defined(__ANDROID__)
        // Android may hold on to freed memory for a moment. The next load would then see too little for the model
        // laid out for this processor, and leave it as it is in the file, which is 40 % slower. A Galaxy A06 (4 GB)
        // had that speed after every second load.
        mallopt(M_PURGE, 0);
#endif
        return true;
      },
      [](jsi::Runtime&, bool) { return jsi::Value::undefined(); });
}

int32_t LlamaCppModel::getVocabSize() const {
  return llama_vocab_n_tokens(loadedModel().vocab);
}

int32_t LlamaCppModel::getContextSize() const {
  return static_cast<int32_t>(llama_n_ctx(loadedModel().ctx));
}

int32_t LlamaCppModel::getEmbeddingSize() const {
  return llama_model_n_embd(loadedModel().model);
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

// Runs on whichever thread holds the model. A failure is part of the result, not an exception.
static CompletionResult runCompletion(rn_llama_context& model, const CompletionOptions& options,
                                      const std::function<void(const rn_stream_chunk&)>& onChunk) {
  const auto callback = [&](const rn_stream_chunk& chunk, bool is_done) {
    if (model.abort_generation) {
      return false;
    }
    if (onChunk && !is_done) {
      onChunk(chunk);
    }
    return !model.abort_generation.load();
  };
  const auto failed = [](const std::string& reason) {
    CompletionResult result;
    result.success    = false;
    result.error_msg  = "Completion failed: " + reason;
    result.error_type = RN_ERROR_INFERENCE;
    return result;
  };
  try {
    return options.messages.empty() ? run_completion(&model, options, callback)
                                    : run_chat_completion(&model, options, callback);
  } catch (const std::exception& e) {
    return failed(e.what());
  } catch (...) {
    return failed("unknown native error");
  }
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

    // The answer again, where a plain completion has it. Empty next to a tool call.
    const json& message = result.chat_response.at("choices").at(0).at("message");
    const std::string text = message.contains("content") && message["content"].is_string()
        ? message["content"].get<std::string>() : "";
    chatResponse.setProperty(rt, "text", jsi::String::createFromUtf8(rt, text));
    chatResponse.setProperty(rt, "tokens_predicted", jsi::Value(result.n_predicted_tokens));
    chatResponse.setProperty(rt, "success", jsi::Value(result.success));
    return chatResponse;
  }

  // Standard completion result
  // `text` and `tokens_predicted` are the documented names. The others stay for apps that use them.
  jsResult.setProperty(rt, "text", jsi::String::createFromUtf8(rt, result.content));
  jsResult.setProperty(rt, "content", jsi::String::createFromUtf8(rt, result.content));
  jsResult.setProperty(rt, "tokens_predicted", jsi::Value(result.n_predicted_tokens));
  {
    jsi::Object timingsObj(rt);
    timingsObj.setProperty(rt, "predicted_n",  jsi::Value(static_cast<double>(result.timings.predicted_n)));
    timingsObj.setProperty(rt, "predicted_ms", jsi::Value(result.timings.predicted_ms));
    timingsObj.setProperty(rt, "prompt_n",     jsi::Value(static_cast<double>(result.timings.prompt_n)));
    timingsObj.setProperty(rt, "prompt_ms",    jsi::Value(result.timings.prompt_ms));
    timingsObj.setProperty(rt, "total_ms",     jsi::Value(result.timings.total_ms));
    jsResult.setProperty(rt, "timings", std::move(timingsObj));
  }
  if (result.n_guessed >= 0) {
    jsResult.setProperty(rt, "draft_tokens", jsi::Value(result.n_guessed));
    jsResult.setProperty(rt, "draft_tokens_accepted", jsi::Value(result.n_guessed_right));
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

// The synchronous completion, kept for compatibility. Blocks the JS thread.
jsi::Value LlamaCppModel::completionJsi(jsi::Runtime& rt, const jsi::Value* args, size_t count) {
  if (count < 1 || !args[0].isObject()) {
    throw jsi::JSError(rt, "completion requires an options object");
  }

  try {
    CompletionOptions options = parseCompletionOptions(rt, args[0].getObject(rt));

    std::function<void(const rn_stream_chunk&)> onChunk;
    if (count > 1 && args[1].isObject() && args[1].getObject(rt).isFunction(rt)) {
      auto callback = std::make_shared<jsi::Function>(args[1].getObject(rt).getFunction(rt));
      onChunk = [callback, &rt](const rn_stream_chunk& chunk) { callback->call(rt, streamChunkToJsi(rt, chunk)); };
    }
    options.stream = (onChunk != nullptr);

    return completionResultToJsi(rt, withModel(n_stops_, [&](rn_llama_context& model) {
      return runCompletion(model, options, onChunk);
    }));
  } catch (const jsi::JSError&) {
    throw;
  } catch (const std::exception& e) {
    throw jsi::JSError(rt, e.what());
  }
}

namespace {

// Hands streamed text to JS in batches, at most every 33 ms. One call per token would queue up faster
// than JS can take them when the model thinks at hundreds of tokens per second, and the growing queue
// gets an app stopped for memory on iOS.
class ChunkStream {
 public:
  explicit ChunkStream(rn_js_function callback) : callback_(std::move(callback)) {}

  void add(const rn_stream_chunk& chunk) {
    batch_.text              += chunk.text;
    batch_.content           += chunk.content;
    batch_.reasoning_content += chunk.reasoning_content;
    const auto now = std::chrono::steady_clock::now();
    // While JS still has 3 batches waiting, keep collecting.
    if (now - last_flush_ >= std::chrono::milliseconds(33) && *n_waiting_ < 3) {
      last_flush_ = now;
      flush();
    }
  }

  void flush() {
    if (batch_.text.empty() && batch_.content.empty() && batch_.reasoning_content.empty()) {
      return;
    }
    ++*n_waiting_;
    callback_.call([batch = std::exchange(batch_, {}), n_waiting = n_waiting_](jsi::Runtime& rt, jsi::Function& fn) {
      --*n_waiting;
      try {
        fn.call(rt, streamChunkToJsi(rt, batch));
      } catch (const std::exception&) {
        // An error in the app's callback does not end the reply.
      }
    });
  }

 private:
  rn_js_function                        callback_;
  rn_stream_chunk                       batch_;
  std::chrono::steady_clock::time_point last_flush_ = std::chrono::steady_clock::now();
  std::shared_ptr<std::atomic<int>>     n_waiting_  = std::make_shared<std::atomic<int>>(0);
};

} // namespace

jsi::Value LlamaCppModel::completionAsyncJsi(jsi::Runtime& rt, const jsi::Value* args, size_t count) {
  if (count < 1 || !args[0].isObject()) {
    throw jsi::JSError(rt, "completion requires an options object");
  }

  CompletionOptions options;
  std::shared_ptr<ChunkStream> stream;
  try {
    options = parseCompletionOptions(rt, args[0].getObject(rt));
    if (count > 1 && args[1].isObject() && args[1].getObject(rt).isFunction(rt)) {
      stream = std::make_shared<ChunkStream>(rn_js_function(rt, args[1].getObject(rt).getFunction(rt), jsInvoker_));
      options.stream = true;
    }
  } catch (const jsi::JSError&) {
    throw;
  } catch (const std::exception& e) {
    throw jsi::JSError(rt, e.what());
  }

  return runWithModel(
      rt,
      [options = std::move(options), stream](rn_llama_context& model) {
        std::function<void(const rn_stream_chunk&)> onChunk;
        if (stream) {
          onChunk = [&](const rn_stream_chunk& chunk) { stream->add(chunk); };
        }
        CompletionResult result = runCompletion(model, options, onChunk);
        if (stream) {
          stream->flush();
        }
        return result;
      },
      [](jsi::Runtime& rt, const CompletionResult& result) { return completionResultToJsi(rt, result); });
}

// Stops the running reply and those still waiting for their turn.
jsi::Value LlamaCppModel::stopCompletionJsi(jsi::Runtime& rt, const jsi::Value*, size_t) {
  ++n_stops_;
  if (model_) {
    model_->abort_generation = true;
  }
  return resolvedPromise(rt, jsi::Value::undefined());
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

    const llama_vocab* vocab = loadedModel().vocab;

    // Use the common_token_to_piece function from llama.cpp for more consistent tokenization
    std::vector<llama_token> tokens;

    if (content.empty()) {
      // Handle empty content specially
      tokens = {};
    } else {
      // First determine how many tokens are needed
      int n_tokens = llama_tokenize(vocab, content.c_str(), content.length(), nullptr, 0, add_special, parse_special);
      if (n_tokens < 0) {
        n_tokens = -n_tokens; // Convert negative value (indicates insufficient buffer)
      }

      // Allocate buffer and do the actual tokenization
      tokens.resize(n_tokens);
      n_tokens = llama_tokenize(vocab, content.c_str(), content.length(), tokens.data(), tokens.size(), add_special, parse_special);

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
        std::string piece = common_token_to_piece(vocab, tokens[i]);
        tokenObj.setProperty(rt, "piece", jsi::String::createFromUtf8(rt, piece));
        tokenObj.setProperty(rt, "text", jsi::String::createFromUtf8(rt, piece)); // the name up to 0.12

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

    const llama_vocab* vocab = loadedModel().vocab;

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
      result_text += common_token_to_piece(vocab, token);
    }

    // Create result object
    jsi::Object result(rt);
    result.setProperty(rt, "content", jsi::String::createFromUtf8(rt, result_text));
    result.setProperty(rt, "text", jsi::String::createFromUtf8(rt, result_text)); // the name up to 0.12

    return result;
  } catch (const std::exception& e) {
    throw jsi::JSError(rt, std::string("Detokenization error: ") + e.what());
  }
}

struct TextEmbedding {
  std::vector<float> values;
  int n_tokens = 0;
};

static TextEmbedding embedText(rn_llama_context& model, const std::string& text, bool add_bos) {
  const std::vector<llama_token> tokens = common_tokenize(model.vocab, text, add_bos, true);
  if (tokens.empty()) {
    throw std::runtime_error("No tokens generated from input text");
  }

  // The chat's token list goes with the cache: it will hold this text, and the next chat call must not
  // reuse it as its prefix.
  llama_memory_clear(llama_get_memory(model.ctx), true);
  model.forget_kv();

  llama_set_embeddings(model.ctx, true);

  // Plain llama_batch + llama_decode: the llama_batch_ext embedding getters are not upstream yet.
  // Android builds this file with -Werror. Keep the deprecated batch API and silence that warning here.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
  const std::unique_ptr<llama_batch, void (*)(llama_batch*)> batch(
      new llama_batch(llama_batch_init(static_cast<int32_t>(tokens.size()), 0, 1)),
      [](llama_batch* b) { llama_batch_free(*b); delete b; });

  // llama.cpp computes an output for every token of an embedding call.
  const llama_seq_id seq_id = 0;
  for (size_t i = 0; i < tokens.size(); i++) {
    rn_batch_add(*batch, tokens[i], static_cast<llama_pos>(i), seq_id, true);
  }

  const rn_core_scope core_scope(model.calling_core);
  const int32_t status = llama_decode(model.ctx, *batch);
#pragma clang diagnostic pop
  llama_set_embeddings(model.ctx, model.params.embedding);
  if (status != 0) {
    throw std::runtime_error("Failed to decode tokens for embedding");
  }

  // May differ from the model's input size.
  const int n_embd = llama_model_n_embd_out(model.model);
  const bool pooled = llama_pooling_type(model.ctx) != LLAMA_POOLING_TYPE_NONE;
  const float* embd = pooled ? llama_get_embeddings_seq(model.ctx, seq_id)
                             : llama_get_embeddings_ith(model.ctx, batch->n_tokens - 1);
  if (!embd || n_embd <= 0) {
    throw std::runtime_error("Failed to extract embeddings - model may not support embeddings or pooling configuration is invalid");
  }

  TextEmbedding result{std::vector<float>(embd, embd + n_embd), static_cast<int>(tokens.size())};
  // Pooled embeddings come out normalized; doing it twice only adds rounding errors.
  if (!pooled) {
    common_embd_normalize(embd, result.values.data(), n_embd, 2);
  }
  return result;
}

static jsi::Array floatsToJsi(jsi::Runtime& rt, const std::vector<float>& values) {
  jsi::Array array(rt, values.size());
  for (size_t i = 0; i < values.size(); i++) {
    array.setValueAtIndex(rt, i, jsi::Value(static_cast<double>(values[i])));
  }
  return array;
}

// One text or a list of them. Empty when it is neither.
static std::vector<std::string> textsFromJsi(jsi::Runtime& rt, const jsi::Value& value) {
  if (value.isString()) {
    return {value.getString(rt).utf8(rt)};
  }
  std::vector<std::string> texts;
  if (value.isObject() && value.getObject(rt).isArray(rt)) {
    const jsi::Array list = value.getObject(rt).getArray(rt);
    for (size_t i = 0; i < list.size(rt); i++) {
      const jsi::Value item = list.getValueAtIndex(rt, i);
      if (!item.isString()) {
        return {};
      }
      texts.push_back(item.getString(rt).utf8(rt));
    }
  }
  return texts;
}

jsi::Value LlamaCppModel::embeddingJsi(jsi::Runtime& rt, const jsi::Value* args, size_t count) {
  if (count < 1 || !args[0].isObject()) {
    throw jsi::JSError(rt, "embedding requires an options object with 'input' or 'content' field");
  }
  jsi::Object options = args[0].getObject(rt);

  // 'input' is OpenAI's name, 'content' llama-server's.
  std::vector<std::string> texts = textsFromJsi(rt, options.getProperty(rt, "input"));
  if (texts.empty()) {
    texts = textsFromJsi(rt, options.getProperty(rt, "content"));
  }
  if (texts.empty()) {
    throw jsi::JSError(rt, "embedding requires 'input' or 'content': a string or a list of strings");
  }

  std::string encoding_format = "float";
  SystemUtils::setIfExists(rt, options, "encoding_format", encoding_format);
  if (encoding_format != "float" && encoding_format != "base64") {
    throw jsi::JSError(rt, "encoding_format must be either 'float' or 'base64'");
  }
  bool add_bos = true;
  SystemUtils::setIfExists(rt, options, "add_bos_token", add_bos);
  std::string model_name = "llamacpp";
  SystemUtils::setIfExists(rt, options, "model", model_name);

  return runWithModel(
      rt,
      [texts = std::move(texts), add_bos](rn_llama_context& model) {
        std::vector<TextEmbedding> results;
        for (const std::string& text : texts) {
          results.push_back(embedText(model, text, add_bos));
        }
        return results;
      },
      [base64 = encoding_format == "base64", model_name](jsi::Runtime& rt, const std::vector<TextEmbedding>& results) {
        jsi::Array data(rt, results.size());
        int n_tokens = 0;
        for (size_t i = 0; i < results.size(); i++) {
          const std::vector<float>& values = results[i].values;
          n_tokens += results[i].n_tokens;
          jsi::Object item(rt);
          if (base64) {
            const std::string encoded = base64::encode(reinterpret_cast<const char*>(values.data()),
                                                       values.size() * sizeof(float));
            item.setProperty(rt, "embedding", jsi::String::createFromUtf8(rt, encoded));
            item.setProperty(rt, "encoding_format", "base64");
          } else {
            item.setProperty(rt, "embedding", floatsToJsi(rt, values));
          }
          item.setProperty(rt, "object", "embedding");
          item.setProperty(rt, "index", static_cast<int>(i));
          data.setValueAtIndex(rt, i, std::move(item));
        }

        jsi::Object usage(rt);
        usage.setProperty(rt, "prompt_tokens", n_tokens);
        usage.setProperty(rt, "total_tokens", n_tokens);

        jsi::Object response(rt);
        response.setProperty(rt, "object", "list");
        response.setProperty(rt, "data", std::move(data));
        response.setProperty(rt, "model", jsi::String::createFromUtf8(rt, model_name));
        response.setProperty(rt, "usage", std::move(usage));
        return response;
      });
}

struct ImageEmbedding {
  std::vector<float> values;
  size_t n_tokens = 0;
  size_t n_embd   = 0;
};

static ImageEmbedding embedBitmap(rn_llama_context& model, mtmd::bitmap bitmap) {
  const mtmd::bitmap fitted = rn_fit_bitmap(model.mtmd_ctx.get(), std::move(bitmap), model.params.image_max_tokens, model.params.n_ubatch);
  EmbedResult res = encode_image_to_embeddings(model.mtmd_ctx.get(), model.ctx, fitted.ptr.get(), model.params.n_batch);
  if (!res.success) {
    throw std::runtime_error(res.error_msg);
  }
  ImageEmbedding image;
  image.n_embd   = static_cast<size_t>(llama_model_n_embd(model.model));
  image.n_tokens = res.embedding.size() / image.n_embd;
  image.values   = std::move(res.embedding);
  return image;
}

static jsi::Object imageEmbeddingToJsi(jsi::Runtime& rt, const ImageEmbedding& image) {
  jsi::Object result(rt);
  result.setProperty(rt, "embedding", floatsToJsi(rt, image.values));
  result.setProperty(rt, "n_tokens", static_cast<int>(image.n_tokens));
  result.setProperty(rt, "n_embd", static_cast<int>(image.n_embd));
  return result;
}

void LlamaCppModel::requireMultimodal(jsi::Runtime& rt, ModelCapability capability, const char* name) const {
  if (!model_ || !model_->mtmd_ctx) {
    throw jsi::JSError(rt, "No multimodal context loaded");
  }
  if (!has_capability(model_->declared_capabilities, capability)) {
    throw jsi::JSError(rt, std::string("Model was not initialised with ") + name + " capability");
  }
}

jsi::Value LlamaCppModel::embedImageJsi(jsi::Runtime& rt, const jsi::Value* args, size_t count) {
  if (count < 1 || !args[0].isString())
    throw jsi::JSError(rt, "embedImage requires a string path argument");
  requireMultimodal(rt, ModelCapability::ImageEncode, "image-encode");

  bool normalize = false;
  if (count > 1 && args[1].isObject()) {
    SystemUtils::setIfExists(rt, args[1].getObject(rt), "normalize", normalize);
  }

  return runWithModel(
      rt,
      [path = args[0].asString(rt).utf8(rt), normalize](rn_llama_context& model) {
        std::string error;
        mtmd::bitmap bitmap(load_bitmap_from_uri(model.mtmd_ctx.get(), path, error));
        if (!bitmap.ptr) {
          throw std::runtime_error("Failed to load image: " + path + (error.empty() ? "" : ": " + error));
        }
        ImageEmbedding image = embedBitmap(model, std::move(bitmap));
        if (normalize) {
          float norm = 0.0f;
          for (float v : image.values) norm += v * v;
          norm = std::sqrt(norm);
          if (norm > 1e-6f) for (float& v : image.values) v /= norm;
        }
        return image;
      },
      imageEmbeddingToJsi);
}

// Asks the model one question about one file, or camera frame, and returns the text of its answer.
static std::string askAboutFile(rn_llama_context& model, json content, std::shared_ptr<const rn_photo> frame = nullptr) {
  CompletionOptions options;
  options.frame     = std::move(frame);
  options.messages  = json::array({{{"role", "user"}, {"content", std::move(content)}}});
  options.n_predict = 2048;
  const CompletionResult result = runCompletion(model, options, nullptr);
  if (!result.success) {
    throw std::runtime_error(result.error_msg);
  }
  return result.content;
}

static jsi::Object segmentToJsi(jsi::Runtime& rt, const rn_transcript_segment& segment) {
  jsi::Object result(rt);
  result.setProperty(rt, "start_s", segment.start_s);
  result.setProperty(rt, "end_s", segment.end_s);
  result.setProperty(rt, "text", jsi::String::createFromUtf8(rt, segment.text));
  return result;
}

jsi::Value LlamaCppModel::transcribeAudioJsi(jsi::Runtime& rt, const jsi::Value* args, size_t count) {
  if (count < 1 || !args[0].isString())
    throw jsi::JSError(rt, "transcribeAudio requires a string path argument");
  requireMultimodal(rt, ModelCapability::AudioTranscribe, "audio-transcribe");
  if (!mtmd_support_audio(model_->mtmd_ctx.get()))
    throw jsi::JSError(rt, "Loaded mmproj does not support audio");

  rn_transcribe_options options;
  options.path = args[0].asString(rt).utf8(rt);
  if (count > 1 && args[1].isObject()) {
    SystemUtils::setIfExists(rt, args[1].getObject(rt), "language", options.language);
  }
  std::function<void(const rn_transcript_segment&)> onSegment;
  if (count > 2 && args[2].isObject() && args[2].getObject(rt).isFunction(rt)) {
    onSegment = [callback = rn_js_function(rt, args[2].getObject(rt).getFunction(rt), jsInvoker_)](
                    const rn_transcript_segment& segment) {
      callback.call([segment](jsi::Runtime& rt, jsi::Function& fn) {
        try {
          fn.call(rt, segmentToJsi(rt, segment));
        } catch (const std::exception&) {
          // An error in the app's callback does not end the transcription.
        }
      });
    };
  }

  return runWithModel(
      rt,
      [options, onSegment](rn_llama_context& model) { return run_transcription(&model, options, onSegment); },
      [](jsi::Runtime& rt, const rn_transcript& transcript) {
        jsi::Array segments(rt, transcript.segments.size());
        for (size_t i = 0; i < transcript.segments.size(); i++) {
          segments.setValueAtIndex(rt, i, segmentToJsi(rt, transcript.segments[i]));
        }
        jsi::Object result(rt);
        result.setProperty(rt, "text", jsi::String::createFromUtf8(rt, transcript.text));
        result.setProperty(rt, "segments", std::move(segments));
        result.setProperty(rt, "stopped", transcript.stopped);
        return result;
      });
}

// What visionReasoning and runOnFrame have in common. url is "frame:" for a frame.
static std::string askAboutPicture(rn_llama_context& model, const std::string& prompt, const std::string& url,
                                   std::shared_ptr<const rn_photo> frame = nullptr) {
  return askAboutFile(model, json::array({
      {{"type", "text"}, {"text", prompt}},
      {{"type", "image_url"}, {"image_url", {{"url", url}}}},
  }), std::move(frame));
}

static std::string picturePrompt(jsi::Runtime& rt, const jsi::Value* args, size_t count) {
  std::string prompt = "Describe what you see in this image in detail.";
  if (count > 1 && args[1].isObject()) {
    SystemUtils::setIfExists(rt, args[1].getObject(rt), "prompt", prompt);
  }
  return prompt;
}

static jsi::Object rawTextToJsi(jsi::Runtime& rt, const std::string& text) {
  jsi::Object result(rt);
  result.setProperty(rt, "raw_text", jsi::String::createFromUtf8(rt, text));
  return result;
}

jsi::Value LlamaCppModel::visionReasoningJsi(jsi::Runtime& rt, const jsi::Value* args, size_t count) {
  if (count < 1 || !args[0].isString())
    throw jsi::JSError(rt, "visionReasoning requires a string path argument");
  requireMultimodal(rt, ModelCapability::VisionReasoning, "vision-reasoning");
  return runWithModel(
      rt,
      [path = args[0].asString(rt).utf8(rt), prompt = picturePrompt(rt, args, count)](rn_llama_context& model) {
        return askAboutPicture(model, prompt, path);
      },
      rawTextToJsi);
}

jsi::Value LlamaCppModel::runOnFrameJsi(jsi::Runtime& rt, const jsi::Value* args, size_t count) {
  const jsi::Value pointer = count > 0 && args[0].isObject() ? args[0].getObject(rt).getProperty(rt, "pointer") : jsi::Value();
  if (!pointer.isBigInt())
    throw jsi::JSError(rt, "runOnFrame needs the camera's native buffer: an object with the pointer as a bigint");
  void* buffer = reinterpret_cast<void*>(static_cast<uintptr_t>(pointer.getBigInt(rt).asUint64(rt)));
  if (!buffer)
    throw jsi::JSError(rt, "runOnFrame: the native buffer is empty");

  const std::string capability = count > 1 && args[1].isString() ? args[1].getString(rt).utf8(rt) : "";
  const bool ask = capability == "vision-reasoning";
  if (!ask && capability != "image-encode")
    throw jsi::JSError(rt, "runOnFrame: the capability must be 'image-encode' or 'vision-reasoning'");
  requireMultimodal(rt, ask ? ModelCapability::VisionReasoning : ModelCapability::ImageEncode, capability.c_str());

  rn_frame_options options;
  if (count > 2 && args[2].isObject()) {
    const jsi::Object given = args[2].getObject(rt);
    int max_size = 0;
    std::string orientation = "up";
    SystemUtils::setIfExists(rt, given, "maxSize", max_size);
    SystemUtils::setIfExists(rt, given, "orientation", orientation);
    SystemUtils::setIfExists(rt, given, "isMirrored", options.mirrored);
    if (max_size > 0) options.max_side = static_cast<uint32_t>(max_size);
    if (!rn_frame_orientation(orientation, options.turn))
      throw jsi::JSError(rt, "runOnFrame: orientation must be 'up', 'right', 'down' or 'left'");
  }

  // Frames that come while one is running are left out: a queue would only grow.
  if (is_processing_frame_.exchange(true)) {
    return resolvedPromise(rt, jsi::Value::null());
  }
  const std::shared_ptr<void> frame_done(nullptr, [self = shared_from_this()](void*) {
    self->is_processing_frame_ = false;
  });

  // The pixels are copied before this returns, so the app can release the buffer at once.
  std::string error;
  auto pixels = rn_read_frame(buffer, options, error);
  if (!pixels)
    throw jsi::JSError(rt, "runOnFrame: " + error);
  auto frame = std::make_shared<const rn_photo>(std::move(*pixels));

  if (ask) {
    return runWithModel(
        rt,
        [frame, prompt = picturePrompt(rt, args + 1, count - 1), frame_done](rn_llama_context& model) {
          return askAboutPicture(model, prompt, "frame:", frame);
        },
        rawTextToJsi);
  }
  return runWithModel(
      rt,
      [frame, frame_done](rn_llama_context& model) { return embedBitmap(model, mtmd::bitmap(rn_bitmap_from_frame(*frame))); },
      imageEmbeddingToJsi);
}

jsi::Value LlamaCppModel::isMultimodalEnabledJsi(jsi::Runtime& rt, const jsi::Value*, size_t) {
  return resolvedPromise(rt, jsi::Value(model_ && model_->mtmd_ctx));
}

jsi::Value LlamaCppModel::getSupportedModalitiesJsi(jsi::Runtime& rt, const jsi::Value*, size_t) {
  const mtmd_context* mtmd = model_ ? model_->mtmd_ctx.get() : nullptr;
  const bool audio = mtmd && mtmd_support_audio(mtmd);
  jsi::Object result(rt);
  result.setProperty(rt, "vision", mtmd && mtmd_support_vision(mtmd));
  result.setProperty(rt, "audio", audio);
  if (const int rate = audio ? mtmd_get_audio_sample_rate(mtmd) : -1; rate > 0) {
    result.setProperty(rt, "audioSampleRate", rate);
  }
  return resolvedPromise(rt, std::move(result));
}

jsi::Value LlamaCppModel::setNThreadsJsi(jsi::Runtime& rt, const jsi::Value* args, size_t count) {
  if (count < 1 || !args[0].isNumber())
    throw jsi::JSError(rt, "setNThreads requires a number argument");
  const auto n = static_cast<int32_t>(args[0].asNumber());
  if (n < 1)
    throw jsi::JSError(rt, "setNThreads: thread count must be >= 1");
  if (!model_)
    throw jsi::JSError(rt, "setNThreads: model not initialized");
  // Only leaves a note, so the JS thread never waits: the running reply picks it up before its next token.
  model_->requested_n_threads.store(n, std::memory_order_release);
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
    return jsi::Function::createFromHostFunction(
      rt, name, 2,
      [this](jsi::Runtime& runtime, const jsi::Value& thisValue, const jsi::Value* args, size_t count) {
        return this->completionAsyncJsi(runtime, args, count);
      });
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
    return jsi::Function::createFromHostFunction(rt, name, 3,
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
  else if (nameStr == "backend") {
    return jsi::String::createFromUtf8(rt, loadedModel().backend);
  }
  else if (nameStr == "n_gpu_layers") {
    return jsi::Value(loadedModel().params.n_gpu_layers);
  }
  else if (nameStr == "cache_type_k") {
    return jsi::String::createFromAscii(rt, ggml_type_name(loadedModel().params.cache_type_k));
  }
  else if (nameStr == "cache_type_v") {
    return jsi::String::createFromAscii(rt, ggml_type_name(loadedModel().params.cache_type_v));
  }
  else if (nameStr == "n_threads") {
    // A new number from setNThreads() is used from the next piece of work on.
    const int requested = loadedModel().requested_n_threads.load();
    return jsi::Value(requested > 0 ? requested : static_cast<int>(llama_n_threads_batch(loadedModel().ctx)));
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
  result.push_back(jsi::PropNameID::forAscii(rt, "backend"));
  result.push_back(jsi::PropNameID::forAscii(rt, "n_gpu_layers"));
  result.push_back(jsi::PropNameID::forAscii(rt, "cache_type_k"));
  result.push_back(jsi::PropNameID::forAscii(rt, "cache_type_v"));
  result.push_back(jsi::PropNameID::forAscii(rt, "n_threads"));
  result.push_back(jsi::PropNameID::forAscii(rt, "setNThreads"));
  return result;
}

} // namespace facebook::react
