#pragma once

#include <ReactCommon/CallInvoker.h>
#include <jsi/jsi.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

#include "rn-llama.h"
#include "rn-multimodal.h"
#include "rn-utils.h"

namespace facebook::react {

/**
 * The model object an app gets from initLlama. It owns its model: several can be loaded side by side,
 * and release() frees everything that belongs to this one.
 *
 * Heavy work runs on a background thread, one job at a time per model. See "Threads" in the .cpp file.
 */
class LlamaCppModel : public jsi::HostObject, public std::enable_shared_from_this<LlamaCppModel> {
public:
  LlamaCppModel(std::shared_ptr<rn_llama_context> model, std::shared_ptr<CallInvoker> jsInvoker);

  /** Stops the running job and turns down the waiting ones, for good. Safe from any thread. */
  void cancel();

  static jsi::Value jsonToJsi(jsi::Runtime& rt, const json& j);

  jsi::Value get(jsi::Runtime& rt, const jsi::PropNameID& name) override;
  void set(jsi::Runtime& rt, const jsi::PropNameID& name, const jsi::Value& value) override;
  std::vector<jsi::PropNameID> getPropertyNames(jsi::Runtime& rt) override;

private:
  jsi::Value completionJsi(jsi::Runtime& rt, const jsi::Value* args, size_t count);
  jsi::Value completionAsyncJsi(jsi::Runtime& rt, const jsi::Value* args, size_t count);
  jsi::Value stopCompletionJsi(jsi::Runtime& rt, const jsi::Value* args, size_t count);
  jsi::Value tokenizeJsi(jsi::Runtime& rt, const jsi::Value* args, size_t count);
  jsi::Value detokenizeJsi(jsi::Runtime& rt, const jsi::Value* args, size_t count);
  jsi::Value embeddingJsi(jsi::Runtime& rt, const jsi::Value* args, size_t count);
  jsi::Value releaseJsi(jsi::Runtime& rt, const jsi::Value* args, size_t count);
  jsi::Value setNThreadsJsi(jsi::Runtime& rt, const jsi::Value* args, size_t count);

  jsi::Value isMultimodalEnabledJsi(jsi::Runtime& rt, const jsi::Value* args, size_t count);
  jsi::Value getSupportedModalitiesJsi(jsi::Runtime& rt, const jsi::Value* args, size_t count);
  jsi::Value embedImageJsi(jsi::Runtime& rt, const jsi::Value* args, size_t count);
  jsi::Value transcribeAudioJsi(jsi::Runtime& rt, const jsi::Value* args, size_t count);
  jsi::Value visionReasoningJsi(jsi::Runtime& rt, const jsi::Value* args, size_t count);
  jsi::Value runOnFrameJsi(jsi::Runtime& rt, const jsi::Value* args, size_t count);

  int32_t getVocabSize() const;
  int32_t getContextSize() const;
  int32_t getEmbeddingSize() const;

  // JS thread only. Throws "Model not loaded" after release().
  rn_llama_context& loadedModel() const;
  void requireMultimodal(jsi::Runtime& rt, ModelCapability capability, const char* name) const;

  // Runs work(model) on the calling thread once no other job uses the model, and returns its result.
  // Throws when the model was released. n_stops is n_stops_ at the time the job was asked for.
  template <typename Work>
  auto withModel(uint32_t n_stops, Work&& work);

  // The same on a background thread: a Promise for toJs(rt, result).
  template <typename Work, typename ToJs>
  jsi::Value runWithModel(jsi::Runtime& rt, Work&& work, ToJs&& toJs);

  CompletionOptions parseCompletionOptions(jsi::Runtime& rt, const jsi::Object& obj);
  static jsi::Object completionResultToJsi(jsi::Runtime& rt, const CompletionResult& result);
  static json jsiValueToJson(jsi::Runtime& rt, const jsi::Value& val);

  std::shared_ptr<rn_llama_context> model_;               // JS thread only, null after release()
  const std::weak_ptr<rn_llama_context> shared_model_;    // the same model, for the other threads
  std::mutex inference_mutex_;                            // held by the job that uses the model
  std::atomic<bool> is_released_{false};
  std::atomic<uint32_t> n_stops_{0};                      // number of stopCompletion() calls
  std::atomic<bool> is_processing_frame_{false};          // runOnFrame drops frames meanwhile
  std::shared_ptr<CallInvoker> jsInvoker_;
};

} // namespace facebook::react
