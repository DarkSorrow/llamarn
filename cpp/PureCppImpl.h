#pragma once

#include <RNLlamaCppSpecJSI.h>

#include <jsi/jsi.h>
#include <ReactCommon/TurboModule.h>
#include <memory>
#include <string>
#include <vector>

// Include the header with the full definition of rn_llama_context
#include "rn-llama.h"

namespace facebook::react {

// Concrete instantiation of the codegen-generated onModelLoadProgress event
// payload template, per the "Supporting custom C++ types" bridging pattern
// (see CLAUDE.md §3.1): alias the codegen template with concrete field types,
// then specialize Bridging<> to inherit the codegen-generated conversion.
using ModelLoadProgressEvent = NativeRNLlamaCppModelLoadProgressEvent<std::string, double>;

template <>
struct Bridging<ModelLoadProgressEvent>
    : NativeRNLlamaCppModelLoadProgressEventBridging<ModelLoadProgressEvent> {};

} // namespace facebook::react

// Forward declarations for C++ only
struct llama_model;
struct llama_context;

// Forward declaration for namespace-qualified types
namespace facebook {
namespace react {
class CallInvoker;
struct rn_llama_context; // Properly scope the forward declaration
class LlamaCppModel;     // Forward declare LlamaCppModel
} // namespace react
} // namespace facebook


namespace facebook::react {

// Note: The class name is PureCppImpl, and it derives from your project's C++ spec
class PureCppImpl : public NativeRNLlamaCppCxxSpec<PureCppImpl>, public std::enable_shared_from_this<PureCppImpl> {
public:
    // Constructor
    PureCppImpl(std::shared_ptr<CallInvoker> jsInvoker);
    ~PureCppImpl() override;

    // Factory method to match LlamaCppRnModule.h
    static std::shared_ptr<TurboModule> create(std::shared_ptr<CallInvoker> jsInvoker);


    // --- JSI Host Functions defined in your new Spec ---
    jsi::Value initLlama(jsi::Runtime &rt, jsi::Object params); // Matches LlamaModelParams
    jsi::Value loadLlamaModelInfo(jsi::Runtime &rt, jsi::String modelPath, std::optional<jsi::String> mmprojPath);

private:
    // The object JS gets for a loaded model. It owns the model.
    jsi::Object createModelObject(jsi::Runtime& runtime, std::shared_ptr<rn_llama_context> model);

    // The models handed out, to stop their work when the app reloads. JS thread only.
    std::vector<std::weak_ptr<LlamaCppModel>> models_;

    // CallInvoker for async operations
    std::shared_ptr<CallInvoker> jsInvoker_;
};

} // namespace facebook::react
