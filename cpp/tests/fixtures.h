#pragma once

#include "rn-llama.h"

#include <functional>
#include <memory>
#include <string>

// vocab-only model from cpp/llama.cpp/models/ggml-vocab-<name>.gguf, cached per name
llama_model * rn_test_vocab(const char * name);

// contents of cpp/llama.cpp/models/templates/<file>
std::string rn_test_template(const char * file);

// rn_llama_context with vocab + chat templates only (no llama_context), for template/tokenizer tests
std::unique_ptr<facebook::react::rn_llama_context> rn_test_vocab_ctx(const char * vocab, const char * template_file);

struct rn_test_model {
    std::unique_ptr<facebook::react::rn_llama_context> rn;
};

// full model from env RN_TEST_MODEL, nullptr when unset. `tweak` changes the parameters before the load.
std::unique_ptr<rn_test_model> rn_test_load_model(
    int n_ctx, int n_batch, int chunk_size,
    const std::function<void(facebook::react::rn_common_params &)> & tweak = {});

// RN_TEST_MODEL plus RN_TEST_MMPROJ. nullptr when either is unset.
// image_max_tokens: as in initLlama, 0 = the default.
std::unique_ptr<rn_test_model> rn_test_load_vision(int image_max_tokens = -1, const std::function<void(facebook::react::rn_common_params &)> & configure = {});

// Everything `run` writes to stderr, where the logs go on every system but Android, without the notice about
// little free memory.
std::string rn_test_stderr(const std::function<void()> & run);
