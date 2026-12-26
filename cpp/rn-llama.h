#pragma once

// Suppress unused function warnings from llama.cpp headers
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wunused-variable"
#include "common.h"
#include "llama.h"
#include "chat.h"
#include "json-schema-to-grammar.h"
#pragma GCC diagnostic pop

#include "rn-utils.h"
#include "rn-multimodal.h"

#include <atomic>
#include <chrono>
#include <functional>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace facebook::react {

// Extend common_params with additional fields needed by our implementation
struct rn_common_params : common_params {
    bool debug = false;
    common_chat_format chat_format = COMMON_CHAT_FORMAT_CONTENT_ONLY;
    common_reasoning_format reasoning_format = COMMON_REASONING_FORMAT_NONE;
    bool use_jinja = false;

    // Reasoning budget from JS. 0 renders the template with enable_thinking=false; otherwise it
    // becomes sampling.reasoning_budget_tokens on chat calls (-1 = no budget sampler, >0 = limit).
    int reasoning_budget = 0;

    // From initLlama. Sets common_chat_templates_inputs::parallel_tool_calls on chat calls.
    bool parallel_tool_calls = false;

    // Cooperative prompt-ingestion loop settings (set at initLlama time).
    // Added after app crashes (GPU fence timeouts) on real Android devices. See
    // docs/CONFIGURATION.md "Prompt pacing".
    // chunk_size: tokens per llama_process call during prompt encoding, clamped to [8, 512]
    //   and to n_batch. Smaller chunks mean shorter GPU submissions. initLlama sets it, by
    //   default to rn_pick_chunk_size().
    // is_cpu_only: caller-declared. When true, a fixed 2 ms sleep follows every chunk and the
    //   GPU gap below is not used. It does not change n_gpu_layers.
    // prompt_chunk_gap_ms: GPU path only. A floor measured from the start of each chunk, plus
    //   1 ms per 2048 prompt tokens: the loop sleeps only for the part of the floor the chunk
    //   did not already take. A chunk that runs longer than the floor gets no sleep.
    int  chunk_size          = 128;
    bool is_cpu_only         = false;
    int  prompt_chunk_gap_ms = 5;
};

struct rn_speculative; // rn-speculative.h

// One loaded model and everything that belongs to it. Destroying it frees all of it, in the reverse
// order of the members: batches, audio/image part and templates before the context and the model.
struct rn_llama_context {
    rn_llama_context();
    ~rn_llama_context();

    // First, so it goes last: see rn_gpu_plan::use.
    std::shared_ptr<void> gpu_use;

    // Owns model, ctx and the LoRA adapters. Null in tests that only borrow a vocabulary.
    common_init_result_ptr init_result;

    // Model parameters - use our extended params structure
    rn_common_params params;

    // Core llama.cpp components
    llama_model* model = nullptr;
    llama_context* ctx = nullptr;
    const llama_vocab* vocab = nullptr;

    // Extensions
    std::vector<common_adapter_lora_info> lora_adapters;
    common_chat_templates_ptr chat_templates;

    // The image/audio part of the model, null without an mmproj file.
    mtmd::context_ptr mtmd_ctx;

    // Bitmask of ModelCapability flags declared at initLlama time
    uint32_t declared_capabilities = 0;

    // Abort flag: set to true to make llama_decode exit on the next graph eval.
    // Read by the abort_callback registered via llama_set_abort_callback().
    std::atomic<bool> abort_generation{false};
    // The piece being read is finished before a stop: this memory cannot be cut in its middle, and all would be lost.
    std::atomic<bool> finish_piece{false};
    // What llama.cpp asks while it computes. data: the rn_llama_context.
    static bool should_abort(void * data) {
        const auto * rn_ctx = static_cast<const rn_llama_context *>(data);
        return rn_ctx->abort_generation.load(std::memory_order_relaxed) && !rn_ctx->finish_piece.load(std::memory_order_relaxed);
    }

    // Thermal management: JS thread writes with memory_order_release (non-blocking);
    // inference loop reads with memory_order_acq_rel at the top of each token iteration
    // and calls rn_set_threads before the next llama_decode. -1 = no change pending.
    std::atomic<int> requested_n_threads{-1};

    // What the model runs on after any fallback, see rn_backend_name().
    std::string backend = "cpu";

    // The core kept free for the thread that decodes, see rn_place_threads(). -1 = any.
    int calling_core = -1;

    // KV cache prefix reuse state.
    // The tokens in seq 0, in position order: the prompt and every decoded token. The next chat
    // call keeps the longest common prefix with its own prompt tokens and encodes the rest, as
    // llama-server's cache_prompt does. Pictures and sound are in it too, see rn_append_media().
    // Empty when the cache holds nothing this list can describe (cleared, an embedding call, a
    // transcription): the next call then encodes from 0.
    std::vector<llama_token> kv_tokens;

    // Snapshots of the memory that cannot be rolled back (recurrent state, sliding window), oldest first: the
    // end of the instructions, the start of the question, and the end of the last message. When a prompt changes
    // after one, reading continues there instead of at 0, as with llama-server's context checkpoints.
    // They belong to the tokens in kv_tokens, so both go together.
    std::vector<common_prompt_checkpoint> kv_checkpoints;

    // How a message of the user and of the model starts, for models whose parser in llama.cpp does not say (LFM).
    // Read from the chat template at the first use, see rn_learn_delimiters().
    std::optional<common_chat_msg_delimiters> learned_delimiters;

    // The token that starts a tool call, LLAMA_TOKEN_NULL when there is none. Read from the chat template at the
    // first tool_choice 'none'.
    std::optional<llama_token> learned_tool_start;

    void forget_kv() {
        kv_tokens.clear();
        kv_checkpoints.clear();
    }

    // prompt_id of the last chat call. A change from a previous non-empty value clears KV.
    // An empty prompt_id does not.
    std::string last_prompt_id;

    // Result of common_context_can_seq_rm, taken once when the context is created.
    // The server uses the same check. PART and RS can drop a suffix; FULL and NO cannot.
    common_context_seq_rm_type kv_seq_rm_type = COMMON_CONTEXT_SEQ_RM_TYPE_PART;

    // Test seam. Null in production. When set, prefix eviction calls this instead of
    // llama_memory_seq_rm so a test can force the full-clear path.
    bool (*kv_seq_rm)(void * data, llama_pos p0, llama_pos p1) = nullptr;
    void * kv_seq_rm_data = nullptr;

    // Reused decode batches (one per context) to avoid per-request alloc/free churn.
    std::unique_ptr<common_batch> gen_batch;
    std::unique_ptr<common_batch> ingest_batch;

    // Null when this model writes one token at a time. After init_result: its context reads from the model's.
    std::unique_ptr<rn_speculative> speculative;
};

void rn_init_batches(rn_llama_context* rn_ctx);

// Reads a prompt of text, image and audio chunks, and returns 0 when the next token can be sampled.
// new_n_past is where the cache ends: at the start, which is 0 or the start of a chunk or a place in a text
// (what comes before is left out), and after the call. checkpoint_pos: see CompletionOptions::kv_checkpoint_pos.
// n_read, when given, gets the number of tokens read.
int32_t rn_eval_chunks(rn_llama_context* rn_ctx, const std::vector<const mtmd_input_chunk*>& chunks, llama_pos* new_n_past,
                       const std::vector<int32_t>& checkpoint_pos = {}, int32_t* n_read = nullptr);

// Builds the chat session, falling back to force_pure_content and then to the non-jinja
// template path when the model's jinja template throws. On return, `inputs` holds the
// settings that succeeded so later renders (KV boundaries) match the decoded prompt.
common_chat_session rn_make_chat_session(const rn_llama_context* rn_ctx, common_chat_templates_inputs& inputs);

// How messages start in the prompt, read from the template: what it writes around a short conversation. Empty when the
// template refuses it.
common_chat_msg_delimiters rn_learn_delimiters(const rn_llama_context* rn_ctx, common_chat_templates_inputs inputs);

// Partial chat parse for streaming deltas, as the server does (task_result_state::update_chat_msg
// in tools/server/server-task.cpp). Each feed() re-parses the whole reply, so parses are spaced
// by `interval` instead of per token; deltas are exact either way because they are diffs between
// parsed states. A slow parse stretches the interval. The final call uses finish(), so the summed deltas equal the final message.
// On a parse or diff error the deltas stop and the final result stays authoritative.
// `session` must be a copy of the call's chat session: feed() mutates it.
struct rn_stream_parser {
    common_chat_session *     session = nullptr;
    std::chrono::milliseconds interval{30};
    common_chat_msg           prev;
    size_t                    n_fed    = 0;
    bool                      disabled = false;
    std::chrono::steady_clock::time_point next_parse{};

    // Feeds generated[n_fed, upto) and appends the content / reasoning deltas to chunk.
    void update(const common_chat_input & generated, size_t upto, bool final, rn_stream_chunk & chunk);
};

// Core completion functions
CompletionResult run_completion(
    rn_llama_context* rn_ctx,
    const CompletionOptions& options,
    rn_stream_callback callback);

CompletionResult run_chat_completion(
    rn_llama_context* rn_ctx,
    const CompletionOptions& options,
    rn_stream_callback callback);

} // namespace facebook::react