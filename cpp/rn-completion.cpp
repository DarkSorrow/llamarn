#include "rn-llama.h"
#include "rn-device.h"
#include "rn-speculative.h"
// Suppress unused function warnings from llama.cpp headers
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wunused-variable"
#include "common.h"
#include "chat.h"
#include "llama.h"
#include "sampling.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#pragma GCC diagnostic pop
#include "rn-utils.h"
#include "rn-kv.h"
#include "rn-multimodal.h"

#include <string>
#include <vector>
#include <thread>
#include <functional>
#include <mutex>
#include <condition_variable>
#include <random>
#include <algorithm>
#include <chrono>
#include <memory>
#include <cmath>
#include <deque>
#include <optional>

namespace facebook::react {

// Struct to track prediction completion state
struct completion_state {
    struct sampler_deleter {
        void operator()(common_sampler* sampler) const {
            if (sampler) {
                common_sampler_free(sampler);
            }
        }
    };

    rn_llama_context* rn_ctx = nullptr;

    bool has_next_token = true;
    bool has_new_line = false;
    bool truncated = false;

    int n_past = 0;
    int n_ctx = 0;
    int n_predict = 0;
    int n_decoded = 0;
    int n_remaining = 0;

    size_t n_sent_text = 0;

    std::string generated_text;
    // Same bytes as generated_text, with the token id on the first byte of each piece.
    // Mirrors server_slot::generated in server-context.cpp process_token.
    common_chat_input generated;
    std::string stopping_word;
    bool stopped_by_limit = false;
    bool context_shifted = false;  // true if at least one context shift occurred
    int shift_n_keep = 0;          // keep count of the shift, 0 when this run did not shift

    std::vector<llama_token> prompt_tokens;
    std::vector<llama_token> generated_tokens;

    std::unique_ptr<common_sampler, sampler_deleter> sampler;
    std::vector<std::string> antiprompt;

};

void rn_stream_parser::update(const common_chat_input & generated, size_t upto, bool final, rn_stream_chunk & chunk) {
    if (!session || disabled) {
        return;
    }
    upto = std::min(upto, generated.size());
    if (upto < n_fed) {
        // A stop string cut text that was already fed. The session cannot unfeed.
        disabled = true;
        return;
    }
    const auto now = std::chrono::steady_clock::now();
    if (!final && now < next_parse) {
        return;
    }
    try {
        const common_chat_input added = generated.substr(n_fed, upto - n_fed);
        n_fed = upto;
        const common_chat_msg & cur = final ? session->finish(added) : session->feed(added);
        for (const auto & d : common_chat_msg_diff::compute_diffs(prev, cur)) {
            chunk.content           += d.content_delta;
            chunk.reasoning_content += d.reasoning_content_delta;
        }
        prev = cur;
    } catch (const std::exception &) {
        disabled = true;
    }
    if (final) {
        disabled = true;
    }
    // Each parse reads the whole reply again, so a fixed interval costs more and more CPU as the
    // reply grows. Waiting 10 times as long as the parse took keeps it under a tenth of one core.
    const auto end = std::chrono::steady_clock::now();
    next_parse = end + std::max<std::chrono::steady_clock::duration>(interval, 10 * (end - now));
}

// Thermal management: applies a thread count that JS asked for with setNThreads. JS only writes the
// atomic, so it never waits for inference. Called before each prompt chunk and each reply token.
static void rn_apply_requested_threads(rn_llama_context * rn_ctx) {
    const int requested = rn_ctx->requested_n_threads.exchange(-1, std::memory_order_acq_rel);
    if (requested > 0) {
        rn_set_threads(rn_ctx->ctx, requested);
        if (rn_ctx->speculative && rn_ctx->speculative->mtp_ctx()) {
            rn_set_threads(rn_ctx->speculative->mtp_ctx(), requested);
        }
    }
}

// Keep generated_text, generated, and generated_tokens on the same kept prefix.
// generated.tokens stores the id on the first byte of a piece and LLAMA_TOKEN_NULL on the rest.
static void rn_truncate_generated(completion_state & state, size_t keep) {
    state.generated.truncate(keep);
    state.generated_text = state.generated.text;
    if (state.n_sent_text > state.generated_text.size()) {
        state.n_sent_text = state.generated_text.size();
    }
    state.generated_tokens.clear();
    for (size_t i = 0; i < state.generated.tokens.size();) {
        const llama_token id = state.generated.tokens[i];
        if (id != LLAMA_TOKEN_NULL) {
            state.generated_tokens.push_back(id);
        }
        ++i;
        while (i < state.generated.tokens.size() && state.generated.tokens[i] == LLAMA_TOKEN_NULL) {
            ++i;
        }
    }
}

// Helper function to check for stopping criteria
static bool check_stop_conditions(
    completion_state& state,
    const std::vector<std::string>& stop_words,
    const std::string& token_text,
    bool ignore_eos) {

    if (state.n_predict >= 0 && state.n_remaining <= 0) {
        state.has_next_token = false;
        state.stopped_by_limit = true;
        return true;
    }

    // Check for stopping strings
    size_t stop_pos = std::string::npos;

    for (const std::string & word : stop_words) {
        size_t pos = state.generated_text.find(word, state.n_sent_text > 0 ? state.n_sent_text - 1 : 0);
        if (pos != std::string::npos && (stop_pos == std::string::npos || pos < stop_pos)) {
            state.stopping_word = word;
            state.has_next_token = false;
            stop_pos = pos;
        }
    }

    if (stop_pos != std::string::npos) {
        // Server: slot.generated.truncate(pos + stop_pos). Drop the stop string and its token ids.
        rn_truncate_generated(state, stop_pos);
        state.has_next_token = false;
        return true;
    }

    // Check for newline condition
    if (token_text.find('\n') != std::string::npos) {
        state.has_new_line = true;
    }

    return false;
}

// Drops the cache from pos on, and returns how much is left: pos, or less when the memory cannot be cut
// there and goes back to its last checkpoint before it. 0 = nothing is left.
static int32_t rn_roll_back(rn_llama_context * rn_ctx, llama_pos pos) {
    llama_memory_t mem = llama_get_memory(rn_ctx->ctx);
    const auto drop_from = [&](llama_pos p) -> bool {
        if (rn_ctx->kv_seq_rm) {
            return rn_ctx->kv_seq_rm(rn_ctx->kv_seq_rm_data, p, -1);
        }
        return llama_memory_seq_rm(mem, 0, p, -1);
    };
    // Same split the server records at startup. FULL and NO cannot drop a suffix.
    const bool part = rn_ctx->kv_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_PART;
    const int32_t n_swa = rn_ctx->params.swa_full || !part ? 0 : llama_model_n_swa(rn_ctx->model);
    const bool can_drop_suffix = (part || rn_ctx->kv_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS) &&
        rn_window_intact(llama_memory_seq_pos_min(mem, 0), pos, n_swa);

    auto & checkpoints = rn_ctx->kv_checkpoints;
    std::erase_if(checkpoints, [&](const auto & c) { return c.n_tokens > pos; });
    if (pos > 0 && static_cast<size_t>(pos) == rn_ctx->kv_tokens.size() && llama_memory_seq_pos_max(mem, 0) == pos - 1) {
        return pos; // stopped between two pieces: nothing to drop
    }
    int32_t kept = pos > 0 && can_drop_suffix && drop_from(pos) ? pos : 0;
    if (kept == 0 && !checkpoints.empty() &&
        checkpoints.back().load_tgt(rn_ctx->ctx, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) &&
        drop_from(static_cast<llama_pos>(checkpoints.back().n_tokens))) {
        kept = static_cast<int32_t>(checkpoints.back().n_tokens);
    }
    if (kept > 0 && static_cast<size_t>(kept) <= rn_ctx->kv_tokens.size()) {
        rn_ctx->kv_tokens.resize(static_cast<size_t>(kept));
        return kept;
    }
    llama_memory_clear(mem, true);
    rn_ctx->forget_kv();
    return 0;
}

// llama_process: 2 = aborted, < -1 = fatal; in both cases ubatches already processed stay
// in the KV cache, so drop everything from this batch on to keep KV in sync with n_past.
static CompletionResult & rn_decode_failed(
    CompletionResult & result,
    rn_llama_context * rn_ctx,
    int32_t ret,
    llama_pos first_pos,
    const char * what) {
    rn_roll_back(rn_ctx, first_pos);
    result.success    = false;
    result.error_type = RN_ERROR_INFERENCE;
    result.error_msg  = ret == 2 ? std::string("Generation aborted")
                                 : std::string(what) + " (llama_process returned " + std::to_string(ret) + ")";
    return result;
}

// Tokens that were decoded together with the last one because they may follow it (rn-speculative.h).
struct rn_guesses {
    rn_llama_context * rn_ctx;
    llama_tokens       tokens;
    size_t             n_right = 0; // the ones the model wrote as well

    // Where the scores for the next token are, for common_sampler_sample.
    int scores_at() const { return tokens.empty() ? -1 : static_cast<int>(n_right); }

    bool next_is(llama_token token) const { return n_right < tokens.size() && tokens[n_right] == token; }

    // Takes the wrong ones out of the cache, which then ends at n_past. False when that is not possible.
    bool settle(llama_pos n_past) {
        if (tokens.empty()) {
            return true;
        }
        const bool all_right = n_right == tokens.size();
        common_speculative_accept(rn_ctx->speculative->guesser.get(), 0, static_cast<uint16_t>(n_right));
        tokens.clear();
        n_right = 0;
        return all_right || rn_roll_back(rn_ctx, n_past) == n_past;
    }

    // Every way out of a reply leaves the cache and kv_tokens alike.
    ~rn_guesses() { settle(static_cast<llama_pos>(rn_ctx->kv_tokens.size())); }
};

// Models whose memory cannot be rolled back to any earlier position.
static bool rn_needs_checkpoints(const rn_llama_context * rn_ctx) {
    return rn_ctx->kv_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
           rn_ctx->kv_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS ||
           (llama_model_n_swa(rn_ctx->model) > 0 && !rn_ctx->params.swa_full);
}

common_chat_msg_delimiters rn_learn_delimiters(const rn_llama_context * rn_ctx, common_chat_templates_inputs inputs) {
    const auto message = [](const char * role, const char * text) {
        common_chat_msg msg;
        msg.role    = role;
        msg.content = text;
        return msg;
    };
    const auto question = message("user", "qwq1"), reply = message("assistant", "qwq2"), next = message("user", "qwq3");
    inputs.tools.clear();
    // What the template writes after `text`.
    const auto after = [&](const std::string & text, const std::vector<common_chat_msg> & messages, bool reply_header = false) {
        inputs.messages              = messages;
        inputs.add_generation_prompt = reply_header;
        const std::string prompt = common_chat_templates_apply(rn_ctx->chat_templates.get(), inputs).prompt.str();
        const size_t at = prompt.rfind(text);
        return at == std::string::npos ? std::string() : prompt.substr(at + text.size());
    };
    const auto shared = [](const std::string & a, const std::string & b) {
        return a.substr(0, static_cast<size_t>(std::mismatch(a.begin(), a.end(), b.begin(), b.end()).first - a.begin()));
    };
    const auto think = [&](bool on) {
        inputs.enable_thinking = on;
        inputs.chat_template_kwargs["enable_thinking"] = on ? "true" : "false";
    };
    common_chat_msg_delimiters learned;
    try {
        const std::string question_end = after(question.content, { question });
        const std::string reply_end    = after(reply.content, { question, reply });
        const std::string to_next      = after(reply.content, { question, reply, next });
        const std::string user         = to_next.substr(shared(reply_end, to_next).size(), to_next.find(next.content) - shared(reply_end, to_next).size());
        // What all replies start with: they may go on with a thought, or an empty one.
        std::string assistant = after(question.content, { question, reply });
        for (const bool on : { true, false }) {
            think(on);
            assistant = shared(assistant, after(question.content, { question }, true));
        }
        assistant = assistant.substr(shared(question_end, assistant).size());
        if (!user.empty() && !assistant.empty()) {
            learned.add(COMMON_CHAT_ROLE_ASSISTANT, assistant);
            learned.add(COMMON_CHAT_ROLE_USER, user);
            learned.tokenize(rn_ctx->vocab);
        }
    } catch (const std::exception &) {
        // Some templates refuse such a conversation. Then the prompt is read again when it changes, as before.
    }
    return learned;
}

// The token that starts a tool call, such as <tool_call>, or LLAMA_TOKEN_NULL when the model has none.
static llama_token rn_learn_tool_start(const rn_llama_context * rn_ctx, common_chat_templates_inputs inputs) {
    common_chat_msg question, reply, call;
    question.role    = "user";
    question.content = "qwq1";
    reply.role       = call.role = "assistant";
    reply.content    = "qwq2";
    call.tool_calls  = { { "qwq3", "{}", "abc123def" } };
    inputs.tool_choice           = COMMON_CHAT_TOOL_CHOICE_AUTO;
    inputs.add_generation_prompt = false;
    inputs.grammar.clear();
    try {
        std::vector<std::string> thinking; // some templates write an empty thought before a call only
        const auto after_question = [&](const common_chat_msg & answer) {
            inputs.messages = { question, answer };
            const auto params = common_chat_templates_apply(rn_ctx->chat_templates.get(), inputs);
            thinking = { params.thinking_start_tag };
            if (!params.thinking_end_tags.empty()) {
                thinking.push_back(params.thinking_end_tags.front()); // the others may be the start of a tool call
            }
            const std::string prompt = params.prompt.str();
            const size_t at = prompt.rfind(question.content);
            return at == std::string::npos ? std::string() : prompt.substr(at + question.content.size());
        };
        const std::string text = after_question(reply), with_call = after_question(call);
        const auto at   = static_cast<size_t>(std::mismatch(text.begin(), text.end(), with_call.begin(), with_call.end()).second - with_call.begin());
        const size_t to = with_call.find(call.tool_calls[0].name, at);
        if (to == std::string::npos) {
            // This template leaves tool calls out (LFM2.5), but llama.cpp may know the token.
            inputs.messages = { question };
            common_params_sampling sampling;
            common_chat_session(rn_ctx->chat_templates.get(), rn_ctx->vocab, inputs).apply_sampling(sampling);
            for (const auto & trigger : sampling.grammar_triggers) {
                if (trigger.type == COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN) {
                    return trigger.token;
                }
            }
            return LLAMA_TOKEN_NULL;
        }
        for (const llama_token token : common_tokenize(rn_ctx->vocab, with_call.substr(at, to - at), /*add_special=*/false, /*parse_special=*/true)) {
            const std::string piece = common_token_to_piece(rn_ctx->vocab, token, /*special=*/true);
            if (piece.find_first_not_of(" \t\r\n") == std::string::npos || std::find(thinking.begin(), thinking.end(), piece) != thinking.end()) {
                continue;
            }
            const auto attr = llama_vocab_get_attr(rn_ctx->vocab, token);
            return attr & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED) ? token : LLAMA_TOKEN_NULL;
        }
    } catch (const std::exception &) {
        // Some templates refuse such a conversation.
    }
    return LLAMA_TOKEN_NULL;
}

// Where the next prompt is likely to leave this one, in order:
// - the first user message: a new conversation with the same instructions,
// - the question being answered: a later turn, whose template drops the thinking of this one, or whose app
//   drops its picture,
// - the end of the last message: the reply or the tool call comes back written a little differently.
// A wrong place costs time only: the memory can be put back to any of them.
// The header of a reply is a few tokens, and reading so few on their own is slow: a GPU and an NPU take as long
// for 64, and Apple's CPU path starts at 32. So the last place only counts when it is far enough from the one before,
// or when a picture lies between them: that takes few places, but long to read.
static std::vector<int32_t> rn_checkpoint_positions(const common_chat_msg_delimiters & delimiters, const std::vector<llama_token> & prompt,
                                                    const std::vector<common_chat_msg> & messages) {
    constexpr int32_t min_gap = 64;
    const auto spans = delimiters.split(prompt).spans;
    std::vector<int32_t> users;
    bool tool_spans = false;
    for (const auto & span : spans) {
        if (span.role == COMMON_CHAT_ROLE_USER) {
            users.push_back(static_cast<int32_t>(span.pos));
        }
        tool_spans = tool_spans || span.role == COMMON_CHAT_ROLE_TOOL;
    }
    if (users.empty()) {
        return {};
    }
    // Some templates (Qwen) write the tool results that follow each other as one user message.
    size_t n_results = 0;
    const auto n_questions = static_cast<size_t>(std::count_if(messages.begin(), messages.end(), [](const auto & m) { return m.role == "user"; }));
    if (!tool_spans && users.size() > n_questions) {
        for (size_t i = messages.size(); i-- > 0 && messages[i].role != "user"; ) {
            if (messages[i].role == "tool" && (i == 0 || messages[i - 1].role != "tool")) {
                n_results++;
            }
        }
    }
    std::vector<int32_t> positions = { users.front() };
    if (users.size() > n_results) {
        positions.push_back(users[users.size() - 1 - n_results]);
    }
    const auto end = static_cast<int32_t>(spans.back().pos);
    if (spans.back().role == COMMON_CHAT_ROLE_ASSISTANT &&
        (end - positions.back() >= min_gap ||
         std::any_of(prompt.begin() + positions.back(), prompt.begin() + end, rn_is_media))) {
        positions.push_back(end); // the header of the reply
    }
    std::sort(positions.begin(), positions.end());
    positions.erase(std::unique(positions.begin(), positions.end()), positions.end());
    std::erase(positions, 0);
    return positions;
}

// Keeps the state before the token at pos, and of the older ones those that are still in `positions`. Not
// when they would cost a phone much memory: the sliding window of a large Gemma takes over 100 MB.
static void rn_take_checkpoint(rn_llama_context * rn_ctx, int32_t pos, const std::vector<int32_t> & positions) {
    static constexpr size_t MAX_BYTES = 64 * 1024 * 1024; // of one. All together: twice that.
    auto & all = rn_ctx->kv_checkpoints;
    std::erase_if(all, [&](const auto & c) {
        return std::find(positions.begin(), positions.end(), static_cast<int32_t>(c.n_tokens)) == positions.end();
    });
    size_t total = 0;
    for (const auto & c : all) {
        if (c.n_tokens == pos) {
            return;
        }
        total += c.size();
    }
    const size_t size = llama_state_seq_get_size_ext(rn_ctx->ctx, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    if (size > MAX_BYTES) {
        return;
    }
    if (total + size > 2 * MAX_BYTES && all.size() > 1) {
        all.erase(all.begin() + 1, all.end()); // the oldest and the newest
    }
    llama_memory_t mem = llama_get_memory(rn_ctx->ctx);
    auto & c = all.emplace_back();
    c.update_pos(pos, llama_memory_seq_pos_min(mem, 0), llama_memory_seq_pos_max(mem, 0));
    c.update_tgt(rn_ctx->ctx, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
}

// Reads tokens into the cache from *pos on, and moves *pos along: on a failure (the code of llama_process,
// 2 = stopped) it is the start of the piece that failed. `last`: the next token is sampled after these.
//
// chunk_size (distinct from n_batch) is the decode granularity; after each chunk we yield to let the OS/UI
// thread run, preventing display fence timeouts (Android) and UI starvation (CPU-only devices).
static int32_t rn_read_tokens(rn_llama_context * rn_ctx, const llama_token * tokens, size_t n_tokens, llama_pos * pos,
                              bool last, size_t n_prompt, const std::vector<int32_t> & checkpoint_pos) {
    // A chunk must never exceed n_batch (one llama_process call per chunk).
    const int max_chunk = std::min(std::clamp(rn_ctx->params.chunk_size, 8, 512),
                                   static_cast<int>(llama_n_batch(rn_ctx->ctx)));
    common_batch & batch = *rn_ctx->ingest_batch;
    // The list follows the cache, or is empty when nobody keeps it (a transcription).
    const bool keep_list = rn_ctx->kv_tokens.size() == static_cast<size_t>(*pos);
    const int  n_total   = static_cast<int>(n_tokens);
    const std::unique_ptr<rn_llama_context, void (*)(rn_llama_context *)> done(rn_ctx, [](rn_llama_context * c) { c->finish_piece = false; });
    for (int i = 0; i < n_total; ) {
        if (rn_ctx->abort_generation.load(std::memory_order_relaxed)) {
            return 2;
        }
        rn_ctx->finish_piece = *pos > 0 && rn_needs_checkpoints(rn_ctx);
        rn_apply_requested_threads(rn_ctx);
        int chunk = std::min(max_chunk, n_total - i);
        for (const int32_t mark : checkpoint_pos) {
            if (mark == *pos) {
                rn_take_checkpoint(rn_ctx, *pos, checkpoint_pos);
            } else if (mark > *pos) {
                chunk = std::min(chunk, mark - *pos); // the next chunk starts there
            }
        }
        const bool last_chunk = last && i + chunk >= n_total;
        batch.clear();
        for (int j = 0; j < chunk; j++) {
            batch.add(tokens[i + j], *pos + j, 0, last_chunk && j == chunk - 1);
        }
        const auto t0 = std::chrono::steady_clock::now();
        const int32_t ret = llama_process(rn_ctx->ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            return ret;
        }
        if (keep_list) {
            rn_speculative_read(*rn_ctx, batch);
            rn_ctx->kv_tokens.insert(rn_ctx->kv_tokens.end(), tokens + i, tokens + i + chunk);
        }
        const auto chunk_elapsed = std::chrono::steady_clock::now() - t0;
        if (rn_ctx->params.is_cpu_only) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        } else {
            int chunk_gap_ms = std::max(0, rn_ctx->params.prompt_chunk_gap_ms);
            if (n_prompt > 2048) {
                chunk_gap_ms += static_cast<int>(n_prompt / 2048);
            }
            const auto min_chunk_gap = std::chrono::milliseconds(chunk_gap_ms);
            if (chunk_elapsed < min_chunk_gap) {
                std::this_thread::sleep_for(min_chunk_gap - chunk_elapsed);
            }
        }
        i    += chunk;
        *pos += chunk;
    }
    return 0;
}

// A model's embedded jinja template can throw (missing field, wrong type, raise_exception).
// Level 1: full jinja + autoparser (grammar, tool-call parser).
// Level 2 (force_pure_content): jinja renders the prompt, no grammar or tool-call parser.
// Level 3 (use_jinja=false): llama_chat_apply_template, zero jinja.
// `inputs` keeps the level that succeeded so later renders (KV boundaries) match the prompt.
common_chat_session rn_make_chat_session(const rn_llama_context * rn_ctx, common_chat_templates_inputs & inputs) {
    try {
        return common_chat_session(rn_ctx->chat_templates.get(), rn_ctx->vocab, inputs);
    } catch (const std::exception &) {}
    inputs.force_pure_content = true;
    try {
        return common_chat_session(rn_ctx->chat_templates.get(), rn_ctx->vocab, inputs);
    } catch (const std::exception &) {}
    inputs.use_jinja = false;
    return common_chat_session(rn_ctx->chat_templates.get(), rn_ctx->vocab, inputs);
}

void rn_init_batches(rn_llama_context * rn_ctx) {
    rn_ctx->gen_batch    = std::make_unique<common_batch>(rn_ctx->ctx);
    rn_ctx->ingest_batch = std::make_unique<common_batch>(rn_ctx->ctx);
}

CompletionResult run_completion(
    rn_llama_context* rn_ctx,
    const CompletionOptions& options,
    rn_stream_callback callback) {

    CompletionResult result;
    completion_state state;

    if (!rn_ctx || !rn_ctx->model || !rn_ctx->ctx) {
        result.success = false;
        result.error_msg = "Model not initialized";
        result.error_type = RN_ERROR_MODEL_LOAD;
        return result;
    }

    if (!rn_ctx->gen_batch || !rn_ctx->ingest_batch) {
        result.success = false;
        result.error_msg = "Decode batches are not initialized";
        result.error_type = RN_ERROR_CONTEXT;
        return result;
    }

    const rn_core_scope core_scope(rn_ctx->calling_core);

    try {
        // Initialize state with context values
        state.rn_ctx = rn_ctx;

        const auto& params = rn_ctx->params;

        // Reset per-request performance counters so timings reflect this request only,
        // not cumulative totals across all prior requests on this context.
        // Mirrors server-context.cpp slot reset behavior.
        llama_synchronize(rn_ctx->ctx); // or a reply that was stopped is counted here
        llama_perf_context_reset(rn_ctx->ctx);

        // Create a copy of sampling parameters and apply per-request overrides.
        // All mutations happen on this LOCAL copy — rn_ctx_->params.sampling is never touched.
        common_params_sampling sampling_params = params.sampling;

        // Apply per-request sampling overrides from CompletionOptions.
        // Only override when the caller explicitly set a value (not NaN / -1 sentinel).
        // When not set, the model's initLlama defaults (params.sampling) are preserved —
        // this respects per-model tuning and GGUF-embedded sampling metadata.
        auto applyF = [](float& dst, float src) { if (!std::isnan(src)) dst = src; };
        auto applyFI = [](int32_t& dst, float src) { if (!std::isnan(src)) dst = static_cast<int32_t>(src); };
        applyF(sampling_params.temp,            options.temperature);
        applyF(sampling_params.top_p,           options.top_p);
        applyFI(sampling_params.top_k,          options.top_k);
        applyF(sampling_params.min_p,           options.min_p);
        applyF(sampling_params.penalty_present, options.presence_penalty);
        applyF(sampling_params.penalty_repeat,  options.repeat_penalty);
        applyF(sampling_params.penalty_freq,    options.frequency_penalty);
        if (options.repeat_last_n >= 0) {
            sampling_params.penalty_last_n = options.repeat_last_n;
        } else if (sampling_params.penalty_last_n == 64) {
            // Neither the caller nor the GGUF set a repeat-penalty window.
            // 64 (llama.cpp hardcoded default) is smaller than a typical paragraph (~80-200 tokens),
            // so paragraph-level repetition passes through the penalty window undetected.
            // Bump to 256 — covers ~2 average paragraphs with no user intent to override.
            sampling_params.penalty_last_n = 256;
        }
        // Map JS sentinel -1 ("use default/random") to the model's configured seed.
        // Only override if the caller supplied an explicit non-negative seed.
        if (options.seed >= 0) {
            sampling_params.seed = static_cast<uint32_t>(options.seed);
        }

        // Chat path: the session owns grammar (user, json_schema or tool calls), lazy triggers
        // and preserved tokens, resolved against the vocab (server: apply_chat_session).
        if (options.chat_session) {
            options.chat_session->apply_sampling(sampling_params);
        } else if (!options.grammar.empty()) {
            sampling_params.grammar      = common_grammar(COMMON_GRAMMAR_TYPE_USER, options.grammar);
            sampling_params.grammar_lazy = options.grammar_lazy;
        }

        for (const llama_token token : options.blocked_tokens) {
            sampling_params.logit_bias.push_back({ token, -INFINITY });
        }

        // Wire reasoning budget into sampling params.
        // The start/end tags come from the chat session (set by run_chat_completion).
        // Mirrors server-common.cpp oaicompat_chat_params_parse() reasoning budget block.
        if (!options.reasoning_budget_start_tag.empty() && !options.reasoning_budget_end_tags.empty()) {
            sampling_params.reasoning_budget_tokens = options.reasoning_budget_tokens;
            sampling_params.reasoning_budget_start  = common_tokenize(rn_ctx->vocab, options.reasoning_budget_start_tag, false, true);

            // reasoning_budget_end is now std::vector<llama_tokens> — one token sequence per end
            // tag (common/common.h). Tokenize each tag separately; the first tag is the forcing one.
            sampling_params.reasoning_budget_end.clear();
            for (const auto& end_tag : options.reasoning_budget_end_tags) {
                if (!end_tag.empty()) {
                    sampling_params.reasoning_budget_end.push_back(
                        common_tokenize(rn_ctx->vocab, end_tag, false, true));
                }
            }

            if (!sampling_params.reasoning_budget_end.empty()) {
                if (!options.reasoning_budget_message.empty()) {
                    // Upstream token-level concatenation pattern (tools/server/server-schema.cpp):
                    // tokenize the end tag and the forced message SEPARATELY, then concatenate the
                    // token vectors. Tokenizing the concatenated STRING as one unit can tokenize
                    // differently at the message/tag boundary.
                    llama_tokens forced         = sampling_params.reasoning_budget_end.front();
                    llama_tokens message_tokens = common_tokenize(rn_ctx->vocab, options.reasoning_budget_message, false, true);
                    forced.insert(forced.begin(), message_tokens.begin(), message_tokens.end());
                    sampling_params.reasoning_budget_forced  = std::move(forced);
                    sampling_params.reasoning_budget_message = options.reasoning_budget_message;
                } else {
                    sampling_params.reasoning_budget_forced = sampling_params.reasoning_budget_end.front();
                }
            }
        }

        // Initialize the sampler with the updated sampling parameters
        state.sampler.reset(common_sampler_init(rn_ctx->model, sampling_params));
        if (!state.sampler) {
            result.success = false;
            result.error_msg = "Failed to initialize sampler";
            result.error_type = RN_ERROR_INFERENCE;
            return result;
        }

        // Stop words
        state.antiprompt = options.stop;

        if (options.mtmd_encoded_n_past >= 0) {
            // Multimodal fast path: images + text were already encoded by run_chat_completion
            // via rn_eval_chunks. Logits are ready; skip tokenize and KV encode.
            state.n_past      = options.mtmd_encoded_n_past;
            state.n_ctx       = llama_n_ctx(rn_ctx->ctx);
            if (options.n_predict >= 0) {
                state.n_predict = options.n_predict;
            } else if (params.n_predict >= 0) {
                state.n_predict = params.n_predict;
            } else {
                state.n_predict = -1; // unlimited — EOS or stop string terminates
            }
            state.n_remaining = state.n_predict;
            result.n_prompt_tokens = 0;
        } else {

        if (!options.prompt_tokens.empty()) {
            state.prompt_tokens = options.prompt_tokens;
        } else {
            if (options.prompt.empty()) {
                result.success = false;
                result.error_msg = "No prompt provided";
                result.error_type = RN_ERROR_INVALID_PARAM;
                return result;
            }
            state.prompt_tokens = common_tokenize(rn_ctx->vocab, options.prompt, true, true);
        }
        if (state.prompt_tokens.empty()) {
            result.success = false;
            result.error_msg = "Empty prompt";
            result.error_type = RN_ERROR_INVALID_PARAM;
            return result;
        }

        // KV cache: run_chat_completion compared kv_tokens with this prompt, dropped the cache
        // after their common prefix and passes that length as kv_hint_pos. Positions below it
        // hold exactly prompt_tokens[0, hint). Direct callers (no hint) start from a full clear.
        bool hint_ok = options.kv_hint_pos >= 0 &&
            static_cast<size_t>(options.kv_hint_pos) < state.prompt_tokens.size() &&
            static_cast<size_t>(options.kv_hint_pos) <= rn_ctx->kv_tokens.size();
        if (hint_ok) {
            state.n_past = options.kv_hint_pos;
            rn_ctx->kv_tokens.resize(static_cast<size_t>(state.n_past));
        } else {
            llama_memory_clear(llama_get_memory(rn_ctx->ctx), true);
            rn_ctx->forget_kv();
            state.n_past = 0;
        }

        // Configure state
        state.n_ctx = llama_n_ctx(rn_ctx->ctx);
        if (options.n_predict >= 0) {
            state.n_predict = options.n_predict;
        } else if (params.n_predict >= 0) {
            state.n_predict = params.n_predict;
        } else {
            state.n_predict = -1; // unlimited — EOS or stop string terminates
        }
        state.n_remaining = state.n_predict;

        // Guard: prompt must fit in the context window, otherwise llama_decode will ggml_abort.
        if (static_cast<int>(state.prompt_tokens.size()) >= state.n_ctx) {
            result.success = false;
            result.error_msg = "Prompt too long: " + std::to_string(state.prompt_tokens.size())
                + " tokens exceeds context size " + std::to_string(state.n_ctx);
            result.error_type = RN_ERROR_INVALID_PARAM;
            return result;
        }

        // With prefix reuse (n_past > 0) only prompt_tokens[n_past:] are encoded, at their own positions.
        llama_pos read_to = state.n_past;
        const int32_t ret = rn_read_tokens(rn_ctx, state.prompt_tokens.data() + state.n_past,
            state.prompt_tokens.size() - static_cast<size_t>(state.n_past), &read_to,
            /*last=*/true, state.prompt_tokens.size(), options.kv_checkpoint_pos);
        if (ret != 0) {
            return rn_decode_failed(result, rn_ctx, ret, read_to, "Failed to process prompt");
        }
        state.n_past = read_to;

        // Seed the sampler with prompt tokens — matches the server's init_sampler() pattern exactly.
        //
        // CORRECT ORDER (server-context.cpp init_sampler):
        //   1. Reset FIRST  → clears prev ring buffer + grammar state to a known-clean baseline
        //   2. Accept ALL prompt tokens with accept_grammar=false
        //      → rebuilds the repetition-penalty window (prev ring buffer)
        //      → does NOT advance grammar state (grammar only tracks generated tokens)
        //
        // WRONG ORDER (previous mobile code):
        //   1. Accept prompt tokens (builds prev)
        //   2. Reset (destroys prev) ← wipes the repetition penalty history we just built
        //
        // The wrong order caused the model to have zero context for repetition penalties,
        // leading to infinite repetition of prompt content on subsequent turns.
        //
        // Why accept_grammar=false:
        //   Grammar state should only track generated tokens, not prompt tokens.
        //   Using true here would advance the grammar FSM through the prompt, which is wrong
        //   for tool-call grammars that expect to start fresh at generation time.
        common_sampler_reset(state.sampler.get());

        for (auto tok : state.prompt_tokens) {
            common_sampler_accept(state.sampler.get(), tok, false);
        }

        result.n_prompt_tokens = state.prompt_tokens.size();

        } // end: normal tokenize + encode path (mtmd_encoded_n_past < 0)

        common_batch& gen_batch = *rn_ctx->gen_batch;

        // Cap n_predict to the space remaining in the context window.
        // When callers set max_tokens far beyond n_ctx (e.g. 8192 tokens with n_ctx=2048),
        // the model is forced into repeated context shifts. Each shift evicts mid-narrative
        // KV entries; the model then loops on content still visible near the beginning —
        // the primary mechanical cause of paragraph-level repetition in long generation.
        // Unlimited generation (n_predict < 0) is never capped; EOS or stop strings end it.
        if (state.n_predict > 0) {
            const int available = state.n_ctx - state.n_past - 4;
            if (available > 0 && state.n_predict > available) {
                state.n_predict   = available;
                state.n_remaining = available;
            }
        }

        // Whether context shift is available for this run.
        // Disabled for multimodal (image chunks have special positioning) and
        // for recurrent models that don't support KV position shifting.
        const bool can_ctx_shift =
            options.mtmd_encoded_n_past < 0 &&
            llama_memory_can_shift(llama_get_memory(rn_ctx->ctx));

        // MP-P2 FIX: pre-reserve generated_text and generated_tokens to avoid
        // repeated heap reallocations inside the token generation loop.
        // Average token is ~4 bytes (mixed ASCII/UTF-8); reserve 4× n_predict chars.
        // For unlimited generation (n_predict < 0), reserve 512 tokens as a reasonable default.
        if (state.n_predict > 0) {
            state.generated_text.reserve(static_cast<size_t>(state.n_predict) * 4);
            state.generated_tokens.reserve(static_cast<size_t>(state.n_predict));
        } else {
            // Thinking models (reasoning_budget != 0) generate 2000-5000 token reasoning
            // blocks with n_predict = -1. Reserve enough upfront to avoid reallocations.
            const bool has_thinking = (rn_ctx->params.reasoning_budget != 0);
            const size_t initial_reserve = has_thinking ? 6144 : 512;
            state.generated_text.reserve(initial_reserve * 4);
            state.generated_tokens.reserve(initial_reserve);
        }

        // Sends generated_text[n_sent_text, upto) plus the parser deltas. Returns the callback's
        // continue flag; an empty chunk is not sent.
        rn_stream_parser stream_parser;
        stream_parser.session = options.stream_session;
        auto send_upto = [&](size_t upto, bool final) -> bool {
            rn_stream_chunk chunk;
            if (upto > state.n_sent_text) {
                chunk.text = state.generated_text.substr(state.n_sent_text, upto - state.n_sent_text);
                state.n_sent_text = upto;
            }
            stream_parser.update(state.generated, state.n_sent_text, final, chunk);
            if (chunk.text.empty() && chunk.content.empty() && chunk.reasoning_content.empty()) {
                return true;
            }
            return callback(chunk, false);
        };

        // llama.cpp counts a decode of several tokens as reading, so a reply with guesses is timed here.
        const bool guessing = rn_ctx->speculative != nullptr;
        CompletionTimings read;
        if (guessing) {
            result.n_guessed = 0;
            rn_speculative_begin(*rn_ctx);
            llama_synchronize(rn_ctx->ctx);
            const auto perf = llama_perf_context(rn_ctx->ctx);
            read.prompt_n   = perf.n_p_eval + (perf.t_eval_ms > 0 ? perf.n_eval : 0); // n_eval is never below 1
            read.prompt_ms  = perf.t_p_eval_ms + perf.t_eval_ms;
        }
        const auto write_start = std::chrono::steady_clock::now();
        rn_guesses guesses{ rn_ctx, {} };

        while (state.has_next_token && (state.n_predict < 0 || state.n_remaining > 0)) {
            rn_apply_requested_threads(rn_ctx);

            // Context shift: if we're about to fill the KV cache, slide the window.
            // This allows infinite-length conversations without hard failures.
            // Mirrors server-context.cpp update_slots() context shift logic.
            if (state.n_past + 1 >= state.n_ctx) {
                if (!can_ctx_shift) {
                    // Recurrent model or multimodal — can't shift, stop generation
                    state.truncated = true;
                    state.has_next_token = false;
                    state.stopped_by_limit = true;
                    break;
                }

                // n_keep: tokens at the head of the cache that a shift must not move.
                // options.n_keep < 0 → stop instead of shifting
                // options.n_keep > 0 → that token count
                // options.n_keep == 0 → the first message boundary when it fits, else half the context
                const int n_keep = rn_shift_n_keep(
                    options.n_keep,
                    state.n_ctx,
                    options.kv_prefix_end,
                    llama_vocab_get_add_bos(rn_ctx->vocab));
                if (n_keep < 0) {
                    state.truncated = true;
                    state.has_next_token = false;
                    state.stopped_by_limit = true;
                    break;
                }

                const int n_left    = state.n_past - n_keep;
                const int n_discard = n_left / 2;

                if (n_discard <= 0) {
                    // n_keep is too large relative to n_ctx — can't shift
                    state.truncated = true;
                    state.has_next_token = false;
                    state.stopped_by_limit = true;
                    break;
                }

                // Remove KV entries at positions [n_keep, n_keep + n_discard)
                llama_memory_seq_rm(llama_get_memory(rn_ctx->ctx), 0, n_keep, n_keep + n_discard);
                // Shift remaining entries [n_keep + n_discard, n_past) backward by n_discard
                llama_memory_seq_add(llama_get_memory(rn_ctx->ctx), 0, n_keep + n_discard, state.n_past, -n_discard);

                // prompt_tokens is not shifted. It holds only the prompt, while n_discard counts
                // generated tokens too, so mirroring the shift there underflowed the resize
                // (std::length_error) once the reply outgrew the prompt. Its only later reader is
                // usage.prompt_tokens, which stays the full rendered prompt.

                // kv_tokens holds the prompt and the reply, the same positions as the cache.
                rn_kv_tokens_shift(rn_ctx->kv_tokens, n_keep, n_discard);
                // Those of the part that stays are still true: usually the end of the instructions.
                std::erase_if(rn_ctx->kv_checkpoints, [&](const auto & c) { return c.n_tokens > n_keep; });
                rn_speculative_begin(*rn_ctx);

                state.n_past -= n_discard;
                state.truncated = true;
                state.context_shifted = true;
                state.shift_n_keep = n_keep;
            }

            // Sample the next token
            llama_token token_id = common_sampler_sample(state.sampler.get(), rn_ctx->ctx, guesses.scores_at());

            // Guard: sampler returns LLAMA_TOKEN_NULL (-1) when the grammar rejects all
            // candidates (e.g. malformed grammar or empty vocabulary after constraints).
            // Passing -1 downstream to common_token_to_piece / llama_vocab_is_eog is UB.
            if (token_id == LLAMA_TOKEN_NULL) {
                result.success = false;
                result.error_msg = "Sampler produced no valid token (grammar may be over-constrained)";
                result.error_type = RN_ERROR_INFERENCE;
                return result;
            }

            // Extract the token text
            std::string token_text = common_token_to_piece(rn_ctx->vocab, token_id);

            // Server process_token: slot.generated.append(token_str, result.tok).
            state.generated.append(token_text, token_id);
            state.generated_text += token_text;
            state.generated_tokens.push_back(token_id);

            // Update state
            state.n_decoded++;
            state.n_remaining--;

            // Decode the generated token to prepare logits for the next sample.
            // IMPORTANT: decode BEFORE accept. The sampler's internal state must reflect
            // the actual KV cache position. Accepting before decode puts the sampler one
            // step ahead of the KV cache, causing logit/sampler mismatch on Android GPU
            // backends (Vulkan/Adreno/Mali) and producing garbled output.
            // Correct order matches server-context.cpp and ai_chat.cpp: sample → decode → accept → n_past++
            int32_t ret = 0;
            if (guesses.next_is(token_id)) {
                guesses.n_right++; // decoded already
                result.n_guessed_right++;
            } else if (!guesses.settle(state.n_past)) {
                ret = -1;
            } else {
                // The last guess has to leave room for the token after it.
                int n_max = state.n_ctx - state.n_past - 2;
                if (state.n_predict >= 0) {
                    n_max = std::min(n_max, state.n_remaining);
                }
                const bool last = !options.ignore_eos && llama_vocab_is_eog(rn_ctx->vocab, token_id);
                llama_tokens next = last ? llama_tokens{} : rn_speculative_guess(*rn_ctx, token_id, state.n_past, n_max);
                gen_batch.clear();
                gen_batch.add(token_id, state.n_past, 0, true);
                for (size_t i = 0; i < next.size(); i++) {
                    gen_batch.add(next[i], state.n_past + 1 + static_cast<llama_pos>(i), 0, true);
                }
                ret = llama_process(rn_ctx->ctx, LLAMA_PROCESS_TYPE_DECODE, gen_batch.get());
                if (ret == 0 && guessing) {
                    rn_speculative_read(*rn_ctx, gen_batch);
                    result.n_guessed += static_cast<int>(next.size());
                    guesses.tokens = std::move(next);
                }
            }
            if (ret == 2 && state.n_decoded > 1) {
                // stopCompletion() came in the middle of this step: the reply ends with the word before it.
                rn_roll_back(rn_ctx, state.n_past);
                rn_truncate_generated(state, state.generated.text.size() - token_text.size());
                state.n_decoded--;
                state.has_next_token = false;
                break;
            }
            if (ret != 0) {
                result.content = state.generated.text;
                result.generated = state.generated;
                result.context_shifted = state.context_shifted;
                result.shift_n_keep = state.shift_n_keep;
                return rn_decode_failed(result, rn_ctx, ret, state.n_past, "Failed to decode generated token");
            }

            // The token is in the cache now, end-of-generation tokens included. The list stays
            // empty when nobody keeps it (a transcription).
            if (rn_ctx->kv_tokens.size() == static_cast<size_t>(state.n_past)) {
                rn_ctx->kv_tokens.push_back(token_id);
            }
            state.n_past++;

            // Accept the token into the sampler AFTER decode and n_past increment.
            // token_id is a plain int32 captured before llama_decode — safe to pass here.
            common_sampler_accept(state.sampler.get(), token_id, true);

            // Check EOS FIRST — before streaming — so the EOS token text is never sent to JS
            // and all end-of-generation tokens are handled (not just the single llama_vocab_eos()).
            // Also erase the EOG token text from generated_text so it does not appear in
            // result.content or any streamed batch: EOG tokens are control tokens, not content.
            if (!options.ignore_eos && llama_vocab_is_eog(rn_ctx->vocab, token_id)) {
                const size_t keep = state.generated_text.size() >= token_text.size()
                    ? state.generated_text.size() - token_text.size()
                    : 0;
                rn_truncate_generated(state, keep);
                state.has_next_token = false;
                // Flush any buffered tokens before breaking on EOS
                if (callback) {
                    send_upto(state.generated_text.size(), false);
                }
                break;
            }

            // Check stopping conditions (stop strings, context limit, n_remaining)
            bool should_stop = check_stop_conditions(state, state.antiprompt, token_text, options.ignore_eos);

            if (should_stop) {
                // Flush any buffered tokens before breaking on stop string / context limit
                if (callback) {
                    send_upto(state.generated_text.size(), false);
                }
                break;
            }

            // Stream unsent text, holding back any suffix that could be the start of a
            // stop word. find_partial_stop_string returns the TEXT position where the
            // potential prefix begins; we only send up to that position.
            if (callback) {
                size_t safe_send_limit = state.generated_text.size();
                for (const std::string& word : state.antiprompt) {
                    size_t partial_pos = find_partial_stop_string(word, state.generated_text);
                    if (partial_pos != std::string::npos && partial_pos < safe_send_limit) {
                        safe_send_limit = partial_pos;
                    }
                }
                if (safe_send_limit > state.n_sent_text && !send_upto(safe_send_limit, false)) {
                    state.has_next_token = false;
                    break;
                }
            }
        }

        if (!guesses.settle(state.n_past)) {
            rn_ctx->forget_kv(); // rn_roll_back cleared the cache: the next call reads its prompt again
        }

        result.stopped_by_length = state.stopped_by_limit;
        result.context_shifted   = state.context_shifted;
        result.shift_n_keep      = state.shift_n_keep;

        // Capture timings from the context performance counters
        {
            auto perf = llama_perf_context(rn_ctx->ctx);
            result.timings.predicted_n  = perf.n_eval;
            result.timings.predicted_ms = perf.t_eval_ms;
            result.timings.prompt_n     = perf.n_p_eval;
            result.timings.prompt_ms    = perf.t_p_eval_ms;
            result.timings.total_ms     = perf.t_p_eval_ms + perf.t_eval_ms;
            if (guessing) {
                read.predicted_n  = state.n_decoded;
                read.predicted_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - write_start).count();
                read.total_ms     = read.prompt_ms + read.predicted_ms;
                result.timings    = read;
            }
        }

        // Set the result. content is the kept text; generated carries the token ids for session.finish.
        result.content = state.generated.text;
        result.generated = state.generated;
        result.tokens = state.generated_tokens;
        result.n_prompt_tokens = state.prompt_tokens.size();
        result.n_predicted_tokens = state.n_decoded;

        // rn_ctx->kv_tokens now matches the cache: the prompt plus every decoded reply token.

        // Flush any tokens not yet sent due to buffering (e.g. when generation ended before
        // the next buf_size boundary — EOS, stop string, or n_predict limit).
        // The final parse runs here too, so the last chunk completes the content / reasoning deltas.
        if (callback) {
            send_upto(state.generated_text.size(), true);
            callback(rn_stream_chunk{}, true);
        }

        return result;

    } catch (const std::exception& e) {
        result.success = false;
        result.error_msg = e.what();
        result.error_type = RN_ERROR_GENERAL;
        return result;
    }
}

// Like mtmd_helper_eval_chunks, with these differences: text goes through rn_read_tokens, consecutive media
// chunks go through the encoder in one batch, and only decoding runs on the pinned core, because the image
// encoder starts its own threads and they would inherit it.
int32_t rn_eval_chunks(rn_llama_context * rn_ctx, const std::vector<const mtmd_input_chunk *> & chunks, llama_pos * new_n_past,
                       const std::vector<int32_t> & checkpoint_pos, int32_t * n_read) {
    const size_t n_chunks = chunks.size();
    const int32_t n_batch = rn_ctx->params.n_batch;
    const auto is_text = [&](size_t i) {
        return mtmd_input_chunk_get_type(chunks[i]) == MTMD_INPUT_CHUNK_TYPE_TEXT;
    };
    using batch_ptr = std::unique_ptr<mtmd_batch, decltype(&mtmd_batch_free)>;
    const auto encode = [&](size_t first, size_t last) {
        batch_ptr batch(mtmd_batch_init(rn_ctx->mtmd_ctx.get()), &mtmd_batch_free);
        for (size_t k = first; k < last && batch; k++) {
            if (mtmd_batch_add_chunk(batch.get(), chunks[k]) != 0) {
                batch.reset();
            }
        }
        if (batch && mtmd_batch_encode(batch.get()) != 0) {
            batch.reset();
        }
        return batch;
    };
    size_t n_prompt = 0;
    for (const auto * chunk : chunks) {
        n_prompt += mtmd_input_chunk_get_n_tokens(chunk);
    }
    const auto count = [&](size_t n) {
        if (n_read) {
            *n_read += static_cast<int32_t>(n);
        }
    };

    bool one_by_one = false; // the backend refused a batch of several
    llama_pos start = 0;     // of chunk i
    for (size_t i = 0; i < n_chunks; ) {
        const llama_pos n_pos = mtmd_input_chunk_get_n_pos(chunks[i]);
        // In the cache. Sound for a separate encoder may take no position: it is always read.
        if (start < *new_n_past && start + n_pos <= *new_n_past) {
            start += n_pos;
            i++;
            continue;
        }
        if (is_text(i)) {
            size_t n_tokens = 0;
            const llama_token * tokens = mtmd_input_chunk_get_tokens_text(chunks[i], &n_tokens);
            const auto n_skip = static_cast<size_t>(*new_n_past - start);
            const rn_core_scope core_scope(rn_ctx->calling_core);
            const int32_t res = rn_read_tokens(rn_ctx, tokens + n_skip, n_tokens - n_skip, new_n_past,
                i == n_chunks - 1, n_prompt, checkpoint_pos);
            if (res != 0) {
                return res;
            }
            count(n_tokens - n_skip);
            start += n_pos;
            i++;
            continue;
        }

        size_t end = i + 1;
        while (!one_by_one && end < n_chunks && !is_text(end)) {
            end++;
        }
        batch_ptr batch = encode(i, end);
        if (!batch && end - i > 1) {
            one_by_one = true;
            continue;
        }
        if (!batch) {
            return 1;
        }
        const rn_core_scope core_scope(rn_ctx->calling_core);
        for (; i < end; i++) {
            if (rn_ctx->abort_generation.load(std::memory_order_relaxed)) {
                return 2;
            }
            const bool keep_list = rn_ctx->kv_tokens.size() == static_cast<size_t>(start);
            llama_pos after = start;
            const int32_t res = mtmd_helper_decode_batch_chunk(rn_ctx->mtmd_ctx.get(), rn_ctx->ctx,
                chunks[i], batch.get(), start, 0, n_batch, &after, nullptr, nullptr);
            if (res != 0) {
                return res;
            }
            if (keep_list) {
                rn_append_media(rn_ctx->kv_tokens, mtmd_input_chunk_get_id(chunks[i]), after - start);
            }
            count(mtmd_input_chunk_get_n_tokens(chunks[i]));
            start = after;
            *new_n_past = after;
        }
    }
    return 0;
}

// Token count of the first message when it is a system message whose own render is a token
// prefix of the prompt; -1 otherwise (a shift then keeps half the context).
static int32_t rn_system_prefix_end(
    const rn_llama_context * rn_ctx,
    const common_chat_templates_inputs & inputs,
    const llama_tokens & prompt_tokens) {
    if (inputs.messages.empty() || inputs.messages.front().role != "system") {
        return -1;
    }
    common_chat_templates_inputs head = inputs;
    head.messages.resize(1);
    head.add_generation_prompt = false;
    try {
        const auto partial = common_chat_templates_apply(rn_ctx->chat_templates.get(), head);
        const auto tokens = rn_tokenize_chat_prompt(rn_ctx->vocab, partial.prompt, true);
        return rn_is_token_prefix(tokens, prompt_tokens) ? static_cast<int32_t>(tokens.size()) : -1;
    } catch (...) {
        // Some templates refuse a conversation with no user message.
        return -1;
    }
}

// The prompt of a turn with pictures or sound, cut into chunks of text and media. False, with the error in
// result, when a file cannot be read.
static bool rn_tokenize_media_prompt(const rn_llama_context * rn_ctx, const common_chat_prompt & prompt, const std::vector<MediaItem> & items,
                                     const rn_photo * frame, mtmd::input_chunks & chunks, CompletionResult & result) {
    std::vector<mtmd::bitmap> bitmaps;
    for (const auto & item : items) {
        std::string error;
        mtmd::bitmap bitmap = rn_fit_bitmap(rn_ctx->mtmd_ctx.get(),
            frame && item.url == "frame:" ? rn_bitmap_from_frame(*frame) : load_bitmap_from_uri(rn_ctx->mtmd_ctx.get(), item.url, error),
            rn_ctx->params.image_max_tokens, rn_ctx->params.n_ubatch);
        if (!bitmap.ptr) {
            result.success    = false;
            result.error_msg  = "Failed to load media: " + item.url + (error.empty() ? "" : ": " + error);
            result.error_type = RN_ERROR_INVALID_PARAM;
            return false;
        }
        bitmaps.push_back(std::move(bitmap));
    }

    // Part by part, as in rn_tokenize_chat_prompt and in the server. In one piece, the last word of the instructions
    // could become another token than in a turn without a picture, and the whole chat would be read again.
    const std::string marker = mtmd_get_marker(rn_ctx->mtmd_ctx.get());
    std::deque<mtmd_input_text> texts; // keeps its addresses
    std::vector<mtmd_input_part> parts;
    size_t n_media = 0;
    for (const auto & part : prompt.parts) {
        for (size_t start = 0; start < part.text.size(); ) {
            const size_t next = part.text.find(marker, start);
            const size_t end  = std::min(next, part.text.size());
            if (end > start) {
                texts.push_back({ part.text.data() + start, end - start, /*add_special=*/false, /*parse_special=*/!part.is_input() });
                parts.push_back({ &texts.back(), nullptr });
            }
            if (next == std::string::npos) {
                break;
            }
            parts.push_back({ nullptr, n_media < bitmaps.size() ? bitmaps[n_media].ptr.get() : nullptr });
            n_media++;
            start = next + marker.size();
        }
    }
    if (n_media != bitmaps.size()) {
        result.success    = false;
        result.error_msg  = "The prompt has " + std::to_string(n_media) + " places for media, but " + std::to_string(bitmaps.size()) + " files were given";
        result.error_type = RN_ERROR_INVALID_PARAM;
        return false;
    }
    std::vector<const mtmd_input_part *> pointers;
    for (const auto & part : parts) {
        pointers.push_back(&part);
    }
    chunks.ptr.reset(mtmd_input_chunks_init());
    const int32_t res = mtmd_tokenize_from_parts(rn_ctx->mtmd_ctx.get(), chunks.ptr.get(), pointers.data(), pointers.size(), /*add_special=*/true);
    if (res != 0) {
        result.success    = false;
        result.error_msg  = "mtmd_tokenize failed (" + std::to_string(res) + ")";
        result.error_type = RN_ERROR_INFERENCE;
        return false;
    }
    for (size_t i = 0; i < chunks.size(); i++) {
        if (mtmd_input_chunk_get_type(chunks[i]) == MTMD_INPUT_CHUNK_TYPE_IMAGE
            && !rn_fits_one_step(rn_ctx->mtmd_ctx.get(), chunks[i], rn_ctx->params.n_ubatch)) {
            result.success    = false;
            result.error_msg  = "This model reads a picture in one step of " + std::to_string(mtmd_input_chunk_get_n_tokens(chunks[i]))
                + " tokens. Set n_ubatch to at least that many";
            result.error_type = RN_ERROR_INVALID_PARAM;
            return false;
        }
    }
    return true;
}

CompletionResult run_chat_completion(
    rn_llama_context* rn_ctx,
    const CompletionOptions& options,
    rn_stream_callback callback) {

    CompletionResult result;
    completion_state state;

    if (!rn_ctx || !rn_ctx->model || !rn_ctx->ctx) {
        result.success = false;
        result.error_msg = "Model not initialized";
        result.error_type = RN_ERROR_MODEL_LOAD;
        return result;
    }

    try {
        // Extract media (image_url/audio_url content parts) before template rendering.
        // extract_media_from_messages replaces media parts with marker strings in-place.
        json messages_json = options.messages;
        std::vector<MediaItem> media_items;
        bool has_media = false;
        if (rn_ctx->mtmd_ctx &&
            !messages_json.is_null() && messages_json.is_array()) {
            media_items = extract_media_from_messages(messages_json, mtmd_get_marker(rn_ctx->mtmd_ctx.get()));
            has_media = !media_items.empty();
        }
        const json& effective_messages = has_media ? messages_json : options.messages;

        // Parse messages directly from options
        std::vector<common_chat_msg> chat_msgs;
        if (!effective_messages.is_null() && !effective_messages.empty()) {
            // common_chat_msgs_parse_oaicompat now takes common_json (upstream #27511), not
            // nlohmann::ordered_json. No implicit conversion exists in either direction —
            // round-trip through dump()/parse() at this boundary.
            chat_msgs = common_chat_msgs_parse_oaicompat(common_json::parse(effective_messages.dump()));
        }

        // Tools and tool_choice are parsed before any KV change, so a bad request leaves the
        // cache and kv_tokens as they were. tool_choice is parsed against the tools
        // (server: oaicompat_chat_params_parse). A named function must match exactly one
        // supplied tool; upstream throws std::invalid_argument otherwise. Null / "" = "auto".
        std::vector<common_chat_tool> parsed_tools;
        if (!options.tools.is_null() && !options.tools.empty()) {
            parsed_tools = common_chat_tools_parse_oaicompat(common_json::parse(options.tools.dump()));
        }
        common_chat_tool_choice parsed_tool_choice = COMMON_CHAT_TOOL_CHOICE_AUTO;
        const bool tool_choice_set = !options.tool_choice.is_null() &&
            !(options.tool_choice.is_string() && options.tool_choice.get<std::string>().empty());
        if (tool_choice_set) {
            try {
                parsed_tool_choice = common_chat_tool_choice_parse_oaicompat(
                    common_json::parse(options.tool_choice.dump()), parsed_tools);
            } catch (const std::exception & e) {
                result.success    = false;
                result.error_msg  = std::string("Invalid tool_choice: ") + e.what();
                result.error_type = RN_ERROR_INVALID_PARAM;
                return result;
            }
        }
        if (!parsed_tools.empty() && parsed_tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE && !options.grammar.empty()) {
            result.success    = false;
            result.error_msg  = "Cannot use custom grammar constraints with tools.";
            result.error_type = RN_ERROR_INVALID_PARAM;
            return result;
        }

        // Build template inputs directly from options — no JSON roundtrip
        common_chat_templates_inputs template_inputs;
        template_inputs.messages             = chat_msgs;
        template_inputs.add_generation_prompt = true;
        template_inputs.use_jinja            = rn_ctx->params.use_jinja;
        template_inputs.reasoning_format     = rn_ctx->params.reasoning_format;
        template_inputs.chat_template_kwargs = rn_ctx->params.default_template_kwargs;

        // enable_thinking from kwargs
        auto it = template_inputs.chat_template_kwargs.find("enable_thinking");
        if (it != template_inputs.chat_template_kwargs.end()) {
            template_inputs.enable_thinking = (it->second == "true");
        }

        if (!options.grammar.empty()) {
            template_inputs.grammar = options.grammar;
        }

        if (!options.tools.is_null() && !options.tools.empty()) {
            template_inputs.tools = std::move(parsed_tools);
            template_inputs.parallel_tool_calls = rn_ctx->params.parallel_tool_calls;
        }
        template_inputs.tool_choice = parsed_tool_choice;

        CompletionOptions cmpl_options = options;

        // Tools forbidden: the token that starts a call is blocked, and a sentence says so, or some models (Gemma 4) write
        // the call as text. llama.cpp puts its sentence into the last question, and everything after it would be read
        // again. The newest message is new anyway. The next turn has no such sentence and goes back to that message. A
        // memory that cannot be cut goes back to the question before it, so there the token alone has to do.
        if (parsed_tool_choice == COMMON_CHAT_TOOL_CHOICE_NONE && !template_inputs.tools.empty() && !template_inputs.messages.empty()) {
            if (!rn_ctx->learned_tool_start) {
                rn_ctx->learned_tool_start = rn_learn_tool_start(rn_ctx, template_inputs);
            }
            const bool has_start = *rn_ctx->learned_tool_start != LLAMA_TOKEN_NULL;
            if (has_start) {
                cmpl_options.blocked_tokens.push_back(*rn_ctx->learned_tool_start);
            }
            template_inputs.prompt_hints = false;
            auto & newest = template_inputs.messages.back();
            const bool only_block = has_start && rn_ctx->kv_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_PART;
            const std::string hint = only_block ? "" : newest.role == "user" ? parsed_tool_choice.prompt_hint()
                : newest.role == "tool" ? "Answer the user now, without another tool call." : "";
            if (!hint.empty() && !newest.content_parts.empty()) {
                newest.content_parts.push_back({ "text", hint });
            } else if (!hint.empty()) {
                newest.content += newest.content.empty() ? hint : "\n\n" + hint;
            }
        }

        // The session owns prompt parts, grammar, lazy triggers, preserved tokens, stops,
        // thinking tags and the PEG parser (server: oaicompat_chat_params_parse).
        common_chat_session session = rn_make_chat_session(rn_ctx, template_inputs);
        cmpl_options.chat_session = &session;
        cmpl_options.grammar.clear();

        // Streaming parses a copy, so the final session.finish below stays one clean parse.
        std::optional<common_chat_session> stream_session;
        if (options.stream) {
            stream_session.emplace(session);
            cmpl_options.stream_session = &*stream_session;
        }

        for (const auto & stop : session.additional_stops()) {
            cmpl_options.stop.push_back(stop);
        }

        // Also before any KV change: a file that cannot be read leaves the cache as it was.
        mtmd::input_chunks media_prompt;
        if (has_media) {
            if (!rn_tokenize_media_prompt(rn_ctx, session.prompt(), media_items, options.frame.get(), media_prompt, result)) {
                return result;
            }
            for (size_t i = 0; i < media_prompt.size(); i++) {
                const mtmd_input_chunk * chunk = media_prompt[i];
                size_t n_tokens = 0;
                if (const llama_token * tokens = mtmd_input_chunk_get_tokens_text(chunk, &n_tokens)) {
                    cmpl_options.prompt_tokens.insert(cmpl_options.prompt_tokens.end(), tokens, tokens + n_tokens);
                } else {
                    rn_append_media(cmpl_options.prompt_tokens, mtmd_input_chunk_get_id(chunk), mtmd_input_chunk_get_n_pos(chunk));
                }
            }
        } else {
            cmpl_options.prompt_tokens = rn_tokenize_chat_prompt(rn_ctx->vocab, session.prompt(), true);
        }

        // Init budget 0 leaves thinking off, so a completion cannot install a cap.
        // A non-zero init budget may be replaced for this call by a positive request.
        // 0 and -1 on the request do not change the template or the init cap.
        const bool has_thinking_end = !session.thinking_end_tags().empty();
        // Thinking is off when the reply starts after an empty thought. Some models (LFM3, Qwen3.5) then open another one
        // now and then, and the user would read it.
        if (has_thinking_end && !session.thinking_start_tag().empty()) {
            const std::string & start = session.thinking_start_tag(), & end = session.thinking_end_tags().front();
            const size_t at = session.generation_prompt().find(start);
            if (at != std::string::npos && session.generation_prompt().find(end, at + start.size()) != std::string::npos) {
                for (const std::string & mark : { start, end }) {
                    const auto tokens = common_tokenize(rn_ctx->vocab, mark, /*add_special=*/false, /*parse_special=*/true);
                    if (tokens.size() == 1) {
                        cmpl_options.blocked_tokens.push_back(tokens[0]);
                    }
                }
            }
        }
        const rn_reasoning_cap reasoning_cap = rn_select_reasoning_cap(
            rn_ctx->params.reasoning_budget, options.reasoning_budget, has_thinking_end);
        const bool budget_active = reasoning_cap.active;
        if (has_thinking_end && rn_ctx->params.reasoning_budget != 0) {
            cmpl_options.reasoning_budget_tokens    = budget_active
                ? reasoning_cap.tokens
                : rn_ctx->params.reasoning_budget;
            cmpl_options.reasoning_budget_start_tag = session.thinking_start_tag();
            cmpl_options.reasoning_budget_end_tags  = session.thinking_end_tags();
        }

        // --- KV cache prefix reuse (server: cache_prompt) ---
        // Decided once the prompt is rendered and tokenized, so a request that fails before this
        // point leaves the cache as it was. The cache keeps the longest common token prefix of
        // what it holds (kv_tokens: the last prompt and its reply) and this prompt. That is exact
        // by construction: no message ids, and no template has to render a message the same
        // way twice (Qwen3 drops an earlier turn's think block once a new user message follows).
        // First cause wins. A later full clear is the consequence, not a second reason.
        std::string cleared = "none";
        auto note_clear = [&](const char * reason) {
            if (cleared == "none") {
                cleared = reason;
            }
        };
        auto clear_kv = [&](const char * reason) {
            llama_memory_clear(llama_get_memory(rn_ctx->ctx), true);
            rn_ctx->forget_kv();
            note_clear(reason);
        };
        if (options.reset_kv_cache) {
            clear_kv("reset");
        }
        // Tools, grammar and template need no check: what they change in the prompt shows in its tokens.
        if (!options.prompt_id.empty()) {
            if (!rn_ctx->last_prompt_id.empty() && rn_ctx->last_prompt_id != options.prompt_id) {
                clear_kv("prompt_id");
            }
            rn_ctx->last_prompt_id = options.prompt_id;
        }

        // Media that takes no position in the cache (a separate encoder) leaves no trace in the token list.
        for (size_t i = 0; has_media && i < media_prompt.size(); i++) {
            if (mtmd_input_chunk_get_type(media_prompt[i]) != MTMD_INPUT_CHUNK_TYPE_TEXT &&
                mtmd_input_chunk_get_n_pos(media_prompt[i]) <= 0) {
                clear_kv("media");
                break;
            }
        }
        int32_t kv_hint_pos = 0; // default: full encode from position 0
        // At most prompt size - 1: the last prompt token is always encoded for fresh logits.
        const size_t reuse = rn_reuse_len(rn_ctx->kv_tokens, cmpl_options.prompt_tokens);
        if (reuse == 0) {
            clear_kv("no_prefix");
        } else if (reuse < rn_ctx->kv_tokens.size()) {
            // Drop the cache after the common prefix (the previous reply, or what changed).
            kv_hint_pos = rn_roll_back(rn_ctx, static_cast<llama_pos>(reuse));
            if (kv_hint_pos == 0) {
                note_clear("seq_rm");
            }
        } else {
            // The cache is exactly a prefix of this prompt: nothing to drop.
            kv_hint_pos = static_cast<int32_t>(reuse);
        }
        cmpl_options.kv_hint_pos = kv_hint_pos;
        if (rn_needs_checkpoints(rn_ctx)) {
            const common_chat_msg_delimiters * delimiters = &session.message_delimiters();
            if (delimiters->delimiters.empty()) {
                if (!rn_ctx->learned_delimiters) {
                    rn_ctx->learned_delimiters = rn_learn_delimiters(rn_ctx, template_inputs);
                }
                delimiters = &*rn_ctx->learned_delimiters;
            }
            cmpl_options.kv_checkpoint_pos = rn_checkpoint_positions(*delimiters, cmpl_options.prompt_tokens, template_inputs.messages);
        }

        // Multimodal: read the text and images that are not in the cache yet. On success, sets
        // cmpl_options.mtmd_encoded_n_past so run_completion skips its own tokenize+encode and
        // jumps straight to the generation loop.
        int32_t n_media_read  = 0;
        double  media_read_ms = 0;
        size_t  n_media_prompt_tokens = 0;
        if (has_media) {
            n_media_prompt_tokens = mtmd_helper_get_n_tokens(media_prompt.ptr.get());
            if (n_media_prompt_tokens >= llama_n_ctx(rn_ctx->ctx)) {
                result.success    = false;
                result.error_type = RN_ERROR_INVALID_PARAM;
                result.error_msg  = "Prompt too long: " + std::to_string(n_media_prompt_tokens) + " tokens exceeds context size "
                    + std::to_string(llama_n_ctx(rn_ctx->ctx)) + ". Use a larger n_ctx, or a smaller image_max_tokens for photos";
                return result;
            }
            std::vector<const mtmd_input_chunk *> all_chunks(media_prompt.size());
            for (size_t i = 0; i < all_chunks.size(); i++) all_chunks[i] = media_prompt[i];
            const auto t0 = std::chrono::steady_clock::now();
            llama_pos n_past = kv_hint_pos;
            const int32_t eval_res = rn_eval_chunks(rn_ctx, all_chunks, &n_past, cmpl_options.kv_checkpoint_pos, &n_media_read);
            if (eval_res != 0) {
                rn_decode_failed(result, rn_ctx, eval_res, n_past, "mtmd eval failed");
                return result;
            }
            media_read_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            cmpl_options.mtmd_encoded_n_past = static_cast<int32_t>(n_past);
            cmpl_options.kv_hint_pos = -1;
        }

        // A shift keeps the system message when it is first and its own render is a token prefix
        // of the prompt. Only a call with no reply cap can shift: run_completion caps a positive
        // n_predict to the free context.
        const bool may_shift = cmpl_options.n_predict < 0 && rn_ctx->params.n_predict < 0;
        if (cmpl_options.n_keep == 0 && !has_media && may_shift) {
            cmpl_options.kv_prefix_end = rn_system_prefix_end(rn_ctx, template_inputs, cmpl_options.prompt_tokens);
        }

        // Run standard completion with the processed prompt
        result = run_completion(rn_ctx, cmpl_options, callback);
        if (has_media) {
            result.n_prompt_tokens  = static_cast<int>(n_media_prompt_tokens);
            // run_completion counts from its own start, after the prompt was read.
            result.timings.prompt_n  = n_media_read;
            result.timings.prompt_ms = media_read_ms;
            result.timings.total_ms  = media_read_ms + result.timings.predicted_ms;
        }
        result.kv_cleared_reason = cleared;
        result.reasoning_budget_active = budget_active;

        if (result.success) {
            // One full parse of the final output (server: task_result_state::update with is_partial=false).
            // Splits reasoning from content even without tools.
            common_chat_msg parsed_msg;
            bool has_parsed_content = false;
            // By a stop or by max_tokens, perhaps in the middle of a tool call: the app must not run half a call.
            const bool cut_off = !template_inputs.tools.empty() && (result.stopped_by_length || rn_ctx->abort_generation.load());
            if (!result.generated.text.empty()) {
                try {
                    // One parse of the token-aligned reply. Do not re-tokenize result.content.
                    parsed_msg = cut_off ? session.feed(result.generated) : session.finish(result.generated);
                    has_parsed_content = true;
                    if (cut_off) {
                        std::erase_if(parsed_msg.tool_calls, [](const auto & call) { return !json::accept(call.arguments); });
                    }
                    // As the server does, for models that write no id. Mistral's templates refuse any other length.
                    for (auto & call : parsed_msg.tool_calls) {
                        if (call.id.empty()) {
                            call.id = rn_random_id(9);
                        }
                    }
                } catch (const std::exception& e) {
                    if (!template_inputs.tools.empty()) {
                        result.tool_call_parse_failed = true;
                        result.tool_call_parse_error = e.what();
                    }
                }
            }
            
            // Create OpenAI-compatible response
            json response = {
                {"id", gen_chatcmplid()},
                {"object", "chat.completion"},
                {"created", static_cast<int>(std::time(nullptr))},
                {"model", options.model.empty() ? "llamacpp-rn" : options.model}
            };

            json choices = json::array();
            json choice = {
                {"index", 0},
                {"message", {
                    {"role", "assistant"}
                }},
                {"finish_reason", result.stopped_by_length ? "length" : "stop"}
            };
            
            // Add parsed content and tool calls if available
            if (has_parsed_content && !parsed_msg.tool_calls.empty()) {
                // Use the server.cpp approach: let the common_chat_msg handle the JSON conversion.
                // to_json_oaicompat() now returns common_json (upstream #27511); round-trip through
                // dump()/parse() back into our nlohmann::ordered_json ("json" alias, rn-utils.h:28).
                choice["message"] = json::parse(parsed_msg.to_json_oaicompat().dump());
                choice["finish_reason"] = "tool_calls";
            } else if (result.tool_call_parse_failed) {
                choice["message"]["content"] = result.content;
                choice["finish_reason"] = "tool_call_parse_error";
                choice["tool_call_parse_error"] = result.tool_call_parse_error;
            } else if (has_parsed_content &&
                       (cut_off || !parsed_msg.content.empty() || !parsed_msg.reasoning_content.empty())) {
                choice["message"]["content"] = parsed_msg.content;
                if (!parsed_msg.reasoning_content.empty()) {
                    choice["message"]["reasoning_content"] = parsed_msg.reasoning_content;
                }
            } else {
                // Fallback to raw content if parsing failed or no tools
                choice["message"]["content"] = result.content;
            }

            choices.push_back(choice);
            response["choices"] = choices;

            // Add usage information. prompt_tokens stays the full rendered prompt.
            response["usage"] = {
                {"prompt_tokens", result.n_prompt_tokens},
                {"completion_tokens", result.n_predicted_tokens},
                {"total_tokens", result.n_prompt_tokens + result.n_predicted_tokens}
            };
            // prompt_n is tokens evaluated into KV this call, not the full prompt length.
            response["timings"] = {
                {"prompt_n", result.timings.prompt_n},
                {"prompt_ms", result.timings.prompt_ms},
                {"predicted_n", result.timings.predicted_n},
                {"predicted_ms", result.timings.predicted_ms},
                {"total_ms", result.timings.total_ms}
            };
            response["context_shifted"] = result.context_shifted;
            response["kv_cleared_reason"] = result.kv_cleared_reason;
            response["reasoning_budget_active"] = result.reasoning_budget_active;
            if (result.n_guessed >= 0) {
                response["draft_tokens"]          = result.n_guessed;
                response["draft_tokens_accepted"] = result.n_guessed_right;
            }

            // Store the response in the result
            result.chat_response = response;
        }

        return result;
    } catch (const std::exception& e) {
        result.success = false;
        result.error_msg = std::string("Chat completion error: ") + e.what();
        result.error_type = RN_ERROR_GENERAL;
        return result;
    }
}

} // namespace facebook::react
