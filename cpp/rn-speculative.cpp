#include "rn-speculative.h"
#include "rn-device.h"
#include "rn-kv.h"

#include <algorithm>

namespace facebook::react {

// Here, where rn_speculative is a complete type.
rn_llama_context::rn_llama_context() = default;
rn_llama_context::~rn_llama_context() = default;

static constexpr auto NGRAM = COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K;
static constexpr auto MTP   = COMMON_SPECULATIVE_TYPE_DRAFT_MTP;

// How many tokens have to match, and how many are copied then. llama.cpp's own values (12 and 48) are made for code.
// Counted in a chat of 17 messages with tools, Qwen3.5-0.8B, right guesses for each token of a tool call and wrong ones
// for each token of an answer: 0.53 and 0.19 with 3 matching tokens, 0.48 and 0.11 with 4, 0.43 and 0.10 with 5,
// 0.41 and 0.06 with 6. In everyday questions 39, 42, 12 and none were wrong. The whole chat was shortest with 5.
struct ngram_lengths { int match, copy; };
static constexpr ngram_lengths NGRAM_ALONE{ 5, 4 };
// MTP guesses short copies as well as this, so next to it only long ones are left to copy.
static constexpr ngram_lengths NGRAM_WITH_MTP{ 8, 8 };
static constexpr int MTP_MAX = 2; // 67 and 81 % right, with three 62 %

static bool has_type(const common_params_speculative & params, common_speculative_type type) {
    return std::find(params.types.begin(), params.types.end(), type) != params.types.end();
}

// Kept in rn_notes(): the file has to be opened for it.
static bool file_has_mtp(const std::string & path) {
    const std::string id = rn_model_id(path);
    const std::string note = "mtp " + id;
    if (const auto known = id.empty() ? std::nullopt : rn_notes().get(note)) {
        return *known == "1";
    }
    const auto types = common_speculative_types_from_gguf(path);
    const bool found = std::find(types.begin(), types.end(), MTP) != types.end();
    if (!id.empty()) {
        rn_notes().set(note, found ? "1" : "0");
    }
    return found;
}

void rn_request_speculative(common_params & params, const rn_speculative_request & request) {
    auto & spec = params.speculative;
    spec.types.clear();
    params.n_outputs_max = params.embedding ? 0 : 1;
    if (params.embedding) {
        return;
    }
    const bool mtp = request.mtp && file_has_mtp(params.model.path);
    int longest = 0;
    if (request.mtp && !mtp) {
        fprintf(stderr, "speculative: this model file has no MTP part\n");
    }
    if (request.ngram) {
        const ngram_lengths lengths = mtp ? NGRAM_WITH_MTP : NGRAM_ALONE;
        longest = request.n_max > 0 ? request.n_max : lengths.copy;
        spec.types.push_back(NGRAM);
        spec.ngram_map_k.size_n = static_cast<uint16_t>(lengths.match);
        spec.ngram_map_k.size_m = static_cast<uint16_t>(longest);
    }
    if (mtp) {
        spec.types.push_back(MTP);
        longest = std::max(longest, request.n_max > 0 ? request.n_max : MTP_MAX);
    }
    if (longest == 0) {
        return;
    }
    if (!has_type(spec, MTP)) {
        // Models like Qwen3.5 can only take back tokens they were told to remember. llama.cpp asks for that
        // (n_rs_seq) with the kinds that have a draft context, so name one. Without its context it does nothing.
        spec.types.push_back(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3);
    }
    spec.draft.n_max     = longest;
    params.n_outputs_max = 1 + longest;
}

void rn_start_speculative(rn_llama_context & rn_ctx, common_params & params) {
    rn_ctx.speculative.reset();
    const bool mtp = has_type(params.speculative, MTP);
    if (!mtp && !has_type(params.speculative, NGRAM)) {
        return;
    }
    const auto undo = rn_ctx.kv_seq_rm_type;
    if (undo != COMMON_CONTEXT_SEQ_RM_TYPE_PART && undo != COMMON_CONTEXT_SEQ_RM_TYPE_RS) {
        return;
    }
    auto s = std::make_unique<rn_speculative>();
    s->params = params.speculative;
    if (mtp) {
        common_params params_mtp = common_base_params_to_speculative(params);
        s->mtp = common_speculative_init_from_params(params_mtp, rn_ctx.model, rn_ctx.ctx);
        if (llama_context * ctx = s->mtp->context()) {
            const rn_core_scope keep_cores(-1); // creating ggml's threads also pins this one
            s->threads.init(ctx, params_mtp);
            rn_set_threads(ctx, params.cpuparams_batch.n_threads);
            llama_set_abort_callback(ctx, [](void * data) -> bool {
                return static_cast<rn_llama_context *>(data)->abort_generation.load(std::memory_order_relaxed);
            }, &rn_ctx);
            s->params.draft.ctx_tgt = rn_ctx.ctx;
            s->params.draft.ctx_dft = ctx;
            s->params.draft.n_max   = std::min(params.speculative.draft.n_max, MTP_MAX);
        } else {
            fprintf(stderr, "speculative: the MTP part could not be used\n");
        }
    }
    s->guesser.reset(common_speculative_init(s->params, 1));
    if (s->guesser) {
        rn_ctx.speculative = std::move(s);
    }
}

void rn_speculative_begin(rn_llama_context & rn_ctx) {
    if (!rn_ctx.speculative) {
        return;
    }
    // With an empty text first: the n-gram kind stops the app when its text changes in the middle.
    common_speculative_begin(rn_ctx.speculative->guesser.get(), 0, {});
    common_speculative_begin(rn_ctx.speculative->guesser.get(), 0, rn_ctx.kv_tokens);
}

void rn_speculative_read(rn_llama_context & rn_ctx, const common_batch & batch) {
    llama_context * ctx = rn_ctx.speculative ? rn_ctx.speculative->mtp_ctx() : nullptr;
    if (!ctx || batch.size() == 0) {
        return;
    }
    // What it holds from here on are guesses, or a text that was taken back since.
    const llama_memory_t mem   = llama_get_memory(ctx);
    const llama_pos      first = batch.tokens.front().pos[0];
    if (!llama_memory_seq_rm(mem, 0, first, -1) || llama_memory_seq_pos_max(mem, 0) != first - 1) {
        llama_memory_clear(mem, false);
    }
    if (!common_speculative_process(rn_ctx.speculative->guesser.get(), batch)) {
        llama_memory_clear(mem, false);
    }
}

llama_tokens rn_speculative_guess(rn_llama_context & rn_ctx, llama_token token, llama_pos n_past, int n_max) {
    llama_tokens guess;
    // Only when the list describes the cache, see rn_llama_context::kv_tokens.
    if (!rn_ctx.speculative || n_max <= 0 || rn_ctx.kv_tokens.size() != static_cast<size_t>(n_past)) {
        return guess;
    }
    if (rn_ctx.kv_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS) {
        n_max = std::min(n_max, static_cast<int>(llama_n_rs_seq(rn_ctx.ctx)));
    }
    if (llama_context * ctx = rn_ctx.speculative->mtp_ctx()) { // it still holds the last guess where that was wrong
        llama_memory_seq_rm(llama_get_memory(ctx), 0, n_past, -1);
    }
    common_speculative * guesser = rn_ctx.speculative->guesser.get();
    auto & request = common_speculative_get_draft_params(guesser, 0);
    request          = {};
    request.drafting = true;
    request.n_max    = n_max;
    request.pos0     = n_past;
    request.id_last  = token;
    request.prompt   = &rn_ctx.kv_tokens;
    request.result   = &guess;
    common_speculative_draft(guesser);

    guess.resize(std::min(guess.size(), static_cast<size_t>(n_max)));
    for (size_t i = 0; i < guess.size(); i++) {
        if (rn_is_media(guess[i]) || guess[i] == LLAMA_TOKEN_NULL) { // a picture earlier in the chat
            guess.resize(i);
        } else if (llama_vocab_is_eog(rn_ctx.vocab, guess[i])) {
            guess.resize(i + 1);
        }
    }
    return guess;
}

} // namespace facebook::react
