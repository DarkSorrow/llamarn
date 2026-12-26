#pragma once

#include "rn-llama.h"

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "speculative.h"
#pragma GCC diagnostic pop

#include <memory>
#include <string>

namespace facebook::react {

// Writes several tokens per step: guesses the next ones cheaply, reads them all in one decode and keeps the
// right ones. The text stays what the model would have written. llama.cpp makes the guesses, two kinds together:
// - n-gram copies what followed the same words earlier in the conversation. Works with every model.
// - MTP is a small extra part of some model files that guesses ordinary sentences. Asked when n-gram has nothing.

// The `speculative` option of initLlama. Off unless the app asks. n-gram against one token at a time on phones, Qwen3.5
// 0.8B and 2B: tool calls and answers from their results are 1 to 30 % faster, but being able to take back a guess
// costs these models the same at every step, so other text is 2 to 5 % slower on a CPU (Pixel 9, Galaxy M32) and up to
// 6 % on Metal and the NPU, on an iPhone 12 with 2B 12 %. MTP runs the big output layer for each guess: not faster than
// n-gram, and other text is 20 % slower or more.
struct rn_speculative_request {
    bool ngram = false;
    bool mtp   = false;
    int  n_max = 0; // longest guess, 0 = the best one for each kind
};

// Before the model is loaded: the kinds this file can use, and how many outputs the context has to make room for.
// llama.cpp keeps room for a whole batch of them unless told, 460 MB with the vocabulary of Qwen3.5.
void rn_request_speculative(common_params & params, const rn_speculative_request & request);

struct rn_speculative {
    common_params_speculative params;
    common_speculative_init_result_ptr mtp; // the second context, only with MTP
    common_threadpools threads;             // of that context
    common_speculative_ptr guesser;

    llama_context * mtp_ctx() const { return params.draft.ctx_dft; }
};

// After the load. Leaves rn_ctx.speculative empty when nothing was asked for, or when the memory of the model
// cannot take back a wrong guess. Needs rn_ctx.kv_seq_rm_type.
void rn_start_speculative(rn_llama_context & rn_ctx, common_params & params);

// Before a reply, and after the context was shifted: the guesses are made from rn_ctx.kv_tokens from now on.
void rn_speculative_begin(rn_llama_context & rn_ctx);

// After every decode of the model, with the same batch: MTP reads along. Never fails: with a gap in what it has
// read it goes on from there, and only guesses a little worse.
void rn_speculative_read(rn_llama_context & rn_ctx, const common_batch & batch);

// What may follow `token`, which is about to be decoded at n_past: n_max tokens at most, often none.
llama_tokens rn_speculative_guess(rn_llama_context & rn_ctx, llama_token token, llama_pos n_past, int n_max);

} // namespace facebook::react
