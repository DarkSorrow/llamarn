// Writing several tokens per step (rn-speculative.h). RN_TEST_MODEL with and without the MTP part: run both.
#include "fixtures.h"
#include "rn-device.h"
#include "rn-kv.h"
#include "rn-speculative.h"
#include "rn-test.h"

#include <algorithm>
#include <cmath>

using namespace facebook::react;

namespace {

const auto no_stream = [](const rn_stream_chunk &, bool) { return true; };

// n_max 0 and both kinds off = one token at a time.
std::unique_ptr<rn_test_model> load(bool ngram, bool mtp, int n_ctx = 4096, int n_max = 0) {
    auto m = rn_test_load_model(n_ctx, 512, 128, [&](rn_common_params & p) {
        rn_speculative_request request;
        request.ngram = ngram;
        request.mtp   = mtp;
        request.n_max = n_max;
        rn_request_speculative(p, request);
    });
    if (!m) {
        RN_SKIP("RN_TEST_MODEL not set");
    }
    m->rn->params.default_template_kwargs["enable_thinking"] = "false";
    return m;
}

bool file_has_mtp() {
    const char * path = getenv("RN_TEST_MODEL");
    return path && !common_speculative_types_from_gguf(path).empty();
}

bool uses(const rn_llama_context & rn, common_speculative_type type) {
    const auto & types = rn.speculative->params.types;
    return std::find(types.begin(), types.end(), type) != types.end();
}

CompletionOptions ask(const std::string & question, int n_predict) {
    CompletionOptions o;
    o.n_predict   = n_predict;
    o.temperature = 0.0f;
    o.top_k       = 1;
    o.seed        = 42;
    o.messages    = json::array({ { { "role", "system" }, { "content", "You are a helpful assistant." } },
                                  { { "role", "user" }, { "content", question } } });
    return o;
}

const std::string LIST = "INV-2041 Clara Weiss 1,250.00 EUR open\nINV-2042 Tom Baker 89.90 EUR paid\n"
                         "INV-2043 Lena Hoffmann 4,300.00 EUR open\nINV-2044 Marc Dupont 612.50 EUR paid\n";
const std::string COPY   = "Repeat this list exactly, word for word, and nothing else:\n" + LIST;
const std::string EXPLAIN = "Explain in four sentences why the sky is blue.";

std::string content(const CompletionResult & r) {
    return r.chat_response["choices"][0]["message"].value("content", std::string());
}

bool kv_in_sync(const rn_llama_context & rn) {
    return static_cast<size_t>(llama_memory_seq_pos_max(llama_get_memory(rn.ctx), 0) + 1) == rn.kv_tokens.size();
}

} // namespace

RN_TEST(speculative_kinds_follow_the_file) {
    auto off = load(false, false);
    RN_CHECK(!off->rn->speculative);
    RN_CHECK_EQ(run_chat_completion(off->rn.get(), ask("Name a fruit.", 4), no_stream).n_guessed, -1);
    off.reset();

    auto both = load(true, true);
    RN_CHECK(both->rn->speculative);
    RN_CHECK(uses(*both->rn, COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K));
    RN_CHECK_EQ(both->rn->speculative->mtp_ctx() != nullptr, file_has_mtp());
    both.reset();

    // Asking for a part the file does not have is not an error: the model writes one token at a time.
    auto mtp = load(false, true);
    RN_CHECK_EQ(mtp->rn->speculative != nullptr, file_has_mtp());
}

RN_TEST(speculative_only_when_asked) {
    const auto kinds = [](rn_speculative_request request) {
        rn_common_params p;
        const char * path = getenv("RN_TEST_MODEL");
        p.model.path = path ? path : "";
        rn_request_speculative(p, request);
        const auto & types = p.speculative.types;
        const auto has = [&](common_speculative_type type) { return std::find(types.begin(), types.end(), type) != types.end(); };
        return std::pair(has(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K), has(COMMON_SPECULATIVE_TYPE_DRAFT_MTP));
    };
    RN_CHECK(kinds({}) == std::pair(false, false));
    RN_CHECK(kinds({ .ngram = true }) == std::pair(true, false));
    RN_CHECK(kinds({ .ngram = true, .mtp = true }) == std::pair(true, file_has_mtp()));
}

RN_TEST(speculative_room_for_outputs) {
    rn_common_params p;
    const char * path = getenv("RN_TEST_MODEL");
    p.model.path = path ? path : "";
    rn_speculative_request off;
    off.ngram = off.mtp = false;
    rn_request_speculative(p, off);
    RN_CHECK_EQ(p.n_outputs_max, 1);
    rn_speculative_request five;
    five.ngram = true;
    five.mtp   = false;
    five.n_max = 5;
    rn_request_speculative(p, five);
    RN_CHECK_EQ(p.n_outputs_max, 6);
    p = {};
    p.embedding = true; // every token has an output
    rn_request_speculative(p, five);
    RN_CHECK_EQ(p.n_outputs_max, 0);
}

// Guesses change the speed, not the text. Where two words are as good as each other, rounding may choose between
// them, because several tokens in one decode take other kernels. Only then the texts may part.
static void same_text(rn_llama_context * guessing, rn_llama_context * plain, const CompletionOptions & o, int min_right) {
    const auto a = run_chat_completion(guessing, o, no_stream);
    RN_CHECK(a.success);
    RN_CHECK(kv_in_sync(*guessing));
    const auto b = run_chat_completion(plain, o, no_stream);
    RN_CHECK(b.success);
    printf("     %d tokens, guessed %d, right %d\n", a.n_predicted_tokens, a.n_guessed, a.n_guessed_right);
    RN_CHECK(a.n_guessed_right >= min_right);
    size_t i = 0;
    while (i < a.tokens.size() && i < b.tokens.size() && a.tokens[i] == b.tokens[i]) {
        i++;
    }
    if (i == a.tokens.size() && i == b.tokens.size()) {
        return;
    }
    // Read everything before the difference again, without guesses, and compare the scores of the two words.
    RN_CHECK(i < a.tokens.size() && i < b.tokens.size());
    auto again = o;
    again.n_predict = static_cast<int>(i);
    const auto r = run_chat_completion(plain, again, no_stream);
    RN_CHECK(r.success);
    const float * logits = llama_get_logits_ith(plain->ctx, -1);
    const float gap = std::fabs(logits[a.tokens[i]] - logits[b.tokens[i]]);
    printf("     the texts part at token %zu, scores %.3f apart\n", i, gap);
    RN_CHECK(gap < 0.5f);
}

RN_TEST(speculative_text_stays_the_same) {
    auto plain = load(false, false);
    {
        auto ngram = load(true, false);
        same_text(ngram->rn.get(), plain->rn.get(), ask(COPY, 160), 30);
        same_text(ngram->rn.get(), plain->rn.get(), ask(EXPLAIN, 120), 0);
    }
    if (file_has_mtp()) {
        auto mtp = load(false, true);
        same_text(mtp->rn.get(), plain->rn.get(), ask(COPY, 160), 30);
        same_text(mtp->rn.get(), plain->rn.get(), ask(EXPLAIN, 120), 20);
        auto both = load(true, true);
        same_text(both->rn.get(), plain->rn.get(), ask(COPY, 160), 30);
        same_text(both->rn.get(), plain->rn.get(), ask(EXPLAIN, 120), 20);
    }
}

// The end of a reply can lie anywhere inside a guess.
RN_TEST(speculative_limits_inside_a_guess) {
    auto m = load(true, true);
    auto * rn = m->rn.get();
    const auto full = run_chat_completion(rn, ask(COPY, 160), no_stream);
    RN_CHECK(full.success && full.n_guessed_right > 0);
    const std::string text = content(full);
    for (int n = 40; n < 52; n++) {
        const auto r = run_chat_completion(rn, ask(COPY, n), no_stream);
        RN_CHECK(r.success);
        RN_CHECK_EQ(r.n_predicted_tokens, n);
        RN_CHECK_EQ(r.tokens.size(), static_cast<size_t>(n));
        RN_CHECK(kv_in_sync(*rn));
        RN_CHECK_EQ(text.compare(0, content(r).size(), content(r)), 0);
    }
    for (const char * stop : { "Hoffmann", "4,300", " open\nINV-2044", "Dupont 612" }) {
        auto o = ask(COPY, 160);
        o.stop = { stop };
        std::string streamed;
        const auto r = run_chat_completion(rn, o, [&](const rn_stream_chunk & c, bool) { streamed += c.text; return true; });
        RN_CHECK(r.success);
        RN_CHECK(kv_in_sync(*rn));
        RN_CHECK_EQ(content(r), text.substr(0, text.find(stop)));
        RN_CHECK_EQ(streamed, r.content);
    }
}

RN_TEST(speculative_tool_call) {
    auto m = load(true, true), p = load(false, false);
    auto o = ask("What is the weather in Paris, in celsius?", 200);
    o.tools = json::parse(R"json([{"type": "function", "function": {"name": "get_weather", "description": "Weather of a city",
        "parameters": {"type": "object", "properties": {"location": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
        "required": ["location"]}}}])json");
    const auto a = run_chat_completion(m->rn.get(), o, no_stream), b = run_chat_completion(p->rn.get(), o, no_stream);
    RN_CHECK(a.success && b.success);
    printf("     %d tokens, guessed %d, right %d\n", a.n_predicted_tokens, a.n_guessed, a.n_guessed_right);
    // Without the IDs of the calls, which are random.
    const auto message = [](const CompletionResult & r) {
        json all = r.chat_response["choices"][0]["message"];
        if (all.contains("tool_calls")) for (auto & call : all["tool_calls"]) {
            call.erase("id");
        }
        return all;
    };
    RN_CHECK_EQ(message(a).dump(), message(b).dump());
    if (!message(b).contains("tool_calls")) {
        RN_SKIP("this model does not call the tool, only the text was compared");
    }
    RN_CHECK_EQ(message(a)["tool_calls"][0]["function"]["name"].get<std::string>(), std::string("get_weather"));
}

// The next question still reads only itself, also after a reply that was stopped in the middle of a guess.
RN_TEST(speculative_conversation_reads_only_what_is_new) {
    auto m = load(true, true), p = load(false, false);
    auto * rn = m->rn.get();
    rn->params.default_template_kwargs["preserve_reasoning"]    = "true";
    p->rn->params.default_template_kwargs["preserve_reasoning"] = "true";
    auto o = ask(COPY, 160);
    CompletionResult r;
    for (const std::string next : { "Which of them are open? Copy their lines.", "Write the paid ones again.", "" }) {
        const llama_tokens had = rn->kv_tokens, had_plain = p->rn->kv_tokens;
        r = run_chat_completion(rn, o, no_stream);
        RN_CHECK(r.success);
        RN_CHECK(kv_in_sync(*rn));
        const auto plain = run_chat_completion(p->rn.get(), o, no_stream);
        RN_CHECK_EQ(content(r), content(plain));
        const auto n_new = [](const CompletionResult & reply, const llama_tokens & before, const llama_tokens & now) {
            return reply.n_prompt_tokens - static_cast<int>(std::mismatch(before.begin(), before.end(), now.begin(), now.end()).first - before.begin());
        };
        const int n = n_new(r, had, rn->kv_tokens), n_plain = n_new(plain, had_plain, p->rn->kv_tokens);
        printf("     read %d of %d new ones, without guesses %d of %d\n", r.timings.prompt_n, n, plain.timings.prompt_n, n_plain);
        RN_CHECK(n <= n_plain); // one less when the last guess of a reply was right
        // More than the new ones when the memory goes back to a snapshot. llama.cpp counts a piece of one token as writing,
        // so the number without guesses can be one too low.
        RN_CHECK(r.timings.prompt_n <= std::max(n, plain.timings.prompt_n));
        o.messages.push_back({ { "role", "assistant" }, { "content", content(r) }, { "reasoning_content", "" } });
        o.messages.push_back({ { "role", "user" }, { "content", next } });
    }
    printf("     read %d of %d\n", r.timings.prompt_n, r.n_prompt_tokens);
    RN_CHECK(r.timings.prompt_n < r.n_prompt_tokens / 2);

    o.messages.erase(o.messages.size() - 1);
    o.messages.push_back({ { "role", "user" }, { "content", COPY } });
    for (int stop_after : { 5, 23, 24, 25, 26 }) {
        int n = 0;
        const auto stopped = run_chat_completion(rn, o, [&](const rn_stream_chunk &, bool) {
            if (++n == stop_after) {
                rn->abort_generation = true;
            }
            return true;
        });
        RN_CHECK(stopped.success);
        RN_CHECK(kv_in_sync(*rn));
        rn->abort_generation = false;
    }
    const auto after = run_chat_completion(rn, o, no_stream);
    RN_CHECK(after.success);
    RN_CHECK(kv_in_sync(*rn));
    RN_CHECK(after.timings.prompt_n < after.n_prompt_tokens / 2);
    RN_CHECK(content(after).find("INV-2043 Lena Hoffmann 4,300.00 EUR open") != std::string::npos);
}

// A full context: the reply ends there, or older text makes room.
RN_TEST(speculative_full_context) {
    auto m = load(true, true, 512);
    auto o = ask("Write the numbers from 1 to 500, one per line.", -1);
    o.ignore_eos = true;
    int n = 0;
    const auto r = run_chat_completion(m->rn.get(), o, [&](const rn_stream_chunk &, bool) { return ++n < 1200; });
    RN_CHECK(r.success);
    RN_CHECK(kv_in_sync(*m->rn));
    RN_CHECK(r.n_predicted_tokens > 300);
}

RN_TEST(speculative_times_add_up) {
    auto m = load(true, true);
    const auto r = run_chat_completion(m->rn.get(), ask(COPY, 160), no_stream);
    RN_CHECK(r.success);
    RN_CHECK_EQ(r.timings.predicted_n, r.n_predicted_tokens);
    RN_CHECK(r.timings.predicted_ms > 0);
    RN_CHECK(r.timings.prompt_n >= r.n_prompt_tokens && r.timings.prompt_n <= r.n_prompt_tokens + 1);
}

// Reads a text into an empty memory, `piece` tokens at a time and its last n_reply `width` at a time, and returns the scores after it.
static std::vector<float> scores_after(rn_llama_context & rn, const llama_tokens & text, size_t n_reply, size_t width, size_t piece) {
    llama_memory_clear(llama_get_memory(rn.ctx), true);
    rn.forget_kv();
    for (size_t at = 0; at < text.size();) {
        const bool   prompt = at < text.size() - n_reply;
        const size_t n      = prompt ? std::min(piece, text.size() - n_reply - at) : std::min(width, text.size() - at);
        common_batch batch(rn.ctx);
        for (size_t i = 0; i < n; i++) {
            batch.add(text[at + i], static_cast<llama_pos>(at + i), 0, at + i + 1 == text.size());
        }
        RN_CHECK_EQ(llama_process(rn.ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()), 0);
        at += n;
    }
    const float * scores = llama_get_logits_ith(rn.ctx, -1);
    return { scores, scores + llama_vocab_n_tokens(rn.vocab) };
}

// A wrong guess must be gone from both memories before the next one, or llama.cpp refuses the next one.
RN_TEST(speculative_goes_on_after_a_wrong_guess) {
    auto m = load(true, true);
    CompletionResult r;
    const std::string log = rn_test_stderr([&] { r = run_chat_completion(m->rn.get(), ask(EXPLAIN, 80), no_stream); });
    RN_CHECK(r.success);
    printf("     guessed %d, right %d\n", r.n_guessed, r.n_guessed_right);
    RN_CHECK(!file_has_mtp() || r.n_guessed > r.n_guessed_right); // some were wrong
    RN_CHECK(log.find("inconsistent") == std::string::npos && log.find("failed") == std::string::npos);
}

// Reading the same text in other portions moves the scores a little, with and without guesses. Where words are equally
// likely, that can choose another one. Anything more would be a mistake in how the guesses are handled.
RN_TEST(speculative_other_words_only_by_rounding) {
    constexpr float PENALTY = 1.05f;
    constexpr int   PENALTY_LAST = 64;
    auto m = load(true, true), p = load(false, false);
    const json tools = json::parse(R"json([
        {"type": "function", "function": {"name": "get_order", "description": "Get one order by its number: status, customer, carrier and delivery date.",
         "parameters": {"type": "object", "properties": {"order_id": {"type": "integer", "description": "The order number"}}, "required": ["order_id"]}}},
        {"type": "function", "function": {"name": "create_task", "description": "Create a task for the user.",
         "parameters": {"type": "object", "properties": {"title": {"type": "string"}, "due": {"type": "string"}}, "required": ["title", "due"]}}}])json");
    const std::string order = R"({"order_id":4512,"status":"in transit","customer":{"name":"Clara Moreau","phone":"+33 4 55 01 42 88","city":"Lyon"},"carrier":"NordPost","expected_delivery":"2026-12-28"})";
    json messages = json::array({ { { "role", "system" }, { "content", "You are the assistant of a small lamp shop. Use a tool when the answer is in the data of the shop. Answer in short sentences." } } });
    int n_other = 0;
    for (const char * question : { "Where is my order 4512, and who is it for?", "Create a task to call Clara Moreau at +33 4 55 01 42 88 on Monday at 9.",
                                   "Write a short, friendly message in French to that customer about the delivery.",
                                   "Explain in three sentences how a warm light helps to sell furniture." }) {
        messages.push_back({ { "role", "user" }, { "content", question } });
        const auto reply = [&](rn_llama_context & rn) {
            rn.params.default_template_kwargs["preserve_reasoning"] = "true";
            auto o = ask("", 160);
            o.repeat_penalty = PENALTY;
            o.repeat_last_n  = PENALTY_LAST;
            o.messages       = messages;
            o.tools          = tools;
            return run_chat_completion(&rn, o, no_stream);
        };
        const auto a = reply(*m->rn), b = reply(*p->rn);
        RN_CHECK(a.success && b.success);
        const llama_tokens with = m->rn->kv_tokens, without = p->rn->kv_tokens;
        const auto [x, y] = std::mismatch(with.begin(), with.end(), without.begin(), without.end());
        if (x != with.end() && y != without.end()) {
            n_other++;
            const llama_tokens same(with.begin(), x);
            const auto n_reply = same.size() - static_cast<size_t>(b.n_prompt_tokens);
            float low = 1e9f, high = -1e9f; // how much more likely the word without guesses is
            // The first word of a reply depends on how its prompt was cut, a later one also on how many words were read at once.
            for (const auto & [width, piece] : std::initializer_list<std::pair<size_t, size_t>>{ { 1, 64 }, { 2, 64 }, { 3, 64 }, { 4, 64 }, { 64, 64 }, { 1, 1 }, { 1, 16 }, { 1, 100 }, { 1, 256 } }) {
                const auto scores = scores_after(*p->rn, same, n_reply, width, piece);
                const auto score  = [&](llama_token token) { // as the sampler sees it, with the penalty below
                    const auto last = same.end() - static_cast<std::ptrdiff_t>(std::min<size_t>(same.size(), PENALTY_LAST));
                    if (std::find(last, same.end(), token) == same.end()) return scores[token];
                    return scores[token] > 0 ? scores[token] / PENALTY : scores[token] * PENALTY;
                };
                const float gap = score(*y) - score(*x);
                low  = std::min(low, gap);
                high = std::max(high, gap);
            }
            printf("     \"%s\" or \"%s\": between %.3f and %.3f apart, without any guess\n",
                common_token_to_piece(p->rn->vocab, *y).c_str(), common_token_to_piece(p->rn->vocab, *x).c_str(), low, high);
            RN_CHECK(std::min(std::abs(low), std::abs(high)) <= std::max(0.2f, (high - low) * 2));
        }
        messages.push_back(b.chat_response["choices"][0]["message"]);
        if (messages.back().contains("tool_calls")) {
            for (const auto & call : json(messages.back()["tool_calls"])) {
                messages.push_back({ { "role", "tool" }, { "tool_call_id", call["id"] }, { "content", order } });
            }
        }
    }
    printf("     %d of 4 replies chose another word\n", n_other);
}
