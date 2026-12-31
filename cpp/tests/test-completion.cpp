#include "fixtures.h"
#include "rn-device.h"
#include "rn-kv.h"
#include "rn-test.h"

#include <atomic>
#include <cstring>

#include <set>
#include <thread>

using namespace facebook::react;

static std::unique_ptr<rn_test_model> load_or_skip(int n_ctx = 2048, int n_batch = 512, int chunk_size = 128) {
    auto m = rn_test_load_model(n_ctx, n_batch, chunk_size);
    if (!m) {
        RN_SKIP("RN_TEST_MODEL not set");
    }
    return m;
}

static CompletionOptions greedy(int n_predict) {
    CompletionOptions o;
    o.n_predict   = n_predict;
    o.temperature = 0.0f;
    o.top_k       = 1;
    o.seed        = 42;
    return o;
}

static const auto no_stream = [](const rn_stream_chunk &, bool) { return true; };

static CompletionOptions chat(std::vector<std::pair<std::string, std::string>> msgs, int n_predict) {
    CompletionOptions o = greedy(n_predict);
    o.messages = json::array();
    for (size_t i = 0; i < msgs.size(); i++) {
        o.messages.push_back({ { "role", msgs[i].first }, { "content", msgs[i].second } });
    }
    return o;
}

static std::string long_prompt(int sentences) {
    std::string s;
    for (int i = 0; i < sentences; i++) {
        s += "Sentence number " + std::to_string(i) + " talks about rivers, mountains and the sea. ";
    }
    return s + "In one word, the topic of all these sentences is";
}

static std::string chat_content(const CompletionResult & r) {
    return r.chat_response["choices"][0]["message"].value("content", std::string());
}

// The token list describes the cache: as many tokens as seq 0 has positions.
static bool kv_in_sync(rn_llama_context * rn) {
    const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(rn->ctx), 0);
    return static_cast<size_t>(pos_max + 1) == rn->kv_tokens.size();
}

RN_TEST(completion_short_prompt) {
    auto m = load_or_skip();
    auto o = greedy(8);
    o.prompt = "The capital of France is";
    auto r = run_completion(m->rn.get(), o, no_stream);
    RN_CHECK(r.success);
    RN_CHECK(r.n_predicted_tokens > 0);
    RN_CHECK(!r.content.empty());
}

RN_TEST(completion_long_prompt_over_n_batch) {
    auto m = load_or_skip(2048, 64, 128);
    auto o = greedy(4);
    o.prompt = long_prompt(20);
    auto r = run_completion(m->rn.get(), o, no_stream);
    RN_CHECK(r.success);
    RN_CHECK(r.n_prompt_tokens > 64);
}

// llama.cpp does not promise identical logits across batch sizes (tools/server/README.md,
// cache_prompt): the CPU backend picks kernels by batch shape (BLAS / repack from 32 tokens up,
// quantized dot products below). Measured at b12780: one 141-token batch vs chunks of 8 moves
// the last logits by up to ~0.5 on Qwen3.5 and SmolLM2, which flips a greedy token on some models.
// So the exact check uses two chunk sizes on the same kernel path. It still covers the loop:
// positions, the last-token logits flag, and many llama_process calls per prompt.
RN_TEST(completion_chunk_size_invariant) {
    auto m = load_or_skip();
    auto o = greedy(12);
    o.prompt = long_prompt(10);

    m->rn->params.chunk_size = 8;
    auto a = run_completion(m->rn.get(), o, no_stream);
    m->rn->params.chunk_size = 16;
    auto b = run_completion(m->rn.get(), o, no_stream);
    RN_CHECK(a.success && b.success);
    RN_CHECK_EQ(a.content, b.content);
    RN_CHECK_EQ(a.n_prompt_tokens, b.n_prompt_tokens);
}

// Across kernel paths (8 vs one 512 chunk) only the token count is exact. timings.prompt_n is
// llama_perf n_p_eval, which upstream counts per sync (llama-context.cpp FIXME): the first
// generated token can land in it, so it may read one above the prompt length.
RN_TEST(completion_chunk_size_encodes_every_token) {
    auto m = load_or_skip();
    auto o = greedy(4);
    o.prompt = long_prompt(10);

    m->rn->params.chunk_size = 8;
    auto a = run_completion(m->rn.get(), o, no_stream);
    m->rn->params.chunk_size = 512;
    auto b = run_completion(m->rn.get(), o, no_stream);
    RN_CHECK(a.success && b.success);
    RN_CHECK_EQ(a.n_prompt_tokens, b.n_prompt_tokens);
    for (const auto * r : { &a, &b }) {
        const int over = r->timings.prompt_n - static_cast<int>(r->n_prompt_tokens);
        RN_CHECK(over == 0 || over == 1);
        RN_CHECK(r->n_predicted_tokens > 0);
    }
}

RN_TEST(completion_abort_then_rerun_matches_fresh) {
    auto m = load_or_skip();
    auto o = greedy(12);
    o.prompt = "Write a short poem about the sea:";

    auto fresh = run_completion(m->rn.get(), o, no_stream);
    RN_CHECK(fresh.success);

    // A stop nearly always comes in the middle of a step. The app then has what was written so far, and may use it.
    auto * rn = m->rn.get();
    std::string streamed;
    int n = 0;
    auto stopped = run_completion(rn, o, [&](const rn_stream_chunk & c, bool) {
        streamed += c.text;
        if (++n == 3) {
            rn->abort_generation = true;
        }
        return true;
    });
    RN_CHECK(stopped.success);
    RN_CHECK(!stopped.stopped_by_length);
    RN_CHECK(!stopped.content.empty());
    RN_CHECK_EQ(stopped.content, streamed);
    RN_CHECK_EQ(fresh.content.compare(0, stopped.content.size(), stopped.content), 0);
    RN_CHECK(stopped.n_predicted_tokens >= 3 && stopped.n_predicted_tokens < 12);
    RN_CHECK_EQ(stopped.tokens.size(), static_cast<size_t>(stopped.n_predicted_tokens));
    RN_CHECK(kv_in_sync(rn));

    // abort before ingest
    rn->abort_generation = true;
    auto aborted_ingest = run_completion(rn, o, no_stream);
    RN_CHECK(!aborted_ingest.success);
    RN_CHECK_EQ(aborted_ingest.error_msg, std::string("Generation aborted"));

    rn->abort_generation = false;
    auto rerun = run_completion(rn, o, no_stream);
    RN_CHECK(rerun.success);
    RN_CHECK_EQ(rerun.content, fresh.content);
}

RN_TEST(completion_context_full_shift_or_stop) {
    auto m = load_or_skip(256, 64, 64);
    auto o = greedy(400);
    o.ignore_eos = true;
    o.prompt = "Count from one to one thousand: one, two, three,";
    auto r = run_completion(m->rn.get(), o, no_stream);
    RN_CHECK(r.success);
    RN_CHECK(r.n_prompt_tokens + r.n_predicted_tokens <= 256 || r.context_shifted);
}

RN_TEST(chat_kv_reuse_matches_full_encode) {
    auto m = load_or_skip();
    auto * rn = m->rn.get();
    // One-word answers. Cut-off thinking leaves two next words almost equally likely, and then how the
    // prompt was split into batches decides, without any cache.
    rn->params.default_template_kwargs["enable_thinking"] = "false";

    auto t1 = chat({ { "system", "You are terse." }, { "user", "Name a fruit." } }, 16);
    auto r1 = run_chat_completion(rn, t1, no_stream);
    RN_CHECK(r1.success);
    RN_CHECK(!rn->kv_tokens.empty());
    RN_CHECK(kv_in_sync(rn));

    auto t2 = chat({ { "system", "You are terse." },
                     { "user", "Name a fruit." },
                     { "assistant", chat_content(r1) },
                     { "user", "Name a color." } }, 16);
    auto reused = run_chat_completion(rn, t2, no_stream);
    RN_CHECK(reused.success);

    t2.reset_kv_cache = true;
    auto full = run_chat_completion(rn, t2, no_stream);
    RN_CHECK(full.success);
    RN_CHECK_EQ(chat_content(reused), chat_content(full));
}

RN_TEST(chat_abort_keeps_matched_prefix) {
    auto m = load_or_skip();
    auto * rn = m->rn.get();

    auto t1 = chat({ { "system", "You are terse." }, { "user", "Name a fruit." } }, 16);
    auto r1 = run_chat_completion(rn, t1, no_stream);
    RN_CHECK(r1.success);

    auto t2 = chat({ { "system", "You are terse." },
                     { "user", "Name a fruit." },
                     { "assistant", chat_content(r1) },
                     { "user", "Name a color." } }, 16);
    auto aborted = run_chat_completion(rn, t2, [rn](const rn_stream_chunk &, bool) {
        rn->abort_generation = true;
        return true;
    });
    RN_CHECK(aborted.success);
    RN_CHECK(aborted.n_predicted_tokens >= 1);
    RN_CHECK(!aborted.content.empty());
    // The cache keeps what was decoded before the abort, and the list says exactly that.
    RN_CHECK(kv_in_sync(rn));
    rn->abort_generation = false;

    auto rerun = run_chat_completion(rn, t2, no_stream);
    RN_CHECK(rerun.success);

    // The same two turns without the stop. Not a cold read of the second one: that reads the reply in one piece,
    // and rounding then decides between two words that are as good as each other.
    t1.reset_kv_cache = true;
    RN_CHECK(run_chat_completion(rn, t1, no_stream).success);
    auto without = run_chat_completion(rn, t2, no_stream);
    RN_CHECK(without.success);
    RN_CHECK_EQ(chat_content(rerun), chat_content(without));
}

// Same tools, kwargs and system prompt as example/src/ModelChatTestScreen.tsx in tools mode.
static json example_tools() {
    return json::parse(R"json([
      {"type": "function", "function": {
        "name": "get_weather",
        "description": "Gets the current weather information for a specific city",
        "parameters": {"type": "object", "properties": {
          "location": {"type": "string", "description": "The city name for which to get weather information"},
          "unit": {"type": "string", "enum": ["celsius", "fahrenheit"], "description": "The unit of temperature to use (default: celsius)"}
        }, "required": ["location"]}}},
      {"type": "function", "function": {
        "name": "get_location",
        "description": "Gets the user's current location",
        "parameters": {"type": "object", "properties": {}, "required": []}}}
    ])json");
}

static void set_init_kwargs(rn_llama_context * rn) {
    auto & kw = rn->params.default_template_kwargs;
    // Same kwargs do_init_llama sets: enable_thinking is the only template variable.
    kw["enable_thinking"] = "false";
    rn->params.parallel_tool_calls = false;
}

RN_TEST(chat_tools_reach_the_prompt) {
    auto m = load_or_skip(4096);
    auto * rn = m->rn.get();
    set_init_kwargs(rn);

    common_chat_templates_inputs inputs;
    inputs.messages = common_chat_msgs_parse_oaicompat(common_json::parse(R"([
      {"role": "system", "content": "You are a helpful AI assistant with access to tools."},
      {"role": "user", "content": "What is the weather in Paris?"}
    ])"));
    inputs.add_generation_prompt = true;
    inputs.use_jinja             = true;
    inputs.chat_template_kwargs  = rn->params.default_template_kwargs;
    inputs.enable_thinking       = false;
    inputs.tools                 = common_chat_tools_parse_oaicompat(common_json::parse(example_tools().dump()));
    inputs.parallel_tool_calls   = true;
    inputs.tool_choice           = common_chat_tool_choice_parse_oaicompat("auto", inputs.tools);

    auto session = rn_make_chat_session(rn, inputs);
    RN_CHECK(inputs.use_jinja);
    RN_CHECK(!inputs.force_pure_content);
    RN_CHECK(session.prompt().str().find("get_weather") != std::string::npos);
}

RN_TEST(chat_tool_call_end_to_end) {
    auto m = load_or_skip(4096);
    auto * rn = m->rn.get();
    set_init_kwargs(rn);

    auto o = chat({ { "system", "You are a helpful AI assistant with access to tools. Use tools only when necessary." },
                    { "user", "What is the weather in Paris?" } }, 256);
    o.tools       = example_tools();
    o.tool_choice = "auto";
    auto r = run_chat_completion(rn, o, no_stream);
    RN_CHECK(r.success);
    const auto & choice = r.chat_response["choices"][0];
    if (choice["finish_reason"] != "tool_calls") {
        throw rn_test_failure("no tool call: " + choice.dump());
    }
    RN_CHECK_EQ(choice["message"]["tool_calls"][0]["function"]["name"].get<std::string>(), std::string("get_weather"));
}

RN_TEST(chat_tool_call_example_settings) {
    auto m = load_or_skip(4096, 128, 32);
    if (strstr(getenv("RN_TEST_MODEL"), "Qwen3-0.6B")) {
        RN_SKIP("this model writes text before a tool call, and does not stop");
    }
    auto * rn = m->rn.get();
    set_init_kwargs(rn);
    std::string last_id;
    int n_without = 0;

    for (int run = 0; run < 3; run++) {
        CompletionOptions o;
        o.messages = json::parse(R"json([
          {"id": "s", "role": "system", "content": "You are a helpful AI assistant with access to tools. Use tools only when necessary.\n\nRules:\n1. For weather information: Use the get_weather tool\n2. For location information: Use the get_location tool\n3. For general questions: Answer directly without tools\n4. Only call tools when necessary to answer the user's specific question\n5. Don't make multiple tool calls for the same information\n6. Keep responses concise and helpful"},
          {"id": "u", "role": "user", "content": "What's the weather in Paris?"}
        ])json");
        o.temperature       = 0.6f;
        o.top_p             = 0.95f;
        o.top_k             = 20;
        o.min_p             = 0.05f;
        o.repeat_penalty    = 1.0f;
        o.repeat_last_n     = 512;
        o.presence_penalty  = 0.0f;
        o.n_predict         = 2048;
        o.stop              = { "</s>", "<|im_end|>", "<|eot_id|>", "<|eom_id|>" };
        o.tools             = example_tools();
        o.tool_choice       = "auto";
        o.reset_kv_cache    = true;
        auto r = run_chat_completion(rn, o, no_stream);
        RN_CHECK(r.success);
        const auto & choice = r.chat_response["choices"][0];
        if (choice["finish_reason"] != "tool_calls") {
            // At this temperature a small model now and then answers without the tool.
            RN_CHECK(++n_without < 2);
            continue;
        }
        // Few models write an id, and an app needs one for the result. Mistral's templates want nine letters or digits.
        const std::string id = choice["message"]["tool_calls"][0].value("id", "");
        RN_CHECK_EQ(id.size(), (size_t) 9);
        RN_CHECK(std::all_of(id.begin(), id.end(), [](unsigned char c) { return std::isalnum(c); }));
        RN_CHECK(id != last_id);
        last_id = id;
    }
}

static std::string cleared_reason(const CompletionResult & r) {
    return r.chat_response.at("kv_cleared_reason").get<std::string>();
}

static bool fail_seq_rm(void *, llama_pos, llama_pos) {
    return false;
}

RN_TEST(chat_result_reports_a_prefix_hit) {
    auto m = load_or_skip();
    auto * rn = m->rn.get();

    auto first = chat({ { "system", "You are terse." }, { "user", "Name a fruit." } }, 8);
    auto r1 = run_chat_completion(rn, first, no_stream);
    RN_CHECK(r1.success);
    RN_CHECK(r1.chat_response.contains("timings"));
    RN_CHECK(r1.chat_response["timings"].contains("prompt_n"));
    RN_CHECK_EQ(cleared_reason(r1), std::string("no_prefix"));
    RN_CHECK(r1.timings.prompt_n + 1 >= r1.n_prompt_tokens);

    first.temperature = 0.8f;
    auto reused = run_chat_completion(rn, first, no_stream);
    RN_CHECK(reused.success);
    RN_CHECK(reused.chat_response["usage"]["prompt_tokens"].get<int>() == reused.n_prompt_tokens);
    const std::string why = cleared_reason(reused);
    // Temperature is not a cache key. none means the suffix was dropped. Anything else re-encodes the prompt.
    if (why == "none") {
        RN_CHECK(reused.timings.prompt_n < reused.n_prompt_tokens);
    } else {
        RN_CHECK(reused.timings.prompt_n + 1 >= reused.n_prompt_tokens);
    }

    auto with_tools = first;
    with_tools.tools = example_tools();
    auto missed = run_chat_completion(rn, with_tools, no_stream);
    RN_CHECK(missed.success);
    RN_CHECK(missed.timings.prompt_n * 2 > missed.n_prompt_tokens); // the tools stand at the start
}

// An agent's instructions: long, and the same on every turn and in every conversation.
static std::string agent_system() {
    std::string s = "You are terse.\n";
    for (int i = 0; i < 25; i++) {
        s += "Rule " + std::to_string(i) + ": name your source and stay short.\n";
    }
    return s;
}

// LFM3 has both a state and a sliding window. After going back the window holds the same words in another order, and the
// last digits of the sums change: by 0.3 at most, reading the text in other pieces changes them by 0.4.
static bool window_and_state(const rn_llama_context * rn) {
    return rn->kv_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_PART && llama_model_n_swa(rn->model) > 0;
}

static bool same_scores(const rn_llama_context * rn, const std::vector<float> & a, const std::vector<float> & b) {
    return window_and_state(rn) ? std::equal(a.begin(), a.end(), b.begin(), b.end(), [](float x, float y) { return std::abs(x - y) < 0.5f; }) : a == b;
}

// The same request on an empty cache gives the same reply, and read everything.
static void check_like_cold(rn_llama_context * rn, CompletionOptions o, const CompletionResult & reused, int max_read) {
    RN_CHECK(reused.success);
    RN_CHECK(kv_in_sync(rn));
    RN_CHECK_EQ(cleared_reason(reused), std::string("none"));
    RN_CHECK(reused.timings.prompt_n <= max_read);
    o.reset_kv_cache = true;
    auto cold = run_chat_completion(rn, o, no_stream);
    RN_CHECK(cold.success);
    RN_CHECK(cold.timings.prompt_n > 250);
    // Llama 3.2 1B wavers between two answers, and the last digits decide.
    if (!strstr(getenv("RN_TEST_MODEL"), "Llama-3.2-1B") && !window_and_state(rn)) {
        RN_CHECK_EQ(chat_content(reused), chat_content(cold));
    }
}

// 'none' blocks the start of a tool call. A sentence about it goes into the newest message, and only where that costs
// little, so the question and the results of the tools are not read again.
RN_TEST(chat_tool_choice_none_reads_only_what_is_new) {
    auto m = load_or_skip(4096);
    auto * rn = m->rn.get();
    rn->params.default_template_kwargs["enable_thinking"] = "false";
    std::string question = "What is the weather in Paris?";
    for (int i = 0; i < 20; i++) {
        question += " I am asking for trip number " + std::to_string(i) + ".";
    }
    auto o = chat({ { "system", agent_system() }, { "user", question } }, 1);
    o.tools = example_tools();
    RN_CHECK(run_chat_completion(rn, o, no_stream).success);

    // The model wants the tool and has no result, the hardest case.
    o.n_predict   = 48;
    o.tool_choice = "none";
    const auto wanted = run_chat_completion(rn, o, no_stream);
    // As after a tool round.
    o.messages.push_back({ { "role", "assistant" }, { "content", "" }, { "tool_calls", json::array({ { { "id", "abc123def" }, { "type", "function" },
        { "function", { { "name", "get_weather" }, { "arguments", R"({"city":"Paris"})" } } } } }) } });
    o.messages.push_back({ { "role", "tool" }, { "tool_call_id", "abc123def" }, { "content", "18 degrees and sunny" } });
    const auto answer = run_chat_completion(rn, o, no_stream);
    // The next question, tools allowed again.
    o.messages.push_back({ { "role", "assistant" }, { "content", chat_content(answer) } });
    o.messages.push_back({ { "role", "user" }, { "content", "Thank you. Is that warm?" } });
    o.tool_choice = "auto";
    const auto next = run_chat_completion(rn, o, no_stream);
    printf("     read %d, %d and %d of %d\n     wanted: %s\n     answer: %s\n", wanted.timings.prompt_n, answer.timings.prompt_n,
        next.timings.prompt_n, next.n_prompt_tokens, chat_content(wanted).c_str(), chat_content(answer).c_str());
    RN_CHECK(wanted.timings.prompt_n < 100); // the question alone is 200
    RN_CHECK(answer.timings.prompt_n < 100);
    // Qwen3.5 also drops the thinking mark of the turn before and reads that turn again (preserve_reasoning).
    RN_CHECK(next.success && next.timings.prompt_n < (strstr(getenv("RN_TEST_MODEL"), "Qwen3.5") ? 300 : 100));

    for (const auto & r : { wanted, answer }) {
        RN_CHECK(r.success);
        const std::string text = chat_content(r);
        RN_CHECK(r.chat_response["choices"][0]["message"].value("tool_calls", json::array()).empty());
        RN_CHECK(!text.empty());
        // Llama 3.2 1B writes the call as text whatever the prompt says.
        for (const char * start : { "<tool_call>", "<|tool_call", "<function", "{\"name\"" }) {
            RN_CHECK(strstr(getenv("RN_TEST_MODEL"), "Llama-3.2-1B") || text.find(start) == std::string::npos);
        }
    }
    RN_CHECK(strstr(getenv("RN_TEST_MODEL"), "Llama-3.2-1B") || chat_content(answer).find("18") != std::string::npos);
}

// With thinking off the reply starts after an empty thought. LFM3 sometimes opened a second one, which the user then read.
RN_TEST(chat_thinking_off_stays_off) {
    auto m = load_or_skip(4096);
    auto * rn = m->rn.get();
    rn->params.default_template_kwargs["enable_thinking"] = "false";
    std::vector<llama_token> marks;
    for (const char * mark : { "<think>", "</think>" }) {
        const auto tokens = common_tokenize(rn->vocab, mark, false, true);
        if (tokens.size() == 1) {
            marks.push_back(tokens[0]);
        }
    }
    if (marks.empty()) {
        RN_SKIP("this model has no tokens for thinking");
    }
    // It has no tool for this request, and there is a little chance in each word.
    int found = 0;
    for (int seed = 1; seed <= 12; seed++) {
        auto o = chat({ { "system", "You are the assistant of a small company's app. Use a tool when the answer is in the company's data, and never guess such data." },
            { "user", "Does Clara Moreau have an unpaid invoice?" }, { "assistant", "Yes, invoice 2033 of 183 EUR is unpaid." },
            { "user", "Write her a short, friendly message in French about that invoice." } }, 24);
        o.tools       = example_tools();
        o.temperature = 1.0f;
        o.top_k       = 40;
        o.seed        = seed;
        const auto r = run_chat_completion(rn, o, no_stream);
        RN_CHECK(r.success);
        for (size_t i = r.n_prompt_tokens; i < rn->kv_tokens.size(); i++) {
            found += std::find(marks.begin(), marks.end(), rn->kv_tokens[i]) != marks.end();
        }
    }
    printf("     thinking marks in the replies: %d\n", found);
    RN_CHECK_EQ(found, 0);
}

RN_TEST(chat_tool_choice_none_keeps_system_and_tools) {
    auto m = load_or_skip(4096);
    auto * rn = m->rn.get();
    rn->params.default_template_kwargs["enable_thinking"] = "false";
    auto o = chat({ { "system", agent_system() }, { "user", "What is the weather in Paris?" } }, 16);
    o.tools = example_tools();
    const auto call = run_chat_completion(rn, o, no_stream);
    RN_CHECK(call.success);

    o.tool_choice = "none";
    const auto answer = run_chat_completion(rn, o, no_stream);
    printf("     read %d of %d: %s\n", answer.timings.prompt_n, answer.n_prompt_tokens, chat_content(answer).c_str());
    RN_CHECK(answer.chat_response["choices"][0]["message"].value("tool_calls", json::array()).empty());
    check_like_cold(rn, o, answer, 60);
}

RN_TEST(chat_prompt_id_change_clears) {
    auto m = load_or_skip();
    auto * rn = m->rn.get();
    auto first = chat({ { "user", "Name a fruit." } }, 4);
    first.prompt_id = "prompt-a";
    auto r1 = run_chat_completion(rn, first, no_stream);
    RN_CHECK(r1.success);

    first.prompt_id = "prompt-b";
    auto r2 = run_chat_completion(rn, first, no_stream);
    RN_CHECK(r2.success);
    RN_CHECK_EQ(cleared_reason(r2), std::string("prompt_id"));
}

RN_TEST(chat_missing_ids_report_no_prefix) {
    auto m = load_or_skip();
    CompletionOptions o = greedy(4);
    o.messages = json::array({ { { "role", "user" }, { "content", "Name a fruit." } } });
    auto r = run_chat_completion(m->rn.get(), o, no_stream);
    RN_CHECK(r.success);
    RN_CHECK_EQ(cleared_reason(r), std::string("no_prefix"));
    RN_CHECK(r.timings.prompt_n + 1 >= r.n_prompt_tokens);
}

RN_TEST(chat_seq_rm_failure_is_visible) {
    auto m = load_or_skip();
    auto * rn = m->rn.get();
    // A single user message is a prefix the template can render, so the suffix drop is actually attempted.
    auto first = chat({ { "user", "Name a fruit." } }, 4);
    auto r1 = run_chat_completion(rn, first, no_stream);
    RN_CHECK(r1.success);
    RN_CHECK(!rn->kv_tokens.empty());

    rn->kv_seq_rm = fail_seq_rm;
    auto second = chat({ { "user", "Name a fruit." }, { "user", "Name a color." } }, 4);
    auto r2 = run_chat_completion(rn, second, no_stream);
    RN_CHECK(r2.success);
    RN_CHECK_EQ(cleared_reason(r2), std::string("seq_rm"));
    RN_CHECK(r2.timings.prompt_n + 1 >= r2.n_prompt_tokens);
}

RN_TEST(chat_shift_keeps_the_first_message) {
    auto m = load_or_skip(96, 64, 64);
    auto * rn = m->rn.get();
    if (!llama_memory_can_shift(llama_get_memory(rn->ctx))) {
        RN_SKIP("memory cannot shift");
    }

    auto seeded = chat({ { "system", "You are terse." }, { "user", "Say hi." } }, 4);
    auto seed = run_chat_completion(rn, seeded, no_stream);
    RN_CHECK(seed.success);

    auto filling = chat({
        { "system", "You are terse." },
        { "user", "Say hi." },
        { "assistant", chat_content(seed) },
        { "user", "Keep talking about rivers and mountains." },
    }, -1);
    filling.ignore_eos = true;
    // llama.cpp rounds n_ctx up to a multiple of 256 (llama-context.cpp), so budget from the
    // real window: enough tokens to fill it once and force one shift.
    const int budget = static_cast<int>(llama_n_ctx(rn->ctx)) + 16;
    int generated = 0;
    auto shifted = run_chat_completion(rn, filling, [&](const rn_stream_chunk &, bool done) {
        if (done) return true;
        return ++generated < budget;
    });
    RN_CHECK(shifted.success);
    RN_CHECK(shifted.context_shifted);
    RN_CHECK(shifted.chat_response["context_shifted"].get<bool>());
    // The system message's boundary, not half the window
    RN_CHECK(shifted.shift_n_keep > 0);
    RN_CHECK(shifted.shift_n_keep < static_cast<int>(llama_n_ctx(rn->ctx)) / 2);
    // The list shifted with the cache
    RN_CHECK(kv_in_sync(rn));

    auto follow = chat({ { "system", "You are terse." }, { "user", "Name one sea." } }, 4);
    auto hit = run_chat_completion(rn, follow, no_stream);
    RN_CHECK(hit.success);
    RN_CHECK_EQ(cleared_reason(hit), std::string("none"));
    RN_CHECK(hit.timings.prompt_n < hit.n_prompt_tokens);
    RN_CHECK(hit.timings.prompt_n <= hit.n_prompt_tokens - shifted.shift_n_keep + 8);
}

RN_TEST(chat_shift_without_ids_keeps_half_the_context) {
    auto m = load_or_skip(96, 64, 64);
    auto * rn = m->rn.get();
    if (!llama_memory_can_shift(llama_get_memory(rn->ctx))) {
        RN_SKIP("memory cannot shift");
    }
    CompletionOptions o = greedy(-1);
    o.ignore_eos = true;
    o.messages = json::array({ { { "role", "user" }, { "content", "Count upward." } } });
    CompletionOptions probe = o;
    probe.n_predict = 1;
    const auto unshifted = run_chat_completion(rn, probe, no_stream);
    RN_CHECK(unshifted.success);
    // Real window, not the requested 96: llama.cpp rounds n_ctx up to a multiple of 256.
    const int budget = static_cast<int>(llama_n_ctx(rn->ctx)) + 16;
    int generated = 0;
    auto r = run_chat_completion(rn, o, [&](const rn_stream_chunk &, bool done) {
        if (done) return true;
        return ++generated < budget;
    });
    RN_CHECK(r.success);
    RN_CHECK(r.context_shifted);
    // A shift that outgrows the prompt used to throw here (prompt_tokens resize underflow).
    // usage.prompt_tokens stays the full rendered prompt after a shift.
    RN_CHECK_EQ(r.n_prompt_tokens, unshifted.n_prompt_tokens);
    RN_CHECK(r.n_predicted_tokens > static_cast<int>(llama_n_ctx(rn->ctx)) - static_cast<int>(r.n_prompt_tokens));
    const int expected = rn_shift_n_keep(0, llama_n_ctx(rn->ctx), -1, llama_vocab_get_add_bos(rn->vocab));
    RN_CHECK_EQ(r.shift_n_keep, expected);
}

RN_TEST(chat_n_keep_negative_stops_without_a_shift) {
    auto m = load_or_skip(96, 64, 64);
    auto * rn = m->rn.get();
    if (!llama_memory_can_shift(llama_get_memory(rn->ctx))) {
        RN_SKIP("memory cannot shift");
    }
    auto o = chat({ { "user", "Count upward." } }, -1);
    o.ignore_eos = true;
    o.n_keep = -1;
    auto r = run_chat_completion(rn, o, no_stream);
    RN_CHECK(r.success);
    RN_CHECK(!r.context_shifted);
    RN_CHECK(r.stopped_by_length);
}

RN_TEST(kv_bytes_track_the_evaluated_prompt) {
    auto m = load_or_skip(2048, 512, 128);
    auto * rn = m->rn.get();
    RN_CHECK_EQ((int) llama_n_ctx(rn->ctx), 2048);
    const auto bytes = rn_kv_bytes_per_token(rn->model);
    if (!bytes.has_value()) {
        // Hybrid and MLA models omit the field. init still honored the requested context.
        return;
    }
    RN_CHECK(*bytes > 0);

    auto o = greedy(1);
    o.prompt = "The capital of France is";
    auto r = run_completion(rn, o, no_stream);
    RN_CHECK(r.success);
    RN_CHECK(r.n_prompt_tokens > 0);
    const int64_t expect = *bytes * r.n_prompt_tokens;
    const int64_t state = static_cast<int64_t>(llama_state_get_size(rn->ctx));
    RN_CHECK(state > expect / 4);
    RN_CHECK(state < expect * 4 + (1 << 20));
}

RN_TEST(chat_reasoning_budget_active_follows_the_cap) {
    auto m = load_or_skip();
    auto * rn = m->rn.get();
    try {
        rn->chat_templates = common_chat_templates_init(rn->model, rn_test_template("Qwen3.5-4B.jinja"));
    } catch (const std::exception &) {
        RN_SKIP("thinking template did not load");
    }
    rn->params.reasoning_budget = 128;
    rn->params.default_template_kwargs["enable_thinking"] = "true";

    auto capped = chat({ { "user", "Say hi." } }, 1);
    capped.reasoning_budget = 32;
    auto r = run_chat_completion(rn, capped, no_stream);
    if (!r.success) {
        RN_SKIP(r.error_msg.c_str());
    }
    RN_CHECK(r.chat_response["reasoning_budget_active"].get<bool>());

    capped.reasoning_budget = 64;
    auto hit = run_chat_completion(rn, capped, no_stream);
    RN_CHECK(hit.success);
    RN_CHECK(hit.chat_response["reasoning_budget_active"].get<bool>());
    const std::string why = cleared_reason(hit);
    // The cap is not part of the cache key. Hybrid memory still cannot drop the tail.
    RN_CHECK(why == "none" || why == "seq_rm");
    if (why == "none") {
        RN_CHECK(hit.timings.prompt_n < hit.n_prompt_tokens);
    }

    rn->params.reasoning_budget = 0;
    rn->params.default_template_kwargs["enable_thinking"] = "false";
    capped.reasoning_budget = 32;
    auto off = run_chat_completion(rn, capped, no_stream);
    RN_CHECK(off.success);
    RN_CHECK(!off.chat_response["reasoning_budget_active"].get<bool>());
}

RN_TEST(chat_reasoning_and_content_split) {
    auto m = load_or_skip();
    m->rn->params.reasoning_format = COMMON_REASONING_FORMAT_AUTO;
    auto o = chat({ { "user", "Say hi." } }, 64);
    auto r = run_chat_completion(m->rn.get(), o, no_stream);
    RN_CHECK(r.success);
    const auto & msg = r.chat_response["choices"][0]["message"];
    RN_CHECK(msg.contains("content"));
    RN_CHECK(msg["content"].get<std::string>().find("</think>") == std::string::npos);
}

RN_TEST(chat_tool_choice_named_function) {
    auto m = load_or_skip(4096);
    if (strstr(getenv("RN_TEST_MODEL"), "Qwen3-0.6B")) {
        RN_SKIP("this model writes text before a tool call, and does not stop");
    }
    auto * rn = m->rn.get();
    set_init_kwargs(rn);

    auto o = chat({ { "user", "Tell me something." } }, 256);
    o.tools       = example_tools();
    o.tool_choice = json::parse(R"({"type": "function", "function": {"name": "get_location"}})");
    o.reset_kv_cache = true;
    auto r = run_chat_completion(rn, o, no_stream);
    RN_CHECK(r.success);
    const auto & choice = r.chat_response["choices"][0];
    // The named choice is required mode plus an allowed list. Required mode is enforced for
    // every template. Narrowing the grammar to the one name is up to the template's upstream
    // handler; at b12780 Qwen3.5 keeps every tool in the grammar, so the name is not checked.
    if (choice["finish_reason"] != "tool_calls") {
        throw rn_test_failure("no tool call: " + choice.dump());
    }
}

RN_TEST(chat_tool_choice_unknown_name_is_invalid_param) {
    auto m = load_or_skip(4096);
    auto * rn = m->rn.get();
    set_init_kwargs(rn);

    auto o = chat({ { "user", "Hi" } }, 8);
    o.tools       = example_tools();
    o.tool_choice = json::parse(R"({"type": "function", "function": {"name": "does_not_exist"}})");
    auto r = run_chat_completion(rn, o, no_stream);
    RN_CHECK(!r.success);
    RN_CHECK(r.error_type == RN_ERROR_INVALID_PARAM);
}

RN_TEST(chat_stream_deltas_sum_to_final_message) {
    auto m = load_or_skip();
    auto * rn = m->rn.get();
    rn->params.reasoning_format = COMMON_REASONING_FORMAT_AUTO;
    auto o = chat({ { "user", "Say hi." } }, 64);
    o.stream = true;
    o.reset_kv_cache = true;
    std::string text, content, reasoning;
    int done = 0;
    auto r = run_chat_completion(rn, o, [&](const rn_stream_chunk & c, bool is_done) {
        if (is_done) {
            done++;
            return true;
        }
        text += c.text;
        content += c.content;
        reasoning += c.reasoning_content;
        return true;
    });
    RN_CHECK(r.success);
    RN_CHECK_EQ(done, 1);
    RN_CHECK_EQ(text, r.content);
    const auto & msg = r.chat_response["choices"][0]["message"];
    if (msg.contains("tool_calls")) {
        return;
    }
    RN_CHECK_EQ(content, msg.value("content", std::string()));
    RN_CHECK_EQ(reasoning, msg.value("reasoning_content", std::string()));
}


// Three turns, each sending the previous reply back with reasoning_content, as an app does.
// Qwen3-style templates render that reply differently once a new user message follows; the
// token prefix still reuses the whole history up to that reply.
RN_TEST(chat_multi_turn_reuses_history) {
    auto m = load_or_skip();
    auto * rn = m->rn.get();

    std::vector<std::pair<std::string, std::string>> history = { { "system", "You are terse." }, { "user", "Name a fruit." } };
    auto first = run_chat_completion(rn, chat(history, 12), no_stream);
    RN_CHECK(first.success);
    RN_CHECK(kv_in_sync(rn));
    RN_CHECK_EQ(rn->kv_tokens.size(), static_cast<size_t>(first.n_prompt_tokens + first.n_predicted_tokens));

    CompletionResult previous = first;
    int32_t same_until = first.n_prompt_tokens; // how much of the previous prompt comes back unchanged
    for (const char * next : { "Name a color.", "Name an animal." }) {
        auto turn = chat(history, 12);
        turn.messages.push_back({ { "role", "assistant" }, { "content", chat_content(previous) }, { "reasoning_content", "Short answer." } });
        turn.messages.push_back({ { "role", "user" }, { "content", next } });
        history.push_back({ "assistant", chat_content(previous) });
        history.push_back({ "user", next });

        auto r = run_chat_completion(rn, turn, no_stream);
        RN_CHECK(r.success);
        RN_CHECK(kv_in_sync(rn));
        const std::string why = cleared_reason(r);
        RN_CHECK_EQ(why, std::string("none"));
        // Everything before the previous question is reused.
        RN_CHECK(r.timings.prompt_n <= r.n_prompt_tokens - (same_until - 16));
        // LFM2.5-VL writes the thought of the last reply, and leaves it out a turn later: the prompt then changes at that reply.
        const bool wrote_thought = common_detokenize(rn->ctx, rn->kv_tokens, true).find("Short answer.") != std::string::npos;
        same_until = wrote_thought ? previous.n_prompt_tokens : r.n_prompt_tokens;
        previous   = r;
    }
}

// With thinking off, Qwen3.5 ends the prompt with an empty think block and leaves it out once the turn is
// history. So the previous prompt is never a prefix of the next one, and its memory cannot be rolled back.
RN_TEST(chat_follow_up_reads_only_the_last_turn) {
    auto m = load_or_skip();
    auto * rn = m->rn.get();
    rn->params.default_template_kwargs["enable_thinking"] = "false"; // what initLlama sets by default
    std::vector<std::pair<std::string, std::string>> history = { { "system", agent_system() }, { "user", "Name a fruit." } };
    auto r = run_chat_completion(rn, chat(history, 8), no_stream);
    RN_CHECK(r.success);
    for (const char * next : { "What color is snow?", "What is the capital of France?" }) { // one clear answer each
        history.push_back({ "assistant", chat_content(r) });
        history.push_back({ "user", next });
        r = run_chat_completion(rn, chat(history, 8), no_stream);
        const auto reused = r;
        check_like_cold(rn, chat(history, 8), reused, 60);
    }
}

// Going back to a snapshot loses nothing: the same request gives the same numbers to the last bit. (Two runs
// that split the prompt into other batches differ a little, with or without a cache.)
RN_TEST(chat_snapshot_restores_exactly) {
    auto m = rn_test_load_model(1024, 128, 128, [](rn_common_params & p) {
        if (rn_find_gpu()) {
            p.devices      = { rn_find_gpu(), nullptr };
            p.n_gpu_layers = -1;
        }
    });
    if (!m) {
        RN_SKIP("RN_TEST_MODEL not set");
    }
    auto * rn = m->rn.get();
    if (rn->kv_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_PART) {
        RN_SKIP("this memory goes back without snapshots");
    }
    const auto o = chat({ { "system", agent_system() }, { "user", "Name a fruit." } }, 4);
    const auto logits = [&] {
        const float * l = llama_get_logits_ith(rn->ctx, -1);
        return std::vector<float>(l, l + llama_vocab_n_tokens(rn->vocab));
    };
    auto cold = run_chat_completion(rn, o, no_stream);
    RN_CHECK(cold.success);
    const auto expected = logits();
    for (int i = 0; i < 2; i++) {
        auto again = run_chat_completion(rn, o, no_stream);
        RN_CHECK(again.success);
        RN_CHECK(again.timings.prompt_n < 30);
        RN_CHECK(same_scores(rn, logits(), expected));
    }
}

// Stopping a reply must not make the next message read the whole conversation again.
RN_TEST(chat_stop_keeps_the_conversation) {
    auto m = load_or_skip();
    auto * rn = m->rn.get();
    rn->params.default_template_kwargs["enable_thinking"] = "false";
    std::vector<std::pair<std::string, std::string>> history = { { "system", agent_system() }, { "user", "Write a poem about the sea." } };
    const auto stopped = run_chat_completion(rn, chat(history, 64), [rn](const rn_stream_chunk &, bool) {
        rn->abort_generation = true;
        return true;
    });
    RN_CHECK(stopped.success);
    RN_CHECK(kv_in_sync(rn));
    rn->abort_generation = false;
    history.push_back({ "assistant", "The sea" });
    history.push_back({ "user", "Name a color." });
    check_like_cold(rn, chat(history, 8), run_chat_completion(rn, chat(history, 8), no_stream), 60);
}

// A reply that ends in the middle of a thought: the user must not read the thought as the answer.
RN_TEST(chat_ends_inside_a_thought) {
    auto m = load_or_skip();
    auto * rn = m->rn.get();
    rn->params.default_template_kwargs["enable_thinking"] = "true";
    rn->params.reasoning_format = COMMON_REASONING_FORMAT_AUTO; // as in an app
    const auto o = chat({ { "user", "What is 17 * 23?" } }, 200);
    const auto whole = run_chat_completion(rn, o, no_stream);
    RN_CHECK(whole.success);
    if (!whole.chat_response["choices"][0]["message"].contains("reasoning_content")) {
        RN_SKIP("this model does not think");
    }
    const auto check = [&](const CompletionResult & r) {
        RN_CHECK(r.success);
        const auto & message = r.chat_response["choices"][0]["message"];
        printf("     %s\n", message.dump().c_str());
        RN_CHECK_EQ(message["content"].get<std::string>(), std::string());
        RN_CHECK(!message["reasoning_content"].get<std::string>().empty());
        RN_CHECK(message["reasoning_content"].get<std::string>().find('<') == std::string::npos);
    };
    int n = 0;
    const auto stopped = run_chat_completion(rn, o, [&](const rn_stream_chunk &, bool) {
        if (++n == 6) {
            rn->abort_generation = true;
        }
        return true;
    });
    rn->abort_generation = false;
    check(stopped);
    auto shorter = o;
    shorter.n_predict = 6;
    check(run_chat_completion(rn, shorter, no_stream));
}

// A reply that ends in the middle of a tool call, by a stop or by max_tokens, must not give the app half a call to run.
RN_TEST(chat_ends_inside_a_tool_call) {
    auto m = load_or_skip();
    auto * rn = m->rn.get();
    rn->params.default_template_kwargs["enable_thinking"] = "false";
    auto o = chat({ { "system", "Use the tool." }, { "user", "Create a task to water the plants in the kitchen tomorrow at nine." } }, 120);
    o.tools = json::parse(R"json([{"type": "function", "function": {"name": "create_task", "description": "Create a task",
        "parameters": {"type": "object", "properties": {"title": {"type": "string"}, "due": {"type": "string"}}, "required": ["title", "due"]}}}])json");
    const auto whole = run_chat_completion(rn, o, no_stream);
    RN_CHECK(whole.success);
    if (!whole.chat_response["choices"][0]["message"].contains("tool_calls")) {
        RN_SKIP("this model does not call the tool");
    }
    const std::string call = whole.chat_response["choices"][0]["message"]["tool_calls"][0]["function"].dump();
    int n_whole = 0;
    const auto check = [&](const CompletionResult & r, const char * reason) {
        RN_CHECK(r.success);
        const auto & choice  = r.chat_response["choices"][0];
        const auto & message = choice["message"];
        if (message.contains("tool_calls")) {
            RN_CHECK_EQ(message["tool_calls"][0]["function"].dump(), call);
            RN_CHECK_EQ(choice["finish_reason"].get<std::string>(), std::string("tool_calls"));
            n_whole++;
            return;
        }
        RN_CHECK_EQ(choice["finish_reason"].get<std::string>(), std::string(reason));
        RN_CHECK(message["content"].get<std::string>().find("create_task") == std::string::npos);
    };
    for (int at = 1; at < whole.n_predicted_tokens; at++) {
        int n = 0;
        std::string shown;
        const auto stopped = run_chat_completion(rn, o, [&](const rn_stream_chunk & c, bool) {
            shown += c.content;
            if (++n == at) {
                rn->abort_generation = true;
            }
            return true;
        });
        rn->abort_generation = false;
        check(stopped, "stop");
        RN_CHECK(shown.find("create_task") == std::string::npos);
        auto shorter = o;
        shorter.n_predict = at;
        check(run_chat_completion(rn, shorter, no_stream), "length");
    }
    printf("     %d tokens, %d of the replies had the whole call\n", whole.n_predicted_tokens, n_whole);
}

// An app reads the instructions and the history ahead of the question. When the question comes while that runs, the app
// stops it, and what was read so far counts.
RN_TEST(chat_preparation_stopped_keeps_what_was_read) {
    auto m = load_or_skip(4096);
    auto * rn = m->rn.get();
    rn->params.default_template_kwargs["enable_thinking"] = "false";
    std::string system = agent_system();
    system += system + system;
    const auto ahead = chat({ { "system", system }, { "user", "Hi" } }, 1), asked = chat({ { "system", system }, { "user", "Name a color." } }, 8);

    rn->kv_tokens.reserve(4096); // the other thread looks at its size, so it must not move
    std::atomic<bool> running{ true };
    std::thread app([&] {
        while (running && rn->kv_tokens.size() < 300) {
            std::this_thread::yield();
        }
        rn->abort_generation = true;
    });
    const auto stopped = run_chat_completion(rn, ahead, no_stream);
    running = false;
    app.join();
    rn->abort_generation = false;
    const int read = static_cast<int>(rn->kv_tokens.size());
    const auto answer = run_chat_completion(rn, asked, no_stream);
    printf("     %d read before the stop, then %d of %d\n", read, answer.timings.prompt_n, answer.n_prompt_tokens);
    RN_CHECK(!stopped.success);
    RN_CHECK(read >= 300 && read < answer.n_prompt_tokens);
    RN_CHECK_EQ(answer.timings.prompt_n, answer.n_prompt_tokens - read);
    check_like_cold(rn, asked, answer, answer.n_prompt_tokens - 300);
}

// An agent answers one question in several rounds. Each round adds a tool call and its result, and reads only
// those. The next question then reads the finished turn, not the conversation before it.
RN_TEST(chat_tool_rounds_read_only_what_is_new) {
    auto m = load_or_skip(4096);
    auto * rn = m->rn.get();
    rn->params.default_template_kwargs["enable_thinking"] = "false";
    std::string story;
    for (int i = 0; i < 30; i++) {
        story += "On day " + std::to_string(i) + " the weather was fine and nothing happened. ";
    }
    auto o = chat({ { "system", agent_system() }, { "user", story }, { "assistant", "Noted." },
                    { "user", "Compare the weather in Paris and in Rome. " + story } }, 8);
    o.tools = json::parse(R"json([{"type": "function", "function": {"name": "get_weather", "description": "Weather of a city",
        "parameters": {"type": "object", "properties": {"location": {"type": "string"}}, "required": ["location"]}}}])json");
    RN_CHECK(run_chat_completion(rn, o, no_stream).success);

    for (const char * city : { "Paris", "Rome" }) {
        o.messages.push_back({ { "role", "assistant" }, { "content", "" }, { "reasoning_content", "" }, { "tool_calls", json::array({
            { { "id", city }, { "type", "function" }, { "function", { { "name", "get_weather" }, { "arguments", json{ { "location", city } }.dump() } } } } }) } });
        o.messages.push_back({ { "role", "tool" }, { "tool_call_id", city }, { "name", "get_weather" }, { "content", "{\"temperature\":21}" } });
        const auto r = run_chat_completion(rn, o, no_stream);
        printf("     round read %d of %d\n", r.timings.prompt_n, r.n_prompt_tokens);
        check_like_cold(rn, o, r, 100);
    }

    // check_like_cold read all of it at once, so the checkpoints come from that call.
    o.messages.push_back({ { "role", "assistant" }, { "content", "Both have 21 degrees." }, { "reasoning_content", "" } });
    o.messages.push_back({ { "role", "user" }, { "content", "Name a color." } });
    const auto next = run_chat_completion(rn, o, no_stream);
    printf("     next question read %d of %d\n", next.timings.prompt_n, next.n_prompt_tokens);
    check_like_cold(rn, o, next, 700);
    RN_CHECK(next.timings.prompt_n < next.n_prompt_tokens / 2);
}

// A chat that goes on from its cache every turn, against its prompt read from scratch by another model. Where a
// prompt is cut into pieces changes the last digits (see completion_chunk_size_invariant), and a small model may
// then word an answer differently. With the same cuts nothing may differ, however long the chat gets.
RN_TEST(chat_long_reuse_is_exact) {
    auto a = load_or_skip(), b = load_or_skip();
    auto * chatting = a->rn.get();
    auto * reading  = b->rn.get();
    if (chatting->kv_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_PART) {
        RN_SKIP("this memory can go back into the middle of a piece, so the cuts are never the same");
    }
    chatting->params.default_template_kwargs["enable_thinking"] = "false";
    const int chunk = chatting->params.chunk_size;
    const auto logits = [](rn_llama_context * rn) {
        const float * l = llama_get_logits_ith(rn->ctx, -1);
        return std::vector<float>(l, l + llama_vocab_n_tokens(rn->vocab));
    };
    std::vector<std::pair<std::string, std::string>> history = { { "system", agent_system() } };
    std::set<int> cuts; // where the pieces of what is in the cache end
    int written_from = 0;
    for (const char * question : { "Hi, my name is Omar.", "Name a fruit.", "What is my name?", "Name a river.", "Why is the sky blue?" }) {
        history.push_back({ "user", question });
        const auto r = run_chat_completion(chatting, chat(history, 1), no_stream);
        RN_CHECK(r.success);
        const auto kept_logits = logits(chatting);
        const std::vector<llama_token> tokens = chatting->kv_tokens; // the prompt, and the word written after it
        const int n = r.n_prompt_tokens, kept = std::max(0, n - r.timings.prompt_n);
        RN_CHECK(history.size() == 2 || kept > 0);

        cuts.erase(cuts.upper_bound(kept), cuts.end());
        cuts.insert(kept);
        for (int at = written_from; at < kept; at++) {
            cuts.insert(at); // of the last reply that stayed, each word was read by itself
        }
        for (int at = kept; at < n; ) {
            int end = std::min(at + chunk, n);
            for (const auto & c : chatting->kv_checkpoints) {
                if (c.n_tokens > at) {
                    end = std::min(end, static_cast<int>(c.n_tokens));
                }
            }
            cuts.insert(at = end);
        }
        llama_memory_clear(llama_get_memory(reading->ctx), true);
        common_batch batch(reading->ctx);
        for (int at = 0; at < static_cast<int>(tokens.size()); ) {
            const auto next = cuts.upper_bound(at);
            const int  end  = next == cuts.end() ? static_cast<int>(tokens.size()) : *next;
            batch.clear();
            for (int i = at; i < end; i++) {
                batch.add(tokens[i], i, 0, i + 1 == static_cast<int>(tokens.size()));
            }
            RN_CHECK_EQ(llama_process(reading->ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()), 0);
            at = end;
        }
        RN_CHECK(same_scores(reading, logits(reading), kept_logits));

        const auto reply = run_chat_completion(chatting, chat(history, 24), no_stream);
        history.push_back({ "assistant", chat_content(reply) });
        written_from = n;
    }
}

RN_TEST(chat_new_conversation_keeps_the_instructions) {
    auto m = load_or_skip();
    auto * rn = m->rn.get();
    std::vector<std::pair<std::string, std::string>> history = { { "system", agent_system() }, { "user", "Name a fruit." } };
    auto r = run_chat_completion(rn, chat(history, 8), no_stream);
    history.push_back({ "assistant", chat_content(r) });
    history.push_back({ "user", "Name a color." });
    RN_CHECK(run_chat_completion(rn, chat(history, 8), no_stream).success);

    const auto fresh = chat({ { "system", agent_system() }, { "user", "Name a river in Europe." } }, 8);
    check_like_cold(rn, fresh, run_chat_completion(rn, fresh, no_stream), 60);

    // Other instructions share nothing worth keeping, and must not meet an old snapshot.
    const auto other = chat({ { "system", "Always answer in French. " + agent_system() }, { "user", "Name a river in Europe." } }, 8);
    auto r1 = run_chat_completion(rn, other, no_stream);
    auto cold = other;
    cold.reset_kv_cache = true;
    RN_CHECK_EQ(chat_content(r1), chat_content(run_chat_completion(rn, cold, no_stream)));
}

RN_TEST(chat_edit_earlier_message_reencodes_from_the_edit) {
    auto m = load_or_skip();
    auto * rn = m->rn.get();

    auto t1 = chat({ { "system", "You are terse." }, { "user", "Name a fruit." } }, 8);
    auto r1 = run_chat_completion(rn, t1, no_stream);
    RN_CHECK(r1.success);

    // The user message changed: only the system part is reused.
    auto t2 = chat({ { "system", "You are terse." }, { "user", "Name a river in Europe." } }, 8);
    auto r2 = run_chat_completion(rn, t2, no_stream);
    RN_CHECK(r2.success);
    RN_CHECK(kv_in_sync(rn));
    RN_CHECK_EQ(cleared_reason(r2), std::string("none"));
    RN_CHECK(r2.timings.prompt_n < r2.n_prompt_tokens);

    t2.reset_kv_cache = true;
    auto cold = run_chat_completion(rn, t2, no_stream);
    RN_CHECK(cold.success);
    RN_CHECK_EQ(cleared_reason(cold), std::string("reset"));
    // The reuse encoded strictly less than the cold run
    RN_CHECK(r2.timings.prompt_n < cold.timings.prompt_n);
}

RN_TEST(chat_kv_tokens_follow_a_shift) {
    auto m = load_or_skip(96, 64, 64);
    auto * rn = m->rn.get();
    if (!llama_memory_can_shift(llama_get_memory(rn->ctx))) {
        RN_SKIP("memory cannot shift");
    }
    CompletionOptions o = greedy(-1);
    o.ignore_eos = true;
    o.messages = json::array({ { { "role", "user" }, { "content", "Count upward." } } });
    const int budget = static_cast<int>(llama_n_ctx(rn->ctx)) + 16;
    int generated = 0;
    auto r = run_chat_completion(rn, o, [&](const rn_stream_chunk &, bool done) {
        if (done) return true;
        return ++generated < budget;
    });
    RN_CHECK(r.success);
    RN_CHECK(r.context_shifted);
    RN_CHECK(kv_in_sync(rn));

    // The kept head is still this prompt's start: the same request reuses it.
    CompletionOptions again = o;
    again.n_predict = 2;
    auto hit = run_chat_completion(rn, again, no_stream);
    RN_CHECK(hit.success);
    // Without instructions there is no checkpoint for a memory that cannot be rolled back.
    RN_CHECK(cleared_reason(hit) == "none" || rn->kv_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_PART);
    RN_CHECK(kv_in_sync(rn));
}

// Each checkpoint cuts the prompt. A graphics processor reads a piece of a few tokens slowly, so there a checkpoint
// has to save more than that.
RN_TEST(chat_checkpoints_are_not_close_together) {
    auto m = load_or_skip();
    auto * rn = m->rn.get();
    if (rn->kv_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_PART) {
        RN_SKIP("this memory goes back without checkpoints");
    }
    const auto places = [&](const std::string & question) {
        auto o = chat({ { "system", agent_system() }, { "user", question } }, 2);
        o.reset_kv_cache = true;
        RN_CHECK(run_chat_completion(rn, o, no_stream).success);
        return rn->kv_checkpoints.size();
    };
    RN_CHECK_EQ(places("Name a fruit."), (size_t) 1); // the question
    std::string list = "Which of these is a fruit?";
    for (int i = 0; i < 40; i++) {
        list += " Chair, apple, lamp.";
    }
    RN_CHECK_EQ(places(list), (size_t) 2); // and the header of the reply
}
