#include "fixtures.h"
#include "rn-multimodal.h"
#include "rn-test.h"

#include <cstdlib>
#include <string>
#include <vector>

using namespace facebook::react;

static int count_image_chunks(mtmd_context * ctx, const std::string & path, int copies) {
    const char * marker = mtmd_get_marker(ctx);
    std::string prompt;
    std::vector<mtmd_bitmap *> owned;
    for (int i = 0; i < copies; i++) {
        prompt += marker;
        mtmd_bitmap * bitmap = load_bitmap_from_uri(ctx, path);
        if (!bitmap) {
            for (mtmd_bitmap * b : owned) {
                mtmd_bitmap_free(b);
            }
            return -1;
        }
        owned.push_back(bitmap);
    }

    std::vector<const mtmd_bitmap *> ptrs(owned.begin(), owned.end());
    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    mtmd_input_text text;
    text.text          = prompt.c_str();
    text.text_len      = prompt.size();
    text.add_special   = false;
    text.parse_special = false;
    const int32_t tok = mtmd_tokenize(ctx, chunks, &text, ptrs.data(), ptrs.size());

    int images = 0;
    if (tok == 0) {
        const size_t n = mtmd_input_chunks_size(chunks);
        for (size_t i = 0; i < n; i++) {
            if (mtmd_input_chunk_get_type(mtmd_input_chunks_get(chunks, i)) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
                images++;
            }
        }
    }
    mtmd_input_chunks_free(chunks);
    for (mtmd_bitmap * b : owned) {
        mtmd_bitmap_free(b);
    }
    return tok == 0 ? images : -1;
}

// RN_TEST_IMAGE is for a phone, where the repo is not there.
static std::string number_image() {
    const char * path = getenv("RN_TEST_IMAGE");
    return path ? path : std::string(RN_TEST_ROOT) + "/../../example/assets/number-7.png";
}

RN_TEST(image_number_png_tokenizes) {
    auto m = rn_test_load_vision();
    if (!m) {
        RN_SKIP("RN_TEST_MODEL and RN_TEST_MMPROJ unset");
    }
    const std::string path = number_image();
    RN_CHECK_EQ(count_image_chunks(m->rn->mtmd_ctx.get(), path, 1), 1);
    RN_CHECK_EQ(count_image_chunks(m->rn->mtmd_ctx.get(), path, 2), 2);
}

static CompletionResult ask_about_images(rn_llama_context * rn, int copies) {
    json content = json::array();
    for (int i = 0; i < copies; i++) {
        content.push_back({ { "type", "image_url" }, { "image_url", { { "url", "file://" + number_image() } } } });
    }
    content.push_back({ { "type", "text" }, { "text", "Which number is shown? Answer with the digit only." } });
    CompletionOptions o;
    o.temperature = 0.0f;
    o.top_k       = 1;
    o.n_predict   = 48;
    o.messages    = json::array({ { { "role", "user" }, { "content", content } } });
    return run_chat_completion(rn, o, nullptr);
}

// Two images in a row go through the encoder together, one image alone does not.
RN_TEST(image_chat_reads_the_number) {
    auto m = rn_test_load_vision();
    if (!m) {
        RN_SKIP("RN_TEST_MODEL and RN_TEST_MMPROJ unset");
    }
    m->rn->params.default_template_kwargs["enable_thinking"] = "false";
    int n_ctx_used[2] = {};
    for (const int copies : { 1, 2 }) {
        const auto r = ask_about_images(m->rn.get(), copies);
        RN_CHECK(r.success);
        const std::string reply = r.chat_response["choices"][0]["message"].dump();
        printf("     %d image(s): %.120s\n", copies, reply.c_str());
        RN_CHECK(reply.find('7') != std::string::npos);
        n_ctx_used[copies - 1] = llama_memory_seq_pos_max(llama_get_memory(m->rn->ctx), 0);
    }
    RN_CHECK(n_ctx_used[1] > n_ctx_used[0]);
}

// --- A photo in a conversation, sent as an agent app sends it: instructions and tools first, the photo on the
// current question only, and again in every tool round that answers it.

static const auto no_stream = [](const rn_stream_chunk &, bool) { return true; };

static json text_message(const char * role, const std::string & text) {
    return { { "role", role }, { "content", text } };
}

static json photo_message(const std::string & url, const std::string & text) {
    return { { "role", "user" }, { "content", json::array({
        { { "type", "text" }, { "text", text } },
        { { "type", "image_url" }, { "image_url", { { "url", url } } } },
    }) } };
}

static CompletionOptions agent_chat(const std::vector<json> & messages, int n_predict = 24) {
    std::string rules = "You are terse.\n";
    for (int i = 0; i < 25; i++) {
        rules += "Rule " + std::to_string(i) + ": name your source and stay short.\n";
    }
    CompletionOptions o;
    o.temperature = 0.0f;
    o.top_k       = 1;
    o.seed        = 42;
    o.n_predict   = n_predict;
    o.messages    = json::array({ text_message("system", rules) });
    for (const auto & m : messages) {
        o.messages.push_back(m);
    }
    o.tools = json::parse(R"json([{"type": "function", "function": {"name": "find_record",
        "description": "Finds a record by its number", "parameters": {"type": "object",
        "properties": {"number": {"type": "integer"}}, "required": ["number"]}}}])json");
    return o;
}

static std::vector<json> tool_round(std::vector<json> messages) {
    messages.push_back({ { "role", "assistant" }, { "content", "" }, { "reasoning_content", "" }, { "tool_calls", json::array({
        { { "id", "call_1" }, { "type", "function" }, { "function", { { "name", "find_record" }, { "arguments", "{\"number\":7}" } } } },
    }) } });
    messages.push_back({ { "role", "tool" }, { "tool_call_id", "call_1" }, { "name", "find_record" }, { "content", "{\"name\":\"Blue bicycle\"}" } });
    return messages;
}

static std::string content_of(const CompletionResult & r) {
    return r.chat_response["choices"][0]["message"].dump();
}

// One entry per position, whatever stands there.
static bool kv_in_sync(rn_llama_context * rn) {
    return static_cast<size_t>(llama_memory_seq_pos_max(llama_get_memory(rn->ctx), 0) + 1) == rn->kv_tokens.size();
}

static std::unique_ptr<rn_test_model> vision_or_skip() {
    auto m = rn_test_load_vision();
    if (!m) {
        RN_SKIP("RN_TEST_MODEL and RN_TEST_MMPROJ unset");
    }
    m->rn->params.default_template_kwargs["enable_thinking"] = "false";
    return m;
}

static std::string big_image() {
    return "file://" + std::string(RN_TEST_ROOT) + "/tools/mtmd/test-1.jpeg";
}

// A second model that never saw the conversation, so nothing the first one keeps can help it.
static CompletionResult cold_run(rn_llama_context * rn, CompletionOptions o) {
    o.reset_kv_cache = true;
    return run_chat_completion(rn, o, no_stream);
}

RN_TEST(image_turn_keeps_the_instructions) {
    auto m = vision_or_skip();
    auto * rn = m->rn.get();
    const auto first = run_chat_completion(rn, agent_chat({ text_message("user", "Name a fruit.") }), no_stream);
    RN_CHECK(first.success);

    const auto ask  = agent_chat({ photo_message("file://" + number_image(), "Which number is shown? Answer with the digit only.") });
    const auto warm = run_chat_completion(rn, ask, no_stream);
    RN_CHECK(warm.success);
    RN_CHECK(kv_in_sync(rn));
    RN_CHECK_EQ(warm.kv_cleared_reason, std::string("none"));
    const auto cold = cold_run(rn, ask);
    RN_CHECK(cold.success);
    printf("     read %d of %d, cold %d\n", warm.timings.prompt_n, warm.n_prompt_tokens, cold.timings.prompt_n);
    // Usage counts the whole prompt, timings only what was read.
    RN_CHECK_EQ(warm.n_prompt_tokens, cold.n_prompt_tokens);
    RN_CHECK(cold.timings.prompt_n >= cold.n_prompt_tokens);
    RN_CHECK(warm.timings.prompt_n < cold.timings.prompt_n - 250);
    RN_CHECK_EQ(content_of(warm), content_of(cold));
    RN_CHECK(content_of(warm).find('7') != std::string::npos);
}

RN_TEST(image_is_read_once_in_a_tool_loop) {
    auto m = vision_or_skip();
    auto * rn = m->rn.get();
    const std::vector<json> question = { photo_message(big_image(), "What is this? Look it up.") };
    const auto first = run_chat_completion(rn, agent_chat(question), no_stream);
    RN_CHECK(first.success);
    RN_CHECK(kv_in_sync(rn));

    const auto round = agent_chat(tool_round(question));
    const auto warm  = run_chat_completion(rn, round, no_stream);
    RN_CHECK(warm.success);
    RN_CHECK(kv_in_sync(rn));
    printf("     tool round read %d of %d in %.0f ms\n", warm.timings.prompt_n, warm.n_prompt_tokens, warm.timings.prompt_ms);
    RN_CHECK_EQ(warm.kv_cleared_reason, std::string("none"));
    RN_CHECK(warm.timings.prompt_n < 120);
    const auto cold = cold_run(rn, round);
    printf("     cold       read %d in %.0f ms\n", cold.timings.prompt_n, cold.timings.prompt_ms);
    RN_CHECK_EQ(content_of(warm), content_of(cold));
}

RN_TEST(image_turn_leaves_the_cache_to_the_next_text_turn) {
    auto m = vision_or_skip();
    auto * rn = m->rn.get();
    const auto first = run_chat_completion(rn, agent_chat({ photo_message(big_image(), "What is this?") }), no_stream);
    RN_CHECK(first.success);
    // The app keeps the photo as a line of text once the turn is history.
    const auto next = agent_chat({ text_message("user", "What is this?[image: photo.jpg]"),
                                   text_message("assistant", "A newspaper."),
                                   text_message("user", "Name a color.") });
    const auto warm = run_chat_completion(rn, next, no_stream);
    RN_CHECK(warm.success);
    RN_CHECK(kv_in_sync(rn));
    RN_CHECK_EQ(warm.kv_cleared_reason, std::string("none"));
    printf("     text turn read %d of %d\n", warm.timings.prompt_n, warm.n_prompt_tokens);
    RN_CHECK(warm.timings.prompt_n < warm.n_prompt_tokens - 250);
    RN_CHECK_EQ(content_of(warm), content_of(cold_run(rn, next)));
}

// Same words, same place, same length: only the content of the file tells the pictures apart.
RN_TEST(image_another_picture_is_never_taken_for_the_last) {
    auto m = vision_or_skip();
    auto * rn = m->rn.get();
    const std::string words = "Describe this picture in five words.";
    const auto one = run_chat_completion(rn, agent_chat({ photo_message(big_image(), words) }), no_stream);
    RN_CHECK(one.success);
    const auto other = agent_chat({ photo_message("file://" + number_image(), words) });
    const auto warm  = run_chat_completion(rn, other, no_stream);
    RN_CHECK(warm.success);
    RN_CHECK(kv_in_sync(rn));
    RN_CHECK_EQ(content_of(warm), content_of(cold_run(rn, other)));
    RN_CHECK(content_of(warm) != content_of(one));
}

RN_TEST(image_missing_file_leaves_the_cache_alone) {
    auto m = vision_or_skip();
    auto * rn = m->rn.get();
    const auto ask = agent_chat({ text_message("user", "Name a fruit.") });
    RN_CHECK(run_chat_completion(rn, ask, no_stream).success);
    const auto kept = rn->kv_tokens;
    const auto bad  = run_chat_completion(rn, agent_chat({ photo_message("file:///no/such/photo.jpg", "What is this?") }), no_stream);
    RN_CHECK(!bad.success);
    RN_CHECK(!bad.error_msg.empty());
    RN_CHECK(rn->kv_tokens == kept);
    RN_CHECK(kv_in_sync(rn));
}

RN_TEST(image_stopped_reply_then_again) {
    auto m = vision_or_skip();
    auto * rn = m->rn.get();
    const auto ask = agent_chat({ photo_message("file://" + number_image(), "Which number is shown? Answer with the digit only.") });
    const auto stopped = run_chat_completion(rn, ask, [rn](const rn_stream_chunk &, bool) {
        rn->abort_generation = true;
        return true;
    });
    RN_CHECK(!stopped.success);
    RN_CHECK(kv_in_sync(rn));
    rn->abort_generation = false;
    const auto again = run_chat_completion(rn, ask, no_stream);
    RN_CHECK(again.success);
    RN_CHECK(kv_in_sync(rn));
    printf("     after the stop read %d of %d\n", again.timings.prompt_n, again.n_prompt_tokens);
    RN_CHECK(again.timings.prompt_n < again.n_prompt_tokens - 250);
    RN_CHECK_EQ(content_of(again), content_of(cold_run(rn, ask)));
}
