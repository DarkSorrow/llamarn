#include "fixtures.h"
#include "rn-multimodal.h"
#include "rn-photo.h"
#include "rn-speculative.h"
#include "rn-test.h"

#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

using namespace facebook::react;

static int count_image_chunks(mtmd_context * ctx, const std::string & path, int copies) {
    const char * marker = mtmd_get_marker(ctx);
    std::string prompt;
    std::vector<mtmd_bitmap *> owned;
    for (int i = 0; i < copies; i++) {
        prompt += marker;
        std::string error;
        mtmd_bitmap * bitmap = load_bitmap_from_uri(ctx, path, error);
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
    const int one = count_image_chunks(m->rn->mtmd_ctx.get(), path, 1); // more than one when the model cuts it into tiles
    RN_CHECK(one >= 1);
    RN_CHECK_EQ(count_image_chunks(m->rn->mtmd_ctx.get(), path, 2), 2 * one);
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
    auto m = rn_test_load_vision(0);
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
    auto m = rn_test_load_vision(0);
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
    RN_CHECK_EQ(bad.error_msg, std::string("Failed to load media: file:///no/such/photo.jpg: No such file or directory"));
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
    RN_CHECK(stopped.success);
    RN_CHECK(kv_in_sync(rn));
    rn->abort_generation = false;
    const auto again = run_chat_completion(rn, ask, no_stream);
    RN_CHECK(again.success);
    RN_CHECK(kv_in_sync(rn));
    printf("     after the stop read %d of %d\n", again.timings.prompt_n, again.n_prompt_tokens);
    RN_CHECK(again.timings.prompt_n < again.n_prompt_tokens - 250);
    RN_CHECK_EQ(content_of(again), content_of(cold_run(rn, ask)));
}

// --- Photos as a camera saves them. RN_TEST_PICTURES is for a phone, where the repo is not there.

static std::vector<unsigned char> read_picture(const std::string & path) {
    std::ifstream in(path, std::ios::binary);
    return { std::istreambuf_iterator<char>(in), {} };
}

static std::string photo_path(const std::string & name) {
    const char * folder = getenv("RN_TEST_PICTURES");
    return (folder ? folder : std::string(RN_TEST_ROOT) + "/../../perf/pictures") + "/" + name;
}

static std::optional<rn_photo> photo(const std::string & name, uint32_t max_side = 2048) {
    const auto bytes = read_picture(photo_path(name));
    return rn_decode_photo(bytes.data(), bytes.size(), max_side);
}

// Average brightness of a box, given in parts of the width and height.
static double light(const rn_photo & p, double x0, double y0, double x1, double y1) {
    double sum = 0;
    size_t n   = 0;
    for (auto y = static_cast<size_t>(y0 * p.height); y < static_cast<size_t>(y1 * p.height); y++) {
        for (auto x = static_cast<size_t>(x0 * p.width); x < static_cast<size_t>(x1 * p.width); x++, n++) {
            const unsigned char * rgb = &p.rgb[(y * p.width + x) * 3];
            sum += (rgb[0] + rgb[1] + rgb[2]) / 3.0;
        }
    }
    return sum / static_cast<double>(n);
}

RN_TEST(photo_is_made_smaller) {
    const auto large = photo("sign_fr_12mp.jpeg");
    RN_CHECK(large.has_value());
    RN_CHECK_EQ(large->width, 2048u);
    RN_CHECK_EQ(large->height, 1536u);
    RN_CHECK_EQ(large->rgb.size(), size_t(2048) * 1536 * 3);
    // A small one keeps its size.
    const auto small = photo("sign_fr_640.jpeg");
    RN_CHECK(small.has_value());
    RN_CHECK_EQ(small->width, 640u);
    RN_CHECK_EQ(small->height, 480u);
    // White paper in the middle, a brown wall in the corner.
    RN_CHECK(light(*large, 0.45, 0.8, 0.55, 0.85) > 210);
    RN_CHECK(light(*large, 0.0, 0.9, 0.05, 1.0) < 130);
}

RN_TEST(photo_is_turned_upright) {
    const auto p = photo("sign_fr_sideways.jpeg");
    RN_CHECK(p.has_value());
    RN_CHECK_EQ(p->width, 1536u);
    RN_CHECK_EQ(p->height, 2048u);
    // Wall above and below the sign. Upside down, the paper would have its empty part and the lines swapped.
    RN_CHECK(light(*p, 0.2, 0.02, 0.8, 0.2) < 140);
    RN_CHECK(light(*p, 0.2, 0.8, 0.8, 0.98) < 140);
    RN_CHECK(light(*p, 0.3, 0.62, 0.7, 0.68) > light(*p, 0.3, 0.32, 0.7, 0.36) + 5);
}

RN_TEST(photo_heic_and_webp) {
    const auto heic = photo("sign_fr_heic.photo");
    const auto jpeg = photo("sign_fr_12mp.jpeg");
    RN_CHECK(heic.has_value() && jpeg.has_value());
    RN_CHECK_EQ(heic->width, jpeg->width);
    RN_CHECK_EQ(heic->height, jpeg->height);
    for (double x = 0; x < 0.95; x += 0.1) {
        RN_CHECK(std::abs(light(*heic, x, 0.3, x + 0.1, 0.4) - light(*jpeg, x, 0.3, x + 0.1, 0.4)) < 3);
    }
    if (!getenv("RN_TEST_PICTURES")) {
        const auto webp = read_picture(std::string(RN_TEST_ROOT) + "/examples/llama.android/app/src/main/res/mipmap-hdpi/ic_launcher.webp");
        const auto icon = rn_decode_photo(webp.data(), webp.size());
        RN_CHECK(icon.has_value() && icon->width == 72 && icon->height == 72);
    }
}

RN_TEST(photo_broken_is_no_photo) {
    auto bytes = read_picture(photo_path("sign_fr_640.jpeg"));
    RN_CHECK(!rn_decode_photo(nullptr, 0).has_value());
    RN_CHECK(!rn_decode_photo(reinterpret_cast<const unsigned char *>("not a picture"), 13).has_value());
    RN_CHECK(!rn_decode_photo(bytes.data(), 100).has_value());
}

// The whole way: the model reads the same phone number from every form of the photo.
RN_TEST(photo_chat_reads_every_form) {
    auto m = rn_test_load_vision(1024);
    if (!m) {
        RN_SKIP("RN_TEST_MODEL and RN_TEST_MMPROJ unset");
    }
    m->rn->params.default_template_kwargs["enable_thinking"] = "false";
    const char * model = getenv("RN_TEST_MODEL");
    if (!model || !strstr(model, "Qwen")) {
        RN_SKIP("a smaller model cannot read the sign");
    }
    for (const char * name : { "sign_fr_12mp.jpeg", "sign_fr_sideways.jpeg", "sign_fr_heic.photo" }) {
        CompletionOptions o;
        o.temperature = 0.0f;
        o.top_k       = 1;
        o.n_predict   = 48;
        o.messages    = json::array({ photo_message("file://" + photo_path(name), "Which phone number is on this sign? Only the number.") });
        const auto r = run_chat_completion(m->rn.get(), o, nullptr);
        printf("%s", r.success ? "" : ("     " + r.error_msg + "\n").c_str());
        RN_CHECK(r.success);
        const std::string reply = content_of(r);
        printf("     %s: %d tokens, %.100s\n", name, r.n_prompt_tokens, reply.c_str());
        std::string digits;
        std::copy_if(reply.begin(), reply.end(), std::back_inserter(digits), [](unsigned char c) { return isdigit(c); });
        RN_CHECK(digits.find("0455014288") != std::string::npos);
    }
}

RN_TEST(photo_too_large_for_the_context_says_so) {
    auto m = rn_test_load_vision();
    const char * model = getenv("RN_TEST_MODEL");
    if (!m || !strstr(model, "Qwen")) {
        RN_SKIP("needs Qwen, which takes a photo as large as it is");
    }
    CompletionOptions o;
    o.n_predict = 8;
    o.messages  = json::array({ photo_message("file://" + photo_path("sign_fr_12mp.jpeg"), "What is this?") });
    const auto r = run_chat_completion(m->rn.get(), o, nullptr);
    RN_CHECK(!r.success);
    RN_CHECK(r.error_msg.find("image_max_tokens") != std::string::npos);
}

// Two turns about a photo, with and without guesses: the same text, and the second turn still reads only itself.
RN_TEST(photo_chat_with_guesses) {
    std::string texts[2];
    for (const bool guess : { false, true }) {
        auto m = rn_test_load_vision(256, [&](rn_common_params & params) {
            rn_request_speculative(params, { .ngram = guess, .mtp = guess });
        });
        if (!m) {
            RN_SKIP("RN_TEST_MODEL and RN_TEST_MMPROJ unset");
        }
        m->rn->params.default_template_kwargs["enable_thinking"]    = "false";
        m->rn->params.default_template_kwargs["preserve_reasoning"] = "true";
        RN_CHECK_EQ(m->rn->speculative != nullptr, guess);
        std::vector<json> messages = { photo_message("file://" + photo_path("sign_fr_640.jpeg"), "Write down the text on this sign, twice.") };
        int guessed = 0;
        for (const char * next : { "Now write it down once more.", "" }) {
            CompletionOptions o;
            o.temperature = 0.0f;
            o.top_k       = 1;
            o.n_predict   = 80;
            o.messages    = json(messages);
            const auto r = run_chat_completion(m->rn.get(), o, nullptr);
            RN_CHECK(r.success);
            RN_CHECK(kv_in_sync(m->rn.get()));
            guessed += std::max(0, r.n_guessed_right);
            const std::string text = r.chat_response["choices"][0]["message"]["content"];
            texts[guess] += text + "\n";
            printf("     %d guesses right of %d, %d tokens\n", r.n_guessed_right, r.n_guessed, r.n_predicted_tokens);
            messages.push_back(text_message("assistant", text));
            messages.push_back(text_message("user", next));
        }
        RN_CHECK(!guess || guessed > 0);
    }
    if (texts[0] != texts[1]) {
        printf("     without: %s     with:    %s", texts[0].c_str(), texts[1].c_str());
    }
    RN_CHECK(texts[0] == texts[1]);
}

// The limit follows what the model runs on, not its name. llama.cpp is never told to take more than the model does.
RN_TEST(image_limit_by_default) {
    const char * mmproj = getenv("RN_TEST_MMPROJ");
    if (!mmproj || !*mmproj) {
        RN_SKIP("set RN_TEST_MMPROJ");
    }
    const auto limits = [&](int wanted, const char * backend, int n_ubatch = 512) {
        mtmd_context_params params = mtmd_context_params_default();
        const int photo = rn_set_image_limit(params, mmproj, wanted, backend, n_ubatch);
        return std::make_pair(photo, params.image_max_tokens);
    };
    const auto start = std::chrono::steady_clock::now();
    const int  tile  = limits(0, "metal").second;
    printf("     a tile takes %d, looked up in %.0f ms\n", tile, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    RN_CHECK(tile > 0 && tile <= 512);
    RN_CHECK(limits(0, "cpu") == std::make_pair(280, std::min(tile, 280)));
    RN_CHECK(limits(0, "hexagon") == std::make_pair(512, tile));
    RN_CHECK(limits(700, "cpu", 1024) == std::make_pair(700, 700)); // the app wins
    RN_CHECK(limits(-1, "cpu") == std::make_pair(-1, strstr(mmproj, "gemma-3") ? tile : -1));
    if (strstr(mmproj, "LFM2")) {
        RN_CHECK_EQ(tile, 256);
    }
}

// Some models read a picture in one step: Gemma 3, and Gemma 4 from 12B on.
RN_TEST(image_in_one_step_fits_n_ubatch) {
    const char * mmproj = getenv("RN_TEST_MMPROJ");
    if (!mmproj || !strstr(mmproj, "gemma-4-12B")) {
        RN_SKIP("set RN_TEST_MMPROJ to the image part of Gemma 4 12B"); // the model itself is not needed
    }
    for (const auto & [wanted, n_ubatch, tokens] : std::vector<std::array<int, 3>>{ { 0, 512, 280 }, { 0, 256, 256 }, { 1120, 512, 512 }, { -1, 200, 200 }, { 1120, 2048, 1120 } }) {
        mtmd_context_params params = mtmd_context_params_default();
        rn_set_image_limit(params, mmproj, wanted, "cpu", n_ubatch);
        RN_CHECK_EQ(params.image_max_tokens, tokens);
    }
}

RN_TEST(image_larger_than_n_ubatch_says_so) {
    const char * mmproj = getenv("RN_TEST_MMPROJ");
    if (!mmproj || !strstr(mmproj, "gemma-3")) {
        RN_SKIP("needs Gemma 3, whose pictures always take 256 tokens, in one step");
    }
    for (const int n_ubatch : { 128, 256 }) {
        auto m = rn_test_load_vision(0, [&](rn_common_params & p) { p.n_ubatch = n_ubatch; });
        const auto r = ask_about_images(m->rn.get(), 1);
        printf("     n_ubatch %d: %s\n", n_ubatch, r.success ? r.content.c_str() : r.error_msg.c_str());
        RN_CHECK_EQ(r.success, n_ubatch == 256);
        RN_CHECK(r.success || r.error_msg.find("n_ubatch") != std::string::npos);
    }
}

static mtmd::bitmap open_photo(const rn_test_model & m, const std::string & path) {
    std::string error;
    return mtmd::bitmap(load_bitmap_from_uri(m.rn->mtmd_ctx.get(), path, error));
}

// Whatever the model does with a photo (as large as it is, or cut into tiles), it stays under the limit.
RN_TEST(photo_stays_under_the_limit) {
    auto m = rn_test_load_vision();
    if (!m) {
        RN_SKIP("RN_TEST_MODEL and RN_TEST_MMPROJ unset");
    }
    mtmd_context * ctx = m->rn->mtmd_ctx.get();
    for (const char * name : { "sign_fr_12mp.jpeg", "sign_fr_sideways.jpeg" }) {
        const auto full = open_photo(*m, photo_path(name));
        const int  all  = rn_count_image_tokens(ctx, full.nx(), full.ny());
        // SmolVLM makes a small picture large again.
        const bool always_the_same = rn_count_image_tokens(ctx, full.nx() / 16, full.ny() / 16) == all;
        RN_CHECK(!always_the_same || !strstr(getenv("RN_TEST_MODEL"), "Qwen"));
        for (const int limit : { -1, 1024, 512, 280 }) {
            const auto fitted = rn_fit_bitmap(ctx, open_photo(*m, photo_path(name)), limit, 512);
            const int  n      = rn_count_image_tokens(ctx, fitted.nx(), fitted.ny());
            printf("     %s, limit %d: %u x %u, %d tokens\n", name, limit, fitted.nx(), fitted.ny(), n);
            RN_CHECK(n > 0);
            RN_CHECK(limit < 0 ? n == all : (n <= limit || always_the_same));
            RN_CHECK_EQ(fitted.id(), full.id());                                                        // still the same photo for the cache
            RN_CHECK(std::abs(double(fitted.nx()) / fitted.ny() - double(full.nx()) / full.ny()) < 0.02); // not squeezed
        }
    }
}

RN_TEST(photo_small_enough_is_left_alone) {
    auto m = rn_test_load_vision();
    if (!m) {
        RN_SKIP("RN_TEST_MODEL and RN_TEST_MMPROJ unset");
    }
    const auto before = open_photo(*m, number_image());
    const auto after  = rn_fit_bitmap(m->rn->mtmd_ctx.get(), open_photo(*m, number_image()), 512, 512);
    RN_CHECK_EQ(after.nx(), before.nx());
    RN_CHECK_EQ(after.ny(), before.ny());
    RN_CHECK(memcmp(after.data(), before.data(), before.n_bytes()) == 0);
}

// A limit no picture can meet: the fewest tokens there are, and no endless search.
RN_TEST(photo_limit_too_low_still_gives_a_photo) {
    auto m = rn_test_load_vision();
    if (!m) {
        RN_SKIP("RN_TEST_MODEL and RN_TEST_MMPROJ unset");
    }
    mtmd_context * ctx = m->rn->mtmd_ctx.get();
    const auto fitted  = rn_fit_bitmap(ctx, open_photo(*m, photo_path("sign_fr_12mp.jpeg")), 1, 512);
    const int  n       = rn_count_image_tokens(ctx, fitted.nx(), fitted.ny());
    printf("     %u x %u, %d tokens\n", fitted.nx(), fitted.ny(), n);
    RN_CHECK(n > 0 && (n <= 280 || strstr(getenv("RN_TEST_MODEL"), "SmolVLM")));
}

RN_TEST(photo_shrunk_keeps_its_colors) {
    std::vector<unsigned char> rgb(8 * 4 * 3);
    for (size_t i = 0; i < 32; i++) {
        rgb[i * 3] = i % 8 < 4 ? 200 : 100; // red on the left, less on the right
        rgb[i * 3 + 1] = i < 16 ? 50 : 150; // green below
        rgb[i * 3 + 2] = 7;
    }
    const auto half = rn_shrink_rgb(rgb.data(), 8, 4, 2, 2);
    RN_CHECK((half == std::vector<unsigned char>{ 200, 50, 7, 100, 50, 7, 200, 150, 7, 100, 150, 7 }));
    const auto uneven = rn_shrink_rgb(rgb.data(), 8, 4, 3, 1); // the middle one is half of each side
    RN_CHECK((uneven == std::vector<unsigned char>{ 200, 100, 7, 150, 100, 7, 100, 100, 7 }));
}
