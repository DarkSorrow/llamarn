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
