#include "rn-multimodal.h"
#include "rn-photo.h"

#include "hash/hash.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <fstream>

namespace facebook::react {

int rn_set_image_limit(mtmd_context_params& params, const char* mmproj_path, int wanted, const std::string& backend, int n_ubatch) {
    // Qwen-VL takes up to 2,116 tokens for a photo of 12 megapixels, LFM2.5-VL 1,770. Qwen3.5-0.8B, first word
    // after, at most 256 / 512 / 1,024 tokens: Galaxy M32 10 / 24 / 57 s, Pixel 9 2.6 / 6.5 / 17 s, iPhone 12
    // 1.4 / 2.5 / 5.7 s, Galaxy S24 Ultra (NPU) 0.3 / 0.5 / 1.0 s. All read the signs without a mistake. The small print
    // of a receipt was complete on every phone only with 512, with 256 one phone left out its last line. More did not
    // read better. 280 is what Gemma 4 takes by itself.
    const int limit = wanted > 0 ? wanted : wanted < 0 ? -1 : backend == "cpu" ? 280 : 512;

    // llama.cpp's limit is for one tile of a photo, and a higher one makes a model take more than it was trained for.
    // So without a number from the app, it can only go down.
    mtmd_context_params probe = params;
    probe.use_gpu = false; // only the file is read
    const mtmd_memory_usage model = mtmd_get_memory_usage(mmproj_path, probe);
    params.image_max_tokens = wanted == 0 && model.image_max_tokens > 0 ? std::min(limit, model.image_max_tokens) : limit;

    // Some models read a picture in one step.
    const int largest = params.image_max_tokens > 0 ? params.image_max_tokens : model.image_max_tokens;
    if (model.use_non_causal && largest > n_ubatch) {
        params.image_max_tokens = n_ubatch;
    }
    return limit;
}

namespace {
struct image_size_check {
    int  n_tokens = 0;    // of the whole picture, 0 = the model cannot take it
    bool one_step = true; // false: the model reads a picture in one step, and a part of this one is larger than n_ubatch
};
} // namespace

// llama.cpp counts for a picture without pixels.
static image_size_check check_image_size(const mtmd_context* ctx, uint32_t nx, uint32_t ny, int n_ubatch) {
    const mtmd::bitmap empty(nx, ny, nullptr);
    const mtmd_bitmap* bitmap = empty.ptr.get();
    const char* marker = mtmd_get_marker(ctx);
    const mtmd_input_text text{marker, strlen(marker), /*add_special=*/false, /*parse_special=*/true};
    const mtmd::input_chunks_ptr chunks(mtmd_input_chunks_init());
    image_size_check check;
    if (mtmd_tokenize(ctx, chunks.get(), &text, &bitmap, 1) != 0) {
        return check;
    }
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks.get()); i++) {
        const mtmd_input_chunk* chunk = mtmd_input_chunks_get(chunks.get(), i);
        if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
            check.n_tokens += static_cast<int>(mtmd_input_chunk_get_n_tokens(chunk));
            check.one_step = check.one_step && rn_fits_one_step(ctx, chunk, n_ubatch);
        }
    }
    return check;
}

bool rn_fits_one_step(const mtmd_context* ctx, const mtmd_input_chunk* chunk, int n_ubatch) {
    return !mtmd_decode_use_non_causal(ctx, chunk) || mtmd_input_chunk_get_n_tokens(chunk) <= static_cast<size_t>(n_ubatch);
}

int rn_count_image_tokens(const mtmd_context* ctx, uint32_t nx, uint32_t ny) {
    return check_image_size(ctx, nx, ny, 0).n_tokens;
}

std::vector<unsigned char> rn_shrink_rgb(const unsigned char* rgb, uint32_t nx, uint32_t ny, uint32_t to_nx, uint32_t to_ny) {
    // Each new pixel is the average of the area it covers, first along the rows, then along the columns.
    struct span { uint32_t first; std::vector<float> weights; };
    const auto spans = [](uint32_t from, uint32_t to) {
        std::vector<span> all(to);
        const double step = static_cast<double>(from) / to;
        for (uint32_t i = 0; i < to; i++) {
            const double start = i * step, end = std::min<double>(from, start + step);
            all[i].first = static_cast<uint32_t>(start);
            for (uint32_t k = all[i].first; k < from && k < end; k++) {
                const double part = std::min<double>(end, k + 1.0) - std::max<double>(start, k);
                all[i].weights.push_back(static_cast<float>(part / step));
            }
        }
        return all;
    };
    const auto columns = spans(nx, to_nx);
    const auto rows    = spans(ny, to_ny);

    std::vector<unsigned char> out(static_cast<size_t>(to_nx) * to_ny * 3);
    std::vector<float> line(static_cast<size_t>(nx) * 3);
    for (uint32_t y = 0; y < to_ny; y++) {
        std::fill(line.begin(), line.end(), 0.0f);
        for (size_t k = 0; k < rows[y].weights.size(); k++) {
            const unsigned char* src = rgb + (rows[y].first + k) * nx * 3;
            const float weight = rows[y].weights[k];
            for (size_t i = 0; i < line.size(); i++) {
                line[i] += weight * src[i];
            }
        }
        for (uint32_t x = 0; x < to_nx; x++) {
            for (size_t c = 0; c < 3; c++) {
                float sum = 0.0f;
                for (size_t k = 0; k < columns[x].weights.size(); k++) {
                    sum += columns[x].weights[k] * line[(columns[x].first + k) * 3 + c];
                }
                out[(static_cast<size_t>(y) * to_nx + x) * 3 + c] = static_cast<unsigned char>(std::min(255.0f, sum + 0.5f));
            }
        }
    }
    return out;
}

mtmd::bitmap rn_fit_bitmap(const mtmd_context* ctx, mtmd::bitmap bitmap, int max_tokens, int n_ubatch) {
    if (!bitmap.ptr || mtmd_bitmap_is_audio(bitmap.ptr.get())) {
        return bitmap;
    }
    const uint32_t nx = bitmap.nx(), ny = bitmap.ny();
    const auto fits = [&](const image_size_check& c) { return c.one_step && (max_tokens <= 0 || c.n_tokens <= max_tokens); };

    // The count is not proportional to the size: some models cut a photo into tiles, some always take the same. So the
    // size goes down step by step. When nothing fits, the largest of those with the fewest tokens is taken.
    uint32_t best_nx = nx, best_ny = ny;
    image_size_check best = check_image_size(ctx, nx, ny, n_ubatch);
    double scale = 1.0;
    for (image_size_check now = best; now.n_tokens > 0 && !fits(now) && std::max(nx, ny) * scale > 64;) {
        const double wanted = max_tokens > 0 ? std::sqrt(static_cast<double>(max_tokens) / now.n_tokens) : 1.0;
        scale *= std::clamp(wanted, 0.5, 0.95);
        const auto to_nx = static_cast<uint32_t>(std::max(1.0, std::round(nx * scale)));
        const auto to_ny = static_cast<uint32_t>(std::max(1.0, std::round(ny * scale)));
        now = check_image_size(ctx, to_nx, to_ny, n_ubatch);
        if (now.n_tokens > 0 && (now.n_tokens < best.n_tokens || fits(now))) {
            best = now;
            best_nx = to_nx;
            best_ny = to_ny;
        }
    }
    if (best_nx == nx && best_ny == ny) {
        return bitmap;
    }
    mtmd::bitmap smaller(best_nx, best_ny, rn_shrink_rgb(bitmap.data(), nx, ny, best_nx, best_ny).data());
    smaller.set_id(bitmap.id().c_str());
    return smaller;
}

std::vector<unsigned char> base64_decode_bytes(const std::string& encoded) {
    static const std::string chars =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::vector<unsigned char> out;
    int val = 0, valb = -8;
    for (unsigned char c : encoded) {
        if (c == '=') break;
        auto pos = chars.find(static_cast<char>(c));
        if (pos == std::string::npos) continue;
        val = (val << 6) + static_cast<int>(pos);
        valb += 6;
        if (valb >= 0) {
            out.push_back(static_cast<unsigned char>((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return out;
}

std::vector<MediaItem> extract_media_from_messages(
    json& messages_json, const std::string& marker)
{
    std::vector<MediaItem> items;
    if (!messages_json.is_array()) return items;
    for (auto& msg : messages_json) {
        if (!msg.is_object() || !msg.contains("content")) continue;
        auto& content = msg["content"];
        if (!content.is_array()) continue;
        std::string text_content;
        for (const auto& part : content) {
            if (!part.is_object()) continue;
            std::string type = part.value("type", "");
            if (type == "text") {
                text_content += part.value("text", "");
            } else if (type == "image_url") {
                std::string url;
                if (part.contains("image_url") && part["image_url"].is_object()) {
                    url = part["image_url"].value("url", "");
                }
                text_content += marker;
                items.push_back({url, MediaType::Image});
            } else if (type == "audio_url") {
                // Explicit audio routing — avoids fragile image_url tricks
                std::string url;
                if (part.contains("audio_url") && part["audio_url"].is_object()) {
                    url = part["audio_url"].value("url", "");
                }
                text_content += marker;
                items.push_back({url, MediaType::Audio});
            }
        }
        content = text_content;
    }
    return items;
}

mtmd_bitmap* load_bitmap_from_uri(mtmd_context* ctx, const std::string& url) {
    std::vector<unsigned char> bytes;
    if (url.rfind("data:", 0) == 0) {
        const auto comma = url.find(',');
        if (comma == std::string::npos) return nullptr;
        bytes = base64_decode_bytes(url.substr(comma + 1));
    } else {
        std::ifstream in(url.rfind("file://", 0) == 0 ? url.substr(7) : url, std::ios::binary | std::ios::ate);
        const std::streamoff size = in ? static_cast<std::streamoff>(in.tellg()) : 0;
        bytes.resize(static_cast<size_t>(std::max<std::streamoff>(size, 0)));
        if (!in.seekg(0).read(reinterpret_cast<char *>(bytes.data()), size)) return nullptr;
    }
    if (bytes.empty()) return nullptr;

    // The phone opens more than llama.cpp does, and turns a photo upright.
    if (const auto photo = rn_decode_photo(bytes.data(), bytes.size())) {
        mtmd_bitmap* bitmap = mtmd_bitmap_init(photo->width, photo->height, photo->rgb.data());
        // The same photo in the next tool round is known by the content of its file, as llama.cpp does it.
        mtmd_bitmap_set_id(bitmap, hash_sha256_hex(bytes.data(), bytes.size()).c_str());
        return bitmap;
    }
    mtmd_helper_bitmap_wrapper wrapper =
        mtmd_helper_bitmap_init_from_buf(ctx, bytes.data(), bytes.size(), /* placeholder */ false, mtmd_helper_init_opt_default());
    // not expected in builds without MTMD_VIDEO, but free defensively if ever set
    if (wrapper.video_ctx) {
        mtmd_helper_video_free(wrapper.video_ctx);
    }
    return wrapper.bitmap;
}

mtmd_bitmap* rn_bitmap_from_frame(const rn_photo& frame) {
    static std::atomic<uint64_t> n_frames{0};
    mtmd_bitmap* bitmap = mtmd_bitmap_init(frame.width, frame.height, frame.rgb.data());
    // No two frames are the same picture, so none is ever taken for the one that was read before.
    mtmd_bitmap_set_id(bitmap, ("frame-" + std::to_string(++n_frames)).c_str());
    return bitmap;
}

EmbedResult encode_image_to_embeddings(
    mtmd_context* mtmd_ctx,
    llama_context* llama_ctx,
    mtmd_bitmap* bitmap,
    int /*n_batch*/)
{
    EmbedResult result;
    if (!mtmd_ctx || !llama_ctx || !bitmap) {
        result.error_msg = "null context or bitmap";
        return result;
    }

    // Build a single-image input with a minimal text placeholder
    mtmd_input_chunks* chunks = mtmd_input_chunks_init();
    mtmd_input_text input_text;
    input_text.text          = mtmd_get_marker(mtmd_ctx);
    input_text.text_len      = strlen(input_text.text);
    input_text.add_special   = false;
    input_text.parse_special = true;
    const mtmd_bitmap* bm_arr[] = { bitmap };
    if (mtmd_tokenize(mtmd_ctx, chunks, &input_text, bm_arr, 1) != 0) {
        mtmd_input_chunks_free(chunks);
        result.error_msg = "mtmd_tokenize failed";
        return result;
    }

    // A photo cut into tiles is several chunks.
    size_t n_chunks = mtmd_input_chunks_size(chunks);
    for (size_t i = 0; i < n_chunks; ++i) {
        const mtmd_input_chunk* chunk = mtmd_input_chunks_get(chunks, i);
        enum mtmd_input_chunk_type ctype = mtmd_input_chunk_get_type(chunk);
        if (ctype != MTMD_INPUT_CHUNK_TYPE_IMAGE && ctype != MTMD_INPUT_CHUNK_TYPE_AUDIO) continue;
        if (mtmd_encode_chunk(mtmd_ctx, chunk) != 0) {
            mtmd_input_chunks_free(chunks);
            result.error_msg = "mtmd_encode_chunk failed";
            return result;
        }
        float* embd_ptr = mtmd_get_output_embd(mtmd_ctx);
        size_t n_tokens = mtmd_input_chunk_get_n_tokens(chunk);
        size_t n_embd   = static_cast<size_t>(llama_model_n_embd(llama_get_model(llama_ctx)));
        result.embedding.insert(result.embedding.end(), embd_ptr, embd_ptr + n_tokens * n_embd);
        result.success = true;
    }
    mtmd_input_chunks_free(chunks);
    if (!result.success) result.error_msg = "no image/audio chunk found";
    return result;
}

} // namespace facebook::react
