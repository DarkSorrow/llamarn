#pragma once

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wunused-variable"
#include "mtmd.h"
#include "mtmd-helper.h"
#pragma GCC diagnostic pop

#include "llama.h"

#define JSON_ASSERT GGML_ASSERT
#include "nlohmann/json.hpp"
using json = nlohmann::ordered_json;

#include <string>
#include <vector>

namespace facebook::react {

// ---- Declared model capabilities -----------------------------------------
// The calling app declares which capabilities are active at initLlama time.
// This lets us allocate exactly what is needed and gate JSI methods cleanly.

enum class ModelCapability : uint32_t {
    VisionChat       = 1 << 0,  // multimodal text generation (LLaVA, Qwen-VL)
    ImageEncode      = 1 << 1,  // CLIP-style image embeddings
    AudioTranscribe  = 1 << 2,  // Whisper-style audio → text
    VisionReasoning  = 1 << 3,  // open-ended image analysis / captioning (returns text, not bboxes)
};

inline uint32_t capabilities_from_strings(const std::vector<std::string>& names) {
    uint32_t flags = 0;
    for (const auto& n : names) {
        if (n == "vision-chat")           flags |= static_cast<uint32_t>(ModelCapability::VisionChat);
        else if (n == "image-encode")     flags |= static_cast<uint32_t>(ModelCapability::ImageEncode);
        else if (n == "audio-transcribe") flags |= static_cast<uint32_t>(ModelCapability::AudioTranscribe);
        else if (n == "vision-reasoning") flags |= static_cast<uint32_t>(ModelCapability::VisionReasoning);
    }
    return flags;
}

inline bool has_capability(uint32_t flags, ModelCapability cap) {
    return (flags & static_cast<uint32_t>(cap)) != 0;
}

// ---- Media item (image/audio URL for multimodal chat) --------------------
enum class MediaType { Image, Audio };

struct MediaItem {
    std::string url;  // file:///... or data:mime;base64,...
    MediaType   type = MediaType::Image;
};

// Decides how many tokens a photo may take, and sets what llama.cpp needs to know of it. wanted: the app's
// image_max_tokens, 0 = not given, -1 = the model's own limit. backend: what the model runs on (rn_backend_name).
// Returns the limit for rn_fit_bitmap.
int rn_set_image_limit(mtmd_context_params& params, const char* mmproj_path, int wanted, const std::string& backend, int n_ubatch);

// Tokens of a picture of this size, all its tiles together. 0 when the model cannot take it.
int rn_count_image_tokens(const mtmd_context* ctx, uint32_t nx, uint32_t ny);

// Some models read a picture in one step, which has to fit n_ubatch.
bool rn_fits_one_step(const mtmd_context* ctx, const mtmd_input_chunk* chunk, int n_ubatch);

// Makes a picture smaller until it takes at most max_tokens (-1 = no limit) and can be read. One that is small enough,
// and sound, come back as they are. llama.cpp's own limit is not enough: it counts for each tile, and not every model
// follows it.
mtmd::bitmap rn_fit_bitmap(const mtmd_context* ctx, mtmd::bitmap bitmap, int max_tokens, int n_ubatch);

// Makes nx * ny pixels smaller. Each new one is the average of the area it covers.
std::vector<unsigned char> rn_shrink_rgb(const unsigned char* rgb, uint32_t nx, uint32_t ny, uint32_t to_nx, uint32_t to_ny);

// ---- Base64 decode -------------------------------------------------------
std::vector<unsigned char> base64_decode_bytes(const std::string& encoded);

// ---- Media extraction from OpenAI-format message array -------------------
// Replaces image_url/audio_url content parts with <__media__> markers in place.
// Returns the list of media items in order of appearance.
std::vector<MediaItem> extract_media_from_messages(
    json& messages_json,
    const std::string& marker = "<__media__>");

// ---- Bitmap loaders ------------------------------------------------------
// Load a bitmap from a data: URI or a file, see rn_read_file() for its addresses.
// Returns nullptr on failure, with the reason in error when the file could not be read.
// Caller must call mtmd_bitmap_free().
mtmd_bitmap* load_bitmap_from_uri(mtmd_context* ctx, const std::string& url, std::string& error);

struct rn_photo;

// The same for a camera frame that is already open.
mtmd_bitmap* rn_bitmap_from_frame(const rn_photo& frame);

// ---- Embedding result ----------------------------------------------------
struct EmbedResult {
    std::vector<float> embedding;  // flat array: n_tokens * n_embd floats
    bool success = false;
    std::string error_msg;
};

// Run the vision encoder on a single image bitmap.
// Returns raw embeddings (n_tokens * n_embd floats).
EmbedResult encode_image_to_embeddings(
    mtmd_context* mtmd_ctx,
    llama_context* ctx,
    mtmd_bitmap* bitmap,
    int n_batch);

} // namespace facebook::react
