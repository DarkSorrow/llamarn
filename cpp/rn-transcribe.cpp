#include "rn-transcribe.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <thread>

namespace facebook::react {

namespace {

// "fr-FR" -> "fr"
std::string language_code(const std::string & language) {
    std::string code = language.substr(0, language.find_first_of("-_"));
    std::transform(code.begin(), code.end(), code.begin(), [](unsigned char c) { return std::tolower(c); });
    const bool ok = (code.size() == 2 || code.size() == 3) &&
        std::all_of(code.begin(), code.end(), [](char c) { return c >= 'a' && c <= 'z'; });
    if (!ok) {
        throw std::invalid_argument("language must be a code such as 'fr' or 'fr-FR', got '" + language + "'");
    }
    return code;
}

// The instructions llama.cpp has for this model, as llama-server uses them for /v1/audio/transcriptions.
common_chat_prompt_preset asr_preset(const rn_llama_context * rn_ctx, const std::string & language, double seconds) {
    const auto * templates = rn_ctx->chat_templates.get();
    auto preset = common_chat_get_asr_prompt(templates, language, seconds);
    if (language.empty()) {
        return preset;
    }
    if (!preset.has_language) {
        preset.user += " (language: " + language + ")";
        return preset;
    }
    // An unknown language gives no error: some models get the instructions for no language at all,
    // others a word that only looks like one of their language tokens.
    const auto none     = common_chat_get_asr_prompt(templates, "", seconds);
    const bool ignored  = preset.system == none.system && preset.assistant_prefix == none.assistant_prefix;
    const std::string token = "<|" + language + "|>";
    const bool no_token = preset.system.find(token) != std::string::npos &&
        common_tokenize(rn_ctx->vocab, token, false, true).size() != 1;
    if (ignored || no_token) {
        throw std::invalid_argument("the model does not know the language '" + language + "'");
    }
    return preset;
}

common_chat_session asr_session(const rn_llama_context * rn_ctx, const common_chat_prompt_preset & preset) {
    const std::string marker = mtmd_get_marker(rn_ctx->mtmd_ctx.get());
    const auto message = [](const char * role, const std::string & content) {
        common_chat_msg msg;
        msg.role    = role;
        msg.content = content;
        return msg;
    };
    common_chat_templates_inputs inputs;
    if (!preset.system.empty()) {
        inputs.messages.push_back(message("system", preset.system));
    }
    inputs.messages.push_back(message("user", preset.media_first ? marker + preset.user : preset.user + marker));
    inputs.use_jinja        = true; // the templates of speech models need it
    inputs.reasoning_format = COMMON_REASONING_FORMAT_AUTO;
    if (!preset.assistant_prefix.empty()) {
        inputs.messages.push_back(message("assistant", preset.assistant_prefix));
        inputs.continue_final_message = COMMON_CHAT_CONTINUATION_AUTO;
        inputs.add_generation_prompt  = false;
    }
    return common_chat_session(rn_ctx->chat_templates.get(), rn_ctx->vocab, inputs);
}

std::string trimmed(const std::string & text) {
    const auto first = text.find_first_not_of(" \t\r\n");
    return first == std::string::npos ? "" : text.substr(first, text.find_last_not_of(" \t\r\n") - first + 1);
}

// Chinese and Japanese put no space between sentences. In UTF-8 their characters and punctuation are
// three bytes long and start with E3 to E9; Korean, which does use spaces, starts later.
bool needs_space(const std::string & before, const std::string & after) {
    const auto cjk = [](const std::string & s, size_t i) {
        const auto c = static_cast<unsigned char>(s[i]);
        return c >= 0xE3 && c <= 0xE9;
    };
    return !before.empty() && !after.empty() && !cjk(after, 0) && !(before.size() >= 3 && cjk(before, before.size() - 3));
}

// For each tenth of a second of the recording, whether it holds any sound. Over nothing at all, as from a muted microphone,
// speech models make up sentences. The faintest noise of a real room is enough to prevent it.
std::vector<bool> tenths_with_sound(const mtmd_bitmap * audio, size_t rate) {
    const size_t  n       = mtmd_bitmap_get_nx(audio);
    const auto *  samples = reinterpret_cast<const float *>(mtmd_bitmap_get_data(audio));
    constexpr float FAINTEST = 1.5f / 32768; // the last bit of a 16-bit recording
    const size_t  step    = std::max<size_t>(1, rate / 10);
    std::vector<bool> result(n / step + 1, false);
    for (size_t i = 0; i < n; i++) {
        if (std::fabs(samples[i]) > FAINTEST) {
            result[i / step] = true;
        }
    }
    return result;
}

// The encoder does most of the work, and its threads are fixed when the model loads. So when the app asked
// for fewer threads (setNThreads, on a hot phone), rest between parts: 1 thread of 4 = work a quarter of the time.
void rest_if_slowed_down(const rn_llama_context * rn_ctx, std::chrono::steady_clock::duration worked) {
    const int full = rn_ctx->params.cpuparams_batch.n_threads;
    const int now  = llama_n_threads_batch(rn_ctx->ctx);
    if (now <= 0 || now >= full) {
        return;
    }
    const auto until = std::chrono::steady_clock::now() + worked * (full - now) / now;
    while (std::chrono::steady_clock::now() < until && !rn_ctx->abort_generation) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
}

} // namespace

rn_transcript run_transcription(
        rn_llama_context * rn_ctx,
        const rn_transcribe_options & options,
        const std::function<void(const rn_transcript_segment &)> & on_segment) {
    mtmd_context * mtmd = rn_ctx->mtmd_ctx.get();
    if (!mtmd || !mtmd_support_audio(mtmd)) {
        throw std::runtime_error("the model has no audio part");
    }
    const std::string language = options.language.empty() ? "" : language_code(options.language);

    // Cheap, and before the file is read, so that a wrong language fails right away.
    asr_preset(rn_ctx, language, 0.0);

    std::string error;
    mtmd::bitmap audio(load_bitmap_from_uri(mtmd, options.path, error));
    if (!audio.ptr || !mtmd_bitmap_is_audio(audio.ptr.get())) {
        throw std::runtime_error("Failed to load audio (WAV, MP3 or FLAC): " + options.path + (error.empty() ? "" : ": " + error));
    }
    const double seconds = static_cast<double>(mtmd_bitmap_get_nx(audio.ptr.get())) / mtmd_get_audio_sample_rate(mtmd);

    common_chat_session session = asr_session(rn_ctx, asr_preset(rn_ctx, language, seconds));
    const std::string   prompt  = session.prompt().str();

    mtmd::input_chunks chunks(mtmd_input_chunks_init());
    const mtmd_input_text text{prompt.c_str(), prompt.size(), /*add_special=*/true, /*parse_special=*/true};
    const mtmd_bitmap * bitmap = audio.ptr.get();
    if (mtmd_tokenize(mtmd, chunks.ptr.get(), &text, &bitmap, 1) != 0) {
        throw std::runtime_error("the recording could not be prepared: " + options.path);
    }
    const std::vector<bool> has_sound = tenths_with_sound(audio.ptr.get(), mtmd_get_audio_sample_rate(mtmd));
    audio.ptr.reset(); // a minute of sound takes 4 MB

    // One prompt per part of the recording. A model with a separate encoder holds the sound of one part
    // only; the others take all parts in one prompt.
    std::vector<const mtmd_input_chunk *> before, sound, after;
    size_t n_sound_tokens = 0;
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks.ptr.get()); i++) {
        const auto * chunk = mtmd_input_chunks_get(chunks.ptr.get(), i);
        if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_AUDIO) {
            n_sound_tokens += mtmd_input_chunk_get_n_tokens(chunk);
            sound.push_back(chunk);
        } else {
            (sound.empty() ? before : after).push_back(chunk);
        }
    }
    const size_t part_size = llama_model_has_encoder(rn_ctx->model) ? 1 : std::max<size_t>(1, sound.size());

    // The chat must not continue on what is left of a recording.
    struct forget_at_end {
        rn_llama_context * rn_ctx;
        ~forget_at_end() { rn_ctx->forget_kv(); }
    } forget{ rn_ctx };

    rn_transcript result;
    double start_s = 0;
    for (size_t first = 0; first < sound.size() && !rn_ctx->abort_generation; first += part_size) {
        const auto started = std::chrono::steady_clock::now();
        const size_t last  = std::min(first + part_size, sound.size());

        size_t n_tokens = 0;
        auto part = before;
        for (size_t i = first; i < last; i++) {
            n_tokens += mtmd_input_chunk_get_n_tokens(sound[i]);
            part.push_back(sound[i]);
        }
        part.insert(part.end(), after.begin(), after.end());
        const double end_s = last == sound.size() ? seconds : start_s + seconds * n_tokens / n_sound_tokens;

        const auto from = has_sound.begin() + std::min(has_sound.size(), static_cast<size_t>(start_s * 10));
        const auto to   = has_sound.begin() + std::min(has_sound.size(), static_cast<size_t>(end_s * 10) + 1);
        if (std::find(from, to, true) == to) {
            start_s = end_s;
            continue;
        }

        llama_memory_clear(llama_get_memory(rn_ctx->ctx), true);
        rn_ctx->forget_kv();

        llama_pos n_past = 0;
        const int32_t status = rn_eval_chunks(rn_ctx, part, &n_past);
        if (rn_ctx->abort_generation) {
            break;
        }
        if (status != 0) {
            throw std::runtime_error("the recording could not be processed (" + std::to_string(status) + ")");
        }

        CompletionOptions completion;
        common_chat_session part_session = session;
        completion.chat_session        = &part_session;
        completion.stop                = part_session.additional_stops();
        completion.mtmd_encoded_n_past = static_cast<int32_t>(n_past);
        completion.temperature         = 0.0f; // the likeliest words, the same ones every time
        // Fast speech is about 10 tokens a second. The limit ends a model that repeats itself over noise.
        completion.n_predict           = 32 + static_cast<int>((end_s - start_s) * 20);
        const CompletionResult reply = run_completion(rn_ctx, completion,
            [rn_ctx](const rn_stream_chunk &, bool) { return !rn_ctx->abort_generation.load(); });
        if (!reply.success && !rn_ctx->abort_generation) {
            throw std::runtime_error(reply.error_msg);
        }

        rn_transcript_segment segment{start_s, end_s, trimmed(part_session.finish(reply.generated).content)};
        start_s = end_s;
        if (!segment.text.empty()) {
            result.text += (needs_space(result.text, segment.text) ? " " : "") + segment.text;
            result.segments.push_back(segment);
            if (on_segment) {
                on_segment(segment);
            }
        }
        if (last < sound.size()) {
            rest_if_slowed_down(rn_ctx, std::chrono::steady_clock::now() - started);
        }
    }
    result.stopped = rn_ctx->abort_generation;
    return result;
}

} // namespace facebook::react
