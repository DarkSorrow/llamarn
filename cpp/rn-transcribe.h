#pragma once

#include "rn-llama.h"

#include <functional>
#include <string>
#include <vector>

namespace facebook::react {

struct rn_transcribe_options {
    std::string path;     // a file path, or a file:// or data: address. WAV, MP3 or FLAC.
    std::string language; // "fr" or "fr-FR". Empty = the model finds out.
};

struct rn_transcript_segment {
    double      start_s = 0;
    double      end_s   = 0;
    std::string text;
};

struct rn_transcript {
    std::string                        text;
    std::vector<rn_transcript_segment> segments;
    bool                               stopped = false; // by stopCompletion(): text holds what was done until then
};

// Speech to text with a model loaded with its audio part (mmproj). Long recordings are cut where the
// speaker pauses and done part by part; on_segment gets each part as soon as it is ready.
// Clears the chat's cache. Throws when the file cannot be read or the model does not know the language.
rn_transcript run_transcription(
    rn_llama_context * rn_ctx,
    const rn_transcribe_options & options,
    const std::function<void(const rn_transcript_segment &)> & on_segment);

} // namespace facebook::react
