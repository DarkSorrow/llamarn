#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace facebook::react {

struct rn_photo {
    uint32_t width  = 0;
    uint32_t height = 0;
    std::vector<unsigned char> rgb; // width * height * 3
};

// Opens a picture with the phone's own decoder, as the camera saved it: HEIC and WebP where the phone knows them,
// turned upright, and never larger than max_side, so that a photo of 12 megapixels does not take 36 MB.
// Empty when this is no picture, or none that the phone can open.
std::optional<rn_photo> rn_decode_photo(const unsigned char * data, size_t size, uint32_t max_side = 2048);

} // namespace facebook::react
