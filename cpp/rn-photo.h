#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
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

// --- Camera frames

struct rn_frame_plane {
    const unsigned char * data = nullptr;
    size_t row  = 0; // bytes from one row to the next, often more than the picture is wide
    size_t step = 0; // bytes from one pixel to the next
};

// A frame in memory: red, green and blue, or brightness and two colors at half the size, as cameras write it.
struct rn_frame_planes {
    uint32_t width  = 0;
    uint32_t height = 0;
    bool yuv        = false;
    bool full_range = true; // false: 16 to 235, as in videos
    rn_frame_plane plane[3];
};

enum class rn_turn { none, clockwise, half, counterclockwise };

struct rn_frame_options {
    uint32_t max_side = 1024; // more than any number of tokens a phone can read in a useful time
    rn_turn  turn     = rn_turn::none;
    bool     mirrored = false; // after the turn
};

// VisionCamera's words for how the pixels lie: 'left' has to be turned clockwise. False for any other word.
bool rn_frame_orientation(const std::string & word, rn_turn & turn);

// Copies a frame upright, and smaller by a whole number when it is larger than max_side.
rn_photo rn_copy_frame(const rn_frame_planes & frame, const rn_frame_options & options);

// Copies a frame of the camera: a CVPixelBufferRef, or an AHardwareBuffer *. Empty, with the reason in error, when the
// phone does not let us read it or its format is another one.
std::optional<rn_photo> rn_read_frame(void * buffer, const rn_frame_options & options, std::string & error);

} // namespace facebook::react
