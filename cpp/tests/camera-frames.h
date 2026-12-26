#pragma once

// Frames as a camera writes them, made from a photo.

#include "rn-photo.h"

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

#if defined(__APPLE__)
#include <CoreVideo/CoreVideo.h>
#elif defined(__ANDROID__)
#include <android/hardware_buffer.h>
#endif

namespace facebook::react {

// A picture in the layouts of a camera: rgba, bgra, NV12, NV21, three planes, and NV12 with the short range of videos.
struct test_frame {
    std::vector<unsigned char> bytes;
    rn_frame_planes planes;
};

inline test_frame make_frame(const rn_photo & p, const std::string & layout) {
    const uint32_t w = p.width, h = p.height, padding = 48; // rows are longer than the picture
    test_frame f;
    f.planes.width  = w;
    f.planes.height = h;
    const auto at = [&](uint32_t x, uint32_t y) { return &p.rgb[(size_t(y) * w + x) * 3]; };
    if (layout == "rgba" || layout == "bgra") {
        const size_t row = w * 4 + padding;
        f.bytes.assign(row * h, 9);
        const int r = layout == "rgba" ? 0 : 2;
        for (uint32_t y = 0; y < h; y++) {
            for (uint32_t x = 0; x < w; x++) {
                unsigned char * out = &f.bytes[y * row + x * 4];
                out[r] = at(x, y)[0], out[1] = at(x, y)[1], out[2 - r] = at(x, y)[2], out[3] = 255;
            }
        }
        f.planes.yuv = false;
        for (int c = 0; c < 3; c++) {
            f.planes.plane[c] = { f.bytes.data() + (c == 1 ? 1 : c == 0 ? r : 2 - r), row, 4 };
        }
        return f;
    }
    const bool   video = layout == "nv12-video";
    const size_t row   = w + padding, luma = row * h, chroma_rows = (h + 1) / 2;
    const size_t step  = layout == "i420" ? 1 : 2, half = row * chroma_rows;
    f.bytes.assign(luma + half * 2, 9);
    unsigned char * u = &f.bytes[luma + (layout == "nv21" ? 1 : 0)];
    unsigned char * v = layout == "i420" ? &f.bytes[luma + half] : &f.bytes[luma + (layout == "nv21" ? 0 : 1)];
    const auto byte = [](double value) { return static_cast<unsigned char>(std::clamp(value + 0.5, 0.0, 255.0)); };
    for (uint32_t y = 0; y < h; y++) {
        for (uint32_t x = 0; x < w; x++) {
            const double r = at(x, y)[0], g = at(x, y)[1], b = at(x, y)[2];
            const double lum = 0.299 * r + 0.587 * g + 0.114 * b;
            f.bytes[y * row + x] = byte(video ? 16 + lum * 219 / 255 : lum);
            if (x % 2 == 0 && y % 2 == 0) {
                const double range = video ? 224.0 / 255 : 1;
                u[(y / 2) * row + (x / 2) * step] = byte(128 + (b - lum) * 0.564 * range);
                v[(y / 2) * row + (x / 2) * step] = byte(128 + (r - lum) * 0.713 * range);
            }
        }
    }
    f.planes.yuv        = true;
    f.planes.full_range = !video;
    f.planes.plane[0]   = { f.bytes.data(), row, 1 };
    f.planes.plane[1]   = { u, row, step };
    f.planes.plane[2]   = { v, row, step };
    return f;
}

// What a camera held on its side writes: the picture turned the other way.
inline rn_photo turned(const rn_photo & p, const std::string & orientation, bool mirrored) {
    rn_photo out = p;
    const bool side = orientation == "left" || orientation == "right";
    if (side) std::swap(out.width, out.height);
    for (uint32_t y = 0; y < p.height; y++) {
        for (uint32_t x = 0; x < p.width; x++) {
            const uint32_t sx = mirrored ? p.width - 1 - x : x;
            uint32_t tx = sx, ty = y;
            if (orientation == "left")  tx = y, ty = p.width - 1 - sx;            // to be turned clockwise
            if (orientation == "right") tx = p.height - 1 - y, ty = sx;           // to be turned the other way
            if (orientation == "down")  tx = p.width - 1 - sx, ty = p.height - 1 - y;
            std::copy_n(&p.rgb[(size_t(y) * p.width + x) * 3], 3, &out.rgb[(size_t(ty) * out.width + tx) * 3]);
        }
    }
    return out;
}

#if defined(__APPLE__)
// The same as the camera of an iPhone hands it over. To be released by the caller.
inline CVPixelBufferRef make_pixel_buffer(const rn_photo & p, OSType format) {
    const void * keys[]   = { kCVPixelBufferIOSurfacePropertiesKey };
    const void * empty    = CFDictionaryCreate(nullptr, nullptr, nullptr, 0, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    CFDictionaryRef attributes = CFDictionaryCreate(nullptr, keys, &empty, 1, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    CVPixelBufferRef buffer = nullptr;
    CVPixelBufferCreate(nullptr, p.width, p.height, format, attributes, &buffer);
    CFRelease(attributes);
    CFRelease(empty);
    const bool rgb = format == kCVPixelFormatType_32BGRA;
    const auto f   = make_frame(p, rgb ? "bgra" : format == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange ? "nv12" : "nv12-video");
    CVPixelBufferLockBaseAddress(buffer, 0);
    for (size_t i = 0; i < (rgb ? 1 : 2); i++) {
        auto * to         = static_cast<unsigned char *>(rgb ? CVPixelBufferGetBaseAddress(buffer) : CVPixelBufferGetBaseAddressOfPlane(buffer, i));
        const size_t row  = rgb ? CVPixelBufferGetBytesPerRow(buffer) : CVPixelBufferGetBytesPerRowOfPlane(buffer, i);
        const size_t from = f.planes.plane[i].row, used = rgb ? p.width * 4 : p.width;
        const unsigned char * data = rgb ? f.bytes.data() : f.planes.plane[i].data;
        for (size_t y = 0; y < (i == 0 ? p.height : p.height / 2); y++) {
            std::copy_n(data + y * from, used, to + y * row);
        }
    }
    CVPixelBufferUnlockBaseAddress(buffer, 0);
    return buffer;
}
#elif defined(__ANDROID__)
// The same as the camera of an Android phone hands it over. To be released by the caller.
inline AHardwareBuffer * make_hardware_buffer(const rn_photo & p, uint32_t format) {
    AHardwareBuffer_Desc desc{ p.width, p.height, 1, format, AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN | AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN, 0, 0, 0 };
    AHardwareBuffer * buffer = nullptr;
    AHardwareBuffer_Planes planes{};
    if (AHardwareBuffer_allocate(&desc, &buffer) != 0) {
        return nullptr;
    }
    if (AHardwareBuffer_lockPlanes(buffer, AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN, -1, nullptr, &planes) != 0) {
        AHardwareBuffer_release(buffer);
        return nullptr;
    }
    const bool rgb = format == AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM;
    const auto f   = make_frame(p, rgb ? "rgba" : "i420");
    for (uint32_t c = 0; c < 3; c++) {
        const auto & from = f.planes.plane[c];
        const auto & to   = planes.planes[rgb ? 0 : c];
        const uint32_t w = rgb || c == 0 ? p.width : p.width / 2, h = rgb || c == 0 ? p.height : p.height / 2;
        for (uint32_t y = 0; y < h; y++) {
            for (uint32_t x = 0; x < w; x++) {
                static_cast<unsigned char *>(to.data)[y * to.rowStride + x * to.pixelStride + (rgb ? c : 0)] = from.data[y * from.row + x * from.step];
            }
        }
    }
    AHardwareBuffer_unlock(buffer, nullptr);
    return buffer;
}
#endif

} // namespace facebook::react
