#include "rn-photo.h"

#include <algorithm>
#include <memory>
#include <type_traits>

#if defined(__ANDROID__)
#include <android/bitmap.h>
#include <android/hardware_buffer.h>
#include <android/imagedecoder.h>
#elif defined(__APPLE__)
#include <CoreGraphics/CoreGraphics.h>
#include <CoreVideo/CoreVideo.h>
#include <ImageIO/ImageIO.h>
#endif

namespace facebook::react {

// Four bytes a pixel to three. The colors are already multiplied by the alpha, so what is transparent gets white.
[[maybe_unused]] static std::vector<unsigned char> to_rgb(const std::vector<unsigned char> & rgba, size_t n_pixels) {
    std::vector<unsigned char> rgb(n_pixels * 3);
    for (size_t i = 0; i < n_pixels; i++) {
        const int white = 255 - rgba[i * 4 + 3];
        for (size_t c = 0; c < 3; c++) {
            rgb[i * 3 + c] = static_cast<unsigned char>(std::min(255, rgba[i * 4 + c] + white));
        }
    }
    return rgb;
}

#if defined(__ANDROID__)

std::optional<rn_photo> rn_decode_photo(const unsigned char * data, size_t size, uint32_t max_side) {
    AImageDecoder * opened = nullptr;
    if (!data || size == 0 || AImageDecoder_createFromBuffer(data, size, &opened) != ANDROID_IMAGE_DECODER_SUCCESS) {
        return std::nullopt;
    }
    const std::unique_ptr<AImageDecoder, decltype(&AImageDecoder_delete)> decoder(opened, &AImageDecoder_delete);

    // Width and height are those of the upright picture: Android reads the camera's note itself.
    const AImageDecoderHeaderInfo * info = AImageDecoder_getHeaderInfo(opened);
    const int64_t w = AImageDecoderHeaderInfo_getWidth(info), h = AImageDecoderHeaderInfo_getHeight(info);
    const int64_t longest = std::max(w, h);
    if (w <= 0 || h <= 0 || AImageDecoder_setAndroidBitmapFormat(opened, ANDROID_BITMAP_FORMAT_RGBA_8888) != ANDROID_IMAGE_DECODER_SUCCESS) {
        return std::nullopt;
    }
    rn_photo photo{ static_cast<uint32_t>(w), static_cast<uint32_t>(h), {} };
    if (longest > max_side) {
        photo.width  = static_cast<uint32_t>(std::max<int64_t>(1, w * max_side / longest));
        photo.height = static_cast<uint32_t>(std::max<int64_t>(1, h * max_side / longest));
        if (AImageDecoder_setTargetSize(opened, static_cast<int32_t>(photo.width), static_cast<int32_t>(photo.height)) != ANDROID_IMAGE_DECODER_SUCCESS) {
            return std::nullopt;
        }
    }
    std::vector<unsigned char> rgba(size_t(photo.width) * photo.height * 4);
    if (AImageDecoder_decodeImage(opened, rgba.data(), size_t(photo.width) * 4, rgba.size()) != ANDROID_IMAGE_DECODER_SUCCESS) {
        return std::nullopt;
    }
    photo.rgb = to_rgb(rgba, size_t(photo.width) * photo.height);
    return photo;
}

#elif defined(__APPLE__)

namespace {
struct cf_release { void operator()(const void * ref) const { CFRelease(ref); } };
template <typename T> using cf_ptr = std::unique_ptr<std::remove_pointer_t<T>, cf_release>;
} // namespace

std::optional<rn_photo> rn_decode_photo(const unsigned char * data, size_t size, uint32_t max_side) {
    if (!data || size == 0) {
        return std::nullopt;
    }
    const cf_ptr<CFDataRef> bytes(CFDataCreateWithBytesNoCopy(nullptr, data, static_cast<CFIndex>(size), kCFAllocatorNull));
    const cf_ptr<CGImageSourceRef> source(bytes ? CGImageSourceCreateWithData(bytes.get(), nullptr) : nullptr);
    // A file that was cut off still has a type, but it is not complete.
    if (!source || CGImageSourceGetCount(source.get()) == 0 || CGImageSourceGetStatus(source.get()) != kCGImageStatusComplete) {
        return std::nullopt;
    }
    // Made from the picture itself, turned as the camera noted. It is never made larger than it is.
    const auto side = static_cast<int32_t>(max_side);
    const cf_ptr<CFNumberRef> longest(CFNumberCreate(nullptr, kCFNumberSInt32Type, &side));
    const void * keys[]   = { kCGImageSourceCreateThumbnailFromImageAlways, kCGImageSourceCreateThumbnailWithTransform, kCGImageSourceThumbnailMaxPixelSize };
    const void * values[] = { kCFBooleanTrue, kCFBooleanTrue, longest.get() };
    const cf_ptr<CFDictionaryRef> options(CFDictionaryCreate(nullptr, keys, values, 3, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks));
    const cf_ptr<CGImageRef> image(CGImageSourceCreateThumbnailAtIndex(source.get(), CGImageSourceGetPrimaryImageIndex(source.get()), options.get()));
    if (!image) {
        return std::nullopt;
    }
    rn_photo photo{ static_cast<uint32_t>(CGImageGetWidth(image.get())), static_cast<uint32_t>(CGImageGetHeight(image.get())), {} };
    std::vector<unsigned char> rgba(size_t(photo.width) * photo.height * 4);
    const cf_ptr<CGColorSpaceRef> colors(CGColorSpaceCreateWithName(kCGColorSpaceSRGB));
    const cf_ptr<CGContextRef> canvas(CGBitmapContextCreate(rgba.data(), photo.width, photo.height, 8, size_t(photo.width) * 4, colors.get(),
        static_cast<uint32_t>(kCGImageAlphaPremultipliedLast) | static_cast<uint32_t>(kCGBitmapByteOrder32Big)));
    if (!canvas) {
        return std::nullopt;
    }
    CGContextDrawImage(canvas.get(), CGRectMake(0, 0, photo.width, photo.height), image.get());
    photo.rgb = to_rgb(rgba, size_t(photo.width) * photo.height);
    return photo;
}

#else

std::optional<rn_photo> rn_decode_photo(const unsigned char *, size_t, uint32_t) { return std::nullopt; }

#endif

bool rn_frame_orientation(const std::string & word, rn_turn & turn) {
    turn = word == "left" ? rn_turn::clockwise : word == "right" ? rn_turn::counterclockwise : word == "down" ? rn_turn::half : rn_turn::none;
    return turn != rn_turn::none || word == "up";
}

rn_photo rn_copy_frame(const rn_frame_planes & frame, const rn_frame_options & options) {
    const uint32_t longest = std::max(frame.width, frame.height);
    const uint32_t box     = options.max_side == 0 ? 1 : (longest + options.max_side - 1) / options.max_side;
    const uint32_t w = std::max(1u, frame.width / box), h = std::max(1u, frame.height / box);
    const bool     side = options.turn == rn_turn::clockwise || options.turn == rn_turn::counterclockwise;
    rn_photo photo{ side ? h : w, side ? w : h, {} };
    photo.rgb.resize(size_t(w) * h * 3);

    const auto byte = [](int value) { return static_cast<unsigned char>(std::clamp(value, 0, 255)); };
    // The average of a plane over the box at x, y.
    const auto average = [](const rn_frame_plane & p, uint32_t x, uint32_t y, uint32_t nx, uint32_t ny) {
        uint32_t sum = 0;
        for (uint32_t j = 0; j < ny; j++) {
            const unsigned char * at = p.data + (y + j) * p.row + x * p.step;
            for (uint32_t i = 0; i < nx; i++, at += p.step) {
                sum += *at;
            }
        }
        return static_cast<int>((sum + nx * ny / 2) / (nx * ny));
    };
    const uint32_t bx = std::min(box, frame.width), by = std::min(box, frame.height);
    for (uint32_t y = 0; y < h; y++) {
        for (uint32_t x = 0; x < w; x++) {
            uint32_t tx = x, ty = y; // where this pixel stands in the upright picture
            switch (options.turn) {
                case rn_turn::none:             break;
                case rn_turn::clockwise:        tx = h - 1 - y; ty = x;         break;
                case rn_turn::half:             tx = w - 1 - x; ty = h - 1 - y; break;
                case rn_turn::counterclockwise: tx = y;         ty = w - 1 - x; break;
            }
            if (options.mirrored) {
                tx = photo.width - 1 - tx;
            }
            unsigned char * out = &photo.rgb[(size_t(ty) * photo.width + tx) * 3];
            if (!frame.yuv) {
                for (int c = 0; c < 3; c++) {
                    out[c] = static_cast<unsigned char>(average(frame.plane[c], x * box, y * box, bx, by));
                }
                continue;
            }
            // BT.601 in 1/1024. The colors are half as many, so half the box.
            const uint32_t cx = x * box / 2, cy = y * box / 2, cn = std::max(1u, box / 2);
            int       lum = average(frame.plane[0], x * box, y * box, bx, by) * 1024;
            const int u   = average(frame.plane[1], cx, cy, cn, cn) - 128;
            const int v   = average(frame.plane[2], cx, cy, cn, cn) - 128;
            int red = 1436 * v, green = -352 * u - 731 * v, blue = 1815 * u;
            if (!frame.full_range) {
                lum = (lum / 1024 - 16) * 1192;
                red = 1634 * v, green = -401 * u - 832 * v, blue = 2066 * u;
            }
            out[0] = byte((lum + red + 512) >> 10);
            out[1] = byte((lum + green + 512) >> 10);
            out[2] = byte((lum + blue + 512) >> 10);
        }
    }
    return photo;
}

#if defined(__ANDROID__)

std::optional<rn_photo> rn_read_frame(void * buffer, const rn_frame_options & options, std::string & error) {
    auto * hardware = static_cast<AHardwareBuffer *>(buffer);
    AHardwareBuffer_Desc desc{};
    AHardwareBuffer_describe(hardware, &desc);
    AHardwareBuffer_Planes planes{};
    if (AHardwareBuffer_lockPlanes(hardware, AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN, -1, nullptr, &planes) != 0) {
        error = "this frame can only be read by the graphics processor. Ask the camera for the pixel format 'yuv' or 'rgb'";
        return std::nullopt;
    }
    rn_frame_planes frame;
    frame.width  = desc.width;
    frame.height = desc.height;
    const auto plane = [&](uint32_t i, size_t offset) {
        return rn_frame_plane{ static_cast<const unsigned char *>(planes.planes[i].data) + offset, planes.planes[i].rowStride, planes.planes[i].pixelStride };
    };
    std::optional<rn_photo> photo;
    if (desc.format == AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM || desc.format == AHARDWAREBUFFER_FORMAT_R8G8B8X8_UNORM) {
        for (size_t c = 0; c < 3; c++) {
            frame.plane[c] = plane(0, c);
        }
        photo = rn_copy_frame(frame, options);
    } else if (desc.format == AHARDWAREBUFFER_FORMAT_Y8Cb8Cr8_420 && planes.planeCount == 3) {
        frame.yuv = true;
        for (uint32_t c = 0; c < 3; c++) {
            frame.plane[c] = plane(c, 0);
        }
        photo = rn_copy_frame(frame, options);
    } else {
        error = "frames of format " + std::to_string(desc.format) + " are not supported, only YUV and RGBA with 8 bits";
    }
    AHardwareBuffer_unlock(hardware, nullptr);
    return photo;
}

#elif defined(__APPLE__)

std::optional<rn_photo> rn_read_frame(void * buffer, const rn_frame_options & options, std::string & error) {
    auto pixels = static_cast<CVPixelBufferRef>(buffer);
    const OSType format = CVPixelBufferGetPixelFormatType(pixels);
    const bool rgb   = format == kCVPixelFormatType_32BGRA;
    const bool video = format == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange;
    if (!rgb && !video && format != kCVPixelFormatType_420YpCbCr8BiPlanarFullRange) {
        const char name[] = { static_cast<char>(format >> 24), static_cast<char>(format >> 16), static_cast<char>(format >> 8), static_cast<char>(format), 0 };
        error = std::string("frames of format '") + name + "' are not supported, only YUV and BGRA with 8 bits";
        return std::nullopt;
    }
    if (CVPixelBufferLockBaseAddress(pixels, kCVPixelBufferLock_ReadOnly) != kCVReturnSuccess) {
        error = "this frame cannot be read";
        return std::nullopt;
    }
    rn_frame_planes frame;
    frame.width      = static_cast<uint32_t>(CVPixelBufferGetWidth(pixels));
    frame.height     = static_cast<uint32_t>(CVPixelBufferGetHeight(pixels));
    frame.yuv        = !rgb;
    frame.full_range = !video;
    if (rgb) {
        const auto * data = static_cast<const unsigned char *>(CVPixelBufferGetBaseAddress(pixels));
        for (size_t c = 0; c < 3; c++) {
            frame.plane[c] = { data + 2 - c, CVPixelBufferGetBytesPerRow(pixels), 4 };
        }
    } else {
        const auto * color = static_cast<const unsigned char *>(CVPixelBufferGetBaseAddressOfPlane(pixels, 1));
        const size_t row   = CVPixelBufferGetBytesPerRowOfPlane(pixels, 1);
        frame.plane[0] = { static_cast<const unsigned char *>(CVPixelBufferGetBaseAddressOfPlane(pixels, 0)), CVPixelBufferGetBytesPerRowOfPlane(pixels, 0), 1 };
        frame.plane[1] = { color, row, 2 };
        frame.plane[2] = { color + 1, row, 2 };
    }
    auto photo = rn_copy_frame(frame, options);
    CVPixelBufferUnlockBaseAddress(pixels, kCVPixelBufferLock_ReadOnly);
    return photo;
}

#else

std::optional<rn_photo> rn_read_frame(void *, const rn_frame_options &, std::string & error) {
    error = "no camera frames here";
    return std::nullopt;
}

#endif

} // namespace facebook::react
