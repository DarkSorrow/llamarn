#include "rn-photo.h"

#include <algorithm>
#include <memory>
#include <type_traits>

#if defined(__ANDROID__)
#include <android/bitmap.h>
#include <android/imagedecoder.h>
#elif defined(__APPLE__)
#include <CoreGraphics/CoreGraphics.h>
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

} // namespace facebook::react
