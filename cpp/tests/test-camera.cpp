// Frames of the live camera. Needs no model and no llama.cpp, so it also builds alone for a phone.
#include "camera-frames.h"
#include "rn-photo.h"
#include "rn-test.h"

#include <array>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

using namespace facebook::react;

static std::optional<rn_photo> photo(const std::string & name) {
    const char * folder = getenv("RN_TEST_PICTURES");
    std::ifstream in(std::string(folder ? folder : RN_TEST_ROOT "/../../perf/pictures") + "/" + name, std::ios::binary);
    const std::vector<unsigned char> bytes{ std::istreambuf_iterator<char>(in), {} };
    return rn_decode_photo(bytes.data(), bytes.size());
}

static double difference(const rn_photo & a, const rn_photo & b) {
    if (a.width != b.width || a.height != b.height || a.rgb.size() != b.rgb.size()) {
        return 999;
    }
    double sum = 0;
    for (size_t i = 0; i < a.rgb.size(); i++) {
        sum += std::abs(int(a.rgb[i]) - int(b.rgb[i]));
    }
    return sum / static_cast<double>(a.rgb.size());
}

RN_TEST(frame_in_every_layout_and_direction) {
    const auto upright = photo("sign_fr_640.jpeg");
    RN_CHECK(upright.has_value());
    for (const char * layout : { "rgba", "bgra", "nv12", "nv21", "i420", "nv12-video" }) {
        for (const char * orientation : { "up", "left", "right", "down" }) {
            for (const bool mirrored : { false, true }) {
                const auto f = make_frame(turned(*upright, orientation, mirrored), layout);
                rn_frame_options options;
                RN_CHECK(rn_frame_orientation(orientation, options.turn));
                options.mirrored = mirrored;
                const double d = difference(rn_copy_frame(f.planes, options), *upright);
                if (d >= 2.5) printf("     %s %s %d: %.2f\n", layout, orientation, mirrored, d);
                RN_CHECK(d < 2.5);
            }
        }
    }
    rn_turn turn;
    RN_CHECK(!rn_frame_orientation("sideways", turn));
}

static rn_photo averaged(const rn_photo & p, uint32_t box) {
    rn_photo out{ p.width / box, p.height / box, {} };
    for (uint32_t y = 0; y < out.height; y++) {
        for (uint32_t x = 0; x < out.width; x++) {
            for (uint32_t c = 0; c < 3; c++) {
                uint32_t sum = 0;
                for (uint32_t i = 0; i < box * box; i++) {
                    sum += p.rgb[(size_t(y * box + i / box) * p.width + x * box + i % box) * 3 + c];
                }
                out.rgb.push_back(static_cast<unsigned char>(sum / (box * box)));
            }
        }
    }
    return out;
}

// Made smaller by a whole number, each pixel the average of those it stands for.
RN_TEST(frame_is_made_smaller) {
    const auto large = photo("sign_fr_12mp.jpeg"); // 2048 x 1536
    const auto f     = make_frame(*large, "nv12");
    for (const auto & [max_side, width, height] : std::vector<std::array<uint32_t, 3>>{ { 4000, 2048, 1536 }, { 1024, 1024, 768 }, { 1000, 682, 512 } }) {
        rn_frame_options options;
        options.max_side = max_side;
        const auto small = rn_copy_frame(f.planes, options);
        RN_CHECK_EQ(small.width, width);
        RN_CHECK_EQ(small.height, height);
        const rn_photo wanted = averaged(*large, large->width / width);
        RN_CHECK(difference(small, wanted) < 3);
    }
}

#if defined(__APPLE__)
RN_TEST(frame_of_an_iphone) {
    const auto upright = photo("sign_fr_640.jpeg");
    for (const OSType format : { kCVPixelFormatType_32BGRA, kCVPixelFormatType_420YpCbCr8BiPlanarFullRange, kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange }) {
        CVPixelBufferRef buffer = make_pixel_buffer(turned(*upright, "right", false), format);
        std::string error;
        rn_frame_options options;
        options.turn = rn_turn::counterclockwise;
        const auto read = rn_read_frame(buffer, options, error);
        CVPixelBufferRelease(buffer);
        RN_CHECK(read.has_value());
        RN_CHECK(difference(*read, *upright) < 2.5);
    }
    CVPixelBufferRef other = nullptr;
    CVPixelBufferCreate(nullptr, 64, 64, kCVPixelFormatType_420YpCbCr10BiPlanarFullRange, nullptr, &other);
    std::string error;
    RN_CHECK(!rn_read_frame(other, {}, error).has_value());
    CVPixelBufferRelease(other);
    RN_CHECK(error.find("'xf20'") != std::string::npos);
}
#endif

#if defined(__ANDROID__)
RN_TEST(frame_of_an_android_phone) {
    const auto upright = photo("sign_fr_640.jpeg");
    RN_CHECK(upright.has_value());
    for (const uint32_t format : { (uint32_t) AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM, (uint32_t) AHARDWAREBUFFER_FORMAT_Y8Cb8Cr8_420 }) {
        AHardwareBuffer * buffer = make_hardware_buffer(turned(*upright, "left", false), format);
        RN_CHECK(buffer != nullptr);
        std::string error;
        rn_frame_options options;
        options.turn = rn_turn::clockwise;
        const auto read = rn_read_frame(buffer, options, error);
        AHardwareBuffer_release(buffer);
        if (!read) printf("     %s\n", error.c_str());
        RN_CHECK(read.has_value());
        const double d = difference(*read, *upright);
        printf("     format %u: %.2f\n", format, d);
        RN_CHECK(d < 2.5);
    }
    AHardwareBuffer_Desc desc{ 64, 64, 1, AHARDWAREBUFFER_FORMAT_R16G16B16A16_FLOAT, AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN | AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN, 0, 0, 0 };
    AHardwareBuffer * other = nullptr;
    if (AHardwareBuffer_allocate(&desc, &other) == 0) {
        std::string error;
        RN_CHECK(!rn_read_frame(other, {}, error).has_value());
        RN_CHECK(!error.empty());
        AHardwareBuffer_release(other);
    }
}
#endif
