#include "rn-file.h"
#include "rn-test.h"

#include "rn-device.h"

#include "ggml-cpp.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>

#include <fcntl.h>
#include <unistd.h>

using namespace facebook::react;

RN_TEST(file_address_to_path) {
    RN_CHECK_EQ(rn_plain_path("/data/a.wav"), std::string("/data/a.wav"));
    RN_CHECK_EQ(rn_plain_path("file:///data/a.wav"), std::string("/data/a.wav"));
    RN_CHECK_EQ(rn_plain_path("file:/data/a.wav"), std::string("/data/a.wav")); // expo-audio on Android
    RN_CHECK_EQ(rn_plain_path("content://media/7"), std::string("content://media/7"));
    RN_CHECK_EQ(rn_plain_path("file:notes.txt"), std::string("file:notes.txt")); // a name, not an address
    RN_CHECK_EQ(rn_plain_path(""), std::string());
}

RN_TEST(file_is_read_whole) {
    const auto path = std::filesystem::temp_directory_path() / "rn-file-test.bin";
    std::string content = "one\0two\r\n";
    content.resize(100000, 'x');
    std::ofstream(path, std::ios::binary) << content;
    for (const std::string & address : { path.string(), "file://" + path.string(), "file:" + path.string() }) {
        std::string error;
        const auto bytes = rn_read_file(address, error);
        RN_CHECK_EQ(std::string(bytes.begin(), bytes.end()), content);
        RN_CHECK_EQ(error, std::string());
    }
    std::filesystem::remove(path);
}

RN_TEST(file_that_cannot_be_read_says_why) {
    const auto empty = std::filesystem::temp_directory_path() / "rn-file-empty.bin";
    std::ofstream(empty).close();
    const auto reason = [](const std::string & address) {
        std::string error;
        RN_CHECK(rn_read_file(address, error).empty());
        return error;
    };
    RN_CHECK_EQ(reason("file:///no/such/file.wav"), std::string("No such file or directory"));
    RN_CHECK_EQ(reason(empty.string()), std::string("the file is empty"));
    RN_CHECK_EQ(reason(std::filesystem::temp_directory_path().string()), std::string("Is a directory"));
    RN_CHECK_EQ(reason("content://media/external/audio/media/7"), std::string("content:// addresses only work on Android"));
    std::filesystem::remove(empty);
}

// Stands in for Android: content://test/<path> opens the file, as another app would hand it over.
struct content_files {
    static constexpr const char * PREFIX = "content://test";
    content_files() {
        rn_set_content_opener([](const std::string & address) { return open(address.substr(strlen(PREFIX)).c_str(), O_RDONLY); });
    }
    ~content_files() { rn_set_content_opener({}); }
};

static std::string refused(const std::string & address) {
    try {
        rn_check_model_address(address);
    } catch (const rn_file_error & e) {
        return e.code;
    }
    return "";
}

static std::filesystem::path vocab_file() {
    return std::filesystem::path(RN_TEST_ROOT) / "models" / "ggml-vocab-qwen2.gguf";
}

RN_TEST(model_address_is_refused_with_a_code) {
    const auto dir = std::filesystem::temp_directory_path();
    const auto text = dir / "rn-not-a-model.gguf", empty = dir / "rn-empty.gguf";
    std::ofstream(text) << "this is a text, and no model at all";
    std::ofstream(empty).close();
    {
        const content_files files;
        RN_CHECK_EQ(refused("content://test" + vocab_file().string()), std::string());
        RN_CHECK_EQ(refused("content://test" + text.string()),  std::string("notAModel"));
        RN_CHECK_EQ(refused("content://test" + empty.string()), std::string("notAModel"));
    }
    int ends[2] = {};
    RN_CHECK_EQ(pipe(ends), 0);
    rn_set_content_opener([&](const std::string &) { return dup(ends[0]); });
    const std::string stream = refused("content://drive/7");
    rn_set_content_opener([](const std::string &) -> int { throw rn_file_error(rn_file_error::NO_PERMISSION, "Permission Denial"); });
    const std::string locked = refused("content://test/x");
    rn_set_content_opener({});
    close(ends[0]);
    close(ends[1]);
    RN_CHECK_EQ(stream, std::string("needsCopy"));
    RN_CHECK_EQ(locked, std::string("noPermission"));
    // A path is not looked at here: it fails later, as before.
    RN_CHECK_EQ(refused("/no/such/model.gguf"), std::string());
    std::filesystem::remove(text);
    std::filesystem::remove(empty);
}

RN_TEST(model_in_parts_is_refused_by_address) {
    gguf_context_ptr parts(gguf_init_empty());
    gguf_set_val_str(parts.get(), "general.architecture", "llama");
    gguf_set_val_u16(parts.get(), "split.no", 0);
    gguf_set_val_u16(parts.get(), "split.count", 2);
    const auto path = std::filesystem::temp_directory_path() / "rn-part-00001-of-00002.gguf";
    RN_CHECK(gguf_write_to_file(parts.get(), path.c_str(), true));
    const content_files files;
    const std::string code = refused("content://test" + path.string());
    std::filesystem::remove(path);
    RN_CHECK_EQ(code, std::string("needsCopy"));
}

RN_TEST(model_id_of_an_address) {
    const content_files files;
    const std::string path = vocab_file().string();
    const std::string id = rn_model_id("content://test" + path);
    RN_CHECK(!id.empty());
    RN_CHECK_EQ(rn_model_id("content://test" + path), id);
    // The same size and date as by its path
    RN_CHECK_EQ(id.substr(id.find(' ')), rn_model_id(path).substr(rn_model_id(path).find(' ')));
    RN_CHECK_EQ(rn_model_id("content://test/no/such/file"), std::string());
}
