#include "rn-file.h"
#include "rn-test.h"

#include <cstdio>
#include <filesystem>
#include <fstream>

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
