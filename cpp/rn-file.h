#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace facebook::react {

// The path in a file's address: file:///data/a.wav, file:/data/a.wav (as Java's File.toURI writes it) or a plain path.
std::string rn_plain_path(const std::string & address);

// A content:// address, as Android's file picker or a gallery gives it.
bool rn_is_content(const std::string & address);

// Why a file cannot be used. The codes reach the app (ModelFileError in NativeRNLlamaCpp.ts).
struct rn_file_error : std::runtime_error {
    static constexpr const char * NEEDS_COPY    = "needsCopy";    // not a file on this phone, or a model in several parts
    static constexpr const char * NO_PERMISSION = "noPermission";
    static constexpr const char * NOT_FOUND     = "notFound";
    static constexpr const char * NOT_A_MODEL   = "notAModel";

    const char * code;
    rn_file_error(const char * code, const std::string & text) : std::runtime_error(text), code(code) {}
};

// Opens a path or, on Android, a content:// address. Every call asks the app that owns the file again, so each
// open file has a place of its own to read from. Android does not let us open a second one through /proc/self/fd.
// Safe on any thread. Throws rn_file_error.
int rn_open_file(const std::string & address);

// A whole file. Empty, with the reason in `error`, when it cannot be read.
std::vector<unsigned char> rn_read_file(const std::string & address, std::string & error);

struct rn_file_facts {
    int64_t size    = 0; // bytes
    int64_t written = 0; // seconds since 1970
};
// Of a file on this phone. nullopt for anything else.
std::optional<rn_file_facts> rn_get_file_facts(const std::string & address);

// Throws rn_file_error when llama.cpp cannot load a model, or its mmproj, from this content:// address.
// Quick: reads the header only. A path is not looked at, it fails while loading.
void rn_check_model_address(const std::string & address);

// For tests: opens content:// addresses instead of Android. Empty puts Android back.
void rn_set_content_opener(std::function<int(const std::string &)> opener);

} // namespace facebook::react
