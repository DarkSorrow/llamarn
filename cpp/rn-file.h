#pragma once

#include <string>
#include <vector>

namespace facebook::react {

// The path in a file's address: file:///data/a.wav, file:/data/a.wav (as Java's File.toURI writes it) or a plain path.
std::string rn_plain_path(const std::string & address);

// A whole file. On Android also a content:// address, as a file picker or a gallery gives it: the file then need not
// be copied into the app first. Safe on any thread. Empty, with the reason in `error`, when it cannot be read.
std::vector<unsigned char> rn_read_file(const std::string & address, std::string & error);

} // namespace facebook::react
