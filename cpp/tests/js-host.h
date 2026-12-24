#pragma once

#include "nlohmann/json.hpp"

#include <memory>
#include <string>

// The Turbo Module as an app sees it: real JavaScript (Hermes) calling the real module.
// Needs the example app's pods, see RN_TESTS_WITH_JS in CMakeLists.txt.
class rn_js_host {
public:
    rn_js_host();
    ~rn_js_host();

    // Runs `body` as an async function and returns what it returns. A rejection or an exception fails the test.
    // In scope: llama (the module), MODEL and MMPROJ (paths, "" when unset), memoryMB(), cpuMs(), gc(), sleep(ms), print(text).
    nlohmann::json run(const std::string & body);

private:
    struct impl;
    std::unique_ptr<impl> impl_;
};
