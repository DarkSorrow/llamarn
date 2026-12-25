// The measurements of perf/cases.js and the conversations of perf/dialogs.js on this computer. Only with RN_PERF=1,
// see perf/run.py.
#include "js-host.h"
#include "rn-test.h"

#include <cstdlib>
#include <fstream>
#include <sstream>

static std::string read_file(const std::string & path) {
    std::ifstream     in(path);
    std::stringstream text;
    text << in.rdbuf();
    return text.str();
}

static void run_script(const std::string & script, bool talk = false) {
    if (!getenv("RN_PERF")) {
        RN_SKIP("set RN_PERF=1");
    }
    const auto env = [](const char * name) { return std::string(getenv(name) ? getenv(name) : ""); };
    const std::string perf = std::string(RN_TEST_ROOT) + "/../../perf/";

    rn_js_host js;
    const auto r = js.run("const module = {};\n" + read_file(perf + script) +
        "\nconst PICTURE = '" + std::string(RN_TEST_ROOT) + "/tools/mtmd/test-1.jpeg'" + ";\nconst REFS = " + read_file(perf + "audio/refs.json") + ", AUDIO = '" + perf + "audio/', PICTURES = '" + perf + "pictures/';\n" +
        "const ASR = { model: '" + env("RN_TEST_ASR_MODEL") + "', mmproj: '" + env("RN_TEST_ASR_MMPROJ") + "' };\n" + R"js(
        const info = () => llama.loadLlamaModelInfo(MODEL);
        const rows = await module.exports({
            initLlama: (options) => llama.initLlama(options),
            chat: MODEL,
            speech: ASR.model && { ...ASR, clips: Object.entries(REFS).map(([name, ref]) => ({ name, path: `${AUDIO}${name}.flac`, ...ref })) },
            vision: MMPROJ && { mmproj: MMPROJ, path: PICTURE },
            photos: Object.fromEntries(['sign_fr_640', 'sign_fr_1024', 'menu_ja_640'].map((name) => [name, `${PICTURES}${name}.jpeg`])),
            gpuLayers: async () => 0, // the GPU of a Mac says nothing about phones
            cpuMs: async () => cpuMs(),
            freeMB: async () => (await info()).availableMemoryMB,
            log: print,
            talk: )js" + std::string(talk ? "true" : "false") + R"js(,
        });
        const { totalMemoryBytes, description } = await info();
        return [{ device: 'Mac', ram_mb: Math.round(totalMemoryBytes / 1048576), chat_model: description }, ...rows, { done: true }];
    )js");
    for (const auto & row : r) {
        printf("PERF %s\n", row.dump().c_str());
    }
}

RN_TEST(js_perf) {
    run_script("cases.js");
}

RN_TEST(js_dialogs) {
    run_script("dialogs.js");
}

RN_TEST(js_talk) {
    run_script("dialogs.js", true);
}
