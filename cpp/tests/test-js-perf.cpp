// The measurements of perf/cases.js, the conversations of perf/dialogs.js and the models of perf/models.js on this computer. Only with RN_PERF=1,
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
    const auto r = js.run("const module = {};\n" + read_file(script[0] == '/' ? script : perf + script) +
        "\nconst PICTURE = '" + std::string(RN_TEST_ROOT) + "/tools/mtmd/test-1.jpeg'" + ";\nconst REFS = " + read_file(perf + "audio/refs.json") + ", AUDIO = '" + perf + "audio/', PICTURES = '" + perf + "pictures/';\n" +
        "const MODELS_FOLDER = '" + perf + "../build/models/', ONLY = '" + env("RN_PERF_MODELS") + "';\n" + "const SETTINGS = " + (getenv("RN_PERF_SETTINGS") ? env("RN_PERF_SETTINGS") : "{}") + ";\n" + "const TUNING = '" + env("RN_PERF_TUNING") + "';\n" + "const ASR = { model: '" + env("RN_TEST_ASR_MODEL") + "', mmproj: '" + env("RN_TEST_ASR_MMPROJ") + "' };\n" + R"js(
        const info = () => llama.loadLlamaModelInfo(MODEL);
        // RN_PERF_OPTIONS: more options for initLlama, such as {"speculative":{"types":["ngram"]}}. With guesses, how
        // many were right, for replies that call a tool and for the others.
        const guesses = { tool: [0, 0, 0], text: [0, 0, 0] };
        const counted = (model) => new Proxy(model, { get: (from, name) => name !== 'completion' ? from[name] : async (...args) => {
            const [asked, ...rest] = args; // RN_PERF_SETTINGS: more options for every completion, such as {"temperature":0.7}
            const reply = await from.completion({ ...asked, ...SETTINGS }, ...rest);
            const sum = guesses[reply.tool_calls && reply.tool_calls.length ? 'tool' : 'text'];
            [reply.tokens_predicted, reply.draft_tokens, reply.draft_tokens_accepted].forEach((n, i) => { sum[i] += n || 0; });
            return reply;
        } });
        const rows = await module.exports({
            initLlama: async (options) => counted(await llama.initLlama({ ...options, ...)js" + (getenv("RN_PERF_OPTIONS") ? env("RN_PERF_OPTIONS") : "{}") + R"js( })),
            chat: MODEL,
            speech: ASR.model && { ...ASR, clips: Object.entries(REFS).map(([name, ref]) => ({ name, path: `${AUDIO}${name}.flac`, ...ref })) },
            vision: MMPROJ && { mmproj: MMPROJ, path: PICTURE },
            photos: { ...Object.fromEntries(['sign_fr_640', 'sign_fr_1024', 'menu_ja_640', 'sign_fr_12mp', 'sign_fr_sideways', 'receipt_fr_12mp']
                .map((name) => [name, `${PICTURES}${name}.jpeg`])), sign_fr_heic: `${PICTURES}sign_fr_heic.photo` },
            mmproj: MMPROJ,
            // For models.js: the files of build/models. RN_PERF_MODELS is a list of names.
            find: async (file) => `${MODELS_FOLDER}${file.slice(file.lastIndexOf('/') + 1)}`,
            layers: async () => 0,
            only: ONLY ? ONLY.split(',') : null,
            gpuLayers: async () => 0, // the GPU of a Mac says nothing about phones
            cpuMs: async () => cpuMs(),
            freeMB: async () => (await info()).availableMemoryMB,
            log: print,
            gapMs: () => () => 0,
            larger: async () => null,
            report: (row) => print(`PERF ${JSON.stringify(row)}`),
            ...(TUNING && { what: TUNING.split(',') }),
            talk: )js" + std::string(!talk ? "false" : getenv("RN_PERF_TALK") ? "'" + env("RN_PERF_TALK") + "'" : "true") + R"js(,
        });
        const { totalMemoryBytes, description } = await info();
        if (!rows) return []; // tuning.js prints what it finds
        return [{ device: 'Mac', ram_mb: Math.round(totalMemoryBytes / 1048576), chat_model: description }, ...rows, { guesses }, { done: true }];
    )js");
    for (const auto & row : r) {
        printf("PERF %s\n", row.dump().c_str());
    }
}

RN_TEST(js_perf) {
    run_script("cases.js");
}

// Only shows that the script works: what it measures is about phones.
RN_TEST(js_tuning) {
    run_script("tuning.js");
}

RN_TEST(js_models) {
    run_script("models.js");
}

RN_TEST(js_dialogs) {
    run_script("dialogs.js");
}

RN_TEST(js_talk) {
    run_script("dialogs.js", true);
}

// Any other script of this kind, by its full path.
RN_TEST(js_script) {
    if (!getenv("RN_PERF_SCRIPT")) {
        RN_SKIP("set RN_PERF_SCRIPT");
    }
    run_script(getenv("RN_PERF_SCRIPT"));
}
