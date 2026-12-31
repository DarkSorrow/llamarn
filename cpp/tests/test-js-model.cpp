// Life of a model object: several at once, release, stop. Through JavaScript, as an app uses it.
#include "camera-frames.h"
#include "fixtures.h"
#include "js-host.h"
#include "rn-file.h"
#include "rn-utils.h"
#include "rn-test.h"

#include <thread>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>

#include <fcntl.h>

using namespace facebook::react;

static void need_model() {
    const char * model = getenv("RN_TEST_MODEL");
    if (!model || !*model) {
        RN_SKIP("set RN_TEST_MODEL");
    }
}

RN_TEST(js_two_models_work_side_by_side) {
    need_model();
    rn_js_host js;
    const auto r = js.run(R"js(
        const a = await llama.initLlama({ model: MODEL, n_ctx: 512,  n_gpu_layers: 0 });
        const b = await llama.initLlama({ model: MODEL, n_ctx: 1024, n_gpu_layers: 0 });
        const ask = { prompt: 'The capital of France is', n_predict: 4, temperature: 0 };
        const fromB = await b.completion(ask);
        const fromA = await a.completion(ask);
        const sizes = [a.n_ctx, b.n_ctx];
        await b.release();
        const afterB = await a.completion(ask);
        await a.release();
        return { sizes, fromA: fromA.content, fromB: fromB.content, afterB: afterB.content };
    )js");
    RN_CHECK_EQ(r["sizes"][0].get<int>(), 512);
    RN_CHECK_EQ(r["sizes"][1].get<int>(), 1024);
    RN_CHECK(!r["fromA"].get<std::string>().empty());
    RN_CHECK_EQ(r["fromB"], r["fromA"]);
    RN_CHECK_EQ(r["afterB"], r["fromA"]);
}

RN_TEST(js_suggested_chunk_size_fits_the_processor) {
    need_model();
    rn_js_host js;
    const auto r = js.run(R"js(
        const info = await llama.loadLlamaModelInfo(MODEL);
        return { cpu: info.isCpuOnly, size: info.suggestedChunkSize };
    )js");
    if (!r["cpu"].get<bool>()) {
        RN_SKIP("the model runs on a GPU here");
    }
    RN_CHECK_EQ(r["size"].get<int>(), 256); // a Mac counts as an iPhone
}

RN_TEST(js_release_gives_the_memory_back) {
    need_model();
    rn_js_host js;
    const auto r = js.run(R"js(
        const load = () => llama.initLlama({ model: MODEL, n_ctx: 512, n_gpu_layers: 0, use_mmap: false });
        const before = memoryMB();
        const model = await load();
        const loaded = memoryMB();
        const released = model.release();
        const isPromise = typeof released?.then === 'function';
        await released;
        return { before, loaded, after: memoryMB(), isPromise };
    )js");
    const double used = r["loaded"].get<double>() - r["before"].get<double>();
    const double left = r["after"].get<double>()  - r["before"].get<double>();
    RN_CHECK(used > 200);
    RN_CHECK(left < used * 0.2);
    RN_CHECK(r["isPromise"].get<bool>());
}

RN_TEST(js_unused_model_is_freed_by_the_garbage_collector) {
    need_model();
    rn_js_host js;
    const auto r = js.run(R"js(
        const load = () => llama.initLlama({ model: MODEL, n_ctx: 512, n_gpu_layers: 0, use_mmap: false });
        const before = memoryMB();
        const loaded = await (async () => { const model = await load(); return model.n_ctx && memoryMB(); })();
        await sleep(10);
        gc();
        await sleep(300);
        return { before, loaded, after: memoryMB() };
    )js");
    const double used = r["loaded"].get<double>() - r["before"].get<double>();
    const double left = r["after"].get<double>()  - r["before"].get<double>();
    RN_CHECK(used > 200);
    RN_CHECK(left < used * 0.2);
}

RN_TEST(js_release_stops_a_running_reply) {
    need_model();
    rn_js_host js;
    const auto r = js.run(R"js(
        const model = await llama.initLlama({ model: MODEL, n_ctx: 2048, n_gpu_layers: 0 });
        let started;
        const firstToken = new Promise((done) => { started = done; });
        const settle = (promise) => promise.then(() => 'resolved', (error) => 'rejected: ' + String(error));
        const running = settle(model.completion({ prompt: 'Count: 1 2 3', n_predict: 1500, ignore_eos: true }, () => started()));
        const waiting = settle(model.completion({ prompt: 'Hello', n_predict: 1500, ignore_eos: true }));
        await firstToken;
        const from = Date.now();
        await model.release();
        const ms = Date.now() - from;
        let use = 'no error';
        try { model.tokenize({ content: 'a' }); } catch (error) { use = error.message; }
        await model.release(); // a second call is harmless
        return { ms, running: await running, waiting: await waiting, use, stop: await settle(Promise.resolve(model.stopCompletion())) };
    )js");
    RN_CHECK(r["ms"].get<double>() < 1000);
    RN_CHECK(r["running"].get<std::string>().find("released") != std::string::npos);
    RN_CHECK(r["waiting"].get<std::string>().find("released") != std::string::npos);
    RN_CHECK(r["use"].get<std::string>().find("Model not loaded") != std::string::npos);
    RN_CHECK_EQ(r["stop"].get<std::string>(), std::string("resolved"));
}

RN_TEST(js_streamed_pieces_add_up_to_the_reply) {
    need_model();
    rn_js_host js;
    const auto r = js.run(R"js(
        const model = await llama.initLlama({ model: MODEL, n_ctx: 1024, n_gpu_layers: 0, use_jinja: true });
        const pieces = [];
        const reply = await model.completion(
            { messages: [{ role: 'user', content: 'List three colours.' }], n_predict: 40, temperature: 0 },
            (piece) => pieces.push(piece));
        await model.release();
        return { streamed: pieces.map((piece) => piece.content || '').join(''),
                 content: reply.choices[0].message.content, count: pieces.length };
    )js");
    RN_CHECK(r["count"].get<int>() > 1);
    RN_CHECK(!r["content"].get<std::string>().empty());
    RN_CHECK_EQ(r["streamed"], r["content"]);
}

RN_TEST(js_embedding_leaves_the_chat_usable) {
    need_model();
    rn_js_host js;
    const auto r = js.run(R"js(
        const model = await llama.initLlama({ model: MODEL, n_ctx: 512, n_gpu_layers: 0, embedding: true });
        const embed = async (content) => (await model.embedding({ content })).data[0].embedding;
        const [a, b, c] = [await embed('a red car'), await embed('a red car'), await embed('quantum physics')];
        const size = model.n_embd;
        const error = await Promise.resolve().then(() => model.embedding({})).then(() => '', (e) => e.message || String(e));
        await model.release();
        return { size, length: a.length, same: a.every((v, i) => v === b[i]), other: a.every((v, i) => v === c[i]), error };
    )js");
    RN_CHECK_EQ(r["length"], r["size"]);
    RN_CHECK(r["same"].get<bool>());
    RN_CHECK(!r["other"].get<bool>());
    RN_CHECK(r["error"].get<std::string>().find("requires") != std::string::npos);
}

RN_TEST(js_image_calls) {
    need_model();
    const char * mmproj = getenv("RN_TEST_MMPROJ");
    if (!mmproj || !*mmproj) {
        RN_SKIP("set RN_TEST_MMPROJ");
    }
    rn_js_host js;
    const auto r = js.run(std::string("const IMAGE = '") + RN_TEST_ROOT + "/tools/mtmd/test-1.jpeg';" + R"js(
        const model = await llama.initLlama({ model: MODEL, mmproj: MMPROJ, n_ctx: 2048, n_gpu_layers: 0, use_jinja: true,
                                              capabilities: ['image-encode', 'vision-reasoning', 'vision-chat'] });
        const settle = (promise) => promise.then(() => 'resolved', (error) => String(error && error.message || error));
        const embedded = await model.embedImage(IMAGE, { normalize: true });
        const tokens = async (image_max_tokens) => {
            const other = await llama.initLlama({ model: MODEL, mmproj: MMPROJ, n_ctx: 512, n_gpu_layers: 0, capabilities: ['image-encode'], image_max_tokens });
            const { n_tokens } = await other.embedImage(IMAGE);
            await other.release();
            return n_tokens;
        };
        const small_tokens = await tokens(100), more_tokens = await tokens(400);
        const seen = await model.visionReasoning(IMAGE, { prompt: 'Which newspaper is this? Answer with its name only.', temperature: 0 });
        const chat = await model.completion({ n_predict: 4, temperature: 0, messages: [{ role: 'user', content: [
            { type: 'image_url', image_url: { url: `file://${IMAGE}` } }, { type: 'text', text: 'Which newspaper is this?' }] }] });
        const missing = await settle(model.embedImage('/no/such/image.png'));
        const missing2 = await settle(model.visionReasoning('/no/such/image.png'));
        let undeclared = '';
        try { await model.transcribeAudio('/a.wav'); } catch (error) { undeclared = error.message; }
        await model.release();
        return { length: embedded.embedding.length, expected: embedded.n_tokens * embedded.n_embd,
                 norm: Math.sqrt(embedded.embedding.reduce((sum, v) => sum + v * v, 0)),
                 text: seen.raw_text.toLowerCase(), image_tokens: embedded.n_tokens, small_tokens, more_tokens, usage: chat.usage, missing, missing2, undeclared };
    )js");
    RN_CHECK(r["length"].get<int>() > 0);
    RN_CHECK_EQ(r["length"], r["expected"]);
    printf("     %d, %d and %d tokens\n", r["small_tokens"].get<int>(), r["image_tokens"].get<int>(), r["more_tokens"].get<int>());
    RN_CHECK(r["image_tokens"].get<int>() <= 280);                       // the default of the CPU
    RN_CHECK(r["more_tokens"].get<int>() <= 400);
    if (strstr(getenv("RN_TEST_MODEL"), "Qwen")) { // others have a few sizes only
        RN_CHECK(r["small_tokens"].get<int>() <= 100);
        RN_CHECK(r["image_tokens"].get<int>() > 200);
        RN_CHECK(r["more_tokens"].get<int>() > 280);                     // what the app says wins
    }
    RN_CHECK(std::abs(r["norm"].get<double>() - 1.0) < 1e-3);
    RN_CHECK(r["text"].get<std::string>().find("new york times") != std::string::npos);
    RN_CHECK(r["usage"]["prompt_tokens"].get<int>() > r["image_tokens"].get<int>());
    RN_CHECK_EQ(r["usage"]["total_tokens"].get<int>(), r["usage"]["prompt_tokens"].get<int>() + r["usage"]["completion_tokens"].get<int>());
    RN_CHECK(r["missing"].get<std::string>().find("Failed to load image") != std::string::npos);
    RN_CHECK(r["missing2"].get<std::string>() != "resolved");
    RN_CHECK(r["undeclared"].get<std::string>().find("audio-transcribe") != std::string::npos);
}

RN_TEST(js_smaller_cache) {
    need_model();
    rn_js_host js;
    const auto r = js.run(R"js(
        const wrong = await Promise.resolve().then(() => llama.initLlama({ model: MODEL, cache_type_k: 'q4_0' })).then(() => '', (e) => e.message);
        const plain = await llama.initLlama({ model: MODEL, n_ctx: 512, n_gpu_layers: 0 });
        const usual = [plain.cache_type_k, plain.cache_type_v];
        await plain.release();
        const model = await llama.initLlama({ model: MODEL, n_ctx: 512, n_gpu_layers: 0, use_jinja: true, cache_type_k: 'q8_0', cache_type_v: 'q8_0' });
        const types = [model.cache_type_k, model.cache_type_v];
        const messages = [{ role: 'user', content: 'What is the capital of France? One word.' }];
        const first = (await model.completion({ messages, n_predict: 12, temperature: 0 })).choices[0].message.content;
        // Longer than the context, so its first half is dropped and the rest is moved.
        let written = 0;
        const long = await model.completion({ prompt: 'Once upon a time', ignore_eos: true, temperature: 0 }, () => { if (++written === 700) model.stopCompletion(); });
        const after = (await model.completion({ messages, n_predict: 12, temperature: 0 })).choices[0].message.content;
        await model.release();
        return { wrong, usual, types, first, after, written: long.tokens_predicted };
    )js");
    RN_CHECK(r["wrong"].get<std::string>().find("cache_type_k must be 'f16' or 'q8_0'") != std::string::npos);
    RN_CHECK_EQ(r["usual"].dump(), std::string(R"(["f16","f16"])"));
    RN_CHECK_EQ(r["types"].dump(), std::string(R"(["q8_0","q8_0"])"));
    RN_CHECK(r["first"].get<std::string>().find("Paris") != std::string::npos);
    RN_CHECK_EQ(r["first"], r["after"]);
    printf("     wrote %d\n", r["written"].get<int>());
    RN_CHECK(r["written"].get<int>() >= (strstr(getenv("RN_TEST_MODEL"), "Qwen3.5") ? 500 : 700)); // that one cannot move, and stops
}

#if defined(__APPLE__)
RN_TEST(js_camera_frames) {
    need_model();
    const char * mmproj = getenv("RN_TEST_MMPROJ");
    if (!mmproj || !*mmproj) {
        RN_SKIP("set RN_TEST_MMPROJ");
    }
    std::ifstream in(std::string(RN_TEST_ROOT) + "/../../perf/pictures/sign_fr_640.jpeg", std::ios::binary);
    const std::vector<unsigned char> file{ std::istreambuf_iterator<char>(in), {} };
    const auto sign = rn_decode_photo(file.data(), file.size());
    RN_CHECK(sign.has_value());
    const std::vector<CVPixelBufferRef> buffers{
        make_pixel_buffer(*sign, kCVPixelFormatType_32BGRA),
        make_pixel_buffer(turned(*sign, "left", false), kCVPixelFormatType_32BGRA),
        make_pixel_buffer(turned(*sign, "right", false), kCVPixelFormatType_420YpCbCr8BiPlanarFullRange),
    };
    std::string pointers = "const FRAMES = [";
    for (CVPixelBufferRef buffer : buffers) {
        pointers += "{ pointer: BigInt('" + std::to_string(reinterpret_cast<uintptr_t>(buffer)) + "') },";
    }
    rn_js_host js;
    const auto r = js.run(pointers + "];" + R"js(
        const model = await llama.initLlama({ model: MODEL, mmproj: MMPROJ, n_ctx: 2048, n_gpu_layers: 0, use_jinja: true, reasoning_budget: 0,
                                              capabilities: ['image-encode', 'vision-reasoning'] });
        const why = (...args) => { try { model.runOnFrame(...args); return ''; } catch (error) { return error.message; } };
        const errors = [why({}, 'image-encode'), why({ pointer: 5 }, 'image-encode'), why({ pointer: BigInt(0) }, 'image-encode'),
                        why(FRAMES[0], 'audio-transcribe'), why(FRAMES[0], 'image-encode', { orientation: 'sideways' })];
        const first = model.runOnFrame(FRAMES[0], 'image-encode');
        const dropped = await model.runOnFrame(FRAMES[1], 'image-encode');
        const upright = await first;
        const turned = await model.runOnFrame(FRAMES[1], 'image-encode', { orientation: 'left' });
        const small = await model.runOnFrame(FRAMES[0], 'image-encode', { maxSize: 224 });
        const seen = await model.runOnFrame(FRAMES[2], 'vision-reasoning', { orientation: 'right', prompt: 'Write down the text of this sign.' });
        const again = await model.runOnFrame(FRAMES[2], 'vision-reasoning', { orientation: 'up', prompt: 'Is this picture wide or tall?' });
        await model.release();
        return { errors, dropped, same: upright.embedding.length === turned.embedding.length && upright.embedding.every((v, i) => v === turned.embedding[i]),
                 tokens: upright.n_tokens, small: small.n_tokens, text: seen.raw_text, again: again.raw_text };
    )js");
    for (CVPixelBufferRef buffer : buffers) {
        CVPixelBufferRelease(buffer);
    }
    printf("     %s\n     %s\n", r["text"].get<std::string>().c_str(), r["again"].get<std::string>().c_str());
    for (const auto & error : r["errors"]) {
        RN_CHECK(!error.get<std::string>().empty());
    }
    RN_CHECK(r["dropped"].is_null());
    RN_CHECK(r["same"].get<bool>());
    RN_CHECK(r["tokens"].get<int>() <= 280);
    RN_CHECK(r["small"].get<int>() <= r["tokens"].get<int>());
    RN_CHECK(!r["again"].get<std::string>().empty());
}
#endif

// An app writes model.stopCompletion().catch(...): a plain value would close it there.
RN_TEST(js_stop_gives_a_promise) {
    need_model();
    rn_js_host js;
    const auto r = js.run(R"js(
        const model = await llama.initLlama({ model: MODEL, n_ctx: 512, n_gpu_layers: 0 });
        const plain = [];
        const asked = async (name, value) => { if (typeof value?.then !== 'function') plain.push(name); return value; };
        const nothing = await asked('stopCompletion', model.stopCompletion());
        await asked('isMultimodalEnabled', model.isMultimodalEnabled());
        await asked('getSupportedModalities', model.getSupportedModalities());
        await asked('release', model.release());
        await asked('stopCompletion after release', model.stopCompletion());
        return { plain, nothing: nothing === undefined };
    )js");
    RN_CHECK_EQ(r["plain"].dump(), std::string("[]"));
    RN_CHECK(r["nothing"].get<bool>());
}

RN_TEST(js_stop_right_after_the_start) {
    need_model();
    rn_js_host js;
    const auto r = js.run(R"js(
        const model = await llama.initLlama({ model: MODEL, n_ctx: 2048, n_gpu_layers: 0 });
        const ask = { prompt: 'Count: 1 2 3', n_predict: 1500, ignore_eos: true };
        const from = Date.now();
        const both = [model.completion(ask), model.completion(ask)];
        model.stopCompletion();
        await Promise.allSettled(both);
        const ms = Date.now() - from;
        const next = await model.completion({ prompt: 'The capital of France is', n_predict: 4, temperature: 0 });
        await model.release();
        return { ms, next: next.content };
    )js");
    RN_CHECK(r["ms"].get<double>() < 1500);
    RN_CHECK(!r["next"].get<std::string>().empty());
}

RN_TEST(js_reload_during_a_reply) {
    need_model();
    const auto from = std::chrono::steady_clock::now();
    {
        rn_js_host js; // gone at the end of this block, as when the app reloads
        js.run(R"js(
            const model = await llama.initLlama({ model: MODEL, n_ctx: 2048, n_gpu_layers: 0 });
            globalThis.model = model;
            await new Promise((started) => {
                model.completion({ prompt: 'Count: 1 2 3', n_predict: 1500, ignore_eos: true }, () => started()).catch(() => {});
            });
        )js");
    }
    // The model still works after the reload, and the old reply no longer uses the processor.
    rn_js_host js;
    const auto r = js.run(R"js(
        const model = await llama.initLlama({ model: MODEL, n_ctx: 512, n_gpu_layers: 0 });
        const reply = await model.completion({ prompt: 'The capital of France is', n_predict: 4, temperature: 0 });
        await sleep(200);
        const idle = cpuMs();
        await sleep(300);
        const used = cpuMs() - idle;
        await model.release();
        return { reply: reply.content, used };
    )js");
    RN_CHECK(!r["reply"].get<std::string>().empty());
    RN_CHECK(r["used"].get<double>() < 100);
    RN_CHECK(std::chrono::steady_clock::now() - from < std::chrono::seconds(30));
}

// The app reloads while a background thread is about to leave the call that handed its result to JS. That
// thread must not be the one that frees the JS function: the runtime it belongs to is gone.
RN_TEST(js_reload_right_after_a_result) {
    {
        rn_js_host js;
        js.hold_callers(std::chrono::milliseconds(100));
        js.run("await llama.loadLlamaModelInfo('/no/such/model.gguf').catch(() => {});");
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    need_model();
    {
        rn_js_host js;
        js.hold_callers(std::chrono::milliseconds(100));
        js.run(R"js(
            const model = await llama.initLlama({ model: MODEL, n_ctx: 512, n_gpu_layers: 0 });
            await new Promise((started) => {
                model.completion({ prompt: 'Count: 1 2 3', n_predict: 200, ignore_eos: true }, () => started()).catch(() => {});
            });
        )js");
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
}

RN_TEST(js_results_have_the_fields_of_the_types) {
    need_model();
    rn_js_host js;
    const auto r = js.run(R"js(
        const model = await llama.initLlama({ model: MODEL, n_ctx: 512, n_gpu_layers: 0, use_jinja: true });
        const plain = await model.completion({ prompt: 'The capital of France is', n_predict: 4, temperature: 0 });
        const chat = await model.completion({ messages: [{ role: 'user', content: 'Say hello.' }], n_predict: 8, temperature: 0 });
        const { tokens } = await model.tokenize({ content: 'a red car', with_pieces: true });
        const { content } = await model.detokenize({ tokens: tokens.map((token) => token.id) });
        const { backend: on, n_gpu_layers: layers, n_threads: threads } = model;
        const names = Object.keys(model);
        await model.release();
        return { plain, chat, on, layers, threads, names, pieces: tokens.map((token) => token.piece).join(''), content };
    )js");
    RN_CHECK_EQ(r["on"].get<std::string>(), "cpu");
    RN_CHECK_EQ(r["layers"].get<int>(), 0);
    RN_CHECK(r["threads"].get<int>() >= 1);
    for (const char * name : { "backend", "n_gpu_layers", "n_threads" }) {
        RN_CHECK(std::find(r["names"].begin(), r["names"].end(), name) != r["names"].end());
    }
    RN_CHECK(r["plain"]["success"].get<bool>());
    RN_CHECK(r["chat"]["success"].get<bool>());
    RN_CHECK(!r["plain"]["content"].get<std::string>().empty());
    RN_CHECK_EQ(r["plain"]["text"], r["plain"]["content"]);
    RN_CHECK_EQ(r["plain"]["tokens_predicted"].get<int>(), 4);
    RN_CHECK_EQ(r["chat"]["text"], r["chat"]["choices"][0]["message"]["content"]);
    RN_CHECK_EQ(r["chat"]["tokens_predicted"], r["chat"]["usage"]["completion_tokens"]);
    RN_CHECK_EQ(r["pieces"].get<std::string>(), "a red car");
    RN_CHECK_EQ(r["content"].get<std::string>(), "a red car");
}

// Guessing ahead: the option, the counts in the result, and a release in the middle.
RN_TEST(js_speculative) {
    need_model();
    rn_js_host js;
    const auto r = js.run(R"js(
        const load = (speculative) => llama.initLlama({ model: MODEL, n_ctx: 1024, n_gpu_layers: 0, use_jinja: true, speculative });
        const list = 'Repeat exactly: INV-2041 Clara Weiss 1,250.00 EUR open, INV-2042 Tom Baker 89.90 EUR paid, INV-2043 Lena Hoffmann 4,300.00 EUR open';
        const ask = (model) => model.completion({ messages: [{ role: 'user', content: list }], max_tokens: 100, temperature: 0 });
        const off = await load({ types: [] });
        const plain = await ask(off);
        await off.release();
        const model = await load({ types: ['ngram', 'mtp'], n_max: 6 });
        const chat = await ask(model);
        const text = await model.completion({ prompt: list + '. ' + list, max_tokens: 60, temperature: 0 });
        let [n, released] = [0, null];
        const finished = await model.completion({ messages: [{ role: 'user', content: list }], ignore_eos: true, max_tokens: 900 }, () => {
            if (++n === 12) released = model.release();
        }).then((reply) => reply.success, () => false);
        await released;
        let unknown = '';
        try { await load({ types: ['ngrams'] }); } catch (e) { unknown = e.message; }
        return { plain, chat, text, finished, unknown };
    )js");
    RN_CHECK(!r["plain"].contains("draft_tokens"));
    RN_CHECK_EQ(r["plain"]["text"], r["chat"]["text"]);
    // One of the two repeats enough to be guessed, whatever the model.
    RN_CHECK(r["chat"]["draft_tokens_accepted"].get<int>() + r["text"]["draft_tokens_accepted"].get<int>() > 0);
    for (const char * reply : { "chat", "text" }) {
        RN_CHECK(r[reply]["draft_tokens"].get<int>() >= r[reply]["draft_tokens_accepted"].get<int>());
    }
    RN_CHECK(!r["finished"].get<bool>());
    RN_CHECK(r["unknown"].get<std::string>().find("ngram") != std::string::npos);
}

// The chat template of Qwen drops the empty thinking mark of a turn as soon as the user asks again, and everything
// after it was read a second time: the reply, and the result of a tool however long.
RN_TEST(js_next_question_reads_only_itself) {
    need_model();
    rn_js_host js;
    const auto r = js.run(R"js(
        const tools = [{ type: 'function', function: { name: 'list_rooms', description: 'Lists the rooms.', parameters: { type: 'object', properties: {} } } }];
        const rooms = Array.from({ length: 30 }, (_, i) => ({ room: i + 1, beds: 1 + (i % 3) }));
        const chat = async (options) => {
        const model = await llama.initLlama({ model: MODEL, n_ctx: 2048, n_gpu_layers: 0, use_jinja: true, ...options });
        const messages = [
            { role: 'system', content: 'You are the assistant of a hotel. Answer in one short sentence.' },
            { role: 'user', content: 'How many beds has room 3?' },
            { role: 'assistant', content: '', tool_calls: [{ id: 'call1', type: 'function', function: { name: 'list_rooms', arguments: '{}' } }] },
            { role: 'tool', tool_call_id: 'call1', content: JSON.stringify(rooms) },
        ];
        const read = [];
        for (const question of ['And room 5?', 'Thank you.', null]) {
            const reply = await model.completion({ messages, tools, temperature: 0, max_tokens: 30 });
            read.push(reply.timings.prompt_n);
            messages.push({ role: 'assistant', content: reply.choices[0].message.content }, { role: 'user', content: question });
        }
        await model.release();
        return read;
        };
        return { asked: await chat({ preserve_reasoning: true }), left_out: await chat({}), off: await chat({ preserve_reasoning: false }) };
    )js");
    printf("     read %s\n", r.dump().c_str());
    RN_CHECK(r["asked"][0].get<int>() > 300);
    RN_CHECK(r["asked"][1].get<int>() < 40);
    RN_CHECK(r["asked"][2].get<int>() < 40);
    // Only when asked for: with the marks, Qwen3.5-2B calls tools again and again instead of answering.
    if (strstr(getenv("RN_TEST_MODEL"), "Qwen3.5")) {
        RN_CHECK(r["left_out"][1].get<int>() > 300);
    }
    RN_CHECK_EQ(r["off"], r["left_out"]);
}

RN_TEST(js_failed_completion_says_why) {
    need_model();
    rn_js_host js;
    const auto r = js.run(R"js(
        const model = await llama.initLlama({ model: MODEL, n_ctx: 64, n_gpu_layers: 0 });
        const prompt = 'one two three four '.repeat(100);
        const later = await model.completion({ prompt, n_predict: 4 });
        const now = model.completionSync({ prompt, n_predict: 4 });
        const after = await model.completion({ prompt: 'one two', n_predict: 2 });
        await model.release();
        return { failed: [later, now], after };
    )js");
    for (const auto & failed : r["failed"]) {
        RN_CHECK(!failed["success"].get<bool>());
        RN_CHECK(failed["error"].get<std::string>().find("Prompt too long") != std::string::npos);
        RN_CHECK_EQ(failed["errorType"].get<int>(), static_cast<int>(RN_ERROR_INVALID_PARAM));
    }
    RN_CHECK(r["after"]["success"].get<bool>());
    RN_CHECK(!r["after"].contains("error"));
}

RN_TEST(js_embedding_of_several_texts) {
    need_model();
    rn_js_host js;
    const auto r = js.run(R"js(
        const model = await llama.initLlama({ model: MODEL, n_ctx: 512, n_gpu_layers: 0, embedding: true });
        const both = await model.embedding({ input: ['a red car', 'quantum physics'] });
        const one = await model.embedding({ input: 'quantum physics' });
        const fail = (input) => Promise.resolve().then(() => model.embedding({ input })).then(() => '', (e) => e.message || String(e));
        const errors = [await fail([]), await fail(['a', 1])];
        await model.release();
        const same = (a, b) => a.length > 0 && a.every((v, i) => v === b[i]);
        return { n: both.data.length, order: both.data.map((item) => item.index), errors,
                 second: same(both.data[1].embedding, one.data[0].embedding),
                 differ: !same(both.data[0].embedding, both.data[1].embedding),
                 more: both.usage.prompt_tokens > one.usage.prompt_tokens };
    )js");
    RN_CHECK_EQ(r["n"].get<int>(), 2);
    RN_CHECK(r["order"] == nlohmann::json({ 0, 1 }));
    RN_CHECK(r["second"].get<bool>());
    RN_CHECK(r["differ"].get<bool>());
    RN_CHECK(r["more"].get<bool>());
    for (const auto & error : r["errors"]) {
        RN_CHECK(error.get<std::string>().find("requires") != std::string::npos);
    }
}

RN_TEST(js_log_is_quiet_unless_asked) {
    need_model();
    rn_js_host js;
    const auto lines = [&js](const std::string & options) {
        const std::string log = rn_test_stderr([&] {
            js.run("const model = await llama.initLlama({ model: MODEL, n_ctx: 512, n_gpu_layers: 0, embedding: true" + options + R"js( });
                await model.completion({ prompt: 'The capital of France is', n_predict: 4 });
                await model.embedding({ input: 'a red car' });
                await model.release();
            )js");
        });
        // What some model files make llama.cpp say: an MTP part that is not used, a token with the wrong type.
        std::istringstream all(log);
        int n = 0;
        for (std::string line; std::getline(all, line);) {
            n += line.find("unused tensor") == std::string::npos && line.find("control-looking token") == std::string::npos;
        }
        return n;
    };
    RN_CHECK_EQ(lines(""), 0);
    const auto some = lines(", verbose: 1");
    RN_CHECK(some > 50);
    RN_CHECK(lines(", verbose: 2") > some);
    RN_CHECK_EQ(lines(""), 0);
}

// On Android a file picker gives an address and not a path. The picture part goes the same way.
RN_TEST(js_model_opens_by_its_address) {
    need_model();
    rn_set_content_opener([](const std::string & address) { return open(address.substr(strlen("content://test")).c_str(), O_RDONLY); });
    struct put_back { ~put_back() { rn_set_content_opener({}); } } after;
    rn_js_host js;
    const auto r = js.run(R"js(
        const byAddress = (path) => path && 'content://test' + path;
        const ask = { prompt: 'The capital of France is', n_predict: 8, temperature: 0 };
        const load = async (model, mmproj, more) => {
            const info = await llama.loadLlamaModelInfo(model, mmproj || undefined);
            const m = await llama.initLlama({ model, n_ctx: 512, n_gpu_layers: 0, ...(mmproj ? { mmproj, capabilities: ['vision-chat'] } : {}), ...more });
            const { content } = await m.completion(ask);
            const { vision } = await m.getSupportedModalities();
            await m.release();
            return { content, vision, layers: info.n_layers, params: info.n_params, bytes: info.model_size_bytes, mmproj: info.mmprojSizeMB ?? 0 };
        };
        const path = await load(MODEL, MMPROJ);
        const address = await load(byAddress(MODEL), byAddress(MMPROJ));
        const read = await load(byAddress(MODEL), '', { use_mmap: false });
        const codeOf = (work) => work.then(() => '', (e) => [e instanceof Error, e.code, typeof e.message]);
        return { path, address, read: read.content,
            missing: await codeOf(llama.initLlama({ model: 'content://test/no/such/file' })),
            noModel: await codeOf(llama.loadLlamaModelInfo('content://test/etc/hosts')),
            noMmproj: await codeOf(llama.initLlama({ model: MODEL, n_ctx: 512, mmproj: 'content://test/etc/hosts' })),
            byPath: await llama.initLlama({ model: '/no/such/file' }).then(() => '', (e) => typeof e) };
    )js");
    RN_CHECK(!r["path"]["content"].get<std::string>().empty());
    RN_CHECK_EQ(r["address"], r["path"]);
    RN_CHECK_EQ(r["read"], r["path"]["content"]);
    RN_CHECK_EQ(r["missing"].dump(),  std::string(R"([true,"notFound","string"])"));
    RN_CHECK_EQ(r["noModel"].dump(),  std::string(R"([true,"notAModel","string"])"));
    RN_CHECK_EQ(r["noMmproj"].dump(), std::string(R"([true,"notAModel","string"])"));
    RN_CHECK_EQ(r["byPath"], "string"); // as before
}

// Apps count tokens in the middle of a reply, where they cannot wait.
RN_TEST(js_tokenize_answers_directly) {
    need_model();
    rn_js_host js;
    const auto r = js.run(R"js(
        const model = await llama.initLlama({ model: MODEL, n_ctx: 256, n_gpu_layers: 0 });
        const { count, tokens } = model.tokenize({ content: 'a red car' });
        const { content } = model.detokenize({ tokens });
        await model.release();
        return { same: count === tokens.length && count > 0, content };
    )js");
    RN_CHECK(r["same"].get<bool>());
    RN_CHECK_EQ(r["content"], "a red car");
}
