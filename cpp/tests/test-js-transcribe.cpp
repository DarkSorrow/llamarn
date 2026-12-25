// Speech to text, as an app uses it. Needs a speech model: RN_TEST_ASR_MODEL and RN_TEST_ASR_MMPROJ.
#include "fixtures.h"
#include "js-host.h"
#include "rn-test.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>

static const std::string AUDIO = std::string(RN_TEST_ROOT) + "/../../perf/audio/";

// The script with the recordings, their texts and the model at hand.
static nlohmann::json run_asr(const std::string & body) {
    const char * model  = getenv("RN_TEST_ASR_MODEL");
    const char * mmproj = getenv("RN_TEST_ASR_MMPROJ");
    if (!model || !*model || !mmproj || !*mmproj) {
        RN_SKIP("set RN_TEST_ASR_MODEL and RN_TEST_ASR_MMPROJ");
    }
    std::ifstream     file(AUDIO + "refs.json");
    std::stringstream refs;
    refs << file.rdbuf();

    rn_js_host js;
    return js.run("const REFS = " + refs.str() + ";\nconst AUDIO = '" + AUDIO + "';\n" +
                  "const ASR = { model: '" + model + "', mmproj: '" + mmproj + "' };\n" + R"js(
        const words = (text) => text.toLowerCase().normalize('NFD').replace(/[\u0300-\u036f]/g, '')
            .split(/[^\p{L}\p{N}]+/u).filter(Boolean);
        // Share of the words (letters for Japanese) that are wrong, missing or too many.
        const wrong = (text, name) => {
            const split = REFS[name].language === 'ja' ? (t) => [...words(t).join('')] : words;
            const [a, b] = [split(REFS[name].text), split(text)];
            let row = b.map((_, j) => j + 1); row.unshift(0);
            for (let i = 1; i <= a.length; i++) {
                const next = [i];
                for (let j = 1; j <= b.length; j++) {
                    next[j] = Math.min(row[j] + 1, next[j - 1] + 1, row[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
                }
                row = next;
            }
            return row[b.length] / a.length;
        };
        const load = () => llama.initLlama({ ...ASR, n_ctx: 1024, n_gpu_layers: 0, n_threads: 4, capabilities: ['audio-transcribe'] });
        const settle = (run) => Promise.resolve().then(run).then(() => 'resolved', (e) => String(e && e.message || e));
    )js" + body);
}

RN_TEST(js_transcribe_short_clips) {
    const auto r = run_asr(R"js(
        const model = await load();
        const out = {};
        for (const name of ['en-0', 'en-1', 'fr-0', 'es-0', 'de-0', 'ja-0']) {
            const { text, segments, stopped } = await model.transcribeAudio(AUDIO + name + '.flac', { language: REFS[name].language });
            const detected = await model.transcribeAudio('file://' + AUDIO + name + '.flac');
            out[name] = { text, segments, stopped, wrong: wrong(text, name), wrongDetected: wrong(detected.text, name),
                          seconds: REFS[name].seconds };
        }
        await model.release();
        return out;
    )js");
    for (const auto & [name, clip] : r.items()) {
        printf("     %s %.2f / %.2f %s\n", name.c_str(), clip["wrong"].get<double>(), clip["wrongDetected"].get<double>(),
               clip["text"].get<std::string>().c_str());
        RN_CHECK(clip["wrong"].get<double>() < 0.2);
        RN_CHECK(clip["wrongDetected"].get<double>() < 0.2);
        RN_CHECK_EQ(clip["stopped"].get<bool>(), false);
        RN_CHECK_EQ(clip["segments"].size(), size_t(1));
        RN_CHECK_EQ(clip["segments"][0]["text"], clip["text"]);
        RN_CHECK_EQ(clip["segments"][0]["start_s"].get<double>(), 0.0);
        RN_CHECK(std::abs(clip["segments"][0]["end_s"].get<double>() - clip["seconds"].get<double>()) < 0.1);
    }
}

RN_TEST(js_transcribe_long_recording_keeps_every_sentence) {
    const auto r = run_asr(R"js(
        const model = await load();
        const live = [];
        const first  = await model.transcribeAudio(AUDIO + 'long-en.flac', { language: 'en-US' }, (segment) => live.push(segment));
        const second = await model.transcribeAudio(AUDIO + 'long-en.flac', { language: 'en' });
        await model.release();
        return { text: first.text, wrong: wrong(first.text, 'long-en'), segments: first.segments, live, same: first.text === second.text };
    )js");
    printf("     %.2f %s\n", r["wrong"].get<double>(), r["text"].get<std::string>().c_str());
    RN_CHECK(r["wrong"].get<double>() < 0.1);
    RN_CHECK(r["same"].get<bool>());
    RN_CHECK_EQ(r["live"], r["segments"]);
    double end = 0;
    for (const auto & segment : r["segments"]) {
        RN_CHECK_EQ(segment["start_s"].get<double>(), end);
        end = segment["end_s"].get<double>();
    }
    RN_CHECK(std::abs(end - 47.34) < 0.1);
}

RN_TEST(js_transcribe_stops_between_parts) {
    const auto r = run_asr(R"js(
        const model = await load();
        const first = await model.transcribeAudio(AUDIO + 'long-en.flac', { language: 'en' }, () => model.stopCompletion());
        const after = await model.transcribeAudio(AUDIO + 'en-0.flac', { language: 'en' });
        await model.release();
        return { first, after };
    )js");
    RN_CHECK(r["first"]["stopped"].get<bool>());
    RN_CHECK_EQ(r["first"]["segments"].size(), size_t(1));
    RN_CHECK(!r["first"]["text"].get<std::string>().empty());
    RN_CHECK(!r["after"]["stopped"].get<bool>());
    RN_CHECK(r["after"]["text"].get<std::string>().find("satellite") != std::string::npos);
}

RN_TEST(js_transcribe_bad_input) {
    // Silence, a click and a damaged file, written next to the test's other temporary files.
    const std::string dir = std::string(getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp") + "/";
    const auto wav = [&](const std::string & name, uint32_t n_samples) {
        std::ofstream out(dir + name, std::ios::binary);
        const uint32_t n_bytes = n_samples * 2, riff = 36 + n_bytes, fmt = 16, rate = 16000, byte_rate = 32000;
        const uint16_t pcm = 1, mono = 1, align = 2, bits = 16;
        const auto put = [&](const auto & value) { out.write(reinterpret_cast<const char *>(&value), sizeof(value)); };
        out << "RIFF"; put(riff); out << "WAVEfmt "; put(fmt); put(pcm); put(mono); put(rate); put(byte_rate); put(align); put(bits);
        out << "data"; put(n_bytes);
        out << std::string(n_bytes, '\0');
    };
    wav("rn-silence.wav", 16000 * 3);
    wav("rn-long-silence.wav", 16000 * 70);
    wav("rn-empty.wav", 0);
    wav("rn-click.wav", 20);
    std::ofstream(dir + "rn-damaged.flac", std::ios::binary) << "fLaC this is not a recording";

    const auto r = run_asr("const DIR = '" + dir + "';" + R"js(
        const model = await load();
        // A muted microphone. The model would make up a sentence in the language it is told to expect.
        const quiet = [];
        for (const language of [undefined, 'fr', 'en', 'es', 'ja', 'ar']) {
            quiet.push(await model.transcribeAudio(DIR + 'rn-silence.wav', { language }));
        }
        quiet.push(await model.transcribeAudio(DIR + 'rn-long-silence.wav', { language: 'fr' }));
        const out = {
            silence: quiet.map(({ text, segments }) => text + segments.length),
            empty:    await settle(() => model.transcribeAudio(DIR + 'rn-empty.wav')),
            click:    await settle(() => model.transcribeAudio(DIR + 'rn-click.wav')),
            damaged:  await settle(() => model.transcribeAudio(DIR + 'rn-damaged.flac')),
            missing:  await settle(() => model.transcribeAudio('/no/such/file.wav')),
            language: await settle(() => model.transcribeAudio(AUDIO + 'en-0.flac', { language: 'klingon' })),
            unknown:  await settle(() => model.transcribeAudio(AUDIO + 'en-0.flac', { language: 'xx' })),
            after: (await model.transcribeAudio(AUDIO + 'en-0.flac')).text,
        };
        await model.release();
        return out;
    )js");
    printf("     %s\n", r.dump().c_str());
    for (const auto & heard : r["silence"]) {
        RN_CHECK_EQ(heard.get<std::string>(), std::string("0"));
    }
    RN_CHECK(r["damaged"].get<std::string>().find("Failed to load audio") != std::string::npos);
    RN_CHECK(r["missing"].get<std::string>().find("Failed to load audio") != std::string::npos);
    RN_CHECK(r["language"].get<std::string>().find("language") != std::string::npos);
    RN_CHECK(r["unknown"].get<std::string>().find("language") != std::string::npos);
    RN_CHECK(r["after"].get<std::string>().find("satellite") != std::string::npos);
}

RN_TEST(js_transcribe_skips_silence_around_speech) {
    // 45 s of nothing, a French sentence, and 45 s of nothing again.
    const std::string dir = std::string(getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp") + "/";
    const std::string plain = dir + "rn-fr-0.wav", mixed = dir + "rn-mixed.wav";
    RN_CHECK_EQ(system(("afconvert -f WAVE -d LEI16@16000 -c 1 '" + AUDIO + "fr-0.flac' '" + plain + "'").c_str()), 0);
    std::stringstream file;
    file << std::ifstream(plain, std::ios::binary).rdbuf();
    const std::string wav = file.str(), nothing(45 * 32000, '\0');
    const size_t data = wav.find("data") + 8;
    RN_CHECK(data > 8 && data < wav.size());
    const std::string sound = nothing + wav.substr(data) + nothing;
    const uint32_t n_bytes = static_cast<uint32_t>(sound.size()), riff = n_bytes + static_cast<uint32_t>(data) - 8;
    std::string head = wav.substr(0, data);
    head.replace(4, 4, reinterpret_cast<const char *>(&riff), 4);
    head.replace(data - 4, 4, reinterpret_cast<const char *>(&n_bytes), 4);
    std::ofstream(mixed, std::ios::binary) << head << sound;

    const auto r = run_asr("const FILE = '" + mixed + "';" + R"js(
        const model = await load();
        const { text, segments } = await model.transcribeAudio(FILE, { language: 'fr' });
        await model.release();
        return { text, wrong: wrong(text, 'fr-0'), start: segments[0].start_s, n: segments.length };
    )js");
    printf("     %s\n", r.dump().c_str());
    RN_CHECK(r["wrong"].get<double>() < 0.1);
    RN_CHECK_EQ(r["n"].get<int>(), 1);
    RN_CHECK(r["start"].get<double>() > 20);
}

RN_TEST(js_transcribe_slows_down_with_fewer_threads) {
    const auto r = run_asr(R"js(
        const model = await load();
        const share = async () => { // processor time per second of waiting
            const [cpu, from] = [cpuMs(), Date.now()];
            const { text } = await model.transcribeAudio(AUDIO + 'long-en.flac', { language: 'en' });
            return { load: (cpuMs() - cpu) / (Date.now() - from), text };
        };
        const full = await share();
        model.setNThreads(1);
        const slow = await share();
        model.setNThreads(4);
        const back = await share();
        await model.release();
        return { full: full.load, slow: slow.load, back: back.load, same: full.text === slow.text };
    )js");
    printf("     %s\n", r.dump().c_str());
    RN_CHECK(r["same"].get<bool>());
    RN_CHECK(r["slow"].get<double>() < r["full"].get<double>() * 0.5);
    RN_CHECK(r["back"].get<double>() > r["full"].get<double>() * 0.8);
}

RN_TEST(js_transcribe_does_not_fill_the_log) {
    const std::string log = rn_test_stderr([] {
        run_asr(R"js(
            const model = await load();
            await model.transcribeAudio(AUDIO + 'en-0.flac', { language: 'en' });
            await model.release();
        )js");
    });
    // One notice of llama.cpp per load: sound input is experimental.
    RN_CHECK_EQ(log.find("embeddings required"), std::string::npos);
    RN_CHECK(std::count(log.begin(), log.end(), '\n') <= 2);
}
