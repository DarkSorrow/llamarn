// Speed, CPU time and memory of the bridge on a real model, one configuration per run.
// CPU time per reply token stands in for heat. Run it through scripts/bench_native_host.sh.
#include "fixtures.h"
#include "rn-device.h"

#include <algorithm>
#include <sys/resource.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

using namespace facebook::react;

using bench_clock = std::chrono::steady_clock;

static double ms_since(bench_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(bench_clock::now() - t).count();
}

static double cpu_ms() {
    rusage u{};
    getrusage(RUSAGE_SELF, &u);
    return (u.ru_utime.tv_sec + u.ru_stime.tv_sec) * 1e3 + (u.ru_utime.tv_usec + u.ru_stime.tv_usec) / 1e3;
}

struct turn_result {
    double ttft_ms = 0, prompt_ms = 0, reply_ms = 0, reply_cpu_ms = 0;
    int    n_prompt = 0, n_reused = 0, n_reply = 0;
    json   message;
};

static turn_result run_turn(rn_llama_context * rn, const CompletionOptions & o) {
    turn_result t;
    const auto start = bench_clock::now();
    double first_cpu = 0;
    auto   first     = start;
    const auto r = run_chat_completion(rn, o, [&](const rn_stream_chunk &, bool) {
        if (t.ttft_ms == 0) {
            first     = bench_clock::now();
            first_cpu = cpu_ms();
            t.ttft_ms = ms_since(start);
        }
        return true;
    });
    if (!r.success) {
        fprintf(stderr, "failed: %s\n", r.error_msg.c_str());
        exit(1);
    }
    t.reply_ms     = ms_since(first);
    t.reply_cpu_ms = cpu_ms() - first_cpu;
    t.n_prompt     = r.timings.prompt_n;
    t.n_reused     = std::max(0, r.n_prompt_tokens - r.timings.prompt_n);
    t.prompt_ms    = r.timings.prompt_ms;
    t.n_reply      = r.n_predicted_tokens;
    t.message      = r.chat_response["choices"][0]["message"];
    return t;
}

int main(int argc, char ** argv) {
    int minutes = 0, every = 30, rules = 60, reply_threads = 0;
    int ngl = 0, threads = 4, poll = 1, chunk = 128, n_reply = 128, then_threads = 0;
    bool cpu_only = false, repack = true, pin = true, think = true, load_only = false, warmup = true;
    const char * device = nullptr;
    for (int i = 1; i < argc; i++) {
        auto value = [&]() { return i + 1 < argc ? atoi(argv[++i]) : 0; };
        if      (!strcmp(argv[i], "--ngl"))          ngl          = value(); // -1 = what the bridge would pick
        else if (!strcmp(argv[i], "--threads"))      threads      = value();
        else if (!strcmp(argv[i], "--then-threads")) then_threads = value(); // setNThreads before the first turn
        else if (!strcmp(argv[i], "--poll"))         poll         = value();
        else if (!strcmp(argv[i], "--chunk"))        chunk        = value();
        else if (!strcmp(argv[i], "--reply"))        n_reply      = value();
        else if (!strcmp(argv[i], "--rules"))        rules        = value(); // length of the system prompt
        else if (!strcmp(argv[i], "--reply-threads")) reply_threads = value(); // prompt keeps --threads
        else if (!strcmp(argv[i], "--device"))       device       = i + 1 < argc ? argv[++i] : nullptr; // e.g. Vulkan0
        else if (!strcmp(argv[i], "--load-only"))    load_only    = true;    // where the load time goes
        else if (!strcmp(argv[i], "--no-warmup"))    warmup       = false;
        else if (!strcmp(argv[i], "--no-think"))     think        = false;   // initLlama's default
        else if (!strcmp(argv[i], "--no-pin"))       pin          = false;   // let the system place the threads
        else if (!strcmp(argv[i], "--minutes"))      minutes      = value(); // heat: keep going, one task every --every s
        else if (!strcmp(argv[i], "--every"))        every        = value();
        else if (!strcmp(argv[i], "--cpu-only"))     cpu_only     = true;    // the bridge's CPU pacing
        else if (!strcmp(argv[i], "--no-repack"))    repack       = false;   // weights only memory-mapped
        else { fprintf(stderr, "unknown option %s\n", argv[i]); return 2; }
    }

    if (threads == 0) { // what the bridge picks on this phone
        threads = rn_default_thread_count();
    }

    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level >= GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
    }, nullptr);
    const auto backends_start = bench_clock::now();
#ifdef __ANDROID__
    if (device) {
        ggml_backend_load_all_from_path("."); // every backend in this folder
    } else {
        rn_load_android_backends(); // what the app would load on this phone
    }
#endif
    llama_backend_init();
    ggml_backend_dev_count(); // on Apple this starts Metal
    const double backends_ms = ms_since(backends_start);

    double info_ms = 0;
    if (load_only) {
        const char * path = getenv("RN_TEST_MODEL");
        const auto t = bench_clock::now();
        rn_model_facts(path ? path : "");
        info_ms = ms_since(t);
        const auto again = bench_clock::now();
        rn_model_facts(path ? path : "");
        printf("model info the second time: %.1f ms\n", ms_since(again));
    }

    double plan_ms = 0;
    const auto load_start = bench_clock::now();
    int used_ngl = 0;
    std::string used_dev = "CPU";
    auto m = rn_test_load_model(4096, 512, chunk, [&](rn_common_params & p) {
        p.cpuparams.poll = poll;
        rn_place_threads(p, threads, {});
        rn_gpu_plan plan;
        if (ngl < 0) {
            p.n_gpu_layers = -1;
            const auto t = bench_clock::now();
            plan = rn_plan_gpu(p, 0, 16LL << 30, 16LL << 30);
            plan_ms = ms_since(t);
        } else if (ngl > 0) {
            plan.dev          = device ? ggml_backend_dev_by_name(device) : rn_find_gpu();
            plan.n_gpu_layers = ngl;
            if (!plan.dev) {
                fprintf(stderr, "no such GPU device: %s\n", device ? device : "(automatic)");
                exit(2);
            }
        }
        rn_apply_gpu_plan(p, plan);
        if (!pin) {
            rn_place_threads(p, threads, {});
        }
        used_ngl = p.n_gpu_layers;
        if (p.devices.front()) {
            used_dev = ggml_backend_dev_name(p.devices.front());
        }
        p.no_extra_bufts = !repack;
        p.warmup         = warmup;
    });
    if (!m) {
        fprintf(stderr, "set RN_TEST_MODEL to a .gguf file\n");
        return 2;
    }
    const double load_ms = ms_since(load_start) - plan_ms;
    if (load_only) {
        const auto t = bench_clock::now();
        const bool ok = rn_check_decode(m->rn->ctx, chunk);
        printf("%s ngl=%d%s%s | backends %.0f ms, model info %.0f ms, plan %.0f ms, load %.0f ms, check of %d tokens %.0f ms (%s)\n",
            used_dev.c_str(), used_ngl, repack ? "" : " no-repack", warmup ? "" : " no-warmup", backends_ms, info_ms, plan_ms, load_ms,
            chunk, ms_since(t), ok ? "ok" : "FAILED");
        return 0;
    }
    m->rn->params.is_cpu_only         = cpu_only;
    if (!think) {
        m->rn->params.default_template_kwargs["enable_thinking"] = "false";
    }
    m->rn->params.prompt_chunk_gap_ms = 5;
    if (then_threads > 0) {
        m->rn->requested_n_threads = then_threads;
    }

    if (reply_threads > 0) {
        llama_set_n_threads(m->rn->ctx, reply_threads, threads);
    }

    // An agent turn: long system prompt, tools, then a second question on the same conversation.
    std::string system = "You are an assistant on a phone. You work with a larger model and call tools when needed.\n";
    for (int i = 0; i < rules; i++) {
        system += "Rule " + std::to_string(i) + ": when the user asks about topic " + std::to_string(i * 7) +
                  ", answer in short sentences and name your source.\n";
    }
    CompletionOptions o;
    o.temperature = 0.0f;
    o.top_k       = 1;
    o.seed        = 42;
    o.n_predict   = n_reply;
    o.ignore_eos  = true;
    o.tools       = json::parse(R"([{"type":"function","function":{"name":"search_notes","description":"Search the user's notes",
        "parameters":{"type":"object","properties":{"query":{"type":"string"},"limit":{"type":"integer"}},"required":["query"]}}}])");
    o.messages = json::array({
        { { "role", "system" }, { "content", system } },
        { { "role", "user" },   { "content", "Explain in a few paragraphs how rivers shape a valley." } },
    });
    const auto t1 = run_turn(m->rn.get(), o);
    o.messages.push_back({ { "role", "assistant" }, { "content", t1.message.value("content", std::string()) } });
    o.messages.push_back({ { "role", "user" }, { "content", "Now say the same about glaciers." } });
    const auto t2 = run_turn(m->rn.get(), o);

    rusage u{};
    getrusage(RUSAGE_SELF, &u);
#ifdef __APPLE__
    const double rss_mb = u.ru_maxrss / 1048576.0;
#else
    const double rss_mb = u.ru_maxrss / 1024.0;
#endif
    const int    n_reply_total = t1.n_reply + t2.n_reply;
    if (reply_threads > 0) {
        printf("reply-threads=%d ", reply_threads);
    }
    printf("%s%s ngl=%-3d threads=%d%s poll=%-2d chunk=%-3d | prompt %4d tok %6.0f tok/s | reply %5.1f tok/s %6.1f CPU ms/tok | "
           "first token %5.0f ms, 2nd turn %5.0f ms (%d reused, %d read) | load %4.0f ms, plan %3.0f ms | peak %4.0f MB\n",
        repack ? "" : "no-repack ", used_dev.c_str(), used_ngl, threads, then_threads ? (">" + std::to_string(then_threads)).c_str() : "", poll, chunk,
        t1.n_prompt, t1.n_prompt / t1.prompt_ms * 1e3,
        n_reply_total / (t1.reply_ms + t2.reply_ms) * 1e3, (t1.reply_cpu_ms + t2.reply_cpu_ms) / n_reply_total,
        t1.ttft_ms, t2.ttft_ms, t2.n_reused, t2.n_prompt, load_ms, plan_ms, rss_mb);

    // A driver bug shows up as nonsense here, not as an error.
    std::string text = t1.message.value("content", std::string()) + t1.message.value("reasoning_content", std::string());
    std::replace(text.begin(), text.end(), '\n', ' ');
    printf("text: %.200s\n", text.c_str());

    fflush(stdout);

    // The same work at the same pace for every configuration, so their heat can be compared.
    // A new first line each time: the prompt is read again in full, as on a new conversation.
    const auto start = bench_clock::now();
    for (int i = 0; minutes > 0 && ms_since(start) < minutes * 60e3; i++) {
        const auto task = bench_clock::now();
        o.messages = json::array({
            { { "role", "system" }, { "content", "Session " + std::to_string(i) + ".\n" + system } },
            { { "role", "user" },   { "content", "Explain in a few paragraphs how rivers shape a valley." } },
        });
        const auto t = run_turn(m->rn.get(), o);
        printf("%4.0f s | prompt %6.0f tok/s | reply %5.1f tok/s | first token %5.0f ms\n",
            ms_since(start) / 1e3, t.n_prompt / t.prompt_ms * 1e3, t.n_reply / t.reply_ms * 1e3, t.ttft_ms);
        fflush(stdout);
        const double left = every * 1e3 - ms_since(task);
        if (left > 0) {
            std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(left));
        }
    }

    m.reset();
    llama_backend_free();
    return 0;
}
