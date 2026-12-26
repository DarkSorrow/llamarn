#include "fixtures.h"
#include "rn-device.h"
#include "rn-speculative.h"

#include "log.h"

#include <cstdio>
#include <exception>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <unistd.h>

using namespace facebook::react;

llama_model * rn_test_vocab(const char * name) {
    static std::map<std::string, llama_model *> cache;
    auto it = cache.find(name);
    if (it != cache.end()) {
        return it->second;
    }
    const std::string path = std::string(RN_TEST_ROOT) + "/models/ggml-vocab-" + name + ".gguf";
    llama_model_params mparams = llama_model_default_params();
    mparams.vocab_only = true;
    llama_model * model = llama_model_load_from_file(path.c_str(), mparams);
    if (!model) {
        throw std::runtime_error("failed to load vocab " + path);
    }
    cache[name] = model;
    return model;
}

std::string rn_test_template(const char * file) {
    const std::string path = std::string(RN_TEST_ROOT) + "/models/templates/" + file;
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("failed to read template " + path);
    }
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

std::unique_ptr<rn_llama_context> rn_test_vocab_ctx(const char * vocab, const char * template_file) {
    auto rn = std::make_unique<rn_llama_context>();
    rn->model            = rn_test_vocab(vocab);
    rn->vocab            = llama_model_get_vocab(rn->model);
    rn->params.use_jinja = true;
    rn->chat_templates   = common_chat_templates_init(rn->model, template_file ? rn_test_template(template_file) : "");
    return rn;
}

#ifdef RN_TESTS_WITH_BRIDGE

std::unique_ptr<rn_test_model> rn_test_load_model(
        int n_ctx, int n_batch, int chunk_size, const std::function<void(rn_common_params &)> & tweak) {
    const char * path = getenv("RN_TEST_MODEL");
    if (!path || !*path) {
        return nullptr;
    }

    rn_common_params params;
    params.model.path   = path;
    params.n_ctx        = n_ctx;
    params.n_batch      = n_batch;
    params.n_ubatch     = n_batch;
    params.n_gpu_layers = 0;
    params.fit_params   = false;
    params.use_jinja    = true;
    params.cpuparams.poll = 1;
#ifdef __ANDROID__
    rn_place_threads(params, 4, rn_read_core_capacities()); // as the app does
#else
    rn_place_threads(params, 4, {});
#endif
    if (const char * cache = getenv("RN_TEST_CACHE"); cache && std::string(cache) == "q8_0") { // the whole suite with a small cache
        params.cache_type_k = params.cache_type_v = GGML_TYPE_Q8_0;
    }
    if (tweak) {
        tweak(params);
    }
    auto init = common_init_from_params(params);
    if (!init || !init->context()) {
        throw std::runtime_error(std::string("failed to load model ") + path);
    }

    auto m = std::make_unique<rn_test_model>();
    m->rn               = std::make_unique<rn_llama_context>();
    m->rn->model        = init->model();
    m->rn->ctx          = init->context();
    m->rn->init_result  = std::move(init);
    m->rn->vocab        = llama_model_get_vocab(m->rn->model);
    m->rn->calling_core = rn_calling_core(params);
    rn_set_threads(m->rn->ctx, params.cpuparams_batch.n_threads);
    m->rn->params       = params;
    m->rn->params.chunk_size  = chunk_size;
    m->rn->params.is_cpu_only = false;
    m->rn->params.prompt_chunk_gap_ms = 0;
    m->rn->chat_templates = common_chat_templates_init(m->rn->model, "");
    rn_init_batches(m->rn.get());
    m->rn->kv_seq_rm_type = common_context_can_seq_rm(m->rn->ctx);
    rn_start_speculative(*m->rn, params);

    llama_set_abort_callback(
        m->rn->ctx,
        &rn_llama_context::should_abort,
        m->rn.get());

    return m;
}

std::unique_ptr<rn_test_model> rn_test_load_vision(int image_max_tokens, const std::function<void(rn_common_params &)> & configure) {
    const char * mmproj = getenv("RN_TEST_MMPROJ");
    if (!mmproj || !*mmproj) {
        return nullptr;
    }
    auto m = rn_test_load_model(2048, 512, 128, configure);
    if (!m) {
        return nullptr;
    }
    mtmd_context_params mparams = mtmd_context_params_default();
    mparams.use_gpu       = false;
    mparams.n_threads     = 4;
    mparams.print_timings = false;
    mparams.warmup        = false;
    m->rn->params.image_max_tokens = rn_set_image_limit(mparams, mmproj, image_max_tokens, "cpu", m->rn->params.n_ubatch);
    m->rn->mtmd_ctx.reset(mtmd_init_from_file(mmproj, m->rn->model, mparams));
    if (!m->rn->mtmd_ctx) {
        throw std::runtime_error(std::string("failed to load mmproj ") + mmproj);
    }
    return m;
}

#else

std::unique_ptr<rn_test_model> rn_test_load_model(int, int, int, const std::function<void(rn_common_params &)> &) {
    return nullptr;
}

std::unique_ptr<rn_test_model> rn_test_load_vision(int, const std::function<void(rn_common_params &)> &) {
    return nullptr;
}

#endif

std::string rn_test_stderr(const std::function<void()> & run) {
    FILE * file = tmpfile();
    if (!file) {
        throw std::runtime_error("no temporary file");
    }
    common_log_flush(common_log_main());
    fflush(stderr);
    const int before = dup(STDERR_FILENO);
    dup2(fileno(file), STDERR_FILENO);
    std::exception_ptr error;
    try {
        run();
    } catch (...) {
        error = std::current_exception();
    }
    common_log_flush(common_log_main()); // written by a thread of its own
    fflush(stderr);
    dup2(before, STDERR_FILENO);
    close(before);

    std::string text;
    char buffer[4096];
    rewind(file);
    while (const size_t n = fread(buffer, 1, sizeof(buffer), file)) {
        text.append(buffer, n);
    }
    fclose(file);
    if (error) {
        std::rethrow_exception(error);
    }
    // Depends on what else runs on this computer, so no test can count on it.
    std::istringstream all(text);
    std::string kept;
    for (std::string line; std::getline(all, line);) {
        if (line.find("little free memory") == std::string::npos) {
            kept += line + "\n";
        }
    }
    return kept;
}
