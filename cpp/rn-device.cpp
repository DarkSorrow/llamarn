#include "rn-device.h"
#include "rn-file.h"
#include "rn-open-model.h"
#include "rn-kv.h"

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "fit.h"
#include "log.h"
#include "speculative.h"
#pragma GCC diagnostic pop
#include "ggml-backend.h"
#include "llama-cpp.h"
#include "mtmd-helper.h"
#include "build-info.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <utility>

#if defined(__APPLE__)
#include <TargetConditionals.h>
#include <sys/sysctl.h>
#include "ggml-metal.h"
#elif defined(__ANDROID__)
#include <android/log.h>
#include <array>
#include <dlfcn.h>
#include <sys/resource.h>
#include <sys/system_properties.h>
#include <unistd.h>
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#endif

namespace facebook::react {

static constexpr int64_t MiB = 1024 * 1024;

int rn_pick_thread_count(const std::vector<int64_t> & capacities, int n_cores) {
    if (n_cores <= 1) {
        return 1;
    }
    const int64_t fastest = capacities.empty() ? 0 : *std::max_element(capacities.begin(), capacities.end());
    int n_threads = 4;
    if (fastest > 0) {
        n_threads = static_cast<int>(std::count_if(capacities.begin(), capacities.end(),
            [fastest](int64_t c) { return c * 2 >= fastest; }));
    }
    return std::min(std::clamp(std::min(n_threads, n_cores - 2), 2, 6), n_cores - 1);
}

static int reply_threads(int n_threads) {
    return std::min(n_threads, 3);
}

void rn_set_threads(llama_context * ctx, int n_threads) {
    llama_set_n_threads(ctx, reply_threads(n_threads), n_threads);
}

static int64_t read_int_file(const std::string & path) {
    std::ifstream in(path);
    int64_t value = 0;
    return (in >> value) && value > 0 ? value : 0;
}

std::vector<int64_t> rn_read_core_capacities(const std::string & sysfs_cpu_dir) {
    auto read_all = [&](const char * file) {
        std::vector<int64_t> values;
        for (size_t i = 0; i < 32; i++) {
            const int64_t value = read_int_file(sysfs_cpu_dir + "/cpu" + std::to_string(i) + file);
            if (value > 0) { // a core can be offline, so a gap does not end the list
                values.resize(i + 1);
                values[i] = value;
            }
        }
        return values;
    };
    std::vector<int64_t> values = read_all("/cpu_capacity");
    if (!values.empty()) {
        return values;
    }
    // Older kernels: only the clock is known. A slow core can run at 80% of a fast core's clock and
    // do a third of the work, so the clock only tells the slowest cluster from the rest.
    values = read_all("/cpufreq/cpuinfo_max_freq");
    int64_t slowest = 0, fastest = 0;
    for (const int64_t v : values) {
        if (v > 0) {
            slowest = slowest == 0 ? v : std::min(slowest, v);
            fastest = std::max(fastest, v);
        }
    }
    for (int64_t & v : values) {
        if (v > 0) {
            v = v > slowest || slowest == fastest ? 1024 : 256;
        }
    }
    return values;
}

void rn_place_threads(common_params & params, int n_threads, const std::vector<int64_t> & capacities) {
    const int64_t fastest = capacities.empty() ? 0 : *std::max_element(capacities.begin(), capacities.end());
    std::vector<int> cores;
    for (int i = 0; i < static_cast<int>(capacities.size()); i++) {
        if (capacities[i] > 0 && capacities[i] * 2 >= fastest) {
            cores.push_back(i);
        }
    }
    std::sort(cores.begin(), cores.end(), [&](int a, int b) {
        return capacities[a] != capacities[b] ? capacities[a] > capacities[b] : a > b;
    });
    const bool pin = n_threads > 0 && n_threads <= static_cast<int>(cores.size());
    const auto place = [&](common_cpu_params & cpu, int n) {
        cpu.n_threads  = n;
        cpu.mask_valid = pin;
        cpu.strict_cpu = pin;
        std::fill(std::begin(cpu.cpumask), std::end(cpu.cpumask), false);
        for (int i = 0; pin && i < n; i++) {
            cpu.cpumask[cores[i]] = true;
        }
    };
    params.cpuparams_batch = params.cpuparams; // how long an idle thread spins
    place(params.cpuparams_batch, n_threads);
    place(params.cpuparams, reply_threads(n_threads));
}

int rn_calling_core(const common_params & params) {
    for (int i = GGML_MAX_N_THREADS - 1; i >= 0; i--) {
        if (params.cpuparams_batch.cpumask[i]) {
            return i;
        }
    }
    return -1;
}

#if defined(__ANDROID__)
rn_core_scope::rn_core_scope(int core) : saved_(sched_getaffinity(0, sizeof(before_), &before_) == 0) {
    if (saved_ && core >= 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(core, &set);
        sched_setaffinity(0, sizeof(set), &set); // fails when the core is not ours to use: then it stays free
    }
}
rn_core_scope::~rn_core_scope() {
    if (saved_) {
        sched_setaffinity(0, sizeof(before_), &before_);
    }
}
#else
rn_core_scope::rn_core_scope(int) {}
rn_core_scope::~rn_core_scope() {}
#endif

int rn_default_thread_count() {
    std::vector<int64_t> capacities;
#if defined(__APPLE__)
    // Level 0 is the fast cores, level 1 the slow ones. Fails before iOS 15 and on equal cores.
    const std::pair<const char *, int64_t> levels[] = {
        { "hw.perflevel0.physicalcpu", 1024 }, { "hw.perflevel1.physicalcpu", 256 } };
    for (const auto & [name, capacity] : levels) {
        int32_t n = 0;
        size_t size = sizeof(n);
        if (sysctlbyname(name, &n, &size, nullptr, 0) == 0 && n > 0) {
            capacities.insert(capacities.end(), n, capacity);
        }
    }
#else
    capacities = rn_read_core_capacities();
#endif
    return rn_pick_thread_count(capacities, static_cast<int>(std::thread::hardware_concurrency()));
}

int64_t rn_cpu_copy_budget(int64_t app_available, int64_t total_ram) {
    return std::max<int64_t>(0, app_available - std::max<int64_t>(512 * MiB, total_ram / 100 * 12));
}

void rn_log_warning(const std::string & text) {
#if defined(__ANDROID__)
    __android_log_write(ANDROID_LOG_WARN, "RNLlamaCpp", text.c_str());
#else
    fprintf(stderr, "%s\n", text.c_str());
#endif
}

int64_t rn_gpu_budget(int64_t device_free, int64_t app_available, int64_t total_ram) {
    int64_t usable = app_available;
    if (device_free >= 0) {
        usable = std::min(usable, device_free);
    }
    const int64_t margin = std::max<int64_t>(768 * MiB, total_ram / 100 * 12);
    return std::max<int64_t>(0, usable - margin);
}

int rn_pick_gpu_layers(int n_layers_all, int64_t need_all, int64_t need_one, int64_t budget) {
    if (n_layers_all <= 0 || need_all <= 0 || budget <= 0) {
        return 0;
    }
    if (need_all <= budget) {
        return n_layers_all;
    }
    if (n_layers_all < 2 || need_one <= 0 || need_one > budget || need_all <= need_one) {
        return 0;
    }
    const int64_t per_layer = std::max<int64_t>(1, (need_all - need_one) / (n_layers_all - 1));
    const int64_t n = 1 + (budget - need_one) / per_layer;
    return static_cast<int>(std::min<int64_t>(n, n_layers_all - 1));
}

// The number after `prefix` in a GPU name, 0 when there is none.
static int gpu_model(const std::string & name, const char * prefix) {
    const size_t pos = name.find(prefix);
    return pos == std::string::npos ? 0 : atoi(name.c_str() + pos + strlen(prefix));
}

int rn_pick_chunk_size(const std::string & backend, bool iphone) {
    // Seconds to the first word with b13710, 1,193 prompt tokens, Qwen3.5-0.8B, chunks of 64 / 128 / 256 / 512:
    //   iPhone 12 CPU    7.60  6.13  5.47  5.30      iPhone 12 Metal  3.57  3.42  3.40  3.28
    //   iPhone 15 CPU    4.95  4.09  3.57  3.42      iPhone 15 Metal  1.67  1.46  1.46  1.44
    //   Pixel 9 CPU      8.43  8.40  8.58  8.77      S24 Ultra NPU    0.39  0.35  0.37  0.31
    //   S24 Ultra CPU    3.36  3.41  3.23  3.16      S25 OpenCL       1.37  1.23  1.16  1.13
    // An Android CPU gains nothing as long as the phone is cool. Small chunks let setNThreads() act sooner.
    if (backend == "cpu") {
        return iphone ? 256 : 64;
    }
    // OpenCL stays at 128: large chunks ended apps on some drivers, and one phone does not prove them safe.
    return backend == "hexagon" ? 512 : 128;
}

std::vector<std::string> rn_pick_gpu_backends(const std::string & gpu_name) {
    // Snapdragon, OpenCL of b13665 against the CPU, Qwen3.5-0.8B Q4_K_M, prompt and reply in tok/s:
    //   840 (Galaxy S26 Ultra)  1074 and 71 to 390 and 66
    //   830 (Galaxy S25)         961 and 64 to 454 and 66, see rn_opencl_switches()
    //   750 (OnePlus 13R)        450 and 28 to 294 and 55, and only with GGML_OPENCL_Q4K_GEMV_WIDE=0: the driver
    //                            ends the app in kernel_gemv_noshuffle_q4_k_f32 otherwise
    //   750 (Galaxy S24 Ultra)   its older compiler (E031.42) fails on kernel_conv_3d, which ends the app
    //   740 (OnePlus 12R)        151 and 24 to 219 and 37
    // Hexagon, the Snapdragon NPU, Qwen3.5-0.8B Q4_0:
    //   v81, 840 (Galaxy S26 Ultra)  4703 and 100 to 469 and 71
    //   v75, 750 (Galaxy S24 Ultra)  2802 and 89 to 448 and 59; OnePlus 13R 2807 and 84 to 314 and 60
    //   v73, 740: right on a Galaxy S23, but a OnePlus 12R got slower with every load and once wrote nonsense
    // Check the answers again after a llama.cpp update, not only the speed: GPU.md, perf/run.py.
    const int adreno = gpu_model(gpu_name, "Adreno (TM) ");
    if (adreno >= 830) {
        return { "hexagon", "opencl" };
    }
    if (adreno == 750) {
        return { "hexagon" };
    }
    // Mali: the CPU. Pixel 8 Pro (G715), Qwen3.5-0.8B Q4, Vulkan with GGML_VK_DISABLE_COOPMAT=1 (the
    // default is 4 times slower) against 5 CPU threads: prompt 89-100 to 108 tok/s, reply 14 to 27, next turn
    // starts after 1.3 s to 0.3 s, 2.4-2.7 GB to 1.3 GB, for 15 to 20% less battery on a long first prompt. A G925 is
    // reported at 126 and 37 tok/s. To measure again: scripts/bench_android_device.sh.
    // PowerVR (wrong results, hangs) and Xclipse (no numbers): the CPU too.
    return {};
}

std::vector<std::pair<std::string, std::string>> rn_opencl_switches(const std::string & gpu_name) {
    const int adreno = gpu_model(gpu_name, "Adreno (TM) ");
    std::vector<std::pair<std::string, std::string>> switches;
    if (adreno >= 830) {
        // gemm_coopk_q4_k_q8_1_dp4a.cl reads some Q4_K scales with the wrong sign when a batch has 2 to 4 tokens,
        // and a prompt often ends with so few. b13852 still has it: https://github.com/mybigday/llama.rn/issues/429
        switches.emplace_back("GGML_OPENCL_COOPK_DP4A", "0");
    }
    if (adreno >= 830 && adreno < 840) {
        // kernel_gemv_noshuffle_q6_K_f32_tiled, used for the output layer of most models, starts 256 work items.
        // The 830's compiler (E031.47) allows 192, and ggml ends the app on the error (-54). The 840 takes 256.
        switches.emplace_back("GGML_OPENCL_Q6K_GEMV_TILED", "0");
    }
    return switches;
}

static constexpr int  MAX_UNFINISHED = 2;
static constexpr auto GUARD_EXPIRY   = std::chrono::hours(24 * 7);

int rn_crash_guard::unfinished() const {
    std::ifstream in(file_);
    int count = 0;
    std::string key;
    return in >> count && std::getline(in >> std::ws, key) && key == key_ ? count : 0;
}

bool rn_crash_guard::allowed() const {
    if (unfinished() < MAX_UNFINISHED) {
        return true;
    }
    std::error_code error;
    const auto written = std::filesystem::last_write_time(file_, error);
    return error || std::filesystem::file_time_type::clock::now() - written > GUARD_EXPIRY;
}

void rn_crash_guard::begin() const {
    const int count = unfinished() + 1;
    std::ofstream(file_) << count << "\n" << key_ << "\n";
}

void rn_crash_guard::done() const {
    std::error_code error;
    std::filesystem::remove(file_, error);
}

std::shared_ptr<void> rn_shared_use::hold() {
    const std::lock_guard<std::mutex> lock(mutex_);
    users_++;
    return { this, [](void * self) {
        auto * use = static_cast<rn_shared_use *>(self);
        const std::lock_guard<std::mutex> done(use->mutex_);
        if (--use->users_ == 0) {
            use->on_unused_();
        }
    } };
}

// A zip file's numbers are little-endian, as every phone is.
template <typename T> static T zip_number(const std::string & bytes, size_t at) {
    T value = 0;
    if (at + sizeof(T) <= bytes.size()) {
        memcpy(&value, bytes.data() + at, sizeof(T));
    }
    return value;
}

static std::string read_at(std::ifstream & in, uint64_t at, size_t size) {
    std::string bytes(size, '\0');
    in.clear();
    in.seekg(static_cast<std::streamoff>(at));
    in.read(bytes.data(), static_cast<std::streamsize>(size));
    bytes.resize(in.gcount() > 0 ? static_cast<size_t>(in.gcount()) : 0);
    return bytes;
}

bool rn_unpack_libraries(const std::string & inside, const std::string & name, const std::string & folder) {
    namespace fs = std::filesystem;
    const size_t split = inside.find("!/");
    if (split == std::string::npos) {
        return false;
    }
    const fs::path apk = inside.substr(0, split);
    const std::string start = inside.substr(split + 2) + "/" + name;
    std::error_code error;
    const uint64_t apk_size = fs::file_size(apk, error);
    const auto apk_time = error ? fs::file_time_type() : fs::last_write_time(apk, error);
    std::ifstream in(apk, std::ios::binary);
    if (error || !in) {
        return false;
    }

    // The list of files is at the end, behind it 22 bytes that say where it starts, and a comment.
    const uint64_t tail_at = apk_size - std::min<uint64_t>(apk_size, 22 + 65535);
    const std::string tail = read_at(in, tail_at, static_cast<size_t>(apk_size - tail_at));
    const size_t end = tail.rfind(std::string("PK\x05\x06"));
    if (end == std::string::npos || end + 22 > tail.size()) {
        return false;
    }
    const uint64_t list_size = zip_number<uint32_t>(tail, end + 12), list_at = zip_number<uint32_t>(tail, end + 16);
    if (list_at + list_size > apk_size) {
        return false;
    }
    const std::string list = read_at(in, list_at, static_cast<size_t>(list_size));

    fs::create_directories(folder, error);
    int found = 0;
    for (size_t at = 0; at + 46 <= list.size() && list.compare(at, 4, "PK\x01\x02") == 0;) {
        const size_t name_size = zip_number<uint16_t>(list, at + 28);
        const std::string path = list.substr(at + 46, name_size);
        const bool stored = zip_number<uint16_t>(list, at + 10) == 0;
        const uint64_t size = zip_number<uint32_t>(list, at + 24), header_at = zip_number<uint32_t>(list, at + 42);
        at += 46 + name_size + zip_number<uint16_t>(list, at + 30) + zip_number<uint16_t>(list, at + 32);
        // Compressed libraries are only in packages that Android unpacks itself.
        if (!stored || path.compare(0, start.size(), start) != 0 || path.find('/', start.size()) != std::string::npos ||
            header_at + 30 + size > apk_size) {
            continue;
        }
        const fs::path file = fs::path(folder) / fs::path(path).filename();
        const bool same_size = fs::file_size(file, error) == size && !error;
        if (same_size && fs::last_write_time(file, error) >= apk_time && !error) {
            found++;
            continue;
        }
        const std::string header = read_at(in, header_at, 30);
        const std::string bytes = read_at(in, header_at + 30 + zip_number<uint16_t>(header, 26) + zip_number<uint16_t>(header, 28),
                                          static_cast<size_t>(size));
        // Replaced in one step, so a crash cannot leave half a file.
        const fs::path next = file.string() + ".new";
        std::ofstream out(next, std::ios::binary);
        out << bytes;
        out.close();
        if (bytes.size() == size && out) {
            fs::rename(next, file, error);
            found += error ? 0 : 1;
        }
    }
    return found > 0;
}

rn_phone_notes::rn_phone_notes(std::string file, std::string key) : file_(std::move(file)), key_(std::move(key)) {
    std::ifstream in(file_);
    std::string line;
    if (!std::getline(in, line) || line != key_) {
        return;
    }
    while (std::getline(in, line)) {
        if (const size_t tab = line.find('\t'); tab != std::string::npos) {
            notes_[line.substr(0, tab)] = line.substr(tab + 1);
        }
    }
}

std::optional<std::string> rn_phone_notes::get(const std::string & name) const {
    const std::lock_guard<std::mutex> lock(mutex_);
    const auto it = notes_.find(name);
    return it == notes_.end() ? std::nullopt : std::optional<std::string>(it->second);
}

void rn_phone_notes::set(const std::string & name, const std::string & value) {
    if ((name + value).find_first_of("\t\n") != std::string::npos) {
        return;
    }
    const std::lock_guard<std::mutex> lock(mutex_);
    if (notes_.size() >= 200) {
        notes_.clear(); // models come and go
    }
    notes_[name] = value;
    if (file_.empty()) {
        return;
    }
    // Replaced in one step, so a crash cannot leave half a file.
    const std::string next = file_ + ".new";
    std::ofstream out(next);
    out << key_ << "\n";
    for (const auto & [n, v] : notes_) {
        out << n << "\t" << v << "\n";
    }
    out.close();
    std::error_code error;
    if (out) {
        std::filesystem::rename(next, file_, error);
    }
}

std::string rn_model_id(const std::string & path) {
    if (rn_is_content(path)) {
        const auto facts = rn_get_file_facts(path);
        return facts ? path + " " + std::to_string(facts->size) + " " + std::to_string(facts->written) : "";
    }
    std::error_code error;
    const auto size = std::filesystem::file_size(path, error);
    if (error) {
        return "";
    }
    const auto written = std::filesystem::last_write_time(path, error);
    return std::filesystem::path(path).filename().string() + " " + std::to_string(size) + " " +
           std::to_string(std::chrono::duration_cast<std::chrono::seconds>(written.time_since_epoch()).count());
}

static nlohmann::ordered_json read_model_facts(const llama_model * model) {
    char desc[512] = {};
    llama_model_desc(model, desc, sizeof(desc));
    // "qwen35 0.8B Q4_K - Medium" -> "Q4_K"
    std::string quant = "Unknown";
    if (const char * q = strstr(desc, " Q"); q && strlen(q) >= 5) {
        quant = std::string(q + 1, 4);
        while (!quant.empty() && !std::isalnum(static_cast<unsigned char>(quant.back()))) {
            quant.pop_back();
        }
    }
    char arch[128] = {};
    const bool has_arch = llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch)) > 0;

    nlohmann::ordered_json facts = {
        { "n_params",         static_cast<int64_t>(llama_model_n_params(model)) },
        { "n_vocab",          llama_vocab_n_tokens(llama_model_get_vocab(model)) },
        { "n_context",        llama_model_n_ctx_train(model) },
        { "n_embd",           llama_model_n_embd(model) },
        { "n_layers",         llama_model_n_layer(model) },
        { "model_size_bytes", static_cast<int64_t>(llama_model_size(model)) },
        { "description",      desc[0] ? desc : "Unknown model" },
        { "quant_type",       quant },
        { "architecture",     has_arch ? arch : "unknown" },
        { "samplingDefaults", nlohmann::ordered_json::object() },
    };
    if (const auto kv = rn_kv_bytes_per_token(model)) {
        facts["kvBytesPerToken"] = *kv;
    }

    // What the model's author recommends. Only what the file has: the app has defaults of its own.
    static constexpr struct { const char * name; llama_model_meta_key key; bool whole; } SAMPLING[] = {
        { "temperature",    LLAMA_MODEL_META_KEY_SAMPLING_TEMP,           false },
        { "top_p",          LLAMA_MODEL_META_KEY_SAMPLING_TOP_P,          false },
        { "top_k",          LLAMA_MODEL_META_KEY_SAMPLING_TOP_K,          true  },
        { "min_p",          LLAMA_MODEL_META_KEY_SAMPLING_MIN_P,          false },
        { "repeat_penalty", LLAMA_MODEL_META_KEY_SAMPLING_PENALTY_REPEAT, false },
        { "repeat_last_n",  LLAMA_MODEL_META_KEY_SAMPLING_PENALTY_LAST_N, true  },
        { "mirostat",       LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT,       true  },
        { "mirostat_tau",   LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT_TAU,   false },
        { "mirostat_eta",   LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT_ETA,   false },
    };
    for (const auto & s : SAMPLING) {
        char text[64] = {};
        if (llama_model_meta_val_str(model, llama_model_meta_key_str(s.key), text, sizeof(text)) <= 0) {
            continue;
        }
        char * end = nullptr;
        const double value = strtod(text, &end);
        if (end != text && value >= 0) {
            if (s.whole) {
                facts["samplingDefaults"][s.name] = static_cast<int64_t>(value);
            } else {
                facts["samplingDefaults"][s.name] = value;
            }
        }
    }
    return facts;
}

nlohmann::ordered_json rn_model_facts(const std::string & path) {
    using json = nlohmann::ordered_json;
    const std::string id = rn_model_id(path);
    const std::string note = "facts " + id;
    if (const auto known = id.empty() ? std::nullopt : rn_notes().get(note)) {
        json facts = json::parse(*known, nullptr, false);
        if (facts.is_object()) {
            return facts;
        }
    }

    ggml_backend_dev_t no_gpu[] = { nullptr };
    llama_model_params params = llama_model_default_params();
    params.devices      = no_gpu;
    params.n_gpu_layers = 0;
    params.no_alloc     = true;
    params.load_mode    = LLAMA_LOAD_MODE_NONE;
    const rn_error_scope errors;
    const llama_model_ptr model(rn_load_model_file(path.c_str(), params));
    if (!model) {
        const std::string reason = errors.reason();
        throw std::runtime_error("Failed to load model from file: " + path + (reason.empty() ? "" : ": " + reason));
    }
    const json facts = read_model_facts(model.get());
    if (!id.empty()) {
        rn_notes().set(note, facts.dump(-1, ' ', false, json::error_handler_t::replace));
    }
    return facts;
}

std::string rn_backend_name(ggml_backend_dev_t dev) {
    if (!dev || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
        return "cpu";
    }
    const std::string name = ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev));
    return name == "HTP" ? "hexagon" : name == "OpenCL" ? "opencl" : name == "MTL" || name == "Metal" ? "metal" : name;
}

bool rn_check_decode(llama_context * ctx, int n_tokens) {
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    const int n = std::min({ n_tokens, static_cast<int>(llama_n_batch(ctx)), static_cast<int>(llama_n_ctx(ctx)) });
    common_batch batch(ctx);
    for (int i = 0; i < n; i++) {
        batch.add(i % n_vocab, i, 0, i == n - 1);
    }
    bool ok = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
    if (ok) {
        const float * logits = llama_get_logits_ith(ctx, -1);
        ok = logits && std::all_of(logits, logits + n_vocab, [](float v) { return std::isfinite(v); });
    }
    llama_memory_clear(llama_get_memory(ctx), true);
    return ok;
}

#if defined(__ANDROID__)
static bool is_android_emulator() {
    char value[PROP_VALUE_MAX] = {};
    for (const char * name : { "ro.kernel.qemu", "ro.boot.qemu" }) {
        if (__system_property_get(name, value) > 0 && strcmp(value, "1") == 0) {
            return true;
        }
    }
    if (__system_property_get("ro.hardware", value) > 0) {
        return strcmp(value, "ranchu") == 0 || strcmp(value, "goldfish") == 0;
    }
    return false;
}

static std::string system_property(const char * name) {
    char value[PROP_VALUE_MAX] = {};
    return __system_property_get(name, value) > 0 ? value : "";
}

// /data/user/<user>/<package>/cache, empty when this process has no such folder.
static std::string app_cache_dir() {
    std::ifstream cmdline("/proc/self/cmdline");
    std::string package;
    std::getline(cmdline, package, '\0');
    package = package.substr(0, package.find(':')); // "package:service" for a named process
    if (package.empty() || package.find('/') != std::string::npos) {
        return "";
    }
    const std::string dir = "/data/user/" + std::to_string(getuid() / 100000) + "/" + package + "/cache";
    return access(dir.c_str(), W_OK) == 0 ? dir : "";
}

static std::string system_version() {
    return system_property("ro.build.version.incremental");
}
#elif TARGET_OS_IPHONE
static std::string app_cache_dir() {
    const char * home = getenv("HOME"); // the app's own container
    return home ? std::string(home) + "/Library/Caches" : "";
}

static std::string system_version() {
    char build[64] = {};
    size_t size = sizeof(build);
    sysctlbyname("kern.osversion", build, &size, nullptr, 0);
    return build;
}
#else
static std::string app_cache_dir()  { return ""; }
static std::string system_version() { return ""; }
#endif

static std::string cache_file(const char * name) {
    const std::string dir = app_cache_dir();
    return dir.empty() ? "" : dir + "/" + name;
}

// A system or library update can bring another driver, so either starts afresh.
static std::string software_version() {
    return system_version() + " " + llama_commit();
}

const rn_crash_guard & rn_gpu_model_guard() {
    static const rn_crash_guard guard(cache_file("rnllama-gpu-model"), software_version());
    return guard;
}

rn_phone_notes & rn_notes() {
    static rn_phone_notes notes(cache_file("rnllama-notes"), software_version());
    return notes;
}

#if defined(__ANDROID__)
static constexpr const char * kLogTag = "RNLlamaCpp";
#endif

bool rn_log_wanted(ggml_log_level level, const char * text, int verbose) {
    static thread_local bool last = false;
    if (level == GGML_LOG_LEVEL_CONT) {
        return last;
    }
    const ggml_log_level lowest = verbose <= 0 ? GGML_LOG_LEVEL_WARN : verbose == 1 ? GGML_LOG_LEVEL_INFO : GGML_LOG_LEVEL_DEBUG;
    // Not a problem: llama.cpp marks the tokens itself. Its own speech code causes this once per recording part.
    last = level >= lowest && (verbose > 1 || !strstr(text, "embeddings required but some input tokens"));
    return last;
}

static std::atomic<int> g_verbose{0};
static thread_local std::string * t_first_error = nullptr;

static void write_log(ggml_log_level level, const char * text, void *) {
    if (level == GGML_LOG_LEVEL_ERROR && t_first_error && t_first_error->empty()) {
        *t_first_error = text;
    }
    if (!rn_log_wanted(level, text, g_verbose)) {
        return;
    }
#if defined(__ANDROID__)
    // Nobody sees stderr on Android.
    __android_log_write(level == GGML_LOG_LEVEL_ERROR ? ANDROID_LOG_ERROR :
                        level == GGML_LOG_LEVEL_WARN  ? ANDROID_LOG_WARN  : ANDROID_LOG_INFO, kLogTag, text);
#else
    fputs(text, stderr);
#endif
}

// Once: common_fit_params() puts its own function in between while it measures.
static void install_log() {
    static std::once_flag once;
    std::call_once(once, [] {
        llama_log_set(write_log, nullptr);
        mtmd_helper_log_set(write_log, nullptr);
    });
}

void rn_set_log_verbosity(int verbose) {
    install_log();
    g_verbose = verbose;
    const int level = rn_common_verbosity(verbose);
    if (common_log_get_verbosity_thold() != level) {
        common_log_set_verbosity_thold(level);
    }
}

int rn_common_verbosity(int verbose) {
    return verbose <= 0 ? LOG_LEVEL_WARN : verbose == 1 ? LOG_LEVEL_INFO : LOG_LEVEL_DEBUG;
}

rn_error_scope::rn_error_scope() : previous_(t_first_error) {
    install_log();
    t_first_error = &text_;
}

rn_error_scope::~rn_error_scope() {
    t_first_error = previous_;
}

std::string rn_error_scope::reason() const {
    std::string line = text_.substr(0, text_.find('\n'));
    // "gguf_init_from_file: failed to open ...": the name says nothing to an app.
    const size_t colon = line.find(": ");
    return colon != std::string::npos && line.find(' ') > colon ? line.substr(colon + 2) : line;
}

#if defined(__ANDROID__)
// The GPU's name from the system's Vulkan loader, empty when there is no driver. Creating an instance
// uses no GPU memory, and no ggml backend has to be loaded to ask.
static std::string read_gpu_name() {
    void * lib = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL); // never closed: drivers do not support it
    const auto get = lib ? reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(lib, "vkGetInstanceProcAddr")) : nullptr;
    const auto create = get ? reinterpret_cast<PFN_vkCreateInstance>(get(nullptr, "vkCreateInstance")) : nullptr;
    VkApplicationInfo app = {};
    app.sType      = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.apiVersion = VK_API_VERSION_1_0;
    VkInstanceCreateInfo info = {};
    info.sType            = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    info.pApplicationInfo = &app;
    VkInstance instance = VK_NULL_HANDLE;
    if (!create || create(&info, nullptr, &instance) != VK_SUCCESS) {
        return "";
    }
    const auto enumerate  = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(get(instance, "vkEnumeratePhysicalDevices"));
    const auto properties = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(get(instance, "vkGetPhysicalDeviceProperties"));
    const auto destroy    = reinterpret_cast<PFN_vkDestroyInstance>(get(instance, "vkDestroyInstance"));
    std::string name;
    uint32_t count = 1; // phones have one GPU
    VkPhysicalDevice device = VK_NULL_HANDLE;
    if (enumerate && properties && enumerate(instance, &count, &device) >= VK_SUCCESS && count > 0) {
        VkPhysicalDeviceProperties props = {};
        properties(device, &props);
        name = props.deviceName;
    }
    if (destroy) {
        destroy(instance, nullptr);
    }
    return name;
}

static constexpr const char * kOpenclCacheDir = "GGML_OPENCL_KERNEL_CACHE_DIR";

// Every program OpenCL has compiled is a file in its folder.
static int opencl_compiled_count() {
    std::error_code error;
    const char * dir = getenv(kOpenclCacheDir);
    int count = 0;
    for (std::filesystem::directory_iterator it(dir ? dir : "", error), end; !error && it != end; it.increment(error)) {
        count++;
    }
    return count;
}

// OpenCL compiles about 300 kernels the first time it runs on a phone, 21 to 29 s on the fastest ones, and reads
// them from its folder in about 2 s from then on. That happens once, on a thread of its own, and models run on
// the CPU until it is done. False until then.
static bool opencl_prepared(ggml_backend_dev_t dev) {
    static std::atomic<bool> ready{false};
    static std::once_flag once;
    std::call_once(once, [dev] {
        // Fewer files than noted: Android has cleared some of the cache folder.
        const int compiled = opencl_compiled_count();
        if (const auto noted = rn_notes().get("opencl kernels"); noted && compiled >= atoi(noted->c_str())) {
            ready = true;
            return;
        }
        std::thread([dev, compiled] {
            setpriority(PRIO_PROCESS, static_cast<id_t>(gettid()), 10); // the model on the CPU goes first
            // With the number of files in the key, an app closed halfway starts a new count, and only a kernel
            // that ends the app every time stops this.
            const rn_crash_guard guard(cache_file("rnllama-gpu-kernels"), software_version() + " " + std::to_string(compiled));
            if (!guard.allowed()) {
                __android_log_write(ANDROID_LOG_WARN, kLogTag, "the GPU kernels failed twice in a row, using the CPU");
                return;
            }
            const rn_crash_guard_scope scope(guard, true);
            // The first buffer makes the backend load its kernels.
            ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer(ggml_backend_dev_buffer_type(dev), 1);
            if (!buffer) {
                return;
            }
            ggml_backend_buffer_free(buffer);
            rn_notes().set("opencl kernels", std::to_string(opencl_compiled_count()));
            ready = true;
        }).detach();
    });
    return ready;
}

// The NPU stays awake at full clock from its first model until the app ends, also with no model loaded
// (https://github.com/ggml-org/llama.cpp/issues/35320), and ggml has no call to close it. Its session belongs to
// the object behind the registry entry, so that object is ended and made again in the same place: the device
// pointers stay valid, and the next model opens a new session. rn_shared_use calls this with no model left.
struct npu_library {
    ggml_backend_reg_t reg = nullptr;
    void * registry = nullptr; // ggml_hexagon_registry. Its list of devices comes first, so device 0 has its address
    void (*end)(void * registry) = nullptr;
    void (*make)(void * registry, ggml_backend_reg_t reg) = nullptr;
};
static npu_library & npu() {
    static npu_library library;
    return library;
}

static rn_shared_use & npu_use() {
    static auto * use = new rn_shared_use([] { // never deleted: a model can outlive the static objects
        npu().end(npu().registry);
        npu().make(npu().registry, npu().reg);
    });
    return *use;
}

// Whether the NPU accepts our library at all. If not, OpenCL or the CPU has to be chosen now, not at the first model.
static bool npu_opens() {
    if (rn_notes().get("npu opens")) {
        return true;
    }
    const auto use = npu_use().hold();
    try {
        ggml_backend_t backend = ggml_backend_dev_init(ggml_backend_reg_dev_get(npu().reg, 0), nullptr);
        if (!backend) {
            return false;
        }
        ggml_backend_free(backend);
    } catch (const std::exception & e) {
        __android_log_print(ANDROID_LOG_WARN, kLogTag, "hexagon: not used: %s", e.what());
        return false;
    }
    rn_notes().set("npu opens", "yes");
    return true;
}

// Libraries are opened by name: the linker finds them inside the APK, where upstream's folder search
// cannot look. True when the backend found a device it can use.
static bool load_gpu_backend(const std::string & name) {
    if (name == "hexagon") {
        // The NPU's own libraries are packaged next to this one.
        Dl_info info;
        if (dladdr(reinterpret_cast<void *>(&load_gpu_backend), &info) && info.dli_fname) {
            std::string folder = std::filesystem::path(info.dli_fname).parent_path();
            if (const std::string cache = cache_file("ggml-npu"); !cache.empty() && rn_unpack_libraries(folder, "libggml-htp-", cache)) {
                folder = cache;
            }
            setenv("GGML_HEXAGON_LIBHTP_DIR", folder.c_str(), 0);
        }
        // With it ggml's scheduler can overwrite numbers the NPU still reads, and Qwen3.5 writes nonsense
        // (https://github.com/ggml-org/llama.cpp/issues/32994). Costs about 5% of the speed.
        setenv("GGML_HEXAGON_HOSTBUF", "0", 0);
    }
    void * handle = dlopen(("libggml-" + name + ".so").c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
        const char * reason = dlerror();
        __android_log_print(ANDROID_LOG_WARN, kLogTag, "%s: not loaded: %s", name.c_str(), reason ? reason : "?");
    }
    const auto init = handle ? reinterpret_cast<ggml_backend_reg_t (*)()>(dlsym(handle, "ggml_backend_init")) : nullptr;
    ggml_backend_reg_t reg = init ? init() : nullptr;
    if (!reg || ggml_backend_reg_dev_count(reg) == 0) {
        return false; // the library stays open: a driver it has started may still have threads
    }
    if (name == "hexagon") {
        npu() = { reg, ggml_backend_reg_dev_get(reg, 0), reinterpret_cast<void (*)(void *)>(dlsym(handle, "_ZN21ggml_hexagon_registryD1Ev")),
                  reinterpret_cast<void (*)(void *, ggml_backend_reg_t)>(dlsym(handle, "_ZN21ggml_hexagon_registryC1EP16ggml_backend_reg")) };
        if (!npu().end || !npu().make) {
            __android_log_write(ANDROID_LOG_WARN, kLogTag, "hexagon: not used, this version cannot be closed");
            return false;
        }
        if (!npu_opens()) {
            return false;
        }
    }
    ggml_backend_register(reg);
    return true;
}

static void load_android_gpu_backend() {
    // The emulator's GPU is a translation layer: slow, and it crashes on large models.
    if (is_android_emulator()) {
        return;
    }
    // Asking the driver takes 0.1 to 0.3 s, so it is asked once.
    std::string gpu_name = rn_notes().get("gpu").value_or("");
    if (!gpu_name.empty() && rn_pick_gpu_backends(gpu_name).empty()) {
        return;
    }
    const rn_crash_guard load_guard(cache_file("rnllama-gpu-load"), software_version());
    if (!load_guard.allowed() || !rn_gpu_model_guard().allowed()) {
        fprintf(stderr, "the GPU failed twice in a row, using the CPU\n");
        return;
    }
    const rn_crash_guard_scope scope(load_guard, true);
    if (gpu_name.empty()) {
        gpu_name = read_gpu_name();
        if (!gpu_name.empty()) {
            rn_notes().set("gpu", gpu_name);
        }
    }
    const std::vector<std::string> backends = rn_pick_gpu_backends(gpu_name);
    if (backends.empty()) {
        return;
    }
    // OpenCL compiles its kernels on every start unless it has a folder to keep them in.
    if (const std::string dir = cache_file("ggml-opencl"); !dir.empty()) {
        setenv(kOpenclCacheDir, dir.c_str(), 0);
    }
    for (const auto & [name, value] : rn_opencl_switches(gpu_name)) {
        setenv(name.c_str(), value.c_str(), 0);
    }
    for (const std::string & name : backends) {
        if (load_gpu_backend(name)) {
            return;
        }
    }
}

// Helper function to load CPU variant libraries on Android
// On Android, ggml_backend_load_best() uses filesystem iteration which doesn't work
// with APK-packaged libraries. This function manually loads CPU variant libraries
// using dlopen() with just the library name - Android's linker finds them in the APK.
// We score each variant and only register the best compatible one (score > 0).
static void load_android_cpu_backends() {
    // Skip if CPU backend is already registered
    if (ggml_backend_reg_by_name("CPU")) {
        return;
    }

    // Try loading all CPU variant libraries (from most advanced to baseline)
    // Score each one and register only the best compatible variant. A variant whose features
    // the CPU lacks scores 0 and its handle is closed.
    // Feature sets match ggml/src/CMakeLists.txt (ggml_add_cpu_backend_variant).
    // The armv9 variants (SVE2, SME) are left out: they are slower on every phone tried. With b13710 and armv8.6
    // instead, a picture is read 2.2 to 3 times as fast and speech 22 to 39 % faster (Pixel 9, Galaxy S24 with
    // Exynos, Galaxy S26 Ultra), and a prompt up to 38 % faster. scripts/build_android_external.sh drops them too.
    static constexpr std::array<const char*, 4> cpu_variants = {{
        "libggml-cpu-android_armv8.6_1.so",  // DOTPROD + FP16 + MATMUL_INT8
        "libggml-cpu-android_armv8.2_2.so",  // DOTPROD + FP16
        "libggml-cpu-android_armv8.2_1.so",  // DOTPROD
        "libggml-cpu-android_armv8.0_1.so",  // Baseline (emulator compatible)
    }};

    using backend_init_fn_t = ggml_backend_reg_t (*)();
    using backend_score_t   = int (*)();

    int best_score = 0;
    void* best_handle = nullptr;
    const char* best_variant = nullptr;
    backend_init_fn_t best_init = nullptr;

    // Score all variants and find the best one
    for (const auto* variant : cpu_variants) {
        void* cpu_handle = dlopen(variant, RTLD_LAZY | RTLD_LOCAL);
        if (cpu_handle) {
            auto score_fn = reinterpret_cast<backend_score_t>(dlsym(cpu_handle, "ggml_backend_score"));
            if (score_fn) {
                int score = score_fn();
                if (score > best_score) {
                    // Close previous best handle if we had one
                    if (best_handle) {
                        dlclose(best_handle);
                    }
                    best_score = score;
                    best_handle = cpu_handle;
                    best_variant = variant;
                    best_init = reinterpret_cast<backend_init_fn_t>(dlsym(cpu_handle, "ggml_backend_init"));
                } else {
                    // This variant is not better, close it
                    dlclose(cpu_handle);
                }
            } else {
                // No score function, close it
                dlclose(cpu_handle);
            }
        }
    }

    // Register the best variant if we found one
    if (best_handle && best_init && best_score > 0) {
        ggml_backend_reg_t cpu_backend = best_init();
        if (cpu_backend) {
            ggml_backend_register(cpu_backend);
            // perf/run.py reads this line
            __android_log_print(ANDROID_LOG_INFO, kLogTag, "CPU library: %s", best_variant);
            // Keep the handle open - it will be cleaned up when the backend is unloaded
        } else {
            dlclose(best_handle);
        }
    }
}

void rn_load_android_backends() {
    install_log();
    load_android_gpu_backend();
    load_android_cpu_backends();
}
#endif

// Lower is better, -1 = do not use.
static int gpu_rank(const char * reg_name) {
    // Registry names. "HTP" is Hexagon.
#if defined(__ANDROID__)
    static constexpr const char * order[] = { "OpenCL", "HTP", "Vulkan" };
#else
    static constexpr const char * order[] = { "MTL", "Metal", "Vulkan" };
#endif
    for (size_t i = 0; i < std::size(order); i++) {
        if (strcmp(reg_name, order[i]) == 0) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

#if TARGET_OS_IPHONE || defined(RN_HOST_METAL)
// Metal's matrix kernels need an A14 or newer (GPU family 7). Older iPhones would read prompts one
// token at a time on the GPU, or send every matrix back to the CPU.
static bool metal_has_matrix_kernels(ggml_backend_dev_t dev) {
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    const bool ok = backend && ggml_backend_metal_supports_family(backend, 7);
    ggml_backend_free(backend);
    return ok;
}
#endif

ggml_backend_dev_t rn_find_gpu() {
#if defined(__APPLE__) && TARGET_OS_SIMULATOR
    // MTLSimDriver traps on the first decode with GPU layers.
    return nullptr;
#endif
    ggml_backend_dev_t best = nullptr;
    int best_rank = -1;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const auto type = ggml_backend_dev_type(dev);
        if (type != GGML_BACKEND_DEVICE_TYPE_GPU && type != GGML_BACKEND_DEVICE_TYPE_IGPU) {
            continue;
        }
        const int rank = gpu_rank(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)));
        if (rank >= 0 && (!best || rank < best_rank)) {
            best      = dev;
            best_rank = rank;
        }
    }
#if TARGET_OS_IPHONE || defined(RN_HOST_METAL)
    static const bool usable = best && rn_gpu_model_guard().allowed() && metal_has_matrix_kernels(best);
    return usable ? best : nullptr;
#else
    return best;
#endif
}

// GPU bytes needed with n_gpu_layers on dev. Throws when the model cannot be opened.
static int64_t measure_gpu_bytes(common_params params, ggml_backend_dev_t dev, int n_gpu_layers, int & n_layers_all) {
    // Opening the model to measure it takes 0.2 to 0.5 s, so each setup is measured once.
    const std::string model = rn_model_id(params.model.path);
    const auto & kinds = params.speculative.types;
    const bool   mtp   = std::find(kinds.begin(), kinds.end(), COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != kinds.end();
    std::ostringstream note;
    note << "gpu bytes " << model << " " << ggml_backend_dev_name(dev) << " layers " << n_gpu_layers << " ctx " << params.n_ctx
         << " cache " << ggml_type_name(params.cache_type_k) << " " << ggml_type_name(params.cache_type_v)
         << " batch " << params.n_batch << " " << params.n_ubatch << " embedding " << params.embedding
         << " outputs " << params.n_outputs_max << " undo " << params.speculative.need_n_rs_seq() << " mtp " << mtp;
    if (const auto known = model.empty() ? std::nullopt : rn_notes().get(note.str())) {
        int64_t bytes = 0;
        if (std::istringstream(*known) >> bytes >> n_layers_all && bytes > 0 && n_layers_all > 0) {
            return bytes;
        }
    }

    params.devices      = { dev, nullptr };
    params.n_gpu_layers = n_gpu_layers;
    // The caller's progress events are for the real load.
    params.load_progress_callback           = nullptr;
    params.load_progress_callback_user_data = nullptr;
    const auto mparams = common_model_params_to_llama(params);
    const auto cparams = common_context_params_to_llama(params);

    std::vector<ggml_backend_dev_t> devs;
    uint32_t n_layer = 0, n_layer_skip = 0, n_ctx_train = 0, n_expert = 0;
    const auto rows = common_get_device_memory_data(params.model.get_paths(), &mparams, &cparams,
        devs, n_layer, n_layer_skip, n_ctx_train, n_expert, nullptr, GGML_LOG_LEVEL_ERROR);

    n_layers_all = static_cast<int>(n_layer + n_layer_skip) + 1;
    int64_t bytes = 0;
    for (size_t i = 0; i < devs.size(); i++) {
        if (devs[i] == dev) {
            bytes += static_cast<int64_t>(rows[i].model + rows[i].context + rows[i].compute);
        }
    }
    if (mtp) { // its own context, on the weights that are loaded anyway
        auto cparams_mtp     = common_context_params_to_llama(common_base_params_to_speculative(params));
        cparams_mtp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        cparams_mtp.n_rs_seq = 0;
        std::vector<ggml_backend_dev_t> devs_mtp;
        const auto rows_mtp = common_get_device_memory_data(params.model.get_paths(), &mparams, &cparams_mtp,
            devs_mtp, n_layer, n_layer_skip, n_ctx_train, n_expert, nullptr, GGML_LOG_LEVEL_ERROR);
        for (size_t i = 0; i < devs_mtp.size(); i++) {
            if (devs_mtp[i] == dev) {
                bytes += static_cast<int64_t>(rows_mtp[i].context + rows_mtp[i].compute);
            }
        }
    }
    if (!model.empty()) {
        rn_notes().set(note.str(), std::to_string(bytes) + " " + std::to_string(n_layers_all));
    }
    return bytes;
}

rn_gpu_plan rn_plan_gpu(const common_params & params, int64_t reserved_bytes,
                        int64_t app_available, int64_t total_ram) {
    rn_gpu_plan plan;
    plan.app_budget = std::max<int64_t>(0, rn_cpu_copy_budget(app_available, total_ram) - reserved_bytes);
    for (const std::string & path : params.model.get_paths()) {
        const auto facts = rn_get_file_facts(path);
        plan.model_bytes += facts ? facts->size : 0;
    }
    if (params.n_gpu_layers == 0) {
        return plan;
    }
    ggml_backend_dev_t dev = rn_find_gpu();
    if (!dev) {
        return plan;
    }
#if defined(__ANDROID__)
    if (strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)), "OpenCL") == 0 && !opencl_prepared(dev)) {
        return plan;
    }
    if (npu().reg && ggml_backend_dev_backend_reg(dev) == npu().reg) {
        plan.use = npu_use().hold(); // measuring opens it too
    }
#endif

    size_t free = 0, total = 0;
    ggml_backend_dev_memory(dev, &free, &total);
    plan.device_free  = total > 0 ? static_cast<int64_t>(free) : -1;
    plan.budget_bytes = std::max<int64_t>(0, rn_gpu_budget(plan.device_free, app_available, total_ram) - reserved_bytes);
    if (plan.budget_bytes == 0) {
        return plan;
    }

    // Context size 0 lets upstream pick it after the load; place the layers for a modest one.
    common_params probe = params;
    if (probe.n_ctx == 0) {
        probe.n_ctx = 4096;
    }

    try {
        int n_all = 0;
        const int64_t need_all = measure_gpu_bytes(probe, dev, -1, n_all);
        plan.n_layers_all = n_all;

        int64_t need_one = 0;
        if (need_all > plan.budget_bytes || (params.n_gpu_layers > 0 && params.n_gpu_layers < n_all)) {
            need_one = measure_gpu_bytes(probe, dev, 1, n_all);
        }
        int n = rn_pick_gpu_layers(n_all, need_all, need_one, plan.budget_bytes);
        if (params.n_gpu_layers > 0) {
            n = std::min(n, params.n_gpu_layers);
        }
        if (n <= 0) {
            return plan;
        }
        plan.dev          = dev;
        plan.n_gpu_layers = n;
        plan.need_bytes   = n >= n_all ? need_all : need_one + (need_all - need_one) / std::max(1, n_all - 1) * (n - 1);
    } catch (const std::exception & e) {
        fprintf(stderr, "rn_plan_gpu: could not measure the model, using the CPU: %s\n", e.what());
    }
    return plan;
}

bool rn_cpu_repack_fits(const rn_gpu_plan & plan) {
    const int     n_all     = std::max(1, plan.n_layers_all);
    const int     n_cpu     = plan.dev ? std::max(0, n_all - plan.n_gpu_layers) : n_all;
    const int64_t gpu_bytes = plan.dev ? plan.need_bytes : 0;
    return gpu_bytes + plan.model_bytes / n_all * n_cpu <= plan.app_budget;
}

void rn_apply_gpu_plan(common_params & params, const rn_gpu_plan & plan) {
    params.devices      = plan.dev ? std::vector<ggml_backend_dev_t>{ plan.dev, nullptr }
                                   : std::vector<ggml_backend_dev_t>{ nullptr };
    params.n_gpu_layers = plan.dev ? plan.n_gpu_layers : 0;
    params.no_extra_bufts = !rn_cpu_repack_fits(plan);
#if defined(__ANDROID__)
    // Not with a GPU: its driver starts threads of its own from ours, and they would share our core.
    static const std::vector<int64_t> capacities = rn_read_core_capacities();
    rn_place_threads(params, params.cpuparams_batch.n_threads, plan.dev ? std::vector<int64_t>{} : capacities);
#endif
    // The layers are settled. Upstream's fit is only still needed to choose an unset context size,
    // and then it has to leave the same margin free as the plan.
    params.fit_params = params.n_ctx == 0;
    if (params.fit_params && plan.dev && plan.device_free >= 0) {
        params.fit_params_target[0] = static_cast<size_t>(std::max<int64_t>(0, plan.device_free - plan.budget_bytes));
    }
}

std::vector<int> rn_gpu_layer_attempts(int n_gpu_layers) {
    std::vector<int> attempts;
    if (n_gpu_layers > 0) {
        attempts.push_back(n_gpu_layers);
        if (n_gpu_layers > 1) {
            attempts.push_back(n_gpu_layers / 2);
        }
    }
    attempts.push_back(0);
    return attempts;
}

} // namespace facebook::react
