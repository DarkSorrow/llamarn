#pragma once

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "common.h"
#include "llama.h"
#include <nlohmann/json.hpp>
#pragma GCC diagnostic pop

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>
#if defined(__ANDROID__)
#include <sched.h>
#endif

namespace facebook::react {

// Picks what a model runs on: which GPU, how many layers, how many CPU threads.
// The rn_pick_* functions are pure, so the host tests cover every kind of device.
// No JSI here: this file also builds in cpp/tests.

// CPU threads for a phone. `capacities` is the relative speed of each core. Counts the cores with at least
// half the speed of the fastest one: a slow core holds up all the others, because every graph node waits for
// its slowest thread. Leaves two cores free for the rest of the phone, or one when it has only 2 or 3. Result is
// 1 to 6, and 4 at most when the speeds are not known.
int rn_pick_thread_count(const std::vector<int64_t> & capacities, int n_cores);

// Reads the prompt with n_threads and writes the reply with 3 at most: writing waits for the memory, not for the
// cores. Qwen3.5-0.8B, 3 threads against 4, tokens per second and processor time for the same text:
// Pixel 9 40.2 and 6.1 s against 40.6 and 7.7 s, Galaxy S24 Ultra 66 and 4.0 s against 64 and 5.0 s, Galaxy S25
// 76.5 and 3.4 s against 74.8 and 4.4 s. Two threads are 10 to 15 % slower.
void rn_set_threads(llama_context * ctx, int n_threads);

// Relative speed of each core from sysfs, by core number, 0 for one that is offline. Empty when the
// system does not say.
std::vector<int64_t> rn_read_core_capacities(const std::string & sysfs_cpu_dir = "/sys/devices/system/cpu");

// Sets up two groups of threads, n_threads for the prompt and those of rn_set_threads() for the reply. In one group
// the threads that do not write would be woken up for every token, and ggml gives the first cores of the group to the
// ones that do, not its fastest. With 3 threads or fewer there is one group.
// Gives every thread a core of its own: the fastest ones. Without it Android can put two
// threads on one core once the phone is warm, and then each spins waiting for the other. On a warm Pixel 8 Pro
// that halved the prompt speed and stalled replies for seconds. Leaves the threads free when there
// are more of them than fast cores, or when the speeds are not known.
void rn_place_threads(common_params & params, int n_threads, const std::vector<int64_t> & capacities);

// The core for the thread that calls llama_process(), -1 when threads are free. ggml pins only its own.
int rn_calling_core(const common_params & params);

// Keeps the calling thread on `core` for the block and puts back what it had. With -1 it only puts back
// what it had. Threads started inside the block inherit the core, so keep it to text decoding: the
// image encoder starts its own. Does nothing outside Android.
class rn_core_scope {
public:
    explicit rn_core_scope(int core);
    ~rn_core_scope();
    rn_core_scope(const rn_core_scope &) = delete;
    rn_core_scope & operator=(const rn_core_scope &) = delete;
#if defined(__ANDROID__)
private:
    cpu_set_t before_;
    bool      saved_;
#endif
};

// The thread count for this device: rn_pick_thread_count() with what the system says about its cores.
int rn_default_thread_count();

// Bytes a model may take on the GPU. Phone GPUs share the system RAM, so it is the smaller of what
// the driver reports free and what the app may still use, minus a margin for the app and the system.
// device_free < 0 means the driver does not report it.
int64_t rn_gpu_budget(int64_t device_free, int64_t app_available, int64_t total_ram);

// Bytes for the copy of the weights that is laid out for the CPU (rn_cpu_repack_fits). The margin is smaller than for a
// GPU: without the copy a phone with 4 GB is 40 % slower, and what is measured as free is really free.
int64_t rn_cpu_copy_budget(int64_t app_available, int64_t total_ram);

// A line in the phone's log. On Android nobody sees what goes to stderr.
void rn_log_warning(const std::string & text);

// GPU layers that fit the budget. need_all and need_one are the measured bytes with every layer
// and with a single layer on the GPU. 0 means the CPU is the better choice.
int rn_pick_gpu_layers(int n_layers_all, int64_t need_all, int64_t need_one, int64_t budget);

// The ggml backends worth using on this phone GPU, best first, named as in libggml-<name>.so.
// Empty means the CPU is the better or the only safe choice. The reasons are in the table in rn-device.cpp.
std::vector<std::string> rn_pick_gpu_backends(const std::string & gpu_name);

// Prompt tokens to read at a time on a processor named as in rn_backend_name(), for apps that do not choose.
int rn_pick_chunk_size(const std::string & backend, bool iphone);

// Environment switches ggml's OpenCL backend needs to run on this phone GPU, set before it is loaded.
std::vector<std::pair<std::string, std::string>> rn_opencl_switches(const std::string & gpu_name);

// A GPU driver can end the whole app: the OpenCL backend calls exit() when a kernel does not compile, and
// Vulkan drivers crash inside the driver. Nothing can catch that, so it is noted in a file: begin()
// before the risky step, done() after it. When two starts in a row never got to done(), allowed() is
// false and the phone stays on the CPU, until `key` (driver and library version) changes or a week passes.
class rn_crash_guard {
public:
    rn_crash_guard(std::string file, std::string key) : file_(std::move(file)), key_(std::move(key)) {}
    bool allowed() const;
    void begin() const;
    void done() const;
private:
    int unfinished() const;
    std::string file_, key_;
};

// What was found out about this phone, so it is not worked out again on every start: the GPU's name, how
// much GPU memory a model takes, that a model decodes correctly on the GPU. Facts only, no decisions, so a
// new rule in the library applies at once. A small file in the app's cache folder; everything in it is
// forgotten when `key` (system and library version) changes. With no folder it lasts until the app closes.
class rn_phone_notes {
public:
    rn_phone_notes(std::string file, std::string key);
    std::optional<std::string> get(const std::string & name) const;
    void set(const std::string & name, const std::string & value);
private:
    std::string file_, key_;
    std::map<std::string, std::string> notes_;
    mutable std::mutex mutex_;
};

// The notes of this phone.
rn_phone_notes & rn_notes();

// Names a model file in the notes. Not by its path: iOS moves the app's folder on every update.
std::string rn_model_id(const std::string & path);

// begin() now, done() at the end of the block, exceptions included. Only the death of the app skips it.
class rn_crash_guard_scope {
public:
    rn_crash_guard_scope(const rn_crash_guard & guard, bool active) : guard_(guard), active_(active) { if (active_) guard_.begin(); }
    ~rn_crash_guard_scope() { if (active_) guard_.done(); }
    // The GPU started but gave no usable result: counts like a crash, so the next starts do not spend time on it.
    void keep() { active_ = false; }
    rn_crash_guard_scope(const rn_crash_guard_scope &) = delete;
    rn_crash_guard_scope & operator=(const rn_crash_guard_scope &) = delete;
private:
    const rn_crash_guard & guard_;
    bool active_;
};

// Counts who uses something and calls on_unused when the last one is gone. That call finishes before the next
// hold() returns. Has to outlive every hold.
class rn_shared_use {
public:
    explicit rn_shared_use(std::function<void()> on_unused) : on_unused_(std::move(on_unused)) {}
    std::shared_ptr<void> hold();
private:
    std::function<void()> on_unused_;
    std::mutex            mutex_;
    int                   users_ = 0;
};

// Copies libraries out of the app's package into `folder`. Android runs its own libraries from inside the APK, but
// the Snapdragon NPU's driver only opens files. `inside` is "<path>/base.apk!/lib/arm64-v8a", as the linker names
// it. Takes the libraries whose name begins with `name`, and skips those copied since the app was installed.
// False when there is nothing to copy or it does not work.
bool rn_unpack_libraries(const std::string & inside, const std::string & name, const std::string & folder);

// The guard for loading a model on the GPU. Its file is in the app's cache folder.
const rn_crash_guard & rn_gpu_model_guard();

// Whether a line of llama.cpp's log is shown. `verbose` is the option of initLlama: 0 = warnings and errors,
// 1 = also information, 2 = everything.
bool rn_log_wanted(ggml_log_level level, const char * text, int verbose);

// Sends the logs of llama.cpp and its image and sound code through rn_log_wanted(), to logcat on Android and
// to stderr elsewhere. `verbose` counts for all models: the logs do not say which one they are about.
void rn_set_log_verbosity(int verbose);

// The same for common_params::verbosity, which has its own scale.
int rn_common_verbosity(int verbose);

// llama.cpp's load functions only return null. The reason is in the first error they log, which this keeps
// while it exists, for calls made on the same thread. The log itself is not changed.
class rn_error_scope {
public:
    rn_error_scope();
    ~rn_error_scope();
    rn_error_scope(const rn_error_scope &) = delete;
    rn_error_scope & operator=(const rn_error_scope &) = delete;
    // Without the name of the function that logged it. Empty when nothing was logged.
    std::string reason() const;
private:
    std::string   text_;
    std::string * previous_;
};

// Android only: registers the best CPU variant and at most one GPU backend, the one
// rn_pick_gpu_backends() names for this phone. Call once, before anything else uses ggml.
void rn_load_android_backends();

// What loadLlamaModelInfo reports about the file itself, under the same names. Reads the header only: no
// weights, no GPU. Kept in rn_notes(), so a known file is not opened again. Throws when it cannot be opened.
nlohmann::ordered_json rn_model_facts(const std::string & path);

// What a model runs on, as apps see it: "cpu" (also for null), "metal", "opencl" or "hexagon".
std::string rn_backend_name(ggml_backend_dev_t dev);

// Decodes n_tokens as one batch, as a real prompt does (upstream's warm-up only decodes two tokens), and
// checks the result. False when the decode fails or gives no usable numbers. Leaves the context empty.
// For contexts that return logits, not embeddings.
bool rn_check_decode(llama_context * ctx, int n_tokens);

// The GPU to use, nullptr when there is none worth using (no driver, emulator, simulator).
// One device only: with several, llama.cpp splits the model across all of them.
ggml_backend_dev_t rn_find_gpu();

struct rn_gpu_plan {
    ggml_backend_dev_t dev = nullptr; // nullptr = CPU only
    int     n_gpu_layers   = 0;       // counts the output layer, as llama.cpp does
    int     n_layers_all   = 0;
    int64_t need_bytes     = 0;       // GPU memory for n_gpu_layers
    int64_t budget_bytes   = 0;
    int64_t app_budget     = 0;       // what the model may take in total, CPU and GPU share the RAM
    int64_t model_bytes    = 0;       // size of the model file(s)
    int64_t device_free    = -1;      // as reported by the driver, -1 = not reported
    std::shared_ptr<void> use;        // keep as long as anything runs on dev: the Snapdragon NPU sleeps without it
};

// Measures the model with upstream's no-alloc load (nothing is read or allocated) and picks the
// layers. params.n_gpu_layers < 0 asks for as many as fit, > 0 is an upper limit. The CPU while a new
// Android phone still compiles its GPU kernels, see opencl_prepared().
// reserved_bytes is set aside for other GPU users such as the image projector.
// Never throws: anything that cannot be measured runs on the CPU.
rn_gpu_plan rn_plan_gpu(const common_params & params, int64_t reserved_bytes,
                        int64_t app_available, int64_t total_ram);

// Whether the layers left on the CPU may be repacked. llama.cpp then keeps a second copy of their
// weights, laid out for the CPU: faster, but the system cannot drop it, while it can always drop
// and reload pages of the mapped model file. False on a phone that has no room for the copy.
bool rn_cpu_repack_fits(const rn_gpu_plan & plan);

// Writes a plan into params. With no GPU the model gets no GPU device at all, so llama.cpp
// allocates no GPU buffers and can memory-map the weights.
void rn_apply_gpu_plan(common_params & params, const rn_gpu_plan & plan);

// Layer counts to try in order when a load fails: the plan, half of it, then the CPU.
std::vector<int> rn_gpu_layer_attempts(int n_gpu_layers);

} // namespace facebook::react
