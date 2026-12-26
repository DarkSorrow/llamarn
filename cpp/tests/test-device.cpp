#include "fixtures.h"
#include "rn-device.h"
#include "rn-kv.h"
#include "rn-speculative.h"
#include "rn-test.h"

#include "llama-cpp.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <unistd.h>
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

using namespace facebook::react;

static constexpr int64_t MiB = 1024 * 1024;
static constexpr int64_t GiB = 1024 * MiB;

RN_TEST(device_threads_big_little) {
    // 1 prime + 3 big + 4 slow
    RN_CHECK_EQ(rn_pick_thread_count({ 250, 250, 250, 250, 870, 870, 870, 1024 }, 8), 4);
    // 1 prime + 5 big + 2 slow
    RN_CHECK_EQ(rn_pick_thread_count({ 300, 300, 800, 800, 800, 800, 800, 1024 }, 8), 6);
    // 2 big + 6 slow
    RN_CHECK_EQ(rn_pick_thread_count({ 380, 380, 380, 380, 380, 380, 1024, 1024 }, 8), 2);
}

RN_TEST(device_threads_limits) {
    // equal cores: never more than 6
    RN_CHECK_EQ(rn_pick_thread_count({ 1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024 }, 8), 6);
    // one fast core still gets a second thread
    RN_CHECK_EQ(rn_pick_thread_count({ 200, 200, 200, 1024 }, 4), 2);
    // some cores are offline or not ours to use
    RN_CHECK_EQ(rn_pick_thread_count({ 1024, 1024, 1024, 1024 }, 2), 1);
    RN_CHECK_EQ(rn_pick_thread_count({ 1024 }, 1), 1);
}

RN_TEST(device_threads_leave_two_cores_free) {
    // for the rest of the phone, however fast all its cores are
    RN_CHECK_EQ(rn_pick_thread_count({ 1024, 1024, 1024, 1024 }, 4), 2);
    RN_CHECK_EQ(rn_pick_thread_count({ 1024, 1024, 1024, 1024, 1024, 1024 }, 6), 4);
    RN_CHECK_EQ(rn_pick_thread_count({ 600, 600, 600, 600, 600, 1024, 1024 }, 7), 5);
    // too few cores for that: one stays free
    RN_CHECK_EQ(rn_pick_thread_count({ 1024, 1024, 1024 }, 3), 2);
    RN_CHECK_EQ(rn_pick_thread_count({ 1024, 1024 }, 2), 1);
    // Pixel 8 Pro: the slow ones are free anyway
    RN_CHECK_EQ(rn_pick_thread_count({ 160, 160, 160, 160, 890, 890, 890, 890, 1024 }, 9), 5);
}

RN_TEST(device_threads_fewer_for_the_reply) {
    auto m = rn_test_load_model(512, 64, 64);
    if (!m) {
        RN_SKIP("RN_TEST_MODEL unset");
    }
    const auto check = [&](int n, int reply) {
        rn_set_threads(m->rn->ctx, n);
        RN_CHECK_EQ(llama_n_threads_batch(m->rn->ctx), n); // reads the prompt
        RN_CHECK_EQ(llama_n_threads(m->rn->ctx), reply);
    };
    check(6, 3);
    check(4, 3);
    check(3, 3);
    check(2, 2);
    check(1, 1);
}

RN_TEST(device_threads_missing_data) {
    RN_CHECK_EQ(rn_pick_thread_count({}, 8), 4);
    RN_CHECK_EQ(rn_pick_thread_count({}, 4), 2);
    RN_CHECK_EQ(rn_pick_thread_count({}, 3), 2);
    RN_CHECK_EQ(rn_pick_thread_count({}, 2), 1);
    RN_CHECK_EQ(rn_pick_thread_count({}, 1), 1);
    RN_CHECK_EQ(rn_pick_thread_count({}, 0), 1);
    RN_CHECK_EQ(rn_pick_thread_count({ 0, 0, 0, 0 }, 4), 2);
}

RN_TEST(device_default_threads) {
#if defined(__APPLE__)
    // Fast cores only, as upstream does: 2 on an iPhone.
    int n_fast = 0;
    size_t size = sizeof(n_fast);
    RN_CHECK_EQ(sysctlbyname("hw.perflevel0.physicalcpu", &n_fast, &size, nullptr, 0), 0);
    RN_CHECK_EQ(rn_default_thread_count(), std::clamp(n_fast, 2, 6));
#else
    RN_CHECK(rn_default_thread_count() >= 1);
#endif
}

struct fake_sysfs {
    std::filesystem::path dir;
    fake_sysfs() {
        std::string name = (std::filesystem::temp_directory_path() / "rn-sysfs-XXXXXX").string();
        dir = mkdtemp(name.data());
    }
    ~fake_sysfs() { std::filesystem::remove_all(dir); }
    void write(int cpu, const std::string & file, int64_t value) const {
        const auto path = dir / ("cpu" + std::to_string(cpu)) / file;
        std::filesystem::create_directories(path.parent_path());
        std::ofstream(path) << value << "\n";
    }
};

RN_TEST(device_reads_core_capacities) {
    fake_sysfs fs;
    RN_CHECK(rn_read_core_capacities(fs.dir.string()).empty());

    // Clock only: cpu1 is offline, and the slow cluster runs at 82% of the fast one's clock.
    fs.write(0, "cpufreq/cpuinfo_max_freq", 1800000);
    fs.write(2, "cpufreq/cpuinfo_max_freq", 1800000);
    fs.write(3, "cpufreq/cpuinfo_max_freq", 2200000);
    fs.write(4, "cpufreq/cpuinfo_max_freq", 2200000);
    RN_CHECK((rn_read_core_capacities(fs.dir.string()) == std::vector<int64_t>{ 256, 0, 256, 1024, 1024 }));
    RN_CHECK_EQ(rn_pick_thread_count(rn_read_core_capacities(fs.dir.string()), 5), 2);

    // The kernel's own capacity wins when it is there.
    for (int i = 0; i < 5; i++) {
        fs.write(i, "cpu_capacity", i < 1 ? 300 : 1024);
    }
    const std::vector<int64_t> expected = { 300, 1024, 1024, 1024, 1024 };
    RN_CHECK(rn_read_core_capacities(fs.dir.string()) == expected);
}

RN_TEST(device_equal_clocks_use_all_cores) {
    fake_sysfs fs;
    for (int i = 0; i < 8; i++) {
        fs.write(i, "cpufreq/cpuinfo_max_freq", 2000000);
    }
    RN_CHECK_EQ(rn_pick_thread_count(rn_read_core_capacities(fs.dir.string()), 8), 6);
}

struct placed_threads { std::vector<int> prompt, reply; };

static placed_threads pinned_cores(const std::vector<int64_t> & capacities, int n_threads) {
    common_params params;
    rn_place_threads(params, n_threads, capacities);
    const auto cores = [](const common_cpu_params & cpu) {
        std::vector<int> found;
        for (int i = 0; i < GGML_MAX_N_THREADS; i++) {
            if (cpu.cpumask[i]) {
                found.push_back(i);
            }
        }
        // ggml has to give each worker one core.
        RN_CHECK_EQ(cpu.strict_cpu, !found.empty());
        RN_CHECK_EQ(cpu.mask_valid, !found.empty());
        // A thread too many is woken up for each token, and spins.
        RN_CHECK(found.empty() || static_cast<int>(found.size()) == cpu.n_threads);
        return found;
    };
    RN_CHECK_EQ(params.cpuparams_batch.n_threads, n_threads);
    RN_CHECK_EQ(params.cpuparams.n_threads, std::min(n_threads, 3));
    const placed_threads placed{ cores(params.cpuparams_batch), cores(params.cpuparams) };
    // ggml hands out the cores in order, workers first, so the last one is left for the caller.
    RN_CHECK_EQ(rn_calling_core(params), placed.prompt.empty() ? -1 : placed.prompt.back());
    return placed;
}

RN_TEST(device_one_core_per_thread) {
    using cores = std::vector<int>;
    const std::vector<int64_t> pixel_8_pro = { 182, 182, 182, 182, 725, 725, 725, 725, 1024 };
    RN_CHECK((pinned_cores(pixel_8_pro, 5).prompt == cores{ 4, 5, 6, 7, 8 }));
    RN_CHECK((pinned_cores(pixel_8_pro, 3).prompt == cores{ 6, 7, 8 }));
    // Fast cores can come first, and one can be offline.
    RN_CHECK((pinned_cores({ 1024, 1024, 0, 300, 300, 300 }, 2).prompt == cores{ 0, 1 }));
    // More threads than fast cores, or nothing known: Android places them.
    RN_CHECK(pinned_cores(pixel_8_pro, 6).prompt.empty());
    RN_CHECK(pinned_cores(pixel_8_pro, 6).reply.empty());
    RN_CHECK(pinned_cores({}, 4).prompt.empty());
}

RN_TEST(device_reply_on_the_fastest_cores) {
    using cores = std::vector<int>;
    // Two fast cores and six that are a little over half as fast: both fast ones have to write.
    const std::vector<int64_t> two_fast = { 550, 550, 550, 550, 550, 550, 1024, 1024 };
    RN_CHECK((pinned_cores(two_fast, 6).prompt == cores{ 2, 3, 4, 5, 6, 7 }));
    RN_CHECK((pinned_cores(two_fast, 6).reply == cores{ 5, 6, 7 }));
    RN_CHECK((pinned_cores({ 182, 182, 182, 182, 725, 725, 725, 725, 1024 }, 5).reply == cores{ 6, 7, 8 }));
    // The same threads do both.
    RN_CHECK((pinned_cores(two_fast, 2).reply == cores{ 6, 7 }));
}

RN_TEST(device_gpu_budget) {
    // 8 GB phone, 4 GB available: the margin is 12% of the RAM.
    RN_CHECK_EQ(rn_gpu_budget(7 * GiB, 4 * GiB, 8 * GiB), 4 * GiB - 8 * GiB / 100 * 12);
    // 4 GB phone: the margin never goes below 768 MB.
    RN_CHECK_EQ(rn_gpu_budget(3 * GiB, 2 * GiB, 4 * GiB), 2 * GiB - 768 * MiB);
    // The driver has less free than the app may use.
    RN_CHECK_EQ(rn_gpu_budget(1 * GiB, 4 * GiB, 4 * GiB), 256 * MiB);
    // The driver does not say.
    RN_CHECK_EQ(rn_gpu_budget(-1, 2 * GiB, 4 * GiB), 2 * GiB - 768 * MiB);
    // The driver says nothing is free, or memory is short.
    RN_CHECK_EQ(rn_gpu_budget(0, 4 * GiB, 8 * GiB), 0);
    RN_CHECK_EQ(rn_gpu_budget(3 * GiB, 600 * MiB, 3 * GiB), 0);
}

RN_TEST(device_gpu_layers) {
    // 25 layers: 100 MB with one layer, 580 MB with all, so 20 MB each.
    RN_CHECK_EQ(rn_pick_gpu_layers(25, 580 * MiB, 100 * MiB, 580 * MiB), 25);
    RN_CHECK_EQ(rn_pick_gpu_layers(25, 580 * MiB, 100 * MiB, 579 * MiB), 24);
    RN_CHECK_EQ(rn_pick_gpu_layers(25, 580 * MiB, 100 * MiB, 340 * MiB), 13);
    RN_CHECK_EQ(rn_pick_gpu_layers(25, 580 * MiB, 100 * MiB, 100 * MiB), 1);
    // Not even one layer, or no memory at all.
    RN_CHECK_EQ(rn_pick_gpu_layers(25, 580 * MiB, 100 * MiB, 99 * MiB), 0);
    RN_CHECK_EQ(rn_pick_gpu_layers(25, 580 * MiB, 100 * MiB, 0), 0);
    // Measurements that make no sense go to the CPU.
    RN_CHECK_EQ(rn_pick_gpu_layers(25, 0, 0, 1 * GiB), 0);
    RN_CHECK_EQ(rn_pick_gpu_layers(25, 580 * MiB, 0, 200 * MiB), 0);
    RN_CHECK_EQ(rn_pick_gpu_layers(0, 580 * MiB, 100 * MiB, 1 * GiB), 0);
}

RN_TEST(device_load_attempts_end_on_cpu) {
    RN_CHECK((rn_gpu_layer_attempts(25) == std::vector<int>{ 25, 12, 0 }));
    RN_CHECK((rn_gpu_layer_attempts(1) == std::vector<int>{ 1, 0 }));
    RN_CHECK((rn_gpu_layer_attempts(0) == std::vector<int>{ 0 }));
}

RN_TEST(device_cpu_plan_uses_no_gpu) {
    common_params params;
    params.n_ctx        = 2048;
    params.n_gpu_layers = -1;
    rn_apply_gpu_plan(params, rn_gpu_plan{});
    RN_CHECK_EQ(params.n_gpu_layers, 0);
    // A list holding only the terminator: llama.cpp then uses no GPU at all, not every GPU.
    RN_CHECK(params.devices == std::vector<ggml_backend_dev_t>{ nullptr });
    RN_CHECK(!params.fit_params);
    RN_CHECK(params.load_mode == LLAMA_LOAD_MODE_AUTO); // weights stay memory-mapped

    params.n_ctx = 0; // upstream still has to choose the context size
    rn_apply_gpu_plan(params, rn_gpu_plan{});
    RN_CHECK(params.fit_params);
}

RN_TEST(device_cpu_copy_budget) {
    // Galaxy Tab A9 Plus, 3,404 MB with 1,199 free: Qwen3.5-0.8B (483 MB) has room for its faster copy.
    RN_CHECK_EQ(rn_cpu_copy_budget(1199 * MiB, 3404 * MiB), 687 * MiB);
    // Nearly full, as a Galaxy A06 at every second load: no copy.
    RN_CHECK(rn_cpu_copy_budget(900 * MiB, 3600 * MiB) < 483 * MiB);
    RN_CHECK_EQ(rn_cpu_copy_budget(400 * MiB, 3404 * MiB), 0);
    // From 8 GB on as for a GPU.
    RN_CHECK_EQ(rn_cpu_copy_budget(4 * GiB, 8 * GiB), rn_gpu_budget(-1, 4 * GiB, 8 * GiB));
}

RN_TEST(device_repacks_only_with_room) {
    rn_gpu_plan plan;
    plan.model_bytes = 500 * MiB;
    plan.app_budget  = 600 * MiB;
    RN_CHECK(rn_cpu_repack_fits(plan));
    plan.app_budget  = 400 * MiB;
    RN_CHECK(!rn_cpu_repack_fits(plan));

    common_params params;
    params.n_ctx = 2048;
    rn_apply_gpu_plan(params, plan);
    RN_CHECK(params.no_extra_bufts);

    // Half on the GPU: only the other half would be copied.
    int dummy = 0;
    plan.dev          = reinterpret_cast<ggml_backend_dev_t>(&dummy); // only compared with null
    plan.n_layers_all = 25;
    plan.n_gpu_layers = 13;
    plan.need_bytes   = 300 * MiB;
    plan.app_budget   = 600 * MiB;
    RN_CHECK(rn_cpu_repack_fits(plan));
    plan.app_budget   = 500 * MiB;
    RN_CHECK(!rn_cpu_repack_fits(plan));
    // Everything on the GPU: nothing to copy.
    plan.n_gpu_layers = 25;
    RN_CHECK(rn_cpu_repack_fits(plan));
}

using backends = std::vector<std::string>;

RN_TEST(device_adreno_backends) {
    // The NPU reads prompts 7 to 10 times faster than the CPU. OpenCL is second, where it beats the CPU.
    const backends npu_first = { "hexagon", "opencl" };
    RN_CHECK(rn_pick_gpu_backends("Adreno (TM) 830") == npu_first); // Snapdragon 8 Elite, NPU v79
    RN_CHECK(rn_pick_gpu_backends("Adreno (TM) 840") == npu_first); // 8 Elite Gen 5, v81
    RN_CHECK(rn_pick_gpu_backends("Adreno (TM) 850") == npu_first);
    // OpenCL ends the app here.
    RN_CHECK(rn_pick_gpu_backends("Adreno (TM) 750") == backends{ "hexagon" }); // 8 Gen 3, v75
    // NPU v73: a OnePlus 12R got slower and slower and once wrote nonsense. OpenCL writes slower than the CPU.
    RN_CHECK(rn_pick_gpu_backends("Adreno (TM) 740").empty());   // 8 Gen 2
    RN_CHECK(rn_pick_gpu_backends("Adreno (TM) 735").empty());   // 8s Gen 3
    RN_CHECK(rn_pick_gpu_backends("Adreno (TM) 722").empty());   // 7 Gen 4
    // Slower than the CPU, or the driver cannot compile the kernels.
    RN_CHECK(rn_pick_gpu_backends("Adreno (TM) 730").empty());   // 8 Gen 1
    RN_CHECK(rn_pick_gpu_backends("Adreno (TM) 642L").empty());  // 778G
    RN_CHECK(rn_pick_gpu_backends("Adreno (TM) 618").empty());
    RN_CHECK(rn_pick_gpu_backends("Adreno (TM) 702").empty());
    // Nobody has published numbers.
    RN_CHECK(rn_pick_gpu_backends("Adreno (TM) 710").empty());
    RN_CHECK(rn_pick_gpu_backends("Adreno (TM) 810").empty());
}

RN_TEST(device_npu_closes_with_its_last_user) {
    int closed = 0;
    rn_shared_use npu([&] { closed++; });
    auto chat   = npu.hold();
    auto speech = npu.hold();
    chat.reset();
    RN_CHECK_EQ(closed, 0); // speech still runs on it
    const auto copy = speech;
    speech.reset();
    RN_CHECK_EQ(closed, 0); // work in the background holds a copy
    auto next = npu.hold();
    next.reset();
    RN_CHECK_EQ(closed, 0);
}

RN_TEST(device_npu_opens_again) {
    int closed = 0;
    rn_shared_use npu([&] { closed++; });
    npu.hold().reset();
    RN_CHECK_EQ(closed, 1);
    npu.hold().reset();
    RN_CHECK_EQ(closed, 2);
}

RN_TEST(device_opencl_switches) {
    // The 830 allows 192 work items in a kernel that llama.cpp starts with 256, which ends the app.
    using switches = std::vector<std::pair<std::string, std::string>>;
    // All of them get wrong numbers from the Q4_K kernel for 2 to 4 tokens.
    RN_CHECK((rn_opencl_switches("Adreno (TM) 830") ==
              switches{ { "GGML_OPENCL_COOPK_DP4A", "0" }, { "GGML_OPENCL_Q6K_GEMV_TILED", "0" } }));
    // Faster with the tiled kernel, and it runs there.
    RN_CHECK((rn_opencl_switches("Adreno (TM) 840") == switches{ { "GGML_OPENCL_COOPK_DP4A", "0" } }));
    RN_CHECK((rn_opencl_switches("Adreno (TM) 850") == switches{ { "GGML_OPENCL_COOPK_DP4A", "0" } }));
    RN_CHECK(rn_opencl_switches("Adreno (TM) 750").empty());
    RN_CHECK(rn_opencl_switches("Mali-G715").empty());
}

RN_TEST(device_other_gpus_use_the_cpu) {
    for (const char * name : {
            "Mali-T880", "Mali-G52", "Mali-G57", "Mali-G68", "Mali-G78", "Mali-G610", "Mali-G615",
            "PowerVR Rogue GE8320", "PowerVR D-Series DXT-48-1536", "Samsung Xclipse 940",
            "SwiftShader Device (LLVM 10.0.0)", "Android Emulator OpenGL ES Translator (Apple M1 Pro)",
            "Maleoon 910", "Adreno", "Mali-", "" }) {
        RN_CHECK(rn_pick_gpu_backends(name).empty());
    }
}

struct temp_dir {
    std::filesystem::path dir;
    temp_dir() {
        std::string name = (std::filesystem::temp_directory_path() / "rn-guard-XXXXXX").string();
        dir = mkdtemp(name.data());
    }
    ~temp_dir() { std::filesystem::remove_all(dir); }
};

static std::string file_text(const std::filesystem::path & path) {
    std::ifstream in(path, std::ios::binary);
    return { std::istreambuf_iterator<char>(in), {} };
}

RN_TEST(device_unpacks_npu_libraries) {
    temp_dir tmp;
    const auto lib = tmp.dir / "lib" / "arm64-v8a";
    std::filesystem::create_directories(lib);
    const std::string v79(200000, 'a'), v81(300, 'b');
    std::ofstream(lib / "libggml-htp-v79.so") << v79;
    std::ofstream(lib / "libggml-htp-v81.so") << v81;
    std::ofstream(lib / "libllama.so") << "not this one";
    // A real package: libraries stored as they are, other files compressed, a comment at the end.
    const std::string cd = "cd " + tmp.dir.string() + " && ";
    std::ofstream(tmp.dir / "code.dex") << std::string(5000, 'x');
    RN_CHECK_EQ(std::system((cd + "zip -q app.apk code.dex && zip -q -0 app.apk lib/arm64-v8a/* && echo hello | zip -q -z app.apk").c_str()), 0);
    const std::string inside = (tmp.dir / "app.apk").string() + "!/lib/arm64-v8a";
    const auto out = tmp.dir / "npu";
    RN_CHECK(rn_unpack_libraries(inside, "libggml-htp-", out.string()));
    RN_CHECK(file_text(out / "libggml-htp-v79.so") == v79);
    RN_CHECK(file_text(out / "libggml-htp-v81.so") == v81);
    RN_CHECK(!std::filesystem::exists(out / "libllama.so"));
    RN_CHECK(!std::filesystem::exists(out / "code.dex"));

    // Kept for the next start, replaced after an update of the app.
    std::ofstream(out / "libggml-htp-v81.so") << std::string(300, 'c');
    RN_CHECK(rn_unpack_libraries(inside, "libggml-htp-", out.string()));
    RN_CHECK(file_text(out / "libggml-htp-v81.so") == std::string(300, 'c'));
    std::filesystem::last_write_time(tmp.dir / "app.apk", std::filesystem::file_time_type::clock::now() + std::chrono::hours(1));
    RN_CHECK(rn_unpack_libraries(inside, "libggml-htp-", out.string()));
    RN_CHECK(file_text(out / "libggml-htp-v81.so") == v81);
}

RN_TEST(device_unpack_refuses_what_is_no_package) {
    temp_dir tmp;
    const std::string out = (tmp.dir / "npu").string();
    RN_CHECK(!rn_unpack_libraries((tmp.dir / "none.apk").string() + "!/lib/arm64-v8a", "lib", out));
    RN_CHECK(!rn_unpack_libraries("/data/app/x/lib/arm64", "lib", out)); // not inside a package
    std::ofstream(tmp.dir / "bad.apk") << "PK\x05\x06 cut off";
    RN_CHECK(!rn_unpack_libraries((tmp.dir / "bad.apk").string() + "!/lib/arm64-v8a", "lib", out));
    std::ofstream(tmp.dir / "wrong.apk", std::ios::binary) << "PK\x05\x06" << std::string(18, '\xff');
    RN_CHECK(!rn_unpack_libraries((tmp.dir / "wrong.apk").string() + "!/lib/arm64-v8a", "lib", out));
}

RN_TEST(device_guard_stops_after_two_crashes) {
    temp_dir tmp;
    // A new guard each time: every crash is a new process.
    const auto guard = [&] { return rn_crash_guard((tmp.dir / "gpu").string(), "Adreno 740/1/b13665"); };
    RN_CHECK(guard().allowed());
    guard().begin();
    RN_CHECK(guard().allowed()); // one can be the user closing the app
    guard().begin();
    RN_CHECK(!guard().allowed());
}

RN_TEST(device_guard_forgets_after_success) {
    temp_dir tmp;
    const rn_crash_guard guard((tmp.dir / "gpu").string(), "k");
    guard.begin();
    guard.begin();
    guard.done();
    RN_CHECK(guard.allowed());
    guard.begin();
    RN_CHECK(guard.allowed());
}

RN_TEST(device_guard_retries_with_a_new_driver) {
    temp_dir tmp;
    const std::string file = (tmp.dir / "gpu").string();
    rn_crash_guard(file, "driver 1").begin();
    rn_crash_guard(file, "driver 1").begin();
    RN_CHECK(!rn_crash_guard(file, "driver 1").allowed());
    RN_CHECK(rn_crash_guard(file, "driver 2").allowed());
    rn_crash_guard(file, "driver 2").begin(); // counts from one again
    RN_CHECK(rn_crash_guard(file, "driver 2").allowed());
}

RN_TEST(device_guard_retries_after_a_week) {
    temp_dir tmp;
    const std::string file = (tmp.dir / "gpu").string();
    const rn_crash_guard guard(file, "k");
    guard.begin();
    guard.begin();
    const auto now = std::filesystem::file_time_type::clock::now();
    std::filesystem::last_write_time(file, now - std::chrono::hours(24 * 6));
    RN_CHECK(!guard.allowed());
    std::filesystem::last_write_time(file, now - std::chrono::hours(24 * 8));
    RN_CHECK(guard.allowed());
    guard.begin(); // one more try, not two
    RN_CHECK(!guard.allowed());
}

RN_TEST(device_guard_without_a_folder) {
    const rn_crash_guard none("", "k"), missing("/nonexistent/gpu", "k");
    for (const auto * guard : { &none, &missing }) {
        guard->begin();
        guard->begin();
        RN_CHECK(guard->allowed());
        guard->done();
    }
}

RN_TEST(device_guard_scope) {
    temp_dir tmp;
    const std::string file = (tmp.dir / "gpu").string();
    const rn_crash_guard guard(file, "k");
    {
        const rn_crash_guard_scope scope(guard, true);
        RN_CHECK(std::filesystem::exists(file));
    }
    RN_CHECK(!std::filesystem::exists(file));
    const rn_crash_guard_scope inactive(guard, false);
    RN_CHECK(!std::filesystem::exists(file));
    for (int start = 0; start < 2; start++) { // starts, but gives nothing usable
        RN_CHECK(guard.allowed());
        rn_crash_guard_scope scope(guard, true);
        scope.keep();
    }
    RN_CHECK(!guard.allowed());
}

RN_TEST(device_notes_survive_a_restart) {
    temp_dir tmp;
    const std::string file = (tmp.dir / "notes").string();
    {
        rn_phone_notes notes(file, "Android 1 / b1");
        RN_CHECK(!notes.get("gpu"));
        notes.set("gpu", "Mali-G715");
        notes.set("none", ""); // an empty answer is an answer
        notes.set("gpu", "Adreno (TM) 740");
        RN_CHECK_EQ(notes.get("gpu").value_or("?"), std::string("Adreno (TM) 740"));
    }
    rn_phone_notes again(file, "Android 1 / b1");
    RN_CHECK_EQ(again.get("gpu").value_or("?"), std::string("Adreno (TM) 740"));
    RN_CHECK_EQ(again.get("none").value_or("?"), std::string());
}

RN_TEST(device_notes_forget_after_an_update) {
    temp_dir tmp;
    const std::string file = (tmp.dir / "notes").string();
    rn_phone_notes(file, "Android 1 / b1").set("gpu", "x");
    rn_phone_notes updated(file, "Android 2 / b1");
    RN_CHECK(!updated.get("gpu"));
    updated.set("other", "y");
    RN_CHECK(!rn_phone_notes(file, "Android 2 / b1").get("gpu"));
}

RN_TEST(device_notes_without_a_folder) {
    for (const char * file : { "", "/nonexistent/notes" }) {
        rn_phone_notes notes(file, "k");
        notes.set("gpu", "x");
        RN_CHECK_EQ(notes.get("gpu").value_or("?"), std::string("x"));
    }
}

RN_TEST(device_notes_ignore_a_damaged_file) {
    temp_dir tmp;
    const std::string file = (tmp.dir / "notes").string();
    std::ofstream(file) << "k\nno separator\n\ngpu\tx\n";
    RN_CHECK_EQ(rn_phone_notes(file, "k").get("gpu").value_or("?"), std::string("x"));
}

RN_TEST(device_model_id) {
    temp_dir a, b;
    const auto write = [](const std::filesystem::path & path, const char * text) { std::ofstream(path) << text; };
    write(a.dir / "m.gguf", "12345");
    std::filesystem::copy_file(a.dir / "m.gguf", b.dir / "m.gguf");
    std::filesystem::last_write_time(b.dir / "m.gguf", std::filesystem::last_write_time(a.dir / "m.gguf"));
    const std::string id = rn_model_id((a.dir / "m.gguf").string());
    RN_CHECK(!id.empty());
    RN_CHECK_EQ(rn_model_id((b.dir / "m.gguf").string()), id); // the app's folder moved
    write(a.dir / "m.gguf", "123456");
    RN_CHECK(rn_model_id((a.dir / "m.gguf").string()) != id);  // another file under the same name
    RN_CHECK_EQ(rn_model_id("/nonexistent.gguf"), std::string());
}

RN_TEST(device_model_facts) {
    const char * path = getenv("RN_TEST_MODEL");
    if (!path || !*path) {
        RN_SKIP("RN_TEST_MODEL not set");
    }
    bool failed = false;
    try { rn_model_facts("/nonexistent.gguf"); } catch (const std::exception &) { failed = true; }
    RN_CHECK(failed);

    const auto facts = rn_model_facts(path);
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    llama_model_ptr full(llama_model_load_from_file(path, mparams));
    RN_CHECK(full);
    const auto number = [&](const char * name) { return facts.at(name).get<int64_t>(); };
    RN_CHECK_EQ(number("n_params"),         static_cast<int64_t>(llama_model_n_params(full.get())));
    RN_CHECK_EQ(number("model_size_bytes"), static_cast<int64_t>(llama_model_size(full.get())));
    RN_CHECK_EQ(number("n_context"),        llama_model_n_ctx_train(full.get()));
    RN_CHECK_EQ(number("n_embd"),           llama_model_n_embd(full.get()));
    RN_CHECK_EQ(number("n_layers"),         llama_model_n_layer(full.get()));
    RN_CHECK_EQ(number("n_vocab"),          llama_vocab_n_tokens(llama_model_get_vocab(full.get())));
    const auto kv = rn_kv_bytes_per_token(full.get());
    RN_CHECK_EQ(facts.contains("kvBytesPerToken"), kv.has_value());
    RN_CHECK_EQ(facts.value("kvBytesPerToken", int64_t(0)), kv.value_or(0));
    char desc[256] = {}, arch[64] = {};
    llama_model_desc(full.get(), desc, sizeof(desc));
    llama_model_meta_val_str(full.get(), "general.architecture", arch, sizeof(arch));
    RN_CHECK_EQ(facts.at("description").get<std::string>(),  std::string(desc));
    RN_CHECK_EQ(facts.at("architecture").get<std::string>(), std::string(arch));
    RN_CHECK(facts.at("samplingDefaults").is_object());

    // The second time the file is not opened.
    const auto start = std::chrono::steady_clock::now();
    RN_CHECK(rn_model_facts(path) == facts);
    RN_CHECK(std::chrono::steady_clock::now() - start < std::chrono::milliseconds(20));
}

RN_TEST(device_check_decode) {
    auto m = rn_test_load_model(512, 128, 128);
    if (!m) {
        RN_SKIP("RN_TEST_MODEL not set");
    }
    RN_CHECK(rn_check_decode(m->rn->ctx, 128));
    RN_CHECK_EQ(llama_memory_seq_pos_max(llama_get_memory(m->rn->ctx), 0), -1); // nothing left behind
    RN_CHECK(rn_check_decode(m->rn->ctx, 4096)); // never more than the context takes
    RN_CHECK(rn_check_decode(m->rn->ctx, 3));
    RN_CHECK(rn_check_decode(m->rn->ctx, 1));
}

RN_TEST(device_check_decode_reports_failure) {
    auto m = rn_test_load_model(512, 128, 128);
    if (!m) {
        RN_SKIP("RN_TEST_MODEL not set");
    }
    llama_set_abort_callback(m->rn->ctx, [](void *) { return true; }, nullptr);
    RN_CHECK(!rn_check_decode(m->rn->ctx, 128));
    RN_CHECK(!rn_check_decode(m->rn->ctx, 1));
    llama_set_abort_callback(m->rn->ctx, nullptr, nullptr);
    RN_CHECK(rn_check_decode(m->rn->ctx, 128));
}

RN_TEST(device_backend_name) {
    RN_CHECK_EQ(rn_backend_name(nullptr), std::string("cpu"));
    RN_CHECK_EQ(rn_backend_name(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)), std::string("cpu"));
}

RN_TEST(device_chunk_size) {
    RN_CHECK_EQ(rn_pick_chunk_size("cpu", true), 256);
    RN_CHECK_EQ(rn_pick_chunk_size("cpu", false), 64);
    RN_CHECK_EQ(rn_pick_chunk_size("metal", true), 128);
    RN_CHECK_EQ(rn_pick_chunk_size("opencl", false), 128); // larger ones ended apps on some drivers
    RN_CHECK_EQ(rn_pick_chunk_size("hexagon", false), 512);
}

RN_TEST(device_plan_measures_the_model) {
    const char * path = getenv("RN_TEST_MODEL");
    if (!path || !*path) {
        RN_SKIP("RN_TEST_MODEL not set");
    }
    common_params params;
    params.model.path = path;
    params.n_ctx      = 2048;

    params.n_gpu_layers = 0;
    RN_CHECK_EQ(rn_plan_gpu(params, 0, 16 * GiB, 16 * GiB).n_gpu_layers, 0);

    params.n_gpu_layers = -1;
    const auto full = rn_plan_gpu(params, 0, 16 * GiB, 16 * GiB);
    if (!rn_find_gpu()) {
        RN_CHECK_EQ(full.n_gpu_layers, 0);
        RN_CHECK(full.dev == nullptr);
        RN_SKIP("built without a GPU backend, only the CPU plan was checked");
    }
    RN_CHECK(full.dev != nullptr);
    RN_CHECK_EQ(full.n_gpu_layers, full.n_layers_all);

    // The second time it is known. Another context size has to be measured again.
    const auto start = std::chrono::steady_clock::now();
    RN_CHECK_EQ(rn_plan_gpu(params, 0, 16 * GiB, 16 * GiB).need_bytes, full.need_bytes);
    RN_CHECK(std::chrono::steady_clock::now() - start < std::chrono::milliseconds(20));
    params.n_ctx = 4096;
    RN_CHECK(rn_plan_gpu(params, 0, 16 * GiB, 16 * GiB).need_bytes > full.need_bytes);
    params.n_ctx = 2048;

    // Room for the scores of one token instead of a whole batch, and guesses, which take some again.
    params.n_outputs_max = 1;
    const auto one = rn_plan_gpu(params, 0, 16 * GiB, 16 * GiB);
    RN_CHECK(one.need_bytes < full.need_bytes);
    rn_request_speculative(params, { .ngram = true });
    const auto guessing = rn_plan_gpu(params, 0, 16 * GiB, 16 * GiB);
    RN_CHECK(guessing.need_bytes > one.need_bytes && guessing.need_bytes < full.need_bytes);
    if (common_speculative_types_from_gguf(path).size() > 0) {
        rn_request_speculative(params, { .ngram = true, .mtp = true });
        RN_CHECK(rn_plan_gpu(params, 0, 16 * GiB, 16 * GiB).need_bytes > guessing.need_bytes);
    }
    params.speculative   = {};
    params.n_outputs_max = 1; // as initLlama does

    // Just enough for half of it.
    const int64_t margin = 16 * GiB / 100 * 12;
    const auto half = rn_plan_gpu(params, 0, margin + one.need_bytes * 2 / 3, 16 * GiB);
    printf("     all %d layers need %lld MB, with a batch of scores %lld MB, with guesses %lld MB\n", full.n_layers_all,
        one.need_bytes / MiB, full.need_bytes / MiB, guessing.need_bytes / MiB);
    RN_CHECK(half.n_gpu_layers > 0 && half.n_gpu_layers < full.n_layers_all);
    RN_CHECK(half.need_bytes <= half.budget_bytes);

    // What another GPU user needs is not available to the model.
    RN_CHECK_EQ(rn_plan_gpu(params, 15 * GiB, 16 * GiB, 16 * GiB).n_gpu_layers, 0);

    // The caller's number is an upper limit.
    params.n_gpu_layers = 5;
    RN_CHECK_EQ(rn_plan_gpu(params, 0, 16 * GiB, 16 * GiB).n_gpu_layers, 5);

    params.n_gpu_layers = -1;
    params.model.path   = "/nonexistent.gguf";
    RN_CHECK_EQ(rn_plan_gpu(params, 0, 16 * GiB, 16 * GiB).n_gpu_layers, 0);
}

// What the app gets to see when a model cannot be opened.
static std::string load_error(const std::string & path) {
    try {
        rn_model_facts(path);
    } catch (const std::exception & e) {
        return e.what();
    }
    return "";
}

RN_TEST(device_load_error_gives_the_reason) {
    RN_CHECK(load_error("/nonexistent.gguf").find("No such file") != std::string::npos);

    // A download that saved the server's error page.
    const std::string path = std::filesystem::temp_directory_path() / "rn-not-a-model.gguf";
    std::ofstream(path) << "<html>404 not found</html>";
    const std::string reason = load_error(path);
    std::filesystem::remove(path);
    RN_CHECK(reason.find("expected 'GGUF'") != std::string::npos);
    RN_CHECK(reason.find(path) != std::string::npos);
    RN_CHECK(reason.find('\n') == std::string::npos);
}

RN_TEST(device_error_scope_keeps_the_first_error) {
    rn_error_scope errors;
    RN_CHECK_EQ(errors.reason(), std::string(""));
    llama_model_load_from_file("/nonexistent.gguf", llama_model_default_params());
    RN_CHECK_EQ(errors.reason(), std::string("failed to open GGUF file '/nonexistent.gguf' (No such file or directory)"));
    // A new one starts empty, for the next attempt.
    RN_CHECK_EQ(rn_error_scope().reason(), std::string(""));
}

RN_TEST(device_log_shows_problems_only_unless_asked) {
    const auto shown = [](int verbose) {
        std::string levels;
        for (const auto & [level, name] : { std::pair{ GGML_LOG_LEVEL_DEBUG, 'd' }, { GGML_LOG_LEVEL_INFO, 'i' },
                                            { GGML_LOG_LEVEL_WARN, 'w' }, { GGML_LOG_LEVEL_ERROR, 'e' } }) {
            if (rn_log_wanted(level, "text", verbose)) {
                levels += name;
            }
        }
        return levels;
    };
    RN_CHECK_EQ(shown(0), std::string("we"));
    RN_CHECK_EQ(shown(1), std::string("iwe"));
    RN_CHECK_EQ(shown(2), std::string("diwe"));
}

RN_TEST(device_log_continues_the_line_before) {
    RN_CHECK(rn_log_wanted(GGML_LOG_LEVEL_WARN, "a warning", 0));
    RN_CHECK(rn_log_wanted(GGML_LOG_LEVEL_CONT, " and its end\n", 0));
    RN_CHECK(!rn_log_wanted(GGML_LOG_LEVEL_INFO, "loading", 0));
    RN_CHECK(!rn_log_wanted(GGML_LOG_LEVEL_CONT, "...", 0));
}
