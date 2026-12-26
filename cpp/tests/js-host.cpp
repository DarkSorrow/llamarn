#include "js-host.h"
#include "rn-test.h"

#include "PureCppImpl.h"

#include <hermes/hermes.h>
#include <jsi/instrumentation.h>
#include <react/bridging/LongLivedObject.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <ctime>
#include <deque>
#include <mach/mach.h>
#include <mutex>
#include <thread>

using namespace facebook;
using namespace facebook::react;

namespace {

// The JS thread's queue: any thread adds work, the test's thread runs it.
class js_queue : public CallInvoker {
public:
    void invokeAsync(CallFunc && fn) noexcept override {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            queue_.push_back(std::move(fn));
        }
        cv_.notify_one();
        if (std::this_thread::get_id() != js_thread_) {
            std::this_thread::sleep_for(hold_callers.load());
        }
    }

    std::atomic<std::chrono::milliseconds> hold_callers{ std::chrono::milliseconds(0) };

    void invokeSync(CallFunc &&) override {
        throw std::runtime_error("invokeSync is not used by the module");
    }

    // One piece of work, false when none came in time.
    bool run_one(jsi::Runtime & rt, std::chrono::milliseconds wait) {
        CallFunc fn;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            if (!cv_.wait_for(lock, wait, [this] { return !queue_.empty(); })) {
                return false;
            }
            fn = std::move(queue_.front());
            queue_.pop_front();
        }
        fn(rt);
        rt.drainMicrotasks();
        return true;
    }

private:
    std::mutex              mutex_;
    std::condition_variable cv_;
    std::deque<CallFunc>    queue_;
    const std::thread::id   js_thread_ = std::this_thread::get_id();
};

// The figure iOS uses to decide which app to stop. Memory-mapped model files are not part of it.
double memory_mb() {
    task_vm_info_data_t    info{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &count) != KERN_SUCCESS) {
        return 0;
    }
    return static_cast<double>(info.phys_footprint) / (1024.0 * 1024.0);
}

std::string env(const char * name) {
    const char * value = getenv(name);
    return value ? value : "";
}

} // namespace

struct rn_js_host::impl {
    std::shared_ptr<js_queue>     queue = std::make_shared<js_queue>();
    std::unique_ptr<jsi::Runtime> rt;

    void global(const char * name, unsigned n_args, jsi::HostFunctionType fn) {
        rt->global().setProperty(*rt, name, jsi::Function::createFromHostFunction(
            *rt, jsi::PropNameID::forAscii(*rt, name), n_args, std::move(fn)));
    }
};

rn_js_host::rn_js_host() : impl_(std::make_unique<impl>()) {
    impl_->rt = facebook::hermes::makeHermesRuntime(::hermes::vm::RuntimeConfig::Builder().withMicrotaskQueue(true).build());
    auto & rt = *impl_->rt;

    rt.global().setProperty(rt, "llama", jsi::Object::createFromHostObject(rt, std::make_shared<PureCppImpl>(impl_->queue)));
    rt.global().setProperty(rt, "MODEL",  jsi::String::createFromUtf8(rt, env("RN_TEST_MODEL")));
    rt.global().setProperty(rt, "MMPROJ", jsi::String::createFromUtf8(rt, env("RN_TEST_MMPROJ")));

    impl_->global("memoryMB", 0, [](jsi::Runtime &, const jsi::Value &, const jsi::Value *, size_t) {
        return jsi::Value(memory_mb());
    });
    impl_->global("cpuMs", 0, [](jsi::Runtime &, const jsi::Value &, const jsi::Value *, size_t) {
        return jsi::Value(static_cast<double>(clock()) * 1000.0 / CLOCKS_PER_SEC); // all threads together
    });
    impl_->global("print", 1, [](jsi::Runtime & rt, const jsi::Value &, const jsi::Value * args, size_t) {
        printf("%s\n", args[0].toString(rt).utf8(rt).c_str());
        fflush(stdout);
        return jsi::Value::undefined();
    });
    impl_->global("gc", 0, [](jsi::Runtime & rt, const jsi::Value &, const jsi::Value *, size_t) {
        rt.instrumentation().collectGarbage("test");
        return jsi::Value::undefined();
    });
    impl_->global("setTimeout", 2, [queue = impl_->queue](jsi::Runtime & rt, const jsi::Value &, const jsi::Value * args, size_t) {
        auto       fn = std::make_shared<jsi::Function>(args[0].asObject(rt).asFunction(rt));
        const auto ms = std::chrono::milliseconds(static_cast<int64_t>(args[1].asNumber()));
        std::thread([queue, fn = std::move(fn), ms]() mutable {
            std::this_thread::sleep_for(ms);
            queue->invokeAsync([fn = std::move(fn)](jsi::Runtime & rt) { fn->call(rt); });
        }).detach();
        return jsi::Value::undefined();
    });
}

rn_js_host::~rn_js_host() {
    LongLivedObjectCollection::get(*impl_->rt).clear(); // as React Native does before the runtime goes
}

void rn_js_host::hold_callers(std::chrono::milliseconds time) {
    impl_->queue->hold_callers = time;
}

nlohmann::json rn_js_host::run(const std::string & body) {
    auto & rt = *impl_->rt;

    struct outcome {
        bool        done = false;
        bool        ok   = false;
        std::string text;
    };
    auto out = std::make_shared<outcome>();
    impl_->global("__finish", 2, [out](jsi::Runtime & rt, const jsi::Value &, const jsi::Value * args, size_t) {
        out->done = true;
        out->ok   = args[0].asBool();
        out->text = args[1].asString(rt).utf8(rt);
        return jsi::Value::undefined();
    });

    const std::string script =
        "const sleep = (ms) => new Promise((done) => setTimeout(done, ms));\n"
        "(async () => {\n" + body + "\n})().then(\n"
        "  (value) => __finish(true, JSON.stringify(value === undefined ? null : value)),\n"
        "  (error) => __finish(false, String(error && error.message ? error.message : error)));\n";
    try {
        rt.evaluateJavaScript(std::make_shared<jsi::StringBuffer>("(() => {" + script + "})()"), "test.js");
        rt.drainMicrotasks();
        const int  limit    = getenv("RN_JS_SECONDS") ? atoi(getenv("RN_JS_SECONDS")) : 300;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(limit);
        while (!out->done) {
            if (std::chrono::steady_clock::now() > deadline) {
                throw rn_test_failure("the script did not finish within " + std::to_string(limit) + " s");
            }
            impl_->queue->run_one(rt, std::chrono::milliseconds(200));
        }
    } catch (const jsi::JSIException & e) {
        throw rn_test_failure(std::string("JavaScript error: ") + e.what());
    }
    if (!out->ok) {
        throw rn_test_failure("rejected: " + out->text);
    }
    return nlohmann::json::parse(out->text);
}
