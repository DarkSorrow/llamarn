#pragma once

#include "rn-file.h"

#include <ReactCommon/CallInvoker.h>
#include <jsi/jsi.h>
#include <react/bridging/Bridging.h>

#include <exception>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>

namespace facebook::react {

// A JS function for background threads. Like React Native's AsyncCallback, but that one holds the function
// itself for a moment on the thread that calls it: when the app reloads right then, this thread frees the
// function after its runtime is gone, and the app crashes. Here a background thread only ever has a weak
// reference: the function is called and freed on the JS thread. Copies share one function.
class rn_js_function {
public:
    rn_js_function(jsi::Runtime & rt, jsi::Function fn, const std::shared_ptr<CallInvoker> & invoker)
        : shared_(std::make_shared<shared>(CallbackWrapper::createWeak(std::move(fn), rt, invoker), invoker)) {}

    void call(std::function<void(jsi::Runtime &, jsi::Function &)> use) const {
        if (const auto invoker = shared_->invoker.lock()) {
            invoker->invokeAsync([kept = shared_, use = std::move(use)](jsi::Runtime & rt) {
                if (const auto wrapper = kept->wrapper.lock()) {
                    use(rt, wrapper->callback());
                }
            });
        }
    }

private:
    struct shared {
        std::weak_ptr<CallbackWrapper> wrapper; // React Native drops the function itself on a reload
        std::weak_ptr<CallInvoker>     invoker;

        shared(std::weak_ptr<CallbackWrapper> w, std::weak_ptr<CallInvoker> i) : wrapper(std::move(w)), invoker(std::move(i)) {}
        shared(const shared &) = delete;
        shared & operator=(const shared &) = delete;

        ~shared() {
            if (const auto js = invoker.lock()) {
                js->invokeAsync([wrapper = std::move(wrapper)](jsi::Runtime &) {
                    if (const auto w = wrapper.lock()) {
                        w->destroy();
                    }
                });
            }
        }
    };

    std::shared_ptr<shared> shared_;
};

// Returns a Promise and runs `work()` on its own thread. The Promise resolves with `to_js(rt, result)`,
// built on the JS thread, and rejects with the message of an exception thrown by either of them.
// `work` must not touch JSI. It is destroyed on its thread, before the Promise settles.
template <typename Work, typename ToJs>
jsi::Value rn_run_async(jsi::Runtime & rt, const std::shared_ptr<CallInvoker> & invoker, Work && work, ToJs && to_js) {
    using Result = std::invoke_result_t<std::decay_t<Work> &>;

    // The executor below runs once, right away, but JS keeps it until the next garbage collection.
    // So it hands `work` over instead of holding a copy of whatever it captured.
    auto job = std::make_shared<std::decay_t<Work>>(std::forward<Work>(work));

    auto executor = jsi::Function::createFromHostFunction(
        rt, jsi::PropNameID::forAscii(rt, "executor"), 2,
        [invoker, job = std::move(job), to_js = std::forward<ToJs>(to_js)](
                jsi::Runtime & rt, const jsi::Value &, const jsi::Value * args, size_t) mutable -> jsi::Value {
            rn_js_function resolve(rt, args[0].asObject(rt).asFunction(rt), invoker);
            rn_js_function reject (rt, args[1].asObject(rt).asFunction(rt), invoker);

            std::thread([job = std::move(job), to_js, resolve = std::move(resolve), reject = std::move(reject)]() mutable {
                const auto fail = [reject](const std::string & message) {
                    reject.call([message](jsi::Runtime & rt, jsi::Function & fn) {
                        fn.call(rt, jsi::String::createFromUtf8(rt, message));
                    });
                };
                try {
                    auto result = std::make_shared<Result>((*job)());
                    job.reset();
                    resolve.call([result, to_js, fail](jsi::Runtime & rt, jsi::Function & fn) {
                        try {
                            fn.call(rt, to_js(rt, *result));
                        } catch (const std::exception & e) {
                            fail(e.what());
                        }
                    });
                } catch (const rn_file_error & e) {
                    job.reset();
                    // An Error with a code, for the app to choose what to do. The others are texts.
                    reject.call([code = std::string(e.code), text = std::string(e.what())](jsi::Runtime & rt, jsi::Function & fn) {
                        const jsi::Value made = rt.global().getPropertyAsFunction(rt, "Error")
                            .callAsConstructor(rt, jsi::String::createFromUtf8(rt, text));
                        made.getObject(rt).setProperty(rt, "code", jsi::String::createFromUtf8(rt, code));
                        fn.call(rt, made);
                    });
                } catch (const std::exception & e) {
                    job.reset();
                    fail(e.what());
                } catch (...) {
                    job.reset();
                    fail("unknown native error");
                }
            }).detach();
            return jsi::Value::undefined();
        });
    return rt.global().getPropertyAsFunction(rt, "Promise").callAsConstructor(rt, std::move(executor));
}

} // namespace facebook::react
