#include "rn-file.h"
#include "rn-open-model.h"

#include "ggml-cpp.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <utility>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__ANDROID__)
#include <fbjni/fbjni.h>
#endif

namespace facebook::react {

std::string rn_plain_path(const std::string & address) {
    if (address.rfind("file://", 0) == 0) {
        return address.substr(7);
    }
    return address.rfind("file:/", 0) == 0 ? address.substr(5) : address;
}

bool rn_is_content(const std::string & address) {
    return address.rfind("content://", 0) == 0;
}

static std::mutex g_opener_mutex;
static std::function<int(const std::string &)> g_opener;

void rn_set_content_opener(std::function<int(const std::string &)> opener) {
    const std::lock_guard<std::mutex> lock(g_opener_mutex);
    g_opener = std::move(opener);
}

[[noreturn]] static void throw_errno() {
    const int reason = errno;
    throw rn_file_error(reason == EACCES || reason == EPERM ? rn_file_error::NO_PERMISSION : rn_file_error::NOT_FOUND, strerror(reason));
}

#if defined(__ANDROID__)

// Asks the app that owns the file. Throws what Java throws, such as a SecurityException without permission.
static int ask_android(const std::string & address) {
    const auto activity = jni::findClassLocal("android/app/ActivityThread");
    const auto app      = activity->getStaticMethod<jobject()>("currentApplication", "()Landroid/app/Application;")(activity);
    if (!app) {
        throw rn_file_error(rn_file_error::NOT_FOUND, "the app is not running yet");
    }
    const auto resolver = app->getClass()->getMethod<jobject()>("getContentResolver", "()Landroid/content/ContentResolver;")(app);
    const auto uri      = jni::findClassLocal("android/net/Uri");
    const auto parsed   = uri->getStaticMethod<jobject(jstring)>("parse", "(Ljava/lang/String;)Landroid/net/Uri;")(uri, jni::make_jstring(address).get());
    const auto file     = resolver->getClass()->getMethod<jobject(jobject, jstring)>("openFileDescriptor",
        "(Landroid/net/Uri;Ljava/lang/String;)Landroid/os/ParcelFileDescriptor;")(resolver, parsed.get(), jni::make_jstring("r").get());
    if (!file) {
        throw rn_file_error(rn_file_error::NOT_FOUND, "nothing is there");
    }
    return file->getClass()->getMethod<jint()>("detachFd", "()I")(file); // ours to close now
}

// "java.lang.SecurityException: Permission Denial: ..."
static const char * code_of(const std::string & java) {
    const std::string kind = java.substr(0, java.find(':'));
    if (kind == "java.lang.SecurityException" || java.find("EACCES") != std::string::npos) {
        return rn_file_error::NO_PERMISSION;
    }
    // An address that nobody knows any more is an IllegalArgumentException with some apps.
    return kind == "java.io.FileNotFoundException" || kind == "java.lang.IllegalArgumentException" ? rn_file_error::NOT_FOUND
                                                                                                   : rn_file_error::NEEDS_COPY;
}

#endif

static int open_content(const std::string & address) {
    std::function<int(const std::string &)> opener;
    {
        const std::lock_guard<std::mutex> lock(g_opener_mutex);
        opener = g_opener;
    }
    if (opener) {
        return opener(address);
    }
#if defined(__ANDROID__)
    const jni::ThreadScope attached; // our threads are not Java's. Outside the try: the error needs it too
    try {
        return ask_android(address);
    } catch (const jni::JniException & e) {
        // Not what(): it needs a class of the app, and our threads only find Android's own
        const std::string text = e.getThrowable()->toString();
        throw rn_file_error(code_of(text), text);
    } catch (const rn_file_error &) {
        throw;
    } catch (const std::exception & e) {
        throw rn_file_error(rn_file_error::NEEDS_COPY, e.what());
    }
#else
    throw rn_file_error(rn_file_error::NEEDS_COPY, "content:// addresses only work on Android");
#endif
}

int rn_open_file(const std::string & address) {
    const int fd = rn_is_content(address) ? open_content(address) : open(rn_plain_path(address).c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        throw_errno();
    }
    return fd;
}

namespace {
struct file_closer {
    void operator()(FILE * file) const { fclose(file); }
};
using file_ptr = std::unique_ptr<FILE, file_closer>;
} // namespace

static file_ptr open_to_read(const std::string & address) {
    const int fd = rn_open_file(address);
    lseek(fd, 0, SEEK_SET); // an app may hand out one open file twice
    file_ptr file(fdopen(fd, "rb"));
    if (!file) {
        const int reason = errno;
        close(fd);
        errno = reason;
        throw_errno();
    }
    return file;
}

// Google Drive and others hand over a stream, or a file that Android asks them for piece by piece.
static bool is_on_phone(int fd, struct stat & info) {
    if (fstat(fd, &info) != 0 || !S_ISREG(info.st_mode)) {
        return false;
    }
    char path[64] = {};
    return readlink(("/proc/self/fd/" + std::to_string(fd)).c_str(), path, sizeof(path) - 1) <= 0 ||
           strncmp(path, "/mnt/appfuse/", strlen("/mnt/appfuse/")) != 0;
}

std::optional<rn_file_facts> rn_get_file_facts(const std::string & address) {
    int fd = -1;
    try {
        fd = rn_open_file(address);
    } catch (const rn_file_error &) {
        return std::nullopt;
    }
    struct stat info{};
    const bool ok = is_on_phone(fd, info);
    close(fd);
    return ok ? std::optional<rn_file_facts>({ static_cast<int64_t>(info.st_size), static_cast<int64_t>(info.st_mtime) }) : std::nullopt;
}

void rn_check_model_address(const std::string & address) {
    if (!rn_is_content(address)) {
        return;
    }
    const file_ptr file = open_to_read(address);
    struct stat info{};
    if (!is_on_phone(fileno(file.get()), info)) {
        throw rn_file_error(rn_file_error::NEEDS_COPY, "not a file on this phone, copy it into the app first");
    }
    const gguf_context_ptr gguf(gguf_init_from_file_ptr(file.get(), { /*no_alloc=*/ true, /*ctx=*/ nullptr }));
    if (!gguf) {
        throw rn_file_error(rn_file_error::NOT_A_MODEL, info.st_size == 0 ? "the file is empty" : "not a GGUF file");
    }
    const int64_t parts = gguf_find_key(gguf.get(), "split.count");
    if (parts >= 0 && gguf_get_kv_type(gguf.get(), parts) == GGUF_TYPE_UINT16 && gguf_get_val_u16(gguf.get(), parts) > 1) {
        throw rn_file_error(rn_file_error::NEEDS_COPY, "a model in several parts, copy all of them into the app first");
    }
    if (gguf_get_n_tensors(gguf.get()) > 0 && gguf_get_data_offset(gguf.get()) % GGUF_DEFAULT_ALIGNMENT != 0) { // cannot be mapped
        throw rn_file_error(rn_file_error::NEEDS_COPY, "the weights are not aligned, copy the file into the app first");
    }
}

// llama.cpp only returns "no" to its callers, so the reason goes the way of its own: into the log.
static void log_reason(const char * address, const std::exception & e) {
    ggml_log_callback log = nullptr;
    void * data = nullptr;
    llama_log_get(&log, &data);
    if (log) {
        log(GGML_LOG_LEVEL_ERROR, (std::string("could not open ") + address + ": " + e.what() + "\n").c_str(), data);
    }
}

llama_model * rn_load_model_file(const char * address, llama_model_params params) {
    if (!rn_is_content(address)) {
        return llama_model_load_from_file(address, params);
    }
    try {
        return llama_model_load_from_file_ptr(open_to_read(address).get(), params);
    } catch (const rn_file_error & e) {
        log_reason(address, e);
        return nullptr;
    }
}

gguf_context * rn_load_gguf(const char * address, gguf_init_params params) {
    if (!rn_is_content(address)) {
        return gguf_init_from_file(address, params);
    }
    try {
        return gguf_init_from_file_ptr(open_to_read(address).get(), params);
    } catch (const rn_file_error & e) {
        log_reason(address, e);
        return nullptr;
    }
}

std::ifstream rn_open_stream(const std::string & address) {
    if (!rn_is_content(address)) {
        return std::ifstream(address, std::ios::binary);
    }
    std::ifstream stream;
#if defined(_LIBCPP_VERSION) // Android and Apple. The standard has no way to read from an open file.
    try {
        const int fd = rn_open_file(address);
        lseek(fd, 0, SEEK_SET);
        stream.__open(fd, std::ios::in | std::ios::binary);
        if (!stream.is_open()) {
            close(fd);
        }
    } catch (const rn_file_error & e) {
        log_reason(address.c_str(), e);
    }
#endif
    if (!stream.is_open()) {
        stream.setstate(std::ios::failbit);
    }
    return stream;
}

std::vector<unsigned char> rn_read_file(const std::string & address, std::string & error) {
    int fd = -1;
    try {
        fd = rn_open_file(address);
    } catch (const rn_file_error & e) {
        error = e.what();
        return {};
    }
    // Not by its size: what another app hands over can be a pipe, which has none.
    std::vector<unsigned char> bytes;
    if (struct stat info; fstat(fd, &info) == 0 && S_ISREG(info.st_mode)) {
        bytes.reserve(static_cast<size_t>(info.st_size) + 1);
    }
    size_t used = 0;
    for (;;) {
        bytes.resize(std::max(bytes.capacity(), used + (size_t(1) << 16)));
        const ssize_t n = read(fd, bytes.data() + used, bytes.size() - used);
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n < 0) {
            error = strerror(errno);
            used  = 0;
        }
        if (n <= 0) {
            break;
        }
        used += static_cast<size_t>(n);
    }
    close(fd);
    bytes.resize(used);
    if (bytes.empty() && error.empty()) {
        error = "the file is empty";
    }
    return bytes;
}

} // namespace facebook::react
