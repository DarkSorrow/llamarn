#include "rn-file.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <exception>
#include <stdexcept>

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

#if defined(__ANDROID__)

// Asks the app that owns the file. Throws what Java throws, such as a SecurityException without permission.
static int open_content(const std::string & address) {
    const auto activity = jni::findClassLocal("android/app/ActivityThread");
    const auto app      = activity->getStaticMethod<jobject()>("currentApplication", "()Landroid/app/Application;")(activity);
    if (!app) {
        throw std::runtime_error("the app is not running yet");
    }
    const auto resolver = app->getClass()->getMethod<jobject()>("getContentResolver", "()Landroid/content/ContentResolver;")(app);
    const auto uri      = jni::findClassLocal("android/net/Uri");
    const auto parsed   = uri->getStaticMethod<jobject(jstring)>("parse", "(Ljava/lang/String;)Landroid/net/Uri;")(uri, jni::make_jstring(address).get());
    const auto file     = resolver->getClass()->getMethod<jobject(jobject, jstring)>("openFileDescriptor",
        "(Landroid/net/Uri;Ljava/lang/String;)Landroid/os/ParcelFileDescriptor;")(resolver, parsed.get(), jni::make_jstring("r").get());
    if (!file) {
        throw std::runtime_error("nothing is there");
    }
    return file->getClass()->getMethod<jint()>("detachFd", "()I")(file); // ours to close now
}

#endif

std::vector<unsigned char> rn_read_file(const std::string & address, std::string & error) {
    int fd = -1;
    if (address.rfind("content://", 0) == 0) {
#if defined(__ANDROID__)
        const jni::ThreadScope attached; // our threads are not Java's. Outside the try: the error needs it too
        try {
            fd = open_content(address);
        } catch (const jni::JniException & e) {
            // Not what(): it needs a class of the app, and our threads only find Android's own
            error = e.getThrowable()->toString();
            return {};
        } catch (const std::exception & e) {
            error = e.what();
            return {};
        }
#else
        error = "content:// addresses only work on Android";
        return {};
#endif
    } else {
        fd = open(rn_plain_path(address).c_str(), O_RDONLY | O_CLOEXEC);
    }
    if (fd < 0) {
        error = strerror(errno);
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
