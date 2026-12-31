#pragma once

#include <jsi/jsi.h>
#include <string>
#include <thread>
#include <vector>
#include <type_traits>  // For std::enable_if, std::is_arithmetic
#include "llama.h"

namespace facebook::react {

class SystemUtils {
public:
  /**
    * CPU threads for llama.cpp. Android: the fast cores only, 2 to 6 (rn_pick_thread_count).
    * iOS: all cores but two.
    */
  static int getOptimalThreadCount();

  /**
    * Makes a path of a file:// or file:/ address, see rn_plain_path().
    * This is useful for handling paths that might come from different sources.
    */
  static void normalizeFilePath(std::string& path);

  /**
   * Returns the number of bytes of memory currently available to the process.
   * MemAvailable on Android. On iOS the app's own limit, which is well below the free RAM.
   */
  static int64_t getAvailableMemoryBytes();

  /**
   * Total physical memory of the device, in bytes.
   * This is the input for a context-size ceiling. Free memory at call time is not.
   */
  static int64_t getTotalPhysicalMemory();

  /**
   * Helper functions to easily set values from a JSI object if the property exists.
   * Returns true if the property was found and the value was set.
   */
  // Template for numeric types (excluding bool so bool specialization is used)
  template<typename T, typename = typename std::enable_if<std::is_arithmetic<T>::value && !std::is_same<T, bool>::value>::type>
  static bool setIfExists(jsi::Runtime& rt, const jsi::Object& options, const std::string& key, T& outValue) {
    if (options.hasProperty(rt, key.c_str())) {
      jsi::Value val = options.getProperty(rt, key.c_str());
      if (val.isNumber()) {
        if (std::is_unsigned<T>::value && val.asNumber() < 0) {
          // Skip negative values for unsigned types
          return false;
        }
        outValue = static_cast<T>(val.asNumber());
        return true;
      }
    }
    return false;
  }

  // Specialized version for std::string
  static bool setIfExists(jsi::Runtime& rt, const jsi::Object& options, const std::string& key, std::string& outValue);

  // Specialized version for bool
  static bool setIfExists(jsi::Runtime& rt, const jsi::Object& options, const std::string& key, bool& outValue);

  // Specialized version for vector
  static bool setIfExists(jsi::Runtime& rt, const jsi::Object& options, const std::string& key, std::vector<jsi::Value>& outValue);
};

} // namespace facebook::react