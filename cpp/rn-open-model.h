#pragma once

// llama.cpp opens a model by its path. These open a content:// address of Android too, and a path as before.
#include "gguf.h"
#include "llama.h"

#include <fstream>
#include <string>

namespace facebook::react {

// The memory map of a model stays after its file is closed, so nothing is kept open.
llama_model *  rn_load_model_file(const char * address, llama_model_params params);
gguf_context * rn_load_gguf(const char * address, gguf_init_params params);
std::ifstream  rn_open_stream(const std::string & address);

} // namespace facebook::react

// rn-common-sources.cmake puts this file in front of the few files of llama.cpp that open a model, so that they
// use ours without a change to them. When llama.cpp opens a model in another file or way, the tests
// js_model_opens_by_its_address and model_address_* fail: run them with RN_TEST_MMPROJ after every update.
#ifdef RN_REPLACE_MODEL_OPEN
#if __has_include("mtmd-impl.h")
#include "mtmd-impl.h" // has its own open_ifstream_binary, so it has to come before the change of name
#define open_ifstream_binary facebook::react::rn_open_stream
#endif
#define llama_model_load_from_file facebook::react::rn_load_model_file
#define gguf_init_from_file        facebook::react::rn_load_gguf
#endif
