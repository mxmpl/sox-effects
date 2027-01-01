#include <dlfcn.h>
#include <sox.h>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <cmath>
#include <cstdarg>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace nb = nanobind;

// Throws a RuntimeError (on the Python side) whose message is the concatenation of `args`.
template <typename... Args> [[noreturn]] void fail(const Args&... args) {
  std::ostringstream msg;
  (msg << ... << args);
  throw std::runtime_error(msg.str());
}
#define CHECK(cond, ...)                                                                           \
  do {                                                                                             \
    if (!(cond)) fail(__VA_ARGS__);                                                                \
  } while (0)

// ================================================================================================
// 1. libsox: runtime loading
// ================================================================================================
namespace libsox {

// Every libsox function used below. Their types come from sox.h, so a mismatch is a compile error.
#define LIBSOX_FUNCTIONS(X)                                                                        \
  X(sox_init)                                                                                      \
  X(sox_version_info)                                                                              \
  X(sox_get_globals)                                                                               \
  X(sox_get_effect_fns)                                                                            \
  X(sox_find_effect)                                                                               \
  X(sox_create_effect)                                                                             \
  X(sox_effect_options)                                                                            \
  X(sox_create_effects_chain)                                                                      \
  X(sox_add_effect)                                                                                \
  X(sox_flow_effects)                                                                              \
  X(sox_delete_effects_chain)                                                                      \
  X(sox_open_mem_read)                                                                             \
  X(sox_open_memstream_write)                                                                      \
  X(sox_close)

struct Api {
#define DECLARE(name) decltype(&::name) name;
  LIBSOX_FUNCTIONS(DECLARE)
#undef DECLARE
};

// Start of sox_globals_t, up to the message handler, in SoX 14.4.x / sox_ng < 14.7 and in sox_ng >= 14.7.
struct GlobalsHead {
  unsigned verbosity;
  sox_output_message_handler_t output_message_handler;
};
struct GlobalsHeadNg {
  char* myname;
  unsigned verbosity;
  sox_output_message_handler_t output_message_handler;
};
static_assert(offsetof(sox_globals_t, output_message_handler) == offsetof(GlobalsHead, output_message_handler) ||
                  offsetof(sox_globals_t, output_message_handler) ==
                      offsetof(GlobalsHeadNg, output_message_handler),
              "sox.h has an unknown sox_globals_t layout");

// Last error reported by libsox on this thread; cleared before each libsox call we check.
thread_local std::string last_error;

void on_message(unsigned level, const char*, const char* fmt, va_list ap) {
  if (level > 1) return; // keep only failures
  char msg[1024];
  std::vsnprintf(msg, sizeof msg, fmt, ap);
  last_error = msg;
}

Api load() {
  std::vector<std::string> candidates = {
      "libsox.so.3",       "libsox.so",       "libsox.3.dylib",    "libsox.dylib", // SoX
      "libsox_ng.so.5",    "libsox_ng.5.dylib", // sox_ng >= 14.8.1
      "libsox_ng.so.4",    "libsox_ng.4.dylib", // sox_ng 14.7.2
      "libsox_ng.so.3",    "libsox_ng.so",    "libsox_ng.3.dylib", "libsox_ng.dylib", // other sox_ng
#ifdef __APPLE__
      "/opt/homebrew/lib/libsox.3.dylib",    "/opt/homebrew/lib/libsox.dylib",
      "/opt/homebrew/lib/libsox_ng.5.dylib", "/opt/homebrew/lib/libsox_ng.4.dylib",
      "/opt/homebrew/lib/libsox_ng.3.dylib", "/opt/homebrew/lib/libsox_ng.dylib",
#endif
  };
  if (const char* path = std::getenv("LIBSOX_PATH")) candidates = {path};
  void* handle = nullptr;
  std::string loaded, errors;
  for (const auto& name : candidates) {
    if ((handle = dlopen(name.c_str(), RTLD_NOW | RTLD_LOCAL))) {
      loaded = name;
      break;
    }
    const char* err = dlerror();
    errors += "\n  " + (err ? std::string(err) : name);
  }
  CHECK(handle != nullptr,
        "could not load libsox. Install it (apt/dnf/brew install sox, or apk add sox), add its directory to the "
        "library search path, or set LIBSOX_PATH to the library file. Tried:", errors);
  Api api;
#define RESOLVE(name)                                                                              \
  api.name = reinterpret_cast<decltype(api.name)>(dlsym(handle, #name));                          \
  CHECK(api.name != nullptr, loaded, " is missing the symbol " #name);
  LIBSOX_FUNCTIONS(RESOLVE)
#undef RESOLVE

  // size, flags and version_code are at the same offsets in every version.
  const sox_version_info_t* info = api.sox_version_info();
  const unsigned code = info->version_code, major = code >> 16, minor = (code >> 8) & 0xff;
  const std::string version = std::to_string(major) + "." + std::to_string(minor) + "." +
                              std::to_string(code & 0xff);
  CHECK(major == 14 && minor >= 4, loaded, " has version ", version,
        ": only SoX 14.4.x and sox_ng 14.x are supported");
  CHECK(info->flags & sox_version_have_memopen, loaded, " (version ", version,
        ") was built without in-memory file support (fmemopen/open_memstream), which sox-effects needs");

  void* globals = api.sox_get_globals();
  if (minor >= 7) // sox_ng >= 14.7: `myname` comes first
    static_cast<GlobalsHeadNg*>(globals)->output_message_handler = on_message;
  else
    static_cast<GlobalsHead*>(globals)->output_message_handler = on_message;
  CHECK(api.sox_init() == SOX_SUCCESS, "sox_init() failed (", loaded, ", version ", version, ")");
  return api;
}

// Loaded and initialized on first use, so importing the package works without libsox.
// If loading throws, the next call retries.
const Api& api() {
  static const Api instance = load();
  return instance;
}

} // namespace libsox

// ================================================================================================
// 2. chain: sox effects chain on interleaved float32 samples
// ================================================================================================
namespace chain {

using Samples = std::vector<float>;
using Effects = std::vector<std::vector<std::string>>;

// Effects that read or write files, or are the CLI's own file input/output.
bool unsupported(const std::string& name) {
  for (const char* n : {"input", "output", "spectrogram", "noiseprof", "noisered", "splice"})
    if (name == n) return true;
  return false;
}

// sox_add_effect copies the effect (taking over its options, `priv`), so we only free the struct itself.
struct FreeEffect {
  void operator()(sox_effect_t* e) const { std::free(e); }
};
using Effect = std::unique_ptr<sox_effect_t, FreeEffect>;

// Applies `effects` to the interleaved samples `in`, described by `sig`.
// Returns the output samples, and updates `sig` to describe them (rate, channels).
Samples run(Samples& in, sox_signalinfo_t& sig, Effects effects) {
  const libsox::Api& sox = libsox::api();
  const sox_signalinfo_t in_sig = sig; // target signal: effects keep rate/channels unless told otherwise
  sox_encodinginfo_t enc{SOX_ENCODING_FLOAT, 32, 0, sox_option_default, sox_option_default,
                         sox_option_default, sox_false};

  struct MemBuffer {
    char* data = nullptr;
    size_t size = 0;
    ~MemBuffer() { std::free(data); }
  } out;
  auto close = [&sox](sox_format_t* f) { sox.sox_close(f); };
  using File = std::unique_ptr<sox_format_t, decltype(close)>;
  File in_file(nullptr, close), out_file(nullptr, close);
  auto delete_chain = [&sox](sox_effects_chain_t* c) { sox.sox_delete_effects_chain(c); };
  std::unique_ptr<sox_effects_chain_t, decltype(delete_chain)> ch(
      sox.sox_create_effects_chain(&enc, &enc), delete_chain);

  auto add = [&](Effect e, const std::string& name) {
    libsox::last_error.clear();
    if (sox.sox_add_effect(ch.get(), e.get(), &sig, &in_sig) == SOX_SUCCESS) return;
    if (sox.sox_version_info()->version_code >= SOX_LIB_VERSION(14, 8, 0))
      (void)e.release(); // sox_ng >= 14.8 frees it, unless only a later channel failed (small leak)
    fail("failed to add effect '", name, "': ", libsox::last_error);
  };
  // `e` is freed on failure, but not its options (`priv`): their offset in sox_effect_t differs
  // between libsox versions. They're small, and it only happens when raising an error.
  auto create = [&](const char* name, std::vector<char*> argv) {
    const sox_effect_handler_t* h = sox.sox_find_effect(name);
    CHECK(h != nullptr, "libsox has no '", name, "' effect");
    Effect e(sox.sox_create_effect(h));
    CHECK(e != nullptr, "failed to create effect '", name, "'");
    libsox::last_error.clear();
    CHECK(sox.sox_effect_options(e.get(), static_cast<int>(argv.size()), argv.data()) == SOX_SUCCESS,
          "invalid options for effect '", name, "': ", libsox::last_error);
    return e;
  };

  // An empty input has nothing to flow (and fmemopen may refuse a 0-byte buffer): the effects are
  // only added, to get the output rate/channels.
  const bool empty = in.empty();
  if (!empty) {
    libsox::last_error.clear();
    in_file.reset(sox.sox_open_mem_read(in.data(), in.size() * sizeof(float), &sig, &enc, "f32"));
    CHECK(in_file != nullptr, "failed to open the input: ", libsox::last_error);
    add(create("input", {reinterpret_cast<char*>(in_file.get())}), "input");
  }

  for (auto& args : effects) {
    CHECK(!args.empty(), "empty effect");
    const std::string& name = args[0];
    CHECK(!unsupported(name) && sox.sox_find_effect(name.c_str()) != nullptr, "unsupported effect: '", name, "'");
    std::vector<char*> argv;
    for (size_t i = 1; i < args.size(); ++i) argv.push_back(args[i].data());
    add(create(name.c_str(), std::move(argv)), name);
  }
  if (empty) return {};

  libsox::last_error.clear();
  out_file.reset(sox.sox_open_memstream_write(&out.data, &out.size, &sig, &enc, "f32", nullptr));
  CHECK(out_file != nullptr, "failed to open the output: ", libsox::last_error);
  add(create("output", {reinterpret_cast<char*>(out_file.get())}), "output");

  libsox::last_error.clear();
  sox.sox_flow_effects(ch.get(), nullptr, nullptr);
  CHECK(libsox::last_error.empty(), "sox_flow_effects failed: ", libsox::last_error);
  ch.reset();
  out_file.reset(); // flushes the output into `out`

  const float* samples = reinterpret_cast<const float*>(out.data);
  return Samples(samples, samples + out.size / sizeof(float));
}

} // namespace chain

// ================================================================================================
// 3. ops: Python bindings; waveforms: any CPU float32 2D array (numpy, torch, jax, ...) via DLPack
// ================================================================================================
namespace ops {

// No dtype/shape/device constraints, so nanobind never converts (copies) the input: anything that
// doesn't match exactly is rejected below with an explicit message. `ro` accepts read-only arrays.
using Input = nb::ndarray<nb::ro>;
using Output = nb::ndarray<nb::array_api, float, nb::ndim<2>>;

std::tuple<Output, int64_t> apply_effects(Input array, int64_t sample_rate,
                                          chain::Effects effects, bool channels_first) {
  if (array.device_type() != nb::device::cpu::value)
    throw nb::type_error("array must be on the CPU");
  if (array.dtype() != nb::dtype<float>()) throw nb::type_error("array must be float32");
  if (array.ndim() != 2)
    throw nb::value_error(("array must be 2D, got " + std::to_string(array.ndim()) + "D").c_str());
  if (sample_rate <= 0) throw nb::value_error("sample_rate must be positive");

  const int cdim = channels_first ? 0 : 1;
  const int64_t C = static_cast<int64_t>(array.shape(cdim));
  const int64_t T = static_cast<int64_t>(array.shape(1 - cdim));
  const int64_t sc = array.stride(cdim), st = array.stride(1 - cdim); // in elements
  if (C == 0) throw nb::value_error("array must have at least one channel");
  const float* x = static_cast<const float*>(array.data());

  float* yp = nullptr;
  int64_t oC = 0, oT = 0, rate = 0;
  {
    // `array` keeps the input alive, so its memory can be read without the GIL.
    nb::gil_scoped_release no_gil;

    // float32 array (any strides) -> interleaved float32. libsox clips values outside [-1, 1].
    chain::Samples in(static_cast<size_t>(C * T));
    for (int64_t t = 0; t < T; ++t)
      for (int64_t c = 0; c < C; ++c)
        in[t * C + c] = x[c * sc + t * st];

    sox_signalinfo_t sig{static_cast<sox_rate_t>(sample_rate), static_cast<unsigned>(C), 32,
                         static_cast<sox_uint64_t>(in.size()), nullptr};
    const chain::Samples out = chain::run(in, sig, std::move(effects));

    // interleaved float32 -> float32 buffer in the input layout
    oC = sig.channels;
    oT = static_cast<int64_t>(out.size()) / oC;
    rate = std::llround(sig.rate);
    yp = new float[static_cast<size_t>(oC * oT)];
    for (int64_t t = 0; t < oT; ++t)
      for (int64_t c = 0; c < oC; ++c)
        yp[channels_first ? c * oT + t : t * oC + c] = out[t * oC + c];
  }

  nb::capsule owner(yp, [](void* p) noexcept { delete[] static_cast<float*>(p); });
  const size_t rows = static_cast<size_t>(channels_first ? oC : oT);
  const size_t cols = static_cast<size_t>(channels_first ? oT : oC);
  return {Output(yp, {rows, cols}, owner), rate};
}

std::vector<std::string> effect_names() {
  std::vector<std::string> names;
  for (const sox_effect_fn_t* fn = libsox::api().sox_get_effect_fns(); *fn; ++fn) {
    const sox_effect_handler_t* h = (*fn)();
    if (h && h->name && !(h->flags & SOX_EFF_DEPRECATED) && !chain::unsupported(h->name))
      names.emplace_back(h->name);
  }
  return names;
}

} // namespace ops

NB_MODULE(_core, m) {
  m.def("apply_effects", &ops::apply_effects, nb::arg("array"), nb::arg("sample_rate"),
        nb::arg("effects"), nb::arg("channels_first") = true,
        "Apply a sox effects chain to a CPU float32 2D array. Returns a DLPack array and the sample rate.");
  m.def("effect_names", &ops::effect_names, "Names of the effects available in the linked libsox.");
}
