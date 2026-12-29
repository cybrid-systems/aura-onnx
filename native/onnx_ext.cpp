// aura-onnx native part (aura_ext ABI 1).
//
// ONNX Runtime is used only through its C API. Everything else is C++26.
// Primitives are registered under the package prefix "aura-onnx":
//   load, close, inputs, outputs, run,
//   vocab_load, vocab_close, encode,
//   embedder_new, embed, embed_batch, embedder_close, live
//
// load / run / embedder_new / embed / embed_batch / encode / close are
// BLOCKING so a scheduler fiber parks on the offload pool instead of
// stalling its worker. File reads are IO_READ.
//
// A handle's finalizer releases the ORT session (close is idempotent).
// atexit releases any session still alive at process exit. The holder
// object itself is deleted by the finalizer, exactly once.

#include "aura_ext.h"

#include <onnxruntime_c_api.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <shared_mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>
#include <chrono>
#include <cstdio>
#include <iomanip>
#if !defined(_WIN32)
#include <unistd.h>
#endif

// C++ gives a namespace-scope const internal linkage. The loader looks
// these two symbols up with dlsym, so they have to be extern.
extern "C" {
extern const uint32_t aura_ext_abi = AURA_EXT_ABI;
extern const uint32_t aura_ext_value_abi = AURA_VALUE_ABI;
}

namespace {

const aura_host_api* g_host = nullptr;

enum class Kind : uint32_t { Session = 1, Embedder = 2, Vocab = 3 };

struct Header {
    Kind kind;
};

struct Session {
    Header head{Kind::Session};
    // Run 之间可以并发（ORT 的 Run 对同一 session 是线程安全的）；只有 close/finalizer
    // 需要独占，等所有在途 Run 结束再 ReleaseSession。
    std::shared_mutex mu;
    OrtSession* session = nullptr;
    bool closed = false;
};

enum class Pool { Cls, Mean };

struct Vocab {
    std::unordered_map<std::string, int32_t> id;
    int32_t pad = 0;
    int32_t unk = 0;
    int32_t cls = 0;
    int32_t sep = 0;
};

struct Embedder {
    Header head{Kind::Embedder};
    Session session;
    Vocab vocab;
    int max_length = 512;
    Pool pooling = Pool::Cls;
    bool normalize = true;
    bool closed = false;
};

struct VocabBox {
    Header head{Kind::Vocab};
    Vocab vocab;
    bool closed = false;
};

struct State {
    std::mutex mu;
    const OrtApi* api = nullptr;
    OrtEnv* env = nullptr;
    OrtMemoryInfo* memory = nullptr;
    OrtRunOptions* shrink_run_opts = nullptr;
    uint64_t shrink_every = 64;
    std::atomic<uint64_t> run_count{0};
    bool env_arena_registered = false;
    std::vector<Session*> sessions;
    bool ready = false;
    bool stopped = false;
};

State& state() {
    static State s;
    return s;
}

[[noreturn]] void fail(std::string message) {
    if (message.rfind("aura-onnx:", 0) != 0)
        message.insert(0, "aura-onnx: ");
    throw std::runtime_error(std::move(message));
}

void check_status(const OrtApi* api, OrtStatus* status, std::string_view prefix) {
    if (status == nullptr)
        return;
    std::string detail = api->GetErrorMessage(status);
    api->ReleaseStatus(status);
    if (prefix.empty())
        fail(detail);
    fail(std::string(prefix) + detail);
}

void ensure_runtime() {
    State& s = state();
    std::lock_guard lock(s.mu);
    if (s.stopped)
        fail("运行时已关闭");
    if (s.ready)
        return;
    const OrtApiBase* base = OrtGetApiBase();
    if (base == nullptr)
        fail("OrtGetApiBase 返回空");
    const OrtApi* api = base->GetApi(ORT_API_VERSION);
    if (api == nullptr)
        fail("ONNX Runtime C API 版本不匹配");
    OrtEnv* env = nullptr;
    check_status(api, api->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "aura-onnx", &env), "初始化失败: ");
    OrtMemoryInfo* memory = nullptr;
    OrtStatus* mem_status = api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &memory);
    if (mem_status != nullptr) {
        std::string detail = api->GetErrorMessage(mem_status);
        api->ReleaseStatus(mem_status);
        api->ReleaseEnv(env);
        fail("初始化失败: " + detail);
    }
    // #5: Register a shared CPU BFC arena with linear growth (kSameAsRequested = 1)
    // instead of ORT's default power-of-two doubling, unless overridden via env.
    bool env_arena_registered = false;
    {
        int strategy = 1; // kSameAsRequested
        if (const char* env_val = std::getenv("AURA_ONNX_ARENA_EXTEND_STRATEGY")) {
            std::string_view sv(env_val);
            if (sv == "off" || sv == "disable" || sv == "-1")
                strategy = -1;
            else if (sv == "0" || sv == "power2")
                strategy = 0;
            else if (sv == "1" || sv == "linear")
                strategy = 1;
        }
        if (strategy == 0 || strategy == 1) {
            const char* keys[1] = {"arena_extend_strategy"};
            const size_t vals[1] = {static_cast<size_t>(strategy)};
            OrtArenaCfg* arena_cfg = nullptr;
            OrtStatus* cfg_st = api->CreateArenaCfgV2(keys, vals, 1, &arena_cfg);
            if (cfg_st == nullptr && arena_cfg != nullptr) {
                OrtStatus* reg_st = api->CreateAndRegisterAllocator(env, memory, arena_cfg);
                api->ReleaseArenaCfg(arena_cfg);
                if (reg_st == nullptr) {
                    env_arena_registered = true;
                } else {
                    api->ReleaseStatus(reg_st);
                }
            } else if (cfg_st != nullptr) {
                api->ReleaseStatus(cfg_st);
            }
        }
    }
    // #5: Periodic CPU arena shrinkage via RunOptions to reclaim spike allocations.
    uint64_t shrink_every = 64;
    if (const char* env_val = std::getenv("AURA_ONNX_ARENA_SHRINK_EVERY")) {
        char* end = nullptr;
        unsigned long long parsed = std::strtoull(env_val, &end, 10);
        if (end != env_val && *end == '\0')
            shrink_every = static_cast<uint64_t>(parsed);
    }
    OrtRunOptions* shrink_run_opts = nullptr;
    if (shrink_every > 0) {
        OrtStatus* ro_st = api->CreateRunOptions(&shrink_run_opts);
        if (ro_st == nullptr && shrink_run_opts != nullptr) {
            OrtStatus* ent_st = api->AddRunConfigEntry(
                shrink_run_opts, "memory.enable_memory_arena_shrinkage", "cpu:0");
            if (ent_st != nullptr) {
                api->ReleaseStatus(ent_st);
                api->ReleaseRunOptions(shrink_run_opts);
                shrink_run_opts = nullptr;
            }
        } else if (ro_st != nullptr) {
            api->ReleaseStatus(ro_st);
            shrink_run_opts = nullptr;
        }
    }
    s.api = api;
    s.env = env;
    s.memory = memory;
    s.shrink_run_opts = shrink_run_opts;
    s.shrink_every = shrink_every;
    s.env_arena_registered = env_arena_registered;
    s.ready = true;
    std::atexit([] {
        State& st = state();
        std::lock_guard guard(st.mu);
        st.stopped = true;
        for (Session* session : st.sessions) {
            std::lock_guard session_lock(session->mu);
            if (session->session != nullptr) {
                st.api->ReleaseSession(session->session);
                session->session = nullptr;
            }
            session->closed = true;
        }
        if (st.shrink_run_opts != nullptr) {
            st.api->ReleaseRunOptions(st.shrink_run_opts);
            st.shrink_run_opts = nullptr;
        }
        if (st.memory != nullptr) {
            st.api->ReleaseMemoryInfo(st.memory);
            st.memory = nullptr;
        }
        if (st.env != nullptr) {
            st.api->ReleaseEnv(st.env);
            st.env = nullptr;
        }
    });
}

void track(Session* session) {
    State& s = state();
    std::lock_guard lock(s.mu);
    s.sessions.push_back(session);
}

// Lock order is State::mu, then Session::mu. Finalizers take both; close()
// only takes the session lock, so it cannot invert the order.
void release_session_unlocked(Session* session) {
    if (session->session != nullptr && state().api != nullptr) {
        state().api->ReleaseSession(session->session);
        session->session = nullptr;
    }
    session->closed = true;
}

void release_session(Session* session) {
    std::lock_guard lock(session->mu);
    release_session_unlocked(session);
}

void finalize_session(void* ptr) {
    auto* session = static_cast<Session*>(ptr);
    if (session == nullptr || session->head.kind != Kind::Session)
        return;
    {
        State& s = state();
        std::lock_guard guard(s.mu);
        auto& all = s.sessions;
        all.erase(std::remove(all.begin(), all.end(), session), all.end());
        std::lock_guard session_lock(session->mu);
        release_session_unlocked(session);
    }
    delete session;
}

void finalize_embedder(void* ptr) {
    auto* emb = static_cast<Embedder*>(ptr);
    if (emb == nullptr || emb->head.kind != Kind::Embedder)
        return;
    {
        State& s = state();
        std::lock_guard guard(s.mu);
        auto& all = s.sessions;
        all.erase(std::remove(all.begin(), all.end(), &emb->session), all.end());
        std::lock_guard session_lock(emb->session.mu);
        release_session_unlocked(&emb->session);
    }
    delete emb;
}

void finalize_vocab(void* ptr) {
    auto* box = static_cast<VocabBox*>(ptr);
    if (box == nullptr || box->head.kind != Kind::Vocab)
        return;
    delete box;
}

bool containers_ok() {
    return g_host != nullptr &&
           g_host->size >= offsetof(aura_host_api, make_list) + sizeof(void*) &&
           g_host->make_vector != nullptr && g_host->make_list != nullptr &&
           g_host->make_string != nullptr && g_host->make_int != nullptr &&
           g_host->make_float != nullptr && g_host->make_handle != nullptr;
}

std::string host_string(aura_v value) {
    const char* data = nullptr;
    size_t len = 0;
    if (g_host->string_data(value, &data, &len) != 0 || data == nullptr)
        fail("需要字符串");
    return std::string(data, len);
}

std::vector<uint8_t> host_bytes(aura_v value) {
    aura_bytes_view view{};
    if (g_host->bytes_view(value, &view) != 0)
        fail("需要字节串");
    if (view.len == 0)
        return {};
    if (view.data == nullptr)
        fail("字节串为空指针");
    return std::vector<uint8_t>(view.data, view.data + view.len);
}

void* host_ptr(aura_v value) {
    void* ptr = nullptr;
    if (g_host->handle_ptr(value, &ptr) != 0 || ptr == nullptr)
        return nullptr;
    return ptr;
}

Session* session_arg(aura_v value, bool allow_closed) {
    auto* session = static_cast<Session*>(host_ptr(value));
    if (session == nullptr || session->head.kind != Kind::Session)
        fail("句柄无效");
    if (!allow_closed && session->closed)
        fail("会话已关闭");
    return session;
}

Embedder* embedder_arg(aura_v value, bool allow_closed) {
    auto* emb = static_cast<Embedder*>(host_ptr(value));
    if (emb == nullptr || emb->head.kind != Kind::Embedder)
        fail("句柄无效");
    if (!allow_closed && emb->closed)
        fail("嵌入器已关闭");
    return emb;
}

VocabBox* vocab_arg(aura_v value, bool allow_closed) {
    auto* box = static_cast<VocabBox*>(host_ptr(value));
    if (box == nullptr || box->head.kind != Kind::Vocab)
        fail("句柄无效");
    if (!allow_closed && box->closed)
        fail("词表已关闭");
    return box;
}

std::unordered_map<std::string, std::string> parse_kv(std::string_view text) {
    std::unordered_map<std::string, std::string> out;
    size_t i = 0;
    while (i < text.size()) {
        size_t j = text.find('\n', i);
        if (j == std::string_view::npos)
            j = text.size();
        std::string_view line = text.substr(i, j - i);
        i = j < text.size() ? j + 1 : j;
        if (line.empty() || line.front() == '#')
            continue;
        if (!line.empty() && line.back() == '\r')
            line.remove_suffix(1);
        const auto eq = line.find('=');
        if (eq == std::string_view::npos)
            fail("选项缺少 '='");
        out.emplace(std::string(line.substr(0, eq)), std::string(line.substr(eq + 1)));
    }
    return out;
}

int parse_int(const std::string& text, const char* key) {
    if (text.empty())
        fail(std::string(key) + " 不是整数");
    size_t i = 0;
    int sign = 1;
    if (text[0] == '-') {
        sign = -1;
        i = 1;
    }
    if (i >= text.size())
        fail(std::string(key) + " 不是整数");
    long long n = 0;
    for (; i < text.size(); ++i) {
        if (text[i] < '0' || text[i] > '9')
            fail(std::string(key) + " 不是整数");
        n = n * 10 + (text[i] - '0');
        if (n > 1000000000LL)
            fail(std::string(key) + " 超出范围");
    }
    n *= sign;
    return static_cast<int>(n);
}

GraphOptimizationLevel parse_graph_opt(const std::string& text) {
    if (text == "disable")
        return ORT_DISABLE_ALL;
    if (text == "basic")
        return ORT_ENABLE_BASIC;
    if (text == "extended")
        return ORT_ENABLE_EXTENDED;
    if (text == "all")
        return ORT_ENABLE_ALL;
    fail("graph_opt 必须是 disable、basic、extended 或 all");
}

struct RunOpts {
    int intra = 0;
    int inter = 0;
    GraphOptimizationLevel opt = ORT_ENABLE_ALL;
};

RunOpts run_opts_from(const std::unordered_map<std::string, std::string>& kv) {
    RunOpts opts;
    if (const auto it = kv.find("intra_threads"); it != kv.end())
        opts.intra = parse_int(it->second, "intra_threads");
    if (const auto it = kv.find("inter_threads"); it != kv.end())
        opts.inter = parse_int(it->second, "inter_threads");
    if (const auto it = kv.find("graph_opt"); it != kv.end())
        opts.opt = parse_graph_opt(it->second);
    if (opts.intra < 0 || opts.inter < 0)
        fail("线程数不能为负");
    return opts;
}

const char* dtype_name(ONNXTensorElementDataType type) {
    switch (type) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
        return "f32";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE:
        return "f64";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
        return "i64";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:
        return "i32";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16:
        return "i16";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:
        return "i8";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:
        return "u8";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL:
        return "bool";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:
        return "f16";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16:
        return "bf16";
    default:
        return "unknown";
    }
}

struct Meta {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
};

std::vector<Meta> read_meta(OrtSession* session, bool outputs) {
    const OrtApi* api = state().api;
    size_t count = 0;
    if (outputs)
        check_status(api, api->SessionGetOutputCount(session, &count), "");
    else
        check_status(api, api->SessionGetInputCount(session, &count), "");
    OrtAllocator* alloc = nullptr;
    check_status(api, api->GetAllocatorWithDefaultOptions(&alloc), "");
    std::vector<Meta> metas;
    metas.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        char* raw_name = nullptr;
        if (outputs)
            check_status(api, api->SessionGetOutputName(session, i, alloc, &raw_name), "");
        else
            check_status(api, api->SessionGetInputName(session, i, alloc, &raw_name), "");
        std::string name = raw_name == nullptr ? std::string() : std::string(raw_name);
        alloc->Free(alloc, raw_name);
        OrtTypeInfo* type_info = nullptr;
        if (outputs)
            check_status(api, api->SessionGetOutputTypeInfo(session, i, &type_info), "");
        else
            check_status(api, api->SessionGetInputTypeInfo(session, i, &type_info), "");
        const OrtTensorTypeAndShapeInfo* tensor = nullptr;
        check_status(api, api->CastTypeInfoToTensorInfo(type_info, &tensor), "");
        if (tensor == nullptr) {
            api->ReleaseTypeInfo(type_info);
            fail("节点不是张量: " + name);
        }
        ONNXTensorElementDataType elem = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
        check_status(api, api->GetTensorElementType(tensor, &elem), "");
        size_t rank = 0;
        check_status(api, api->GetDimensionsCount(tensor, &rank), "");
        std::vector<int64_t> dims(rank);
        if (rank != 0)
            check_status(api, api->GetDimensions(tensor, dims.data(), rank), "");
        api->ReleaseTypeInfo(type_info);
        metas.push_back(Meta{std::move(name), dtype_name(elem), std::move(dims)});
    }
    return metas;
}

namespace ext_cache {

bool env_flag_enabled(const char* name, bool default_val) {
    const char* v = std::getenv(name);
    if (v == nullptr || *v == '\0')
        return default_val;
    std::string_view sv(v);
    if (sv == "0" || sv == "false" || sv == "FALSE" || sv == "no" || sv == "off")
        return false;
    return true;
}

void try_add_session_config(const OrtApi* api, OrtSessionOptions* options, const char* key, const char* val) {
    OrtStatus* st = api->AddSessionConfigEntry(options, key, val);
    if (st != nullptr)
        api->ReleaseStatus(st);
}

bool read_varint(const uint8_t* b, size_t end, size_t& pos, uint64_t& out) {
    uint64_t v = 0;
    unsigned shift = 0;
    while (pos < end && shift < 64) {
        uint8_t c = b[pos++];
        v |= static_cast<uint64_t>(c & 0x7fu) << shift;
        if ((c & 0x80u) == 0) {
            out = v;
            return true;
        }
        shift += 7;
    }
    return false;
}

void append_varint(std::vector<uint8_t>& out, uint64_t v) {
    do {
        uint8_t byte = static_cast<uint8_t>(v & 0x7fu);
        v >>= 7;
        if (v != 0)
            byte |= 0x80u;
        out.push_back(byte);
    } while (v != 0);
}

void append_tag_varint(std::vector<uint8_t>& out, uint32_t field_num, uint64_t val) {
    append_varint(out, (static_cast<uint64_t>(field_num) << 3) | 0u);
    append_varint(out, val);
}

void append_tag_bytes(std::vector<uint8_t>& out, uint32_t field_num, const uint8_t* data, size_t len) {
    append_varint(out, (static_cast<uint64_t>(field_num) << 3) | 2u);
    append_varint(out, len);
    out.insert(out.end(), data, data + len);
}

void append_kv_entry(std::vector<uint8_t>& out, uint32_t field_num, std::string_view k, std::string_view v) {
    std::vector<uint8_t> entry;
    entry.reserve(k.size() + v.size() + 8);
    append_tag_bytes(entry, 1, reinterpret_cast<const uint8_t*>(k.data()), k.size());
    append_tag_bytes(entry, 2, reinterpret_cast<const uint8_t*>(v.data()), v.size());
    append_tag_bytes(out, field_num, entry.data(), entry.size());
}

struct FieldSpan {
    uint32_t num;
    uint32_t wire;
    uint64_t varint_val;
    size_t val_start;
    size_t val_end;
    size_t field_start;
    size_t field_end;
};

bool next_field(const uint8_t* b, size_t end, size_t& pos, FieldSpan& f) {
    if (pos >= end)
        return false;
    f.field_start = pos;
    uint64_t key = 0;
    if (!read_varint(b, end, pos, key))
        return false;
    f.num = static_cast<uint32_t>(key >> 3);
    f.wire = static_cast<uint32_t>(key & 7u);
    f.varint_val = 0;
    if (f.wire == 0) {
        if (!read_varint(b, end, pos, f.varint_val))
            return false;
        f.val_start = pos;
        f.val_end = pos;
    } else if (f.wire == 1) {
        if (end - pos < 8)
            return false;
        f.val_start = pos;
        pos += 8;
        f.val_end = pos;
    } else if (f.wire == 2) {
        uint64_t len = 0;
        if (!read_varint(b, end, pos, len) || len > end - pos)
            return false;
        f.val_start = pos;
        pos += static_cast<size_t>(len);
        f.val_end = pos;
    } else if (f.wire == 5) {
        if (end - pos < 4)
            return false;
        f.val_start = pos;
        pos += 4;
        f.val_end = pos;
    } else {
        return false;
    }
    f.field_end = pos;
    return true;
}

uint64_t fnv1a64(std::string_view sv) {
    uint64_t h = 14695981039346656037ull;
    for (unsigned char c : sv) {
        h ^= c;
        h *= 1099511628211ull;
    }
    return h;
}

std::filesystem::path resolve_cache_dir() {
    if (const char* d = std::getenv("AURA_ONNX_CACHE_DIR"); d != nullptr && *d != '\0')
        return std::filesystem::path(d);
    if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg != nullptr && *xdg != '\0')
        return std::filesystem::path(xdg) / "aura-onnx";
    if (const char* home = std::getenv("HOME"); home != nullptr && *home != '\0')
        return std::filesystem::path(home) / ".cache" / "aura-onnx";
    return std::filesystem::temp_directory_path() / "aura-onnx";
}

// Rewrites a single-file .onnx (>= 1 MiB) into a cached (model.onnx, weights.bin)
// external-data pair so ORT can mmap weights.bin read-only via MAP_SHARED
// (session.use_external_initializer_file_buffers_directly=1).
// Returns the original path on any fallback or if already externalized.
std::string prepare_external_cache(const std::string& orig_path) {
    constexpr uintmax_t kMinModelBytes = 1024ull * 1024ull;
    constexpr size_t kMinTensorBytes = 4096;
    constexpr size_t kPageAlign = 4096;

    std::error_code ec;
    auto canonical = std::filesystem::weakly_canonical(orig_path, ec);
    if (ec)
        canonical = std::filesystem::path(orig_path);
    auto fsize = std::filesystem::file_size(canonical, ec);
    if (ec || fsize < kMinModelBytes)
        return orig_path;
    auto mtime = std::filesystem::last_write_time(canonical, ec);
    if (ec)
        return orig_path;

    auto mtime_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(mtime.time_since_epoch()).count();
    std::string key_input = canonical.string() + '\0' + std::to_string(fsize) + '\0' + std::to_string(mtime_ns);
    std::ostringstream hex;
    hex << std::hex << std::setfill('0') << std::setw(16) << fnv1a64(key_input);
    const std::string key = hex.str();

    std::filesystem::path cache_dir = resolve_cache_dir();
    std::filesystem::create_directories(cache_dir, ec);
    if (ec)
        return orig_path;

    const std::string weights_name = key + ".weights.bin";
    const std::filesystem::path cached_onnx = cache_dir / (key + ".onnx");
    const std::filesystem::path cached_weights = cache_dir / weights_name;

    if (std::filesystem::is_regular_file(cached_onnx, ec) && !ec &&
        std::filesystem::file_size(cached_onnx, ec) > 0 && !ec &&
        std::filesystem::is_regular_file(cached_weights, ec) && !ec &&
        std::filesystem::file_size(cached_weights, ec) > 0 && !ec) {
        return cached_onnx.string();
    }

    std::ifstream in(canonical, std::ios::binary);
    if (!in)
        return orig_path;
    std::vector<uint8_t> data(static_cast<size_t>(fsize));
    if (!in.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(fsize)))
        return orig_path;
    in.close();

    const std::string pid_suffix = ".tmp." + std::to_string(
#if defined(_WIN32)
        0
#else
        static_cast<long>(::getpid())
#endif
    );
    const std::filesystem::path tmp_weights = cache_dir / (weights_name + pid_suffix);
    const std::filesystem::path tmp_onnx = cache_dir / (key + ".onnx" + pid_suffix);

    std::ofstream wout(tmp_weights, std::ios::binary | std::ios::trunc);
    if (!wout)
        return orig_path;

    uint64_t weights_off = 0;
    size_t externalized = 0;
    bool already_external = false;
    bool parse_ok = true;
    static constexpr uint8_t kZeros[kPageAlign] = {};

    auto rewrite_tensor = [&](size_t s, size_t e, std::vector<uint8_t>& tout) -> bool {
        size_t pos = s;
        FieldSpan f{};
        size_t raw_s = 0, raw_e = 0;
        bool has_raw = false;
        while (pos < e) {
            if (!next_field(data.data(), e, pos, f))
                return false;
            if (f.num == 14 && f.wire == 0 && f.varint_val == 1) {
                already_external = true;
                return false;
            }
            if (f.num == 9 && f.wire == 2) {
                raw_s = f.val_start;
                raw_e = f.val_end;
                has_raw = true;
            } else if (f.num == 13 || f.num == 14) {
                // stripped when externalizing
            } else {
                tout.insert(tout.end(), data.data() + f.field_start, data.data() + f.field_end);
            }
        }
        if (has_raw) {
            const size_t raw_len = raw_e - raw_s;
            if (raw_len >= kMinTensorBytes) {
                if (size_t rem = static_cast<size_t>(weights_off & (kPageAlign - 1)); rem != 0) {
                    size_t pad = kPageAlign - rem;
                    wout.write(reinterpret_cast<const char*>(kZeros), static_cast<std::streamsize>(pad));
                    weights_off += pad;
                }
                const uint64_t off = weights_off;
                wout.write(reinterpret_cast<const char*>(data.data() + raw_s), static_cast<std::streamsize>(raw_len));
                if (!wout)
                    return false;
                weights_off += raw_len;
                append_kv_entry(tout, 13, "location", weights_name);
                append_kv_entry(tout, 13, "offset", std::to_string(off));
                append_kv_entry(tout, 13, "length", std::to_string(raw_len));
                append_tag_varint(tout, 14, 1); // TensorProto::EXTERNAL
                ++externalized;
            } else {
                append_tag_bytes(tout, 9, data.data() + raw_s, raw_len);
            }
        }
        return true;
    };

    std::vector<uint8_t> model_out;
    model_out.reserve(256 * 1024);
    size_t pos = 0;
    FieldSpan mf{};
    while (pos < data.size()) {
        if (!next_field(data.data(), data.size(), pos, mf)) {
            parse_ok = false;
            break;
        }
        if (mf.num == 7 && mf.wire == 2) {
            std::vector<uint8_t> graph_out;
            graph_out.reserve(256 * 1024);
            size_t gpos = mf.val_start;
            FieldSpan gf{};
            while (gpos < mf.val_end) {
                if (!next_field(data.data(), mf.val_end, gpos, gf)) {
                    parse_ok = false;
                    break;
                }
                if (gf.num == 5 && gf.wire == 2) {
                    std::vector<uint8_t> tout;
                    if (!rewrite_tensor(gf.val_start, gf.val_end, tout)) {
                        parse_ok = false;
                        break;
                    }
                    append_tag_bytes(graph_out, 5, tout.data(), tout.size());
                } else {
                    graph_out.insert(graph_out.end(), data.data() + gf.field_start, data.data() + gf.field_end);
                }
            }
            if (!parse_ok)
                break;
            append_tag_bytes(model_out, 7, graph_out.data(), graph_out.size());
        } else {
            model_out.insert(model_out.end(), data.data() + mf.field_start, data.data() + mf.field_end);
        }
    }

    wout.close();
    if (!parse_ok || already_external || externalized == 0 || !wout) {
        std::filesystem::remove(tmp_weights, ec);
        return orig_path;
    }

    std::ofstream mout(tmp_onnx, std::ios::binary | std::ios::trunc);
    if (!mout || !mout.write(reinterpret_cast<const char*>(model_out.data()),
                             static_cast<std::streamsize>(model_out.size()))) {
        mout.close();
        std::filesystem::remove(tmp_weights, ec);
        std::filesystem::remove(tmp_onnx, ec);
        return orig_path;
    }
    mout.close();

    // Publish weights first, then .onnx so presence of .onnx guarantees both exist.
    std::filesystem::rename(tmp_weights, cached_weights, ec);
    if (ec) {
        std::filesystem::remove(tmp_weights, ec);
        std::filesystem::remove(tmp_onnx, ec);
        if (std::filesystem::is_regular_file(cached_onnx, ec) && !ec)
            return cached_onnx.string();
        return orig_path;
    }
    std::filesystem::rename(tmp_onnx, cached_onnx, ec);
    if (ec) {
        std::filesystem::remove(tmp_onnx, ec);
        if (std::filesystem::is_regular_file(cached_onnx, ec) && !ec)
            return cached_onnx.string();
        return orig_path;
    }
    return cached_onnx.string();
}

} // namespace ext_cache

OrtSession* open_session(const std::string& path, const RunOpts& opts) {
    if (!std::filesystem::is_regular_file(path))
        fail("找不到文件 " + path);
    ensure_runtime();
    State& s = state();
    const OrtApi* api = s.api;
    OrtSessionOptions* options = nullptr;
    check_status(api, api->CreateSessionOptions(&options), "模型加载失败: ");
    struct OptionsGuard {
        const OrtApi* api;
        OrtSessionOptions* options;
        ~OptionsGuard() {
            if (options != nullptr)
                api->ReleaseSessionOptions(options);
        }
    } guard{api, options};
    check_status(api, api->SetSessionGraphOptimizationLevel(options, opts.opt), "模型加载失败: ");
    if (s.env_arena_registered)
        check_status(api, api->AddSessionConfigEntry(options, "session.use_env_allocators", "1"),
                     "模型加载失败: ");
    if (opts.intra > 0)
        check_status(api, api->SetIntraOpNumThreads(options, opts.intra), "模型加载失败: ");
    if (opts.inter > 1) {
        check_status(api, api->SetSessionExecutionMode(options, ORT_PARALLEL), "模型加载失败: ");
        check_status(api, api->SetInterOpNumThreads(options, opts.inter), "模型加载失败: ");
    } else {
        check_status(api, api->SetSessionExecutionMode(options, ORT_SEQUENTIAL), "模型加载失败: ");
        if (opts.inter == 1)
            check_status(api, api->SetInterOpNumThreads(options, 1), "模型加载失败: ");
    }
    const bool direct_mmap = ext_cache::env_flag_enabled("AURA_ONNX_DIRECT_MMAP", true);
    if (direct_mmap) {
        ext_cache::try_add_session_config(api, options, "session.use_external_initializer_file_buffers_directly", "1");
    }
    ext_cache::try_add_session_config(api, options, "session.set_denormal_as_zero", "1");
    if (ext_cache::env_flag_enabled("AURA_ONNX_DISABLE_PREPACKING", false)) {
        ext_cache::try_add_session_config(api, options, "session.disable_prepacking", "1");
    }
    std::string load_path = direct_mmap ? ext_cache::prepare_external_cache(path) : path;
    OrtSession* session = nullptr;
    check_status(api, api->CreateSession(s.env, load_path.c_str(), options, &session), "模型加载失败: ");
    return session;
}

aura_v meta_to_aura(const std::vector<Meta>& metas) {
    if (!containers_ok())
        fail("需要带 make_vector / make_list 的 Aura");
    std::vector<aura_v> rows;
    rows.reserve(metas.size());
    for (const Meta& meta : metas) {
        aura_v name = g_host->make_string(meta.name.data(), meta.name.size());
        std::vector<aura_v> dims;
        dims.reserve(meta.shape.size());
        for (int64_t dim : meta.shape)
            dims.push_back(g_host->make_int(dim));
        aura_v shape = g_host->make_vector(dims.empty() ? nullptr : dims.data(), dims.size());
        aura_v dtype = g_host->make_string(meta.dtype.data(), meta.dtype.size());
        aura_v items[3] = {name, dtype, shape};
        rows.push_back(g_host->make_vector(items, 3));
    }
    return g_host->make_list(rows.empty() ? nullptr : rows.data(), rows.size());
}

struct Feed {
    std::string name;
    bool f32 = false;
    std::vector<int64_t> shape;
    size_t offset = 0;
    size_t count = 0;
};

std::vector<Feed> parse_spec(std::string_view spec) {
    std::vector<Feed> feeds;
    std::string text(spec);
    std::istringstream lines(text);
    std::string line;
    while (std::getline(lines, line)) {
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
        if (line.empty())
            continue;
        std::istringstream in(line);
        Feed feed;
        std::string dtype;
        int rank = 0;
        if (!(in >> feed.name >> dtype >> rank))
            fail("输入描述不完整");
        if (feed.name.empty() || feed.name.find_first_of(" \t") != std::string::npos)
            fail("输入名无效");
        if (dtype == "f32" || dtype == "float32" || dtype == "float")
            feed.f32 = true;
        else if (dtype == "i64" || dtype == "int64")
            feed.f32 = false;
        else
            fail("不支持的数据类型 " + dtype);
        if (rank < 1 || rank > 8)
            fail("张量秩必须在 1 到 8 之间");
        feed.shape.resize(static_cast<size_t>(rank));
        int64_t product = 1;
        for (int i = 0; i < rank; ++i) {
            if (!(in >> feed.shape[static_cast<size_t>(i)]))
                fail("输入描述不完整");
            const int64_t dim = feed.shape[static_cast<size_t>(i)];
            if (dim < 0)
                fail("输入维度不能为负");
            if (dim != 0 && product > (INT64_C(2000000) / dim))
                fail("输入元素过多");
            product *= dim;
        }
        long long offset = 0;
        long long count = 0;
        if (!(in >> offset >> count))
            fail("输入描述不完整");
        std::string extra;
        if (in >> extra)
            fail("输入描述多余字段");
        if (offset < 0 || count < 0)
            fail("输入偏移无效");
        if (count != product)
            fail("输入形状与数据长度不一致");
        if (count == 0)
            fail("输入不能为空");
        feed.offset = static_cast<size_t>(offset);
        feed.count = static_cast<size_t>(count);
        for (const Feed& prev : feeds) {
            if (prev.name == feed.name)
                fail("输入名称重复: " + feed.name);
        }
        feeds.push_back(std::move(feed));
    }
    if (feeds.empty())
        fail("没有输入");
    return feeds;
}

std::vector<int64_t> unpack_i64(const std::vector<uint8_t>& bytes) {
    if (bytes.size() % sizeof(int64_t) != 0)
        fail("int64 缓冲区长度不是 8 的倍数");
    std::vector<int64_t> out(bytes.size() / sizeof(int64_t));
    if (!bytes.empty())
        std::memcpy(out.data(), bytes.data(), bytes.size());
    return out;
}

std::vector<float> unpack_f32(const std::vector<uint8_t>& bytes) {
    if (bytes.size() % sizeof(float) != 0)
        fail("float32 缓冲区长度不是 4 的倍数");
    std::vector<float> out(bytes.size() / sizeof(float));
    if (!bytes.empty())
        std::memcpy(out.data(), bytes.data(), bytes.size());
    return out;
}

struct OutTensor {
    std::string name;
    std::vector<int64_t> shape;
    std::vector<float> data;
};

std::vector<OutTensor> run_locked(Session* session, const std::vector<Feed>& feeds,
                                  const std::vector<int64_t>& i64, const std::vector<float>& f32) {
    if (session->session == nullptr)
        fail("会话已关闭");
    const OrtApi* api = state().api;
    for (const Feed& feed : feeds) {
        const size_t end = feed.offset + feed.count;
        if (feed.f32) {
            if (end > f32.size())
                fail("float32 数据越界");
        } else if (end > i64.size()) {
            fail("int64 数据越界");
        }
    }
    std::vector<OrtValue*> owned;
    owned.reserve(feeds.size());
    struct ValueGuard {
        const OrtApi* api;
        std::vector<OrtValue*>& values;
        ~ValueGuard() {
            for (OrtValue* value : values)
                if (value != nullptr)
                    api->ReleaseValue(value);
        }
    } guard{api, owned};
    std::vector<const char*> input_names;
    input_names.reserve(feeds.size());
    for (const Feed& feed : feeds) {
        void* data = nullptr;
        size_t nbytes = 0;
        ONNXTensorElementDataType type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
        if (feed.f32) {
            data = const_cast<float*>(f32.data() + feed.offset);
            nbytes = feed.count * sizeof(float);
            type = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
        } else {
            data = const_cast<int64_t*>(i64.data() + feed.offset);
            nbytes = feed.count * sizeof(int64_t);
            type = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
        }
        OrtValue* value = nullptr;
        check_status(api,
                     api->CreateTensorWithDataAsOrtValue(state().memory, data, nbytes, feed.shape.data(),
                                                         feed.shape.size(), type, &value),
                     "构造输入失败: ");
        owned.push_back(value);
        input_names.push_back(feed.name.c_str());
    }
    const std::vector<Meta> outputs_meta = read_meta(session->session, true);
    if (outputs_meta.empty())
        fail("模型没有输出");
    std::vector<const char*> output_names;
    output_names.reserve(outputs_meta.size());
    for (const Meta& meta : outputs_meta)
        output_names.push_back(meta.name.c_str());
    std::vector<OrtValue*> outputs(outputs_meta.size(), nullptr);
    std::vector<const OrtValue*> inputs;
    inputs.reserve(owned.size());
    for (OrtValue* value : owned)
        inputs.push_back(value);
    State& st = state();
    const OrtRunOptions* run_opts = nullptr;
    if (st.shrink_run_opts != nullptr && st.shrink_every > 0) {
        const uint64_t n = st.run_count.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n % st.shrink_every == 0)
            run_opts = st.shrink_run_opts;
    }
    check_status(api,
                 api->Run(session->session, run_opts, input_names.data(), inputs.data(), inputs.size(),
                          output_names.data(), output_names.size(), outputs.data()),
                 "推理失败: ");
    for (OrtValue* value : outputs)
        owned.push_back(value);

    std::vector<OutTensor> result;
    result.reserve(outputs.size());
    for (size_t i = 0; i < outputs.size(); ++i) {
        OrtTensorTypeAndShapeInfo* info = nullptr;
        check_status(api, api->GetTensorTypeAndShape(outputs[i], &info), "读取输出失败: ");
        struct InfoGuard {
            const OrtApi* api;
            OrtTensorTypeAndShapeInfo* info;
            ~InfoGuard() {
                if (info != nullptr)
                    api->ReleaseTensorTypeAndShapeInfo(info);
            }
        } info_guard{api, info};
        ONNXTensorElementDataType elem = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
        check_status(api, api->GetTensorElementType(info, &elem), "读取输出失败: ");
        if (elem != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
            fail("输出不是 float32: " + outputs_meta[i].name);
        size_t rank = 0;
        check_status(api, api->GetDimensionsCount(info, &rank), "读取输出失败: ");
        std::vector<int64_t> dims(rank);
        if (rank != 0)
            check_status(api, api->GetDimensions(info, dims.data(), rank), "读取输出失败: ");
        size_t count = 0;
        check_status(api, api->GetTensorShapeElementCount(info, &count), "读取输出失败: ");
        if (count > 2000000)
            fail("输出过大");
        void* raw = nullptr;
        check_status(api, api->GetTensorMutableData(outputs[i], &raw), "读取输出失败: ");
        OutTensor tensor;
        tensor.name = outputs_meta[i].name;
        tensor.shape = std::move(dims);
        tensor.data.resize(count);
        if (count != 0) {
            if (raw == nullptr)
                fail("输出数据为空");
            std::memcpy(tensor.data.data(), raw, count * sizeof(float));
        }
        result.push_back(std::move(tensor));
    }
    return result;
}

aura_v outs_to_aura(const std::vector<OutTensor>& outs) {
    if (!containers_ok())
        fail("需要带 make_vector / make_list 的 Aura");
    std::vector<aura_v> rows;
    rows.reserve(outs.size());
    for (const OutTensor& out : outs) {
        aura_v name = g_host->make_string(out.name.data(), out.name.size());
        std::vector<aura_v> dims;
        dims.reserve(out.shape.size());
        for (int64_t dim : out.shape)
            dims.push_back(g_host->make_int(dim));
        aura_v shape = g_host->make_vector(dims.empty() ? nullptr : dims.data(), dims.size());
        std::vector<aura_v> nums;
        nums.reserve(out.data.size());
        for (float value : out.data)
            nums.push_back(g_host->make_float(static_cast<double>(value)));
        aura_v data = g_host->make_vector(nums.empty() ? nullptr : nums.data(), nums.size());
        aura_v items[3] = {name, shape, data};
        rows.push_back(g_host->make_vector(items, 3));
    }
    return g_host->make_list(rows.empty() ? nullptr : rows.data(), rows.size());
}

bool utf8_decode(std::string_view text, std::vector<uint32_t>& cps, std::vector<size_t>& offs) {
    cps.clear();
    offs.clear();
    offs.push_back(0);
    for (size_t i = 0; i < text.size();) {
        const auto c = static_cast<unsigned char>(text[i]);
        uint32_t cp = 0;
        size_t need = 1;
        if (c < 0x80) {
            cp = c;
        } else if ((c & 0xE0) == 0xC0) {
            cp = c & 0x1F;
            need = 2;
        } else if ((c & 0xF0) == 0xE0) {
            cp = c & 0x0F;
            need = 3;
        } else if ((c & 0xF8) == 0xF0) {
            cp = c & 0x07;
            need = 4;
        } else {
            return false;
        }
        if (i + need > text.size())
            return false;
        for (size_t k = 1; k < need; ++k) {
            const auto cc = static_cast<unsigned char>(text[i + k]);
            if ((cc & 0xC0) != 0x80)
                return false;
            cp = (cp << 6) | (cc & 0x3F);
        }
        if ((need == 2 && cp < 0x80) || (need == 3 && cp < 0x800) || (need == 4 && cp < 0x10000))
            return false;
        if (cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF))
            return false;
        cps.push_back(cp);
        i += need;
        offs.push_back(i);
    }
    return true;
}

void append_utf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

bool is_space(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\f' || cp == '\v' ||
           cp == 0x00A0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 ||
           cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

bool is_control(uint32_t cp) {
    if (is_space(cp))
        return false;
    if (cp == 0 || cp == 0xFFFD)
        return true;
    if (cp < 32 || cp == 0x7F)
        return true;
    return cp >= 0x80 && cp <= 0x9F;
}

bool is_cjk(uint32_t cp) {
    return (cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x3400 && cp <= 0x4DBF) ||
           (cp >= 0xF900 && cp <= 0xFAFF) || (cp >= 0x20000 && cp <= 0x2A6DF) ||
           (cp >= 0x2A700 && cp <= 0x2B73F) || (cp >= 0x2B740 && cp <= 0x2B81F) ||
           (cp >= 0x2B820 && cp <= 0x2CEAF) || (cp >= 0x2F800 && cp <= 0x2FA1F);
}

bool is_punct(uint32_t cp) {
    if ((cp >= 33 && cp <= 47) || (cp >= 58 && cp <= 64) || (cp >= 91 && cp <= 96) ||
        (cp >= 123 && cp <= 126))
        return true;
    if (cp >= 0xA1 && cp <= 0xBF)
        return true;
    if ((cp >= 0x2010 && cp <= 0x2027) || (cp >= 0x2030 && cp <= 0x205E))
        return true;
    if (cp >= 0x3001 && cp <= 0x303F)
        return true;
    return (cp >= 0xFF01 && cp <= 0xFF0F) || (cp >= 0xFF1A && cp <= 0xFF20) ||
           (cp >= 0xFF3B && cp <= 0xFF40) || (cp >= 0xFF5B && cp <= 0xFF65);
}

std::vector<std::string> basic_tokenize(const std::vector<uint32_t>& cps) {
    std::vector<std::string> tokens;
    std::string cur;
    auto flush = [&] {
        if (!cur.empty()) {
            tokens.push_back(std::move(cur));
            cur.clear();
        }
    };
    for (uint32_t cp : cps) {
        if (is_control(cp))
            continue;
        if (is_space(cp)) {
            flush();
            continue;
        }
        if (is_cjk(cp) || is_punct(cp)) {
            flush();
            std::string one;
            append_utf8(one, cp);
            tokens.push_back(std::move(one));
            continue;
        }
        if (cp >= 'A' && cp <= 'Z')
            cp = cp - 'A' + 'a';
        append_utf8(cur, cp);
    }
    flush();
    return tokens;
}

std::vector<int32_t> wordpiece(const Vocab& vocab, std::string_view token) {
    std::vector<uint32_t> cps;
    std::vector<size_t> offs;
    if (!utf8_decode(token, cps, offs))
        return {vocab.unk};
    if (cps.size() > 200)
        return {vocab.unk};
    std::vector<int32_t> ids;
    size_t start = 0;
    while (start < cps.size()) {
        size_t end = cps.size();
        bool found = false;
        while (end > start) {
            std::string piece(token.substr(offs[start], offs[end] - offs[start]));
            if (start > 0)
                piece.insert(0, "##");
            const auto it = vocab.id.find(piece);
            if (it != vocab.id.end()) {
                ids.push_back(it->second);
                found = true;
                break;
            }
            --end;
        }
        if (!found)
            return {vocab.unk};
        start = end;
    }
    return ids;
}

struct Encoded {
    std::vector<int64_t> ids;
    std::vector<int64_t> mask;
    std::vector<int64_t> types;
};

Encoded encode_text(const Vocab& vocab, std::string_view text, int max_length) {
    if (max_length < 2 || max_length > 8192)
        fail("max_length 必须在 2 到 8192 之间");
    std::vector<uint32_t> cps;
    std::vector<size_t> offs;
    if (!utf8_decode(text, cps, offs))
        fail("文本不是合法的 UTF-8");
    const std::vector<std::string> basic = basic_tokenize(cps);
    std::vector<int32_t> pieces;
    for (const std::string& token : basic) {
        const std::vector<int32_t> parts = wordpiece(vocab, token);
        pieces.insert(pieces.end(), parts.begin(), parts.end());
    }
    const int room = max_length - 2;
    if (static_cast<int>(pieces.size()) > room)
        pieces.resize(static_cast<size_t>(room));
    Encoded encoded;
    encoded.ids.reserve(static_cast<size_t>(max_length));
    encoded.ids.push_back(vocab.cls);
    for (int32_t id : pieces)
        encoded.ids.push_back(id);
    encoded.ids.push_back(vocab.sep);
    const int content = static_cast<int>(encoded.ids.size());
    while (static_cast<int>(encoded.ids.size()) < max_length)
        encoded.ids.push_back(vocab.pad);
    encoded.mask.assign(static_cast<size_t>(max_length), 0);
    for (int i = 0; i < content; ++i)
        encoded.mask[static_cast<size_t>(i)] = 1;
    encoded.types.assign(static_cast<size_t>(max_length), 0);
    return encoded;
}

int32_t require_token(const Vocab& vocab, const char* token) {
    const auto it = vocab.id.find(token);
    if (it == vocab.id.end())
        fail(std::string("词表缺少 ") + token);
    return it->second;
}

Vocab load_vocab_file(const std::string& path) {
    if (!std::filesystem::is_regular_file(path))
        fail("找不到文件 " + path);
    std::ifstream in(path, std::ios::binary);
    if (!in)
        fail("找不到文件 " + path);
    std::string data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (data.size() >= 3 && static_cast<unsigned char>(data[0]) == 0xEF &&
        static_cast<unsigned char>(data[1]) == 0xBB && static_cast<unsigned char>(data[2]) == 0xBF)
        data.erase(0, 3);
    Vocab vocab;
    size_t i = 0;
    int32_t next = 0;
    bool trailing_break = data.empty() || data.back() == '\n';
    while (i < data.size()) {
        size_t j = data.find('\n', i);
        if (j == std::string::npos)
            j = data.size();
        std::string line = data.substr(i, j - i);
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
        const bool last_empty = trailing_break && j == data.size() - 1 && line.empty() && j != i;
        // A terminating newline does not create an extra token. A blank
        // line in the middle still does (and then collides with another "").
        if (!(last_empty && j + 1 == data.size())) {
            if (!vocab.id.emplace(line, next).second)
                fail("词表项重复: " + line);
            ++next;
        }
        i = j < data.size() ? j + 1 : j;
    }
    vocab.pad = require_token(vocab, "[PAD]");
    vocab.unk = require_token(vocab, "[UNK]");
    vocab.cls = require_token(vocab, "[CLS]");
    vocab.sep = require_token(vocab, "[SEP]");
    return vocab;
}

aura_v ints_to_vector(const std::vector<int64_t>& values) {
    std::vector<aura_v> items;
    items.reserve(values.size());
    for (int64_t value : values)
        items.push_back(g_host->make_int(value));
    return g_host->make_vector(items.empty() ? nullptr : items.data(), items.size());
}

aura_v floats_to_vector(const std::vector<float>& values) {
    std::vector<aura_v> items;
    items.reserve(values.size());
    for (float value : values)
        items.push_back(g_host->make_float(static_cast<double>(value)));
    return g_host->make_vector(items.empty() ? nullptr : items.data(), items.size());
}

void l2_normalize(std::vector<float>& values) {
    double sum = 0.0;
    for (float value : values)
        sum += static_cast<double>(value) * static_cast<double>(value);
    if (sum <= 0.0)
        return;
    const float inv = static_cast<float>(1.0 / std::sqrt(sum));
    for (float& value : values)
        value *= inv;
}

const OutTensor& pick_hidden(const std::vector<OutTensor>& outs) {
    const OutTensor* named = nullptr;
    const OutTensor* rank3 = nullptr;
    const OutTensor* rank2 = nullptr;
    for (const OutTensor& out : outs) {
        if (out.name == "last_hidden_state" && out.shape.size() == 3)
            named = &out;
        if (out.shape.size() == 3 && rank3 == nullptr)
            rank3 = &out;
        if (out.shape.size() == 2 && rank2 == nullptr)
            rank2 = &out;
    }
    if (named != nullptr)
        return *named;
    if (rank3 != nullptr)
        return *rank3;
    if (rank2 != nullptr)
        return *rank2;
    fail("模型没有 float32 隐藏状态输出");
}

std::vector<float> pool_row(const OutTensor& hidden, const std::vector<int64_t>& mask, int64_t batch,
                            int64_t seq, Pool pooling, bool normalize) {
    if (hidden.shape.size() == 2) {
        if (hidden.shape.size() != 2 || hidden.shape[0] <= batch)
            fail("输出形状与输入不一致");
        const int64_t width = hidden.shape[1];
        const float* src = hidden.data.data() + batch * width;
        std::vector<float> values(src, src + width);
        if (normalize)
            l2_normalize(values);
        return values;
    }
    if (hidden.shape.size() != 3 || hidden.shape[0] <= batch || hidden.shape[1] != seq)
        fail("输出形状与输入不一致");
    const int64_t width = hidden.shape[2];
    std::vector<float> values(static_cast<size_t>(width), 0.f);
    if (pooling == Pool::Cls) {
        const float* src = hidden.data.data() + (batch * seq) * width;
        std::copy(src, src + width, values.begin());
    } else {
        std::vector<double> acc(static_cast<size_t>(width), 0.0);
        int64_t count = 0;
        for (int64_t t = 0; t < seq; ++t) {
            if (mask[static_cast<size_t>(batch * seq + t)] == 0)
                continue;
            ++count;
            const float* src = hidden.data.data() + (batch * seq + t) * width;
            for (int64_t d = 0; d < width; ++d)
                acc[static_cast<size_t>(d)] += static_cast<double>(src[d]);
        }
        if (count > 0) {
            for (int64_t d = 0; d < width; ++d)
                values[static_cast<size_t>(d)] =
                    static_cast<float>(acc[static_cast<size_t>(d)] / static_cast<double>(count));
        }
    }
    if (normalize)
        l2_normalize(values);
    return values;
}

std::vector<std::vector<float>> embed_texts(Embedder* emb, const std::vector<std::string>& texts) {
    if (texts.empty())
        return {};
    if (texts.size() > 64)
        fail("批次过大");
    std::vector<Encoded> encoded;
    encoded.reserve(texts.size());
    for (const std::string& text : texts)
        encoded.push_back(encode_text(emb->vocab, text, emb->max_length));
    const int64_t batch = static_cast<int64_t>(encoded.size());
    const int64_t seq = emb->max_length;
    std::vector<Meta> inputs;
    {
        std::shared_lock lock(emb->session.mu);
        if (emb->session.session == nullptr)
            fail("嵌入器已关闭");
        inputs = read_meta(emb->session.session, false);
    }
    std::vector<int64_t> buffer;
    std::vector<Feed> feeds;
    std::vector<int64_t> mask_flat;
    mask_flat.reserve(static_cast<size_t>(batch * seq));
    for (const Encoded& row : encoded)
        mask_flat.insert(mask_flat.end(), row.mask.begin(), row.mask.end());
    for (const Meta& input : inputs) {
        if (input.dtype != "i64")
            fail("模型输入不是 int64: " + input.name);
        const std::vector<int64_t> Encoded::* field = nullptr;
        if (input.name == "input_ids")
            field = &Encoded::ids;
        else if (input.name == "attention_mask")
            field = &Encoded::mask;
        else if (input.name == "token_type_ids")
            field = &Encoded::types;
        else
            fail("不认识的模型输入 " + input.name);
        Feed feed;
        feed.name = input.name;
        feed.f32 = false;
        feed.shape = {batch, seq};
        feed.offset = buffer.size();
        feed.count = static_cast<size_t>(batch * seq);
        for (const Encoded& row : encoded)
            buffer.insert(buffer.end(), (row.*field).begin(), (row.*field).end());
        feeds.push_back(std::move(feed));
    }
    std::vector<OutTensor> outs;
    {
        std::shared_lock lock(emb->session.mu);
        outs = run_locked(&emb->session, feeds, buffer, {});
    }
    const OutTensor& hidden = pick_hidden(outs);
    std::vector<std::vector<float>> vectors;
    vectors.reserve(texts.size());
    for (int64_t b = 0; b < batch; ++b)
        vectors.push_back(pool_row(hidden, mask_flat, b, seq, emb->pooling, emb->normalize));
    return vectors;
}

std::vector<std::string> split_batch(const std::vector<uint8_t>& blob) {
    std::vector<std::string> texts;
    size_t i = 0;
    while (i < blob.size()) {
        if (i + 4 > blob.size())
            fail("批次数据被截断");
        const uint32_t n = static_cast<uint32_t>(blob[i]) | (static_cast<uint32_t>(blob[i + 1]) << 8) |
                           (static_cast<uint32_t>(blob[i + 2]) << 16) |
                           (static_cast<uint32_t>(blob[i + 3]) << 24);
        i += 4;
        if (i + n > blob.size())
            fail("批次数据被截断");
        texts.emplace_back(reinterpret_cast<const char*>(blob.data() + i), n);
        i += n;
    }
    return texts;
}

int live_count() {
    State& s = state();
    std::lock_guard lock(s.mu);
    int n = 0;
    for (Session* session : s.sessions) {
        std::shared_lock session_lock(session->mu);
        if (session->session != nullptr)
            ++n;
    }
    return n;
}

aura_v guard_call(aura_v (*fn)(const aura_v*, size_t), const aura_v* args, size_t nargs) {
    try {
        return fn(args, nargs);
    } catch (const std::exception& ex) {
        if (g_host == nullptr || g_host->make_error == nullptr)
            return 0;
        return g_host->make_error(ex.what());
    } catch (...) {
        if (g_host == nullptr || g_host->make_error == nullptr)
            return 0;
        return g_host->make_error("aura-onnx: 内部错误");
    }
}

aura_v load_impl(const aura_v* args, size_t nargs) {
    if (nargs != 2)
        fail("load 需要路径和选项文本");
    const std::string path = host_string(args[0]);
    const std::string opt_text = host_string(args[1]);
    const auto kv = parse_kv(opt_text);
    for (const auto& [key, _] : kv) {
        if (key != "intra_threads" && key != "inter_threads" && key != "graph_opt")
            fail("未知选项 " + key);
    }
    auto* session = new Session();
    try {
        session->session = open_session(path, run_opts_from(kv));
    } catch (...) {
        delete session;
        throw;
    }
    track(session);
    return g_host->make_handle(session, finalize_session);
}

aura_v close_impl(const aura_v* args, size_t nargs) {
    if (nargs != 1)
        fail("close 需要会话句柄");
    Session* session = session_arg(args[0], true);
    release_session(session);
    return g_host->make_int(0);
}

aura_v inputs_impl(const aura_v* args, size_t nargs) {
    if (nargs != 1)
        fail("inputs 需要会话句柄");
    Session* session = session_arg(args[0], false);
    std::vector<Meta> metas;
    {
        std::shared_lock lock(session->mu);
        if (session->session == nullptr)
            fail("会话已关闭");
        metas = read_meta(session->session, false);
    }
    return meta_to_aura(metas);
}

aura_v outputs_impl(const aura_v* args, size_t nargs) {
    if (nargs != 1)
        fail("outputs 需要会话句柄");
    Session* session = session_arg(args[0], false);
    std::vector<Meta> metas;
    {
        std::shared_lock lock(session->mu);
        if (session->session == nullptr)
            fail("会话已关闭");
        metas = read_meta(session->session, true);
    }
    return meta_to_aura(metas);
}

aura_v run_impl(const aura_v* args, size_t nargs) {
    if (nargs != 4)
        fail("run 需要会话、描述、int64 缓冲区和 float32 缓冲区");
    Session* session = session_arg(args[0], false);
    const std::string spec = host_string(args[1]);
    const std::vector<uint8_t> i64_bytes = host_bytes(args[2]);
    const std::vector<uint8_t> f32_bytes = host_bytes(args[3]);
    const std::vector<Feed> feeds = parse_spec(spec);
    const std::vector<int64_t> i64 = unpack_i64(i64_bytes);
    const std::vector<float> f32 = unpack_f32(f32_bytes);
    std::vector<OutTensor> outs;
    {
        std::shared_lock lock(session->mu);
        outs = run_locked(session, feeds, i64, f32);
    }
    return outs_to_aura(outs);
}

aura_v vocab_load_impl(const aura_v* args, size_t nargs) {
    if (nargs != 1)
        fail("load-vocab 需要路径");
    const std::string path = host_string(args[0]);
    auto* box = new VocabBox();
    try {
        box->vocab = load_vocab_file(path);
    } catch (...) {
        delete box;
        throw;
    }
    return g_host->make_handle(box, finalize_vocab);
}

aura_v vocab_close_impl(const aura_v* args, size_t nargs) {
    if (nargs != 1)
        fail("close-vocab 需要词表句柄");
    VocabBox* box = vocab_arg(args[0], true);
    box->closed = true;
    return g_host->make_int(0);
}

aura_v encode_impl(const aura_v* args, size_t nargs) {
    if (nargs != 3)
        fail("encode 需要词表、文本和 max_length");
    if (!containers_ok())
        fail("需要带 make_vector 的 Aura");
    VocabBox* box = vocab_arg(args[0], false);
    const std::string text = host_string(args[1]);
    int64_t max_length = 0;
    if (g_host->as_int(args[2], &max_length) != 0)
        fail("max_length 必须是整数");
    const Encoded encoded = encode_text(box->vocab, text, static_cast<int>(max_length));
    aura_v ids = ints_to_vector(encoded.ids);
    aura_v mask = ints_to_vector(encoded.mask);
    aura_v types = ints_to_vector(encoded.types);
    aura_v items[3] = {ids, mask, types};
    return g_host->make_vector(items, 3);
}

aura_v embedder_new_impl(const aura_v* args, size_t nargs) {
    if (nargs != 1)
        fail("make-embedder 需要选项文本");
    const std::string text = host_string(args[0]);
    const auto kv = parse_kv(text);
    for (const auto& [key, _] : kv) {
        if (key != "model" && key != "vocab" && key != "max_length" && key != "pooling" &&
            key != "normalize" && key != "intra_threads" && key != "inter_threads" && key != "graph_opt")
            fail("未知选项 " + key);
    }
    const auto model = kv.find("model");
    const auto vocab_path = kv.find("vocab");
    if (model == kv.end() || model->second.empty())
        fail("缺少选项 model");
    if (vocab_path == kv.end() || vocab_path->second.empty())
        fail("缺少选项 vocab");
    int max_length = 512;
    if (const auto it = kv.find("max_length"); it != kv.end())
        max_length = parse_int(it->second, "max_length");
    Pool pooling = Pool::Cls;
    if (const auto it = kv.find("pooling"); it != kv.end()) {
        if (it->second == "cls")
            pooling = Pool::Cls;
        else if (it->second == "mean")
            pooling = Pool::Mean;
        else
            fail("pooling 必须是 cls 或 mean");
    }
    bool normalize = true;
    if (const auto it = kv.find("normalize"); it != kv.end()) {
        if (it->second == "1" || it->second == "true")
            normalize = true;
        else if (it->second == "0" || it->second == "false")
            normalize = false;
        else
            fail("normalize 必须是布尔值");
    }
    auto* emb = new Embedder();
    emb->session.head.kind = Kind::Session;
    emb->max_length = max_length;
    emb->pooling = pooling;
    emb->normalize = normalize;
    try {
        emb->vocab = load_vocab_file(vocab_path->second);
        emb->session.session = open_session(model->second, run_opts_from(kv));
    } catch (...) {
        delete emb;
        throw;
    }
    track(&emb->session);
    return g_host->make_handle(emb, finalize_embedder);
}

aura_v embed_impl(const aura_v* args, size_t nargs) {
    if (nargs != 2)
        fail("embed 需要嵌入器和文本");
    if (!containers_ok())
        fail("需要带 make_vector 的 Aura");
    Embedder* emb = embedder_arg(args[0], false);
    const std::string text = host_string(args[1]);
    const std::vector<std::vector<float>> vectors = embed_texts(emb, {text});
    return floats_to_vector(vectors.at(0));
}

aura_v embed_batch_impl(const aura_v* args, size_t nargs) {
    if (nargs != 2)
        fail("embed-batch 需要嵌入器和文本批次");
    if (!containers_ok())
        fail("需要带 make_vector / make_list 的 Aura");
    Embedder* emb = embedder_arg(args[0], false);
    const std::vector<uint8_t> blob = host_bytes(args[1]);
    const std::vector<std::string> texts = split_batch(blob);
    const std::vector<std::vector<float>> vectors = embed_texts(emb, texts);
    std::vector<aura_v> rows;
    rows.reserve(vectors.size());
    for (const std::vector<float>& values : vectors)
        rows.push_back(floats_to_vector(values));
    return g_host->make_list(rows.empty() ? nullptr : rows.data(), rows.size());
}

aura_v embedder_close_impl(const aura_v* args, size_t nargs) {
    if (nargs != 1)
        fail("close-embedder 需要嵌入器句柄");
    Embedder* emb = embedder_arg(args[0], true);
    emb->closed = true;
    release_session(&emb->session);
    return g_host->make_int(0);
}

aura_v live_impl(const aura_v*, size_t nargs) {
    if (nargs != 0)
        fail("live 不接受参数");
    return g_host->make_int(live_count());
}

aura_v prim_load(const aura_v* args, size_t nargs) { return guard_call(load_impl, args, nargs); }
aura_v prim_close(const aura_v* args, size_t nargs) { return guard_call(close_impl, args, nargs); }
aura_v prim_inputs(const aura_v* args, size_t nargs) { return guard_call(inputs_impl, args, nargs); }
aura_v prim_outputs(const aura_v* args, size_t nargs) { return guard_call(outputs_impl, args, nargs); }
aura_v prim_run(const aura_v* args, size_t nargs) { return guard_call(run_impl, args, nargs); }
aura_v prim_vocab_load(const aura_v* args, size_t nargs) { return guard_call(vocab_load_impl, args, nargs); }
aura_v prim_vocab_close(const aura_v* args, size_t nargs) { return guard_call(vocab_close_impl, args, nargs); }
aura_v prim_encode(const aura_v* args, size_t nargs) { return guard_call(encode_impl, args, nargs); }
aura_v prim_embedder_new(const aura_v* args, size_t nargs) {
    return guard_call(embedder_new_impl, args, nargs);
}
aura_v prim_embed(const aura_v* args, size_t nargs) { return guard_call(embed_impl, args, nargs); }
aura_v prim_embed_batch(const aura_v* args, size_t nargs) { return guard_call(embed_batch_impl, args, nargs); }
aura_v prim_embedder_close(const aura_v* args, size_t nargs) {
    return guard_call(embedder_close_impl, args, nargs);
}
aura_v prim_live(const aura_v* args, size_t nargs) { return guard_call(live_impl, args, nargs); }

void publish(void (*reg)(const aura_prim_desc*), const char* name, const char* sig, uint32_t effects,
             uint32_t flags, aura_v (*fn)(const aura_v*, size_t)) {
    aura_prim_desc desc;
    desc.name = name;
    desc.sig = sig;
    desc.effects = effects;
    desc.flags = flags;
    desc.fn = fn;
    reg(&desc);
}

}  // namespace

extern "C" int aura_ext_init(const aura_host_api* host, void (*reg)(const aura_prim_desc*)) {
    if (host == nullptr || reg == nullptr || host->make_error == nullptr || host->make_int == nullptr ||
        host->make_handle == nullptr || host->handle_ptr == nullptr || host->string_data == nullptr ||
        host->as_int == nullptr || host->bytes_view == nullptr)
        return 1;
    g_host = host;
    const uint32_t blocking = AURA_EXT_BLOCKING;
    const uint32_t io = AURA_EXT_EFFECT_IO_READ;
    publish(reg, "load", "(String String) -> Handle", io, blocking, prim_load);
    publish(reg, "close", "(Handle) -> Int", 0, blocking, prim_close);
    publish(reg, "inputs", "(Handle) -> List", 0, 0, prim_inputs);
    publish(reg, "outputs", "(Handle) -> List", 0, 0, prim_outputs);
    publish(reg, "run", "(Handle String Bytes Bytes) -> List", 0, blocking, prim_run);
    publish(reg, "vocab_load", "(String) -> Handle", io, blocking, prim_vocab_load);
    publish(reg, "vocab_close", "(Handle) -> Int", 0, 0, prim_vocab_close);
    publish(reg, "encode", "(Handle String Int) -> Vector", 0, blocking, prim_encode);
    publish(reg, "embedder_new", "(String) -> Handle", io, blocking, prim_embedder_new);
    publish(reg, "embed", "(Handle String) -> Vector", 0, blocking, prim_embed);
    publish(reg, "embed_batch", "(Handle Bytes) -> List", 0, blocking, prim_embed_batch);
    publish(reg, "embedder_close", "(Handle) -> Int", 0, blocking, prim_embedder_close);
    publish(reg, "live", "() -> Int", 0, 0, prim_live);
    return 0;
}
