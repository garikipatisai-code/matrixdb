#pragma once
// http_server.hpp — bounded HTTP/1.1 core for M12 T1a (hand-rolled, zero deps, C++17).
// Thin adapter over CPUMockEngine: a loopback-only accept loop, a bounded request reader, and a
// minimal JSON reader/writer. Opt-in via matrixdbd --http; the default TCP server is unchanged.
// See docs/plans/m12-http.md (T1a). No chunked encoding, no TLS (both deferred).
#include "server.hpp"          // CPUMockEngine + EngineStats (compute_mock.cpp included once via #pragma once)
#include "tiered_column.hpp"   // M12 T1b: TieredColumn / VectorColumn / DictStringColumn (load_raw targets)
#include "wal.hpp"             // M12 T1b: per-table WAL (GROUP_COMMIT)
#if defined(MATRIX_USE_CUDA)
#include "compactor.hpp"       // M12 T1b: on-demand Compactor (nvcc-only; wal=nullptr, never started here)
#endif
#include <sys/socket.h>
#include <sys/time.h>          // struct timeval (SO_RCVTIMEO/SO_SNDTIMEO)
#include <netinet/in.h>
#include <netinet/tcp.h>       // TCP_NODELAY
#include <unistd.h>
#include <sys/stat.h>          // M15: mkdir for persistence roots
#include <fcntl.h>             // M15: open/O_DIRECTORY for atomic writes
#include <dirent.h>            // M15: (best-effort directory handling)
#include <cerrno>              // M15: errno/EEXIST
#include <thread>
#include <mutex>
#include <atomic>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <string>
#include <cstring>
#include <cstdio>
#include <cctype>
#include <cstdlib>
#include <functional>
#include <chrono>          // M12 T1c: gpu_ms timing
#include <sys/stat.h>      // B6: mkdir -p for per-table WAL dirs
#include <sys/types.h>
#include <algorithm>       // M12 T1c: sort hits
#include <cmath>           // F1: isfinite/floor hardening
#include <future>          // M18: micro-batch promises
#include <condition_variable> // M18: micro-batch leader wait

// ============================== Minimal JSON ==============================

struct JVal {
    enum T { NUL, NUM, STR, BOOL, ARR, OBJ } t = NUL;
    double num = 0;
    bool   b   = false;
    std::string s;
    std::vector<JVal> a;
    std::vector<std::pair<std::string, JVal>> o;
};

namespace jdetail {

struct Parser {
    const char* p;
    const char* e;
    bool ok = true;

    void ws() { while (p < e && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p; }

    bool val(JVal& v, int d) {
        if (d > 16) { ok = false; return false; }      // recursion depth cap
        ws();
        if (p >= e) { ok = false; return false; }
        const char c = *p;
        if (c == '{') return obj(v, d);
        if (c == '[') return arr(v, d);
        if (c == '"') { v.t = JVal::STR; return str(v.s); }
        if (c == 't' || c == 'f') return boolean(v);
        if (c == 'n') {
            if (e - p >= 4 && std::strncmp(p, "null", 4) == 0) { p += 4; v.t = JVal::NUL; return true; }
            ok = false; return false;
        }
        return num(v);
    }

    bool obj(JVal& v, int d) {
        v.t = JVal::OBJ; ++p; ws();
        if (p < e && *p == '}') { ++p; return true; }
        while (true) {
            ws();
            JVal k;
            if (!val(k, d + 1) || k.t != JVal::STR) { ok = false; return false; }
            ws();
            if (p >= e || *p != ':') { ok = false; return false; }
            ++p;
            JVal mv;
            if (!val(mv, d + 1)) { ok = false; return false; }
            v.o.emplace_back(std::move(k.s), std::move(mv));
            ws();
            if (p >= e) { ok = false; return false; }
            if (*p == ',') { ++p; continue; }
            if (*p == '}') { ++p; return true; }
            ok = false; return false;
        }
    }

    bool arr(JVal& v, int d) {
        v.t = JVal::ARR; ++p; ws();
        if (p < e && *p == ']') { ++p; return true; }
        while (true) {
            JVal mv;
            if (!val(mv, d + 1)) { ok = false; return false; }
            v.a.push_back(std::move(mv));
            ws();
            if (p >= e) { ok = false; return false; }
            if (*p == ',') { ++p; continue; }
            if (*p == ']') { ++p; return true; }
            ok = false; return false;
        }
    }

    bool str(std::string& out) {
        ++p;                                            // opening quote
        while (p < e) {
            const char c = *p++;
            if (c == '"') return true;
            if (c == '\\') {
                if (p >= e) { ok = false; return false; }
                const char esc = *p++;
                switch (esc) {
                    case '"':  out += '"';  break;
                    case '\\': out += '\\'; break;
                    case '/':  out += '/';  break;
                    case 'b':  out += '\b'; break;
                    case 'f':  out += '\f'; break;
                    case 'n':  out += '\n'; break;
                    case 'r':  out += '\r'; break;
                    case 't':  out += '\t'; break;
                    case 'u': {
                        if (e - p < 4) { ok = false; return false; }
                        unsigned cp = 0;
                        for (int i = 0; i < 4; ++i) {
                            const char h = *p++; cp <<= 4;
                            if      (h >= '0' && h <= '9') cp |= (unsigned)(h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= (unsigned)(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= (unsigned)(h - 'A' + 10);
                            else { ok = false; return false; }
                        }
                        // encode BMP code point as UTF-8 (surrogate pairs not combined — basic support)
                        if      (cp < 0x80)  out += (char)cp;
                        else if (cp < 0x800) { out += (char)(0xC0 | (cp >> 6)); out += (char)(0x80 | (cp & 0x3F)); }
                        else { out += (char)(0xE0 | (cp >> 12)); out += (char)(0x80 | ((cp >> 6) & 0x3F)); out += (char)(0x80 | (cp & 0x3F)); }
                        break;
                    }
                    default: ok = false; return false;
                }
            } else {
                out += c;
            }
        }
        ok = false; return false;                        // unterminated string
    }

    bool boolean(JVal& v) {
        if (e - p >= 4 && std::strncmp(p, "true", 4) == 0)  { p += 4; v.t = JVal::BOOL; v.b = true;  return true; }
        if (e - p >= 5 && std::strncmp(p, "false", 5) == 0) { p += 5; v.t = JVal::BOOL; v.b = false; return true; }
        ok = false; return false;
    }

    bool num(JVal& v) {
        const char* st = p;
        char* endp = nullptr;
        const double d = std::strtod(st, &endp);
        if (endp == st) { ok = false; return false; }
        p = endp;
        if (p > e) { ok = false; return false; }
        v.t = JVal::NUM; v.num = d; return true;
    }
};

} // namespace jdetail

// Parse a JSON document of length n. Returns false on any malformed input (trailing garbage,
// over-deep nesting, bad escape, empty). `s` must be readable for n bytes (a NUL at s[n] is assumed
// by strtod, which std::string guarantees).
inline bool jparse(const char* s, size_t n, JVal& out) {
    jdetail::Parser ps{ s, s + n };
    JVal tmp;
    if (!ps.val(tmp, 0) || !ps.ok) return false;
    ps.ws();
    if (ps.p != ps.e) return false;                     // trailing garbage
    out = std::move(tmp);
    return true;
}

inline void jdump_str(std::string& o, const std::string& s) {
    o += '"';
    for (const char c : s) {
        switch (c) {
            case '"':  o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n";  break;
            case '\r': o += "\\r";  break;
            case '\t': o += "\\t";  break;
            case '\b': o += "\\b";  break;
            case '\f': o += "\\f";  break;
            default:
                if ((unsigned char)c < 0x20) { char b[8]; std::snprintf(b, sizeof(b), "\\u%04x", (unsigned char)c); o += b; }
                else o += c;
        }
    }
    o += '"';
}

inline std::string jdump(const JVal& v) {
    std::string o;
    switch (v.t) {
        case JVal::NUL:  o += "null"; break;
        case JVal::NUM:  { char b[64]; std::snprintf(b, sizeof(b), "%g", v.num); o += b; break; }
        case JVal::BOOL: o += v.b ? "true" : "false"; break;
        case JVal::STR:  jdump_str(o, v.s); break;
        case JVal::ARR:
            o += '[';
            for (size_t i = 0; i < v.a.size(); ++i) { if (i) o += ','; o += jdump(v.a[i]); }
            o += ']';
            break;
        case JVal::OBJ:
            o += '{';
            for (size_t i = 0; i < v.o.size(); ++i) { if (i) o += ','; jdump_str(o, v.o[i].first); o += ':'; o += jdump(v.o[i].second); }
            o += '}';
            break;
    }
    return o;
}

// ============================== HTTP/1.1 core ==============================

struct Req {
    std::string method;
    std::string path;
    std::string body;
    std::string version;   // "HTTP/1.1" or "HTTP/1.0"
    std::string authorization;   // raw Authorization header value (e.g. "Bearer <key>")
    bool keep_alive = false;
};

// Safe suffix match: true iff `s` ends with `suffix` (bounds-checked, no off-by-one).
inline bool ends_with(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() &&
           s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

// Bounded request reader. Returns 0 on success (req filled), else the HTTP status to answer with.
// Caps: request line <= 8 KiB, <= 64 headers, header block <= 32 KiB, JSON body <= 1 MiB.
// Rejects Transfer-Encoding / Content-Encoding (400) and Expect (417); POST/PUT require Content-Length.
// `buf` is a carry-over buffer across keep-alive iterations: on success any bytes beyond the
// request body remain in `buf` (pipelined bytes). Caller closes after response when `buf` non-empty
// to reject pipelining (brief: process at most when buffer exactly consumed).
inline int http_read_request(int fd, Req& req, std::string& buf) {
    const size_t kHeaderCap = 32u * 1024u;
    const size_t kLineCap   = 8u * 1024u;
    const long long kJsonCap = 1024LL * 1024LL;                 // 1 MiB JSON body cap
    const long long kRawCap  = 1024LL * 1024LL * 1024LL;        // 1 GiB raw cap (M12 T1b load_raw)

    char tmp[4096];
    size_t hdr_end = std::string::npos;
    while (true) {
        if (buf.size() > kHeaderCap) return 431;
        hdr_end = buf.find("\r\n\r\n");
        if (hdr_end != std::string::npos) break;
        const int n = (int)::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return buf.empty() ? -1 : 400;   // -1 = idle close/timeout, no bytes read
        buf.append(tmp, (size_t)n);
        if (buf.size() > kHeaderCap) return 431;
    }
    const std::string head = buf.substr(0, hdr_end);
    std::string rest       = buf.substr(hdr_end + 4);

    // split head into CRLF-separated lines
    std::vector<std::string> lines;
    size_t s = 0;
    while (s < head.size()) {
        const size_t e = head.find("\r\n", s);
        if (e == std::string::npos) { lines.push_back(head.substr(s)); break; }
        lines.push_back(head.substr(s, e - s));
        s = e + 2;
    }
    if (lines.empty()) return 400;

    // request line
    const std::string& rl = lines[0];
    if (rl.size() > kLineCap) return 400;
    const size_t sp1 = rl.find(' ');
    if (sp1 == std::string::npos) return 400;
    const size_t sp2 = rl.find(' ', sp1 + 1);
    if (sp2 == std::string::npos) return 400;
    req.method = rl.substr(0, sp1);
    req.path   = rl.substr(sp1 + 1, sp2 - sp1 - 1);
    req.version = rl.substr(sp2 + 1);
    if (req.version != "HTTP/1.1" && req.version != "HTTP/1.0") return 400;

    // headers
    if (lines.size() - 1 > 64) return 400;
    bool te = false, ce = false, expect = false;
    long long content_length = -1;
    std::string conn_hdr;
    for (size_t i = 1; i < lines.size(); ++i) {
        const std::string& h = lines[i];
        const size_t c = h.find(':');
        if (c == std::string::npos) return 400;
        std::string name = h.substr(0, c);
        std::string val  = h.substr(c + 1);
        const size_t vs = val.find_first_not_of(" \t");
        val = (vs == std::string::npos) ? std::string() : val.substr(vs);
        // trim trailing OWS
        while (!val.empty() && (val.back() == ' ' || val.back() == '\t')) val.pop_back();
        for (char& ch : name) ch = (char)std::tolower((unsigned char)ch);
        if      (name == "transfer-encoding") te = true;
        else if (name == "content-encoding")  ce = true;
        else if (name == "expect")            expect = true;
        else if (name == "content-length")    content_length = std::atoll(val.c_str());
        else if (name == "connection")        conn_hdr = val;
        else if (name == "authorization")     req.authorization = val;
    }
    if (te || ce) return 400;
    if (expect)   return 417;

    // keep-alive: HTTP/1.1 defaults on unless Connection: close; HTTP/1.0 defaults off unless keep-alive.
    std::string conn_l = conn_hdr;
    for (char& ch : conn_l) ch = (char)std::tolower((unsigned char)ch);
    if (req.version == "HTTP/1.1") req.keep_alive = (conn_l != "close");
    else                           req.keep_alive = (conn_l == "keep-alive");

    // body (POST/PUT require Content-Length; capped). The load_raw route carries a
    // 1 GiB raw envelope, so its cap is raw+json; search_batch carries B<=128 queries
    // (worst case ~1.6MB) so 4MiB+json overhead; every other route stays at 1 MiB JSON.
    if (req.method == "POST" || req.method == "PUT") {
        if (content_length < 0) return 400;
        const bool load_raw = ends_with(req.path, "/load_raw");
        const bool load_chunk = ends_with(req.path, "/load_chunk");
        const bool search_batch = ends_with(req.path, "/search_batch");
        const long long cap = load_raw ? (kRawCap + kJsonCap + 8)
                            : load_chunk ? (kRawCap + kJsonCap + 8)
                            : search_batch ? (4LL * 1024LL * 1024LL + kJsonCap + 8)
                            : kJsonCap;
        if (content_length > cap) return 413;
        std::string body = rest;
        while ((long long)body.size() < content_length) {
            const int n = (int)::recv(fd, tmp, sizeof(tmp), 0);
            if (n <= 0) return 400;
            body.append(tmp, (size_t)n);
        }
        req.body = body.substr(0, (size_t)content_length);
        // leave any pipelined bytes beyond the body in buf for caller to detect/reject
        buf = body.substr((size_t)content_length);
    } else {
        // no body: any bytes after header are pipelined (reject by leaving in buf)
        req.body.clear();
        buf = std::move(rest);
    }
    return 0;
}

inline std::string http_reason(int code) {
    switch (code) {
        case 200: return "OK";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 413: return "Payload Too Large";
        case 417: return "Expectation Failed";
        case 431: return "Request Header Fields Too Large";
        default:  return "Error";
    }
}

inline std::string http_response(int code, const std::string& body, bool keep_alive = false) {
    char hdr[256];
    std::snprintf(hdr, sizeof(hdr),
                  "HTTP/1.1 %d %s\r\nContent-Type: application/json\r\nContent-Length: %zu\r\nConnection: %s\r\n\r\n",
                  code, http_reason(code).c_str(), body.size(),
                  keep_alive ? "keep-alive" : "close");
    return std::string(hdr) + body;
}

// M12 T1b: a loaded table — columnar payloads resident in VRAM (no commit).
// meta: u32/i64/f64 TieredColumns (HOST). dicts: DictStringColumn (codes migrated to DEVICE).
// vecs: VectorColumn (fp32/fp16/int8, migrated to DEVICE). Per u32 meta column: a WAL
// (GROUP_COMMIT, only when a wal_dir is configured) + an on-demand Compactor (never started).
struct M12Table {
    struct MetaWal {
        std::unique_ptr<WAL> wal;                 // null when no wal_dir configured
        uint32_t col_idx = 0;                     // descriptor index (0-based across meta+dict cols)
#if defined(MATRIX_USE_CUDA)
        std::unique_ptr<Compactor> comp;          // created, NOT started (on-demand compact_once)
#endif
    };
    std::mutex mu;
    uint64_t rows = 0;
    std::unordered_map<std::string, std::unique_ptr<TieredColumn>> meta;
    std::unordered_map<std::string, std::unique_ptr<DictStringColumn>> dicts;
    std::unordered_map<std::string, std::unique_ptr<VectorColumn>> vecs;
    std::unordered_map<std::string, std::string> vec_metric;   // M15E: per-vec "dot"|"cosine"
    std::unordered_map<std::string, std::unique_ptr<MetaWal>> meta_wal;
    std::vector<uint8_t> tombstones;   // M15B: 1=deleted row (live delete bitmap)
    // M18 IVF-Flat (additive). Centroids/ids/offsets live on DEVICE.
    bool ivf_built = false;
    int ivf_nlist = 0;
    int ivf_dim = 0;
    void *ivf_centroids_d = nullptr;   // float[nlist*dim]
    uint32_t *ivf_ids_d = nullptr;     // row ids sorted by cluster, [rows]
    uint32_t *ivf_off_d = nullptr;     // cluster offsets, [nlist+1]
    // M18.5: streaming load contract (total_rows required for appends).
    bool load_has_total_rows = false;
    uint64_t load_total_rows = 0;
};

#if defined(MATRIX_USE_CUDA)
#include <cublas_v2.h>

// ---- M18 IVF (k-means + inverted lists) ----
__global__ void ivf_argmin_kernel(const float* scores, const float* xnrm, const float* cnrm,
                                  int S, int N, uint32_t* assign) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= S) return;
    float best = 1e30f;
    uint32_t bestj = 0;
    float xr = xnrm[r];
    const float* row = scores + (size_t)r * N;
    for (int j = 0; j < N; ++j) {
        float d = xr - 2.0f * row[j] + cnrm[j];
        if (d < best) { best = d; bestj = (uint32_t)j; }
    }
    assign[r] = bestj;
}

__global__ void ivf_accum_kernel(const float* samp, const uint32_t* assign, int S, int D,
                                 float* sums, uint32_t* counts) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= S) return;
    uint32_t j = assign[r];
    atomicAdd(counts + j, 1u);
    const float* src = samp + (size_t)r * D;
    float* dst = sums + (size_t)j * D;
    for (int d = 0; d < D; ++d) {
        atomicAdd(dst + d, src[d]);
    }
}

__global__ void ivf_finalize_kernel(float* cent, const float* sums, const uint32_t* counts,
                                    int N, int D) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= N) return;
    uint32_t c = counts[j];
    float* dst = cent + (size_t)j * D;
    const float* src = sums + (size_t)j * D;
    if (c > 0) {
        float inv = 1.0f / (float)c;
        double acc = 0.0;
        for (int d = 0; d < D; ++d) {
            float v = src[d] * inv;
            dst[d] = v;
            acc += (double)v * (double)v;
        }
        float norm = sqrtf((float)acc);
        if (norm > 0.0f) {
            float ninv = 1.0f / norm;
            for (int d = 0; d < D; ++d) dst[d] *= ninv;
        }
    }
    // else keep existing centroid
}

__global__ void ivf_normalize_kernel(float* cent, int N, int D) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= N) return;
    float* dst = cent + (size_t)j * D;
    double acc = 0.0;
    for (int d = 0; d < D; ++d) {
        double v = dst[d];
        acc += v * v;
    }
    float norm = sqrtf((float)acc);
    if (norm > 0.0f) {
        float inv = 1.0f / norm;
        for (int d = 0; d < D; ++d) dst[d] *= inv;
    }
}

// M18.5: per-row squared L2 norm (one thread per row).
__global__ void m18_rownorm_kernel(const float* x, int rows, int D, float* out) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float* p = x + (size_t)r * D;
    double acc = 0.0;
    for (int d = 0; d < D; ++d) { double v = (double)p[d]; acc += v * v; }
    out[r] = (float)acc;
}

// M18.5: dequantize a contiguous slice of rows from device storage to FP32 scratch.
// dtype: 0=FP32, 1=FP16, 2=INT8. Only the matching src pointer is read.
__global__ void m18_dequant_rows_to_fp32(const float* src_fp32, const __half* src_fp16,
                                         const int8_t* src_i8, const float* scales,
                                         int dtype, float* dst, int D, int nrows, int src_row_base) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = nrows * D;
    if (idx >= total) return;
    int r = idx / D;
    int d = idx % D;
    size_t si = (size_t)(src_row_base + r) * D + (size_t)d;
    if (dtype == 0) {
        dst[idx] = src_fp32[si];
    } else if (dtype == 1) {
        dst[idx] = __half2float(src_fp16[si]);
    } else {
        float sc = scales ? scales[src_row_base + r] : 1.0f;
        dst[idx] = sc * (float)src_i8[si];
    }
}

bool m18_build_ivf(M12Table& t, int nlist, std::string& err) {
    // free existing IVF bufs first
    if (t.ivf_centroids_d) { cudaFree(t.ivf_centroids_d); t.ivf_centroids_d = nullptr; }
    if (t.ivf_ids_d)       { cudaFree(t.ivf_ids_d);       t.ivf_ids_d = nullptr; }
    if (t.ivf_off_d)       { cudaFree(t.ivf_off_d);       t.ivf_off_d = nullptr; }
    t.ivf_built = false;
    t.ivf_nlist = 0;
    t.ivf_dim = 0;

    auto it = t.vecs.find("v");
    if (it == t.vecs.end() || !it->second) { err = "m18_build_ivf: missing vecs[\"v\"]"; return false; }
    VectorColumn* vc = it->second.get();
    auto dt = vc->dtype();
    if (dt != VectorColumn::DType::FP32 && dt != VectorColumn::DType::FP16 && dt != VectorColumn::DType::INT8) { err = "m18_build_ivf: unsupported dtype"; return false; }
    if (vc->tier() != MemorySpace::DEVICE) vc->migrate_to(MemorySpace::DEVICE);
    int D = (int)vc->dim();
    int rows = (int)vc->rows();
    if (D <= 0 || rows <= 0) { err = "m18_build_ivf: empty table"; return false; }
    if (nlist <= 0) { err = "m18_build_ivf: nlist must be > 0"; return false; }
    const float*  src_fp32 = (dt == VectorColumn::DType::FP32) ? vc->device_ptr() : nullptr;
    const __half* src_fp16 = (dt == VectorColumn::DType::FP16) ? static_cast<const __half*>(vc->device_fp16()) : nullptr;
    const int8_t* src_i8   = (dt == VectorColumn::DType::INT8) ? static_cast<const int8_t*>(vc->device_int8()) : nullptr;
    const float*  src_sc   = (dt == VectorColumn::DType::INT8) ? vc->scale() : nullptr;
    if (dt == VectorColumn::DType::FP32 && !src_fp32) { err = "m18_build_ivf: device_ptr null"; return false; }
    if (dt == VectorColumn::DType::FP16 && !src_fp16) { err = "m18_build_ivf: device_fp16 null"; return false; }
    if (dt == VectorColumn::DType::INT8 && (!src_i8 || !src_sc)) { err = "m18_build_ivf: device_int8 null"; return false; }
    int dtype_i = (dt == VectorColumn::DType::FP32) ? 0 : (dt == VectorColumn::DType::FP16 ? 1 : 2);

    int N = std::min(nlist, rows);
    int S = std::min(rows, 64 * N);
    if (S > 262144) S = 262144;
    if (S < N) N = S;
    // 16384 rows * D*4 bytes scratch (~50MB at D=768) — fits P2200 5GB shared with resident Ollama; L4 may raise.
    const int batch = 16384;
    int scratch_rows = std::max(S, std::min(batch, rows));

    // scratch device pointers (reusable)
    float *batch_d = nullptr, *cent_d = nullptr, *scores_d = nullptr, *xnrm_d = nullptr, *cnrm_d = nullptr;
    float *sums_d = nullptr;
    uint32_t *assign_d = nullptr, *counts_d = nullptr;
    uint32_t *ids_d = nullptr, *off_d = nullptr;
    cublasHandle_t handle = nullptr;
    bool cublas_ok = false;
    std::vector<uint32_t> h_assign;

    auto cleanup = [&]() {
        if (batch_d) cudaFree(batch_d);
        if (cent_d) cudaFree(cent_d);
        if (scores_d) cudaFree(scores_d);
        if (xnrm_d) cudaFree(xnrm_d);
        if (cnrm_d) cudaFree(cnrm_d);
        if (sums_d) cudaFree(sums_d);
        if (assign_d) cudaFree(assign_d);
        if (counts_d) cudaFree(counts_d);
        if (ids_d) cudaFree(ids_d);
        if (off_d) cudaFree(off_d);
        if (cublas_ok) cublasDestroy(handle);
    };

#define M18_CKCUDA(call) do { cudaError_t _e = (call); if (_e != cudaSuccess) { err = std::string("cuda: ") + cudaGetErrorString(_e); cleanup(); return false; } } while(0)
#define M18_CKBLAS(call) do { cublasStatus_t _s = (call); if (_s != CUBLAS_STATUS_SUCCESS) { err = std::string("cublas: ") + std::to_string((int)_s); cleanup(); return false; } } while(0)

    // allocate scratch/centroids/scores/norms
    M18_CKCUDA(cudaMalloc(&batch_d, (size_t)scratch_rows * D * sizeof(float)));
    M18_CKCUDA(cudaMalloc(&cent_d, (size_t)N * D * sizeof(float)));
    M18_CKCUDA(cudaMalloc(&scores_d, (size_t)scratch_rows * N * sizeof(float)));
    M18_CKCUDA(cudaMalloc(&xnrm_d, (size_t)scratch_rows * sizeof(float)));
    M18_CKCUDA(cudaMalloc(&cnrm_d, (size_t)N * sizeof(float)));
    M18_CKCUDA(cudaMalloc(&assign_d, (size_t)scratch_rows * sizeof(uint32_t)));
    M18_CKCUDA(cudaMalloc(&sums_d, (size_t)N * D * sizeof(float)));
    M18_CKCUDA(cudaMalloc(&counts_d, (size_t)N * sizeof(uint32_t)));

    // sample: STRIDED gather over full rows (step = rows/S) so ordered/clustered
    // tables cover all regions (contiguous first-S missed late clusters -> 0.73 recall).
    // Host-side one-row D2H + dequant to avoid materializing full FP32 on device;
    // total D2H = S*D*elem_bytes (<= ~50MB FP16, 16384 tiny transfers, one-time build).
    {
        std::vector<float> h_samp((size_t)S * (size_t)D);
        if (dtype_i == 0) {
            std::vector<float> h_row((size_t)D);
            for (int j = 0; j < S; ++j) {
                int src_row = (int)((size_t)j * (size_t)rows / (size_t)S);
                M18_CKCUDA(cudaMemcpy(h_row.data(), src_fp32 + (size_t)src_row * D,
                                      (size_t)D * sizeof(float), cudaMemcpyDeviceToHost));
                std::memcpy(h_samp.data() + (size_t)j * D, h_row.data(), (size_t)D * sizeof(float));
            }
        } else if (dtype_i == 1) {
            std::vector<__half> h_row((size_t)D);
            for (int j = 0; j < S; ++j) {
                int src_row = (int)((size_t)j * (size_t)rows / (size_t)S);
                M18_CKCUDA(cudaMemcpy(h_row.data(), src_fp16 + (size_t)src_row * D,
                                      (size_t)D * sizeof(__half), cudaMemcpyDeviceToHost));
                float* dst = h_samp.data() + (size_t)j * D;
                for (int d = 0; d < D; ++d) dst[d] = __half2float(h_row[(size_t)d]);
            }
        } else { // INT8
            std::vector<int8_t> h_row((size_t)D);
            for (int j = 0; j < S; ++j) {
                int src_row = (int)((size_t)j * (size_t)rows / (size_t)S);
                M18_CKCUDA(cudaMemcpy(h_row.data(), src_i8 + (size_t)src_row * D,
                                      (size_t)D * sizeof(int8_t), cudaMemcpyDeviceToHost));
                float sc = 1.0f;
                M18_CKCUDA(cudaMemcpy(&sc, src_sc + src_row, sizeof(float), cudaMemcpyDeviceToHost));
                float* dst = h_samp.data() + (size_t)j * D;
                for (int d = 0; d < D; ++d) dst[d] = sc * (float)h_row[(size_t)d];
            }
        }
        M18_CKCUDA(cudaMemcpy(batch_d, h_samp.data(), (size_t)S * (size_t)D * sizeof(float), cudaMemcpyHostToDevice));
    }
    // init centroids = strided rows from scratch (device-to-device)
    for (int j = 0; j < N; ++j) {
        size_t src_row = (size_t)j * (size_t)S / (size_t)N;
        M18_CKCUDA(cudaMemcpy(cent_d + (size_t)j * D,
                              batch_d + src_row * D,
                              (size_t)D * sizeof(float), cudaMemcpyDeviceToDevice));
    }
    {
        int tpb = 256;
        int blocksN = (N + tpb - 1) / tpb;
        ivf_normalize_kernel<<<blocksN, tpb>>>(cent_d, N, D);
        M18_CKCUDA(cudaGetLastError());
    }

    // precompute sample norms on GPU
    {
        int tpb = 256;
        int blocks = (S + tpb - 1) / tpb;
        m18_rownorm_kernel<<<blocks, tpb>>>(batch_d, S, D, xnrm_d);
        M18_CKCUDA(cudaGetLastError());
    }

    M18_CKBLAS(cublasCreate(&handle));
    cublas_ok = true;

    const float alpha = 1.0f;
    const float beta0 = 0.0f;

    for (int iter = 0; iter < 10; ++iter) {
        // centroid norms on GPU
        {
            int tpb = 256;
            int blocksN = (N + tpb - 1) / tpb;
            m18_rownorm_kernel<<<blocksN, tpb>>>(cent_d, N, D, cnrm_d);
            M18_CKCUDA(cudaGetLastError());
        }

        // scores = sample (SxD) * cent^T (DxN) => SxN row-major
        M18_CKBLAS(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                               N, S, D,
                               &alpha,
                               cent_d, D,
                               batch_d, D,
                               &beta0,
                               scores_d, N));

        int tpb = 256;
        int blocks = (S + tpb - 1) / tpb;
        ivf_argmin_kernel<<<blocks, tpb>>>(scores_d, xnrm_d, cnrm_d, S, N, assign_d);
        M18_CKCUDA(cudaGetLastError());

        M18_CKCUDA(cudaMemset(sums_d, 0, (size_t)N * D * sizeof(float)));
        M18_CKCUDA(cudaMemset(counts_d, 0, (size_t)N * sizeof(uint32_t)));
        ivf_accum_kernel<<<blocks, tpb>>>(batch_d, assign_d, S, D, sums_d, counts_d);
        M18_CKCUDA(cudaGetLastError());

        int blocksN = (N + tpb - 1) / tpb;
        ivf_finalize_kernel<<<blocksN, tpb>>>(cent_d, sums_d, counts_d, N, D);
        M18_CKCUDA(cudaGetLastError());
    }
    M18_CKCUDA(cudaDeviceSynchronize());

    // final centroid norms on GPU
    {
        int tpb = 256;
        int blocksN = (N + tpb - 1) / tpb;
        m18_rownorm_kernel<<<blocksN, tpb>>>(cent_d, N, D, cnrm_d);
        M18_CKCUDA(cudaGetLastError());
    }

    // full assign: contiguous 16384-row batches, download ONLY assigns
    h_assign.assign((size_t)rows, 0);
    for (int base = 0; base < rows; base += batch) {
        int B = std::min(batch, rows - base);
        int tpb = 256;
        int total = B * D;
        int blocks_deq = (total + tpb - 1) / tpb;
        m18_dequant_rows_to_fp32<<<blocks_deq, tpb>>>(src_fp32, src_fp16, src_i8, src_sc,
                                                      dtype_i, batch_d, D, B, base);
        M18_CKCUDA(cudaGetLastError());
        int blocks_rows = (B + tpb - 1) / tpb;
        m18_rownorm_kernel<<<blocks_rows, tpb>>>(batch_d, B, D, xnrm_d);
        M18_CKCUDA(cudaGetLastError());

        M18_CKBLAS(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                               N, B, D,
                               &alpha,
                               cent_d, D,
                               batch_d, D,
                               &beta0,
                               scores_d, N));
        ivf_argmin_kernel<<<blocks_rows, tpb>>>(scores_d, xnrm_d, cnrm_d, B, N, assign_d);
        M18_CKCUDA(cudaGetLastError());
        M18_CKCUDA(cudaMemcpy(h_assign.data() + base, assign_d, (size_t)B * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    }

    // free batch scratch before host sort/upload
    if (batch_d) { cudaFree(batch_d); batch_d = nullptr; }
    if (scores_d) { cudaFree(scores_d); scores_d = nullptr; }
    if (xnrm_d) { cudaFree(xnrm_d); xnrm_d = nullptr; }
    if (cnrm_d) { cudaFree(cnrm_d); cnrm_d = nullptr; }
    if (sums_d) { cudaFree(sums_d); sums_d = nullptr; }
    if (assign_d) { cudaFree(assign_d); assign_d = nullptr; }
    if (counts_d) { cudaFree(counts_d); counts_d = nullptr; }
    if (cublas_ok) { cublasDestroy(handle); cublas_ok = false; }

    // host counting sort -> offsets (N+1), ids (rows)
    std::vector<uint32_t> h_off((size_t)N + 1, 0);
    for (int i = 0; i < rows; ++i) {
        uint32_t a = h_assign[i];
        if (a >= (uint32_t)N) a = 0;
        h_off[(size_t)a + 1]++;
    }
    for (int j = 0; j < N; ++j) h_off[(size_t)j + 1] += h_off[j];
    std::vector<uint32_t> h_ids((size_t)rows, 0);
    std::vector<uint32_t> cursor = h_off; // copy of starts
    for (int i = 0; i < rows; ++i) {
        uint32_t a = h_assign[i];
        if (a >= (uint32_t)N) a = 0;
        h_ids[cursor[a]++] = (uint32_t)i;
    }

    // upload ids/offsets
    M18_CKCUDA(cudaMalloc(&ids_d, (size_t)rows * sizeof(uint32_t)));
    M18_CKCUDA(cudaMalloc(&off_d, ((size_t)N + 1) * sizeof(uint32_t)));
    M18_CKCUDA(cudaMemcpy(ids_d, h_ids.data(), (size_t)rows * sizeof(uint32_t), cudaMemcpyHostToDevice));
    M18_CKCUDA(cudaMemcpy(off_d, h_off.data(), ((size_t)N + 1) * sizeof(uint32_t), cudaMemcpyHostToDevice));

    // commit to table
    t.ivf_centroids_d = cent_d; cent_d = nullptr;
    t.ivf_ids_d = ids_d; ids_d = nullptr;
    t.ivf_off_d = off_d; off_d = nullptr;
    t.ivf_nlist = N;
    t.ivf_dim = D;
    t.ivf_built = true;

    // free scratch
    cleanup();
    batch_d = nullptr; cent_d = nullptr; scores_d = nullptr; xnrm_d = nullptr; cnrm_d = nullptr;
    sums_d = nullptr; assign_d = nullptr; counts_d = nullptr; ids_d = nullptr; off_d = nullptr;
    cublas_ok = false;

#undef M18_CKCUDA
#undef M18_CKBLAS
    err.clear();
    return true;
}

#endif // MATRIX_USE_CUDA


class HttpServer {
public:
    explicit HttpServer(CPUMockEngine& eng) : eng_(eng) {}

    // M12 T1b: directory the per-table WALs live in (empty -> no WAL, compactor still on-demand).
    void set_wal_dir(std::string dir) { wal_dir_ = std::move(dir); }

    // M15 Step-1a: root directory for per-table column snapshots (empty -> no persistence).
    std::string data_dir_;
    void set_data_dir(std::string d) { data_dir_ = std::move(d); }

    // M15F: optional "--api-key Bearer" auth. Empty -> loopback-open (no auth).
    std::string api_key_;
    void set_api_key(std::string k) { api_key_ = std::move(k); }

    bool start(uint16_t port) {
        // M15 Step-2: rehydrate persisted tables from --data-dir before serving.
        if (!data_dir_.empty()) load_all_tables();
        const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) return false;
        int one = 1;
        ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        sockaddr_in a{};
        a.sin_family      = AF_INET;
        a.sin_port        = htons(port);
        a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);     // loopback bind only (127.0.0.1)
        if (::bind(fd, (sockaddr*)&a, sizeof(a)) < 0) { ::close(fd); return false; }
        if (::listen(fd, 128) < 0)                    { ::close(fd); return false; }
        listen_fd_ = fd;
        running_.store(true, std::memory_order_release);
        accept_thread_ = std::thread([this] { accept_loop(); });
        return true;
    }

    void stop() {
        running_.store(false, std::memory_order_release);
        if (listen_fd_ >= 0) ::shutdown(listen_fd_, SHUT_RDWR);   // unblock accept()
        if (accept_thread_.joinable()) accept_thread_.join();
        // B8: workers are detached; stop() closes the listen fd and lets in-flight
        // detached workers drain on their own (no join over a removed vector).
        if (listen_fd_ >= 0) { ::close(listen_fd_); listen_fd_ = -1; }
        // M15 Step-1a: flush every resident table to data_dir_ (best-effort, no reload yet).
        if (!data_dir_.empty()) {
            std::lock_guard<std::mutex> lk(tables_mu_);
            for (auto& kv : tables_) {
                std::lock_guard<std::mutex> tlk(kv.second->mu);
                persist_table_locked(*kv.second, kv.first);
            }
        }
    }

    bool running() const { return running_.load(std::memory_order_acquire); }

    static bool valid_table_name(const std::string& n) {
        if (n.empty() || n.size() > 64) return false;
        for (const char c : n)
            if (!((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
                  (c >= '0' && c <= '9') || c == '_' || c == '-')) return false;
        return true;
    }

private:
    void accept_loop() {
        while (running_.load(std::memory_order_acquire)) {
            sockaddr_in cli{};
            socklen_t cl = sizeof(cli);
            const int cfd = ::accept(listen_fd_, (sockaddr*)&cli, &cl);
            if (cfd < 0) { if (!running_.load(std::memory_order_acquire)) break; continue; }
            if (conn_count_.load(std::memory_order_acquire) >= 64) { ::close(cfd); continue; }  // max 64 concurrent
            conn_count_.fetch_add(1, std::memory_order_acq_rel);
            active_workers_.fetch_add(1, std::memory_order_acq_rel);
            // B8: detached worker; decrements the atomic counter on exit (no joinable vector).
            std::thread([this, cfd] { handle_conn(cfd); --active_workers_; }).detach();
        }
    }

    void handle_conn(int fd) {
        timeval tv{ 30, 0 };                                            // 30s recv/send timeouts (idle keep-alive too)
        ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
        int one = 1;
        ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

        std::string buf;            // carry-over buffer across keep-alive iterations
        int served = 0;
        const int kMaxKeepAlive = 100;
        while (served < kMaxKeepAlive) {
            Req req;
            const int rc = http_read_request(fd, req, buf);
            if (rc == -1) break;    // idle timeout / clean close, no bytes read
            std::string resp;
            bool keep_alive = false;
            if (rc != 0) {
                resp = http_response(rc, http_error_json("bad request"), false);
            } else {
                int status = 200;
                std::string body;
                // M15F: Bearer auth gate (constant-time). /health is exempt (unauthenticated probes).
                bool authorized = true;
                if (!api_key_.empty() && req.path != "/health") {
                    const std::string expected = "Bearer " + api_key_;
                    const std::string& provided = req.authorization;
                    const size_t n = std::max(expected.size(), provided.size());
                    unsigned char d = (expected.size() != provided.size()) ? 1u : 0u;
                    for (size_t i = 0; i < n; ++i) {
                        const unsigned char a = (i < expected.size()) ? (unsigned char)expected[i] : 0u;
                        const unsigned char b = (i < provided.size()) ? (unsigned char)provided[i] : 0u;
                        d |= (unsigned char)(a ^ b);
                    }
                    if (d != 0) authorized = false;
                }
                if (!authorized) {
                    status = 401;
                    body = http_error_json("unauthorized");
                    keep_alive = false;
                } else {
                    try {
                        body = dispatch(req, status);
                    } catch (...) {                             // F-worker: never std::terminate
                        status = 500;
                        body = http_error_json("internal error");
                    }
                    // Honor client keep-alive only when buffer exactly consumed (reject pipelining).
                    keep_alive = req.keep_alive && buf.empty();
                }
                resp = http_response(status, body, keep_alive);
            }
            size_t off = 0;
            bool send_ok = true;
            while (off < resp.size()) {
                const int n = (int)::send(fd, resp.data() + off, resp.size() - off, MSG_NOSIGNAL);
                if (n <= 0) { send_ok = false; break; }
                off += (size_t)n;
            }
            ++served;
            if (!send_ok || rc != 0 || !keep_alive) break;
            // keep-alive: loop to read next request (buf is empty here)
        }
        ::close(fd);
        conn_count_.fetch_sub(1, std::memory_order_acq_rel);
    }

    std::string dispatch(const Req& req, int& status) {
        if (req.path == "/health") {
            if (req.method != "GET") { status = 405; return http_error_json("method not allowed"); }
            status = 200;
            return health_json();
        }
        // F2: validate {name} for ANY /tables/{name}/... route before dispatch (WAL path traversal).
        if (req.path.find('\0') != std::string::npos) { status = 400; return http_error_json("invalid table name"); }
        if (req.path.compare(0, 8, "/tables/") == 0) {
            const size_t slash = req.path.find('/', 8);
            const std::string tname = req.path.substr(8, slash == std::string::npos ? std::string::npos : slash - 8);
            if (!valid_table_name(tname)) { status = 400; return http_error_json("invalid table name"); }
        }
        // B14: shared /tables/{name}/{action} parser with explicit bounds (fixes 1-char name bug).
        // Returns true and fills name/action when the path matches the table-route shape.
        auto parse_table_route = [](const std::string& p, std::string& name, std::string& action) -> bool {
            const std::string kPrefix = "/tables/";
            if (p.compare(0, kPrefix.size(), kPrefix) != 0) return false;
            const size_t name_start = kPrefix.size();
            const size_t slash = p.find('/', name_start);
            if (slash == std::string::npos || slash <= name_start) return false;   // need >=1 name char
            name = p.substr(name_start, slash - name_start);
            action = p.substr(slash + 1);                                          // may be empty -> 404
            return true;
        };
        std::string tname, action;
        if (parse_table_route(req.path, tname, action)) {
            // M12 T1b: POST /tables/{name}/load_raw
            if (action == "load_raw") {
                if (req.method != "POST") { status = 405; return http_error_json("method not allowed"); }
                return load_raw(tname, req.body, status);
            }
            // M18: POST /tables/{name}/load_chunk (append chunk)
            if (action == "load_chunk") {
                if (req.method != "POST") { status = 405; return http_error_json("method not allowed"); }
                return load_chunk(tname, req.body, status);
            }
            // M18: POST /tables/{name}/build_ivf
            if (action == "build_ivf") {
                if (req.method != "POST") { status = 405; return http_error_json("method not allowed"); }
                return build_ivf_route(tname, req.body, status);
            }
            // M12 T1c: POST /tables/{name}/aggregate
            if (action == "aggregate") {
                if (req.method != "POST") { status = 405; return http_error_json("method not allowed"); }
                return aggregate(tname, req.body, status);
            }
            // M12: POST /tables/{name}/upsert
            if (action == "upsert") {
                if (req.method != "POST") { status = 405; return http_error_json("method not allowed"); }
                return upsert(tname, req.body, status);
            }
            // M13: POST /tables/{name}/upsert_batch
            if (action == "upsert_batch") {
                if (req.method != "POST") { status = 405; return http_error_json("method not allowed"); }
                return upsert_batch(tname, req.body, status);
            }
            // M12 T1c: POST /tables/{name}/vector_search
            if (action == "vector_search") {
                if (req.method != "POST") { status = 405; return http_error_json("method not allowed"); }
                return vector_search(tname, req.body, status);
            }
            // M18: POST /tables/{name}/search_batch
            if (action == "search_batch") {
                if (req.method != "POST") { status = 405; return http_error_json("method not allowed"); }
                return search_batch(tname, req.body, status);
            }
            // M15B: POST /tables/{name}/delete  {"row":N}
            if (action == "delete") {
                if (req.method != "POST") { status = 405; return http_error_json("method not allowed"); }
                return delete_rows(tname, req.body, status);
            }
            // M15C: POST /tables/{name}/insert  {"vec":[dim floats],"price":N,"tenant":"acme","acl":"public"}
            if (action == "insert") {
                if (req.method != "POST") { status = 405; return http_error_json("method not allowed"); }
                return insert_row(tname, req.body, status);
            }
        }
        status = 404;
        return http_error_json("not found");
    }

    std::string health_json() {
        std::string o = "{\"ok\":true,\"gpu\":";
#if defined(MATRIX_USE_CUDA)
        o += "true";
#else
        o += "false";
#endif
        o += ",\"tables\":[";
        bool first = true; uint64_t delta_total = 0;
        {
            std::lock_guard<std::mutex> lk(tables_mu_);
            for (auto& kv : tables_) {
                std::shared_ptr<M12Table> t = kv.second;
                uint64_t rows = 0, dsum = 0;
                {
                    std::lock_guard<std::mutex> tlk(t->mu);
                    rows = t->rows;
                    for (auto& m : t->meta) dsum += m.second->delta_count();
                }
                if (!first) o += ','; first = false;
                o += "{\"name\":\"" + kv.first + "\",\"rows\":" + std::to_string(rows) +
                     ",\"delta_count\":" + std::to_string(dsum) + "}";
                delta_total += dsum;
            }
        }
        o += "],\"cold_borrows\":" + std::to_string(eng_.stats().cold_borrows) +
             ",\"wal_checkpoint_lsn\":0,\"delta_count\":" + std::to_string(delta_total) + "}";
        return o;
    }

    static std::string http_error_json(const char* msg) {
        JVal e; e.t = JVal::OBJ;
        JVal ok;  ok.t = JVal::BOOL; ok.b = false;
        JVal m;   m.t = JVal::STR; m.s = msg;
        e.o.emplace_back("ok", std::move(ok));
        e.o.emplace_back("error", std::move(m));
        return jdump(e);
    }

    // M12 T1b: POST /tables/{name}/load_raw. Envelope = LE32 json_len | JSON | raw bytes.
    // Validates the column table (kinds/offsets/bytes), then loads each column into a
    // resident M12Table (meta/dict/vec migrated to DEVICE; u32 meta gets a WAL+Compactor).
    // Returns the reply JSON; on error sets `status` (400/413) and returns an error JSON.
    static const JVal* jget(const JVal& o, const char* k) {
        if (o.t != JVal::OBJ) return nullptr;
        for (const auto& p : o.o) if (p.first == k) return &p.second;
        return nullptr;
    }
    static std::string jstr(const JVal* v) { return (v && v->t == JVal::STR) ? v->s : std::string(); }
    static double jnum(const JVal* v)     { return (v && v->t == JVal::NUM) ? v->num : 0.0; }
    static bool j_u32(const JVal* v, uint32_t& out) {
        if (!v || v->t != JVal::NUM) return false;
        const double d = v->num;
        if (!std::isfinite(d) || d < 0.0 || d > (double)UINT32_MAX || d != std::floor(d)) return false;
        out = (uint32_t)d;
        return true;
    }

    std::string load_raw(const std::string& name, const std::string& body, int& status) {
        const long long kJsonCap = 1024LL * 1024LL;
        auto fail = [&](int st, const char* msg) -> std::string { status = st; return http_error_json(msg); };
        if (body.size() < 4) return fail(400, "envelope too short");
        uint32_t json_len = (uint32_t)(unsigned char)body[0] |
                            ((uint32_t)(unsigned char)body[1] << 8) |
                            ((uint32_t)(unsigned char)body[2] << 16) |
                            ((uint32_t)(unsigned char)body[3] << 24);
        if ((long long)json_len > kJsonCap) return fail(413, "json too large");
        if ((size_t)4 + json_len > body.size()) return fail(400, "truncated json");
        JVal root;
        if (!jparse(body.data() + 4, json_len, root) || root.t != JVal::OBJ) return fail(400, "bad json");
        const size_t raw_off = (size_t)4 + json_len;
        const size_t raw_len = body.size() - raw_off;
        const JVal* rowsv = jget(root, "rows");
        const JVal* colsv = jget(root, "columns");
        if (!rowsv || rowsv->t != JVal::NUM || !colsv || colsv->t != JVal::ARR) return fail(400, "missing rows/columns");
        // F1: rows must be a finite integer in [1, 20'000'000]; no unbounded double->u64 wrap.
        const double rowsd = jnum(rowsv);
        if (!std::isfinite(rowsd) || rowsd < 1.0 || rowsd > 20000000.0 || rowsd != std::floor(rowsd))
            return fail(400, "bad rows");
        const uint64_t rows = (uint64_t)rowsd;
        const std::vector<JVal>& cols = colsv->a;
        if (cols.size() > 32) return fail(400, "too many columns");
        // ---- validate column table: kinds, exact bytes, contiguous offsets, dup names ----
        const double kGiB = 1073741824.0;   // 1 GiB per-column cap
        uint64_t expect_off = 0;
        std::unordered_set<std::string> seen;
        for (const JVal& c : cols) {
            const std::string cn = jstr(jget(c, "name"));
            const std::string ck = jstr(jget(c, "kind"));
            if (!valid_table_name(cn)) return fail(400, "bad column name");
            if (!seen.insert(cn).second) return fail(400, "duplicate column");
            // F1: offset/bytes must be finite non-negative integers <= 1 GiB.
            const double offd = jnum(jget(c, "offset"));
            const double bytd = jnum(jget(c, "bytes"));
            if (!std::isfinite(offd) || offd < 0.0 || offd != std::floor(offd) || offd > kGiB)
                return fail(400, "bad offset");
            if (!std::isfinite(bytd) || bytd < 0.0 || bytd != std::floor(bytd) || bytd > kGiB)
                return fail(400, "bad bytes");
            // F1: expected size via overflow-checked u64 multiply chain.
            uint64_t width;
            if      (ck == "u32" || ck == "dict") width = 4;
            else if (ck == "i64" || ck == "f64")  width = 8;
            else if (ck == "vec") {
                const double dimd = jnum(jget(c, "dim"));
                if (!std::isfinite(dimd) || dimd < 1.0 || dimd > 4096.0 || dimd != std::floor(dimd))
                    return fail(400, "bad dim");
                // B4: validate dtype token in the pre-pass, BEFORE any table clear.
                std::string dtv = jstr(jget(c, "dtype"));
                for (char& ch : dtv) ch = (char)std::toupper((unsigned char)ch);
                if (!(dtv == "FP16" || dtv == "FLOAT16" || dtv == "INT8" ||
                      dtv == "FP32" || dtv == "FLOAT32"))
                    return fail(400, "unknown dtype");
                if (__builtin_mul_overflow((uint64_t)dimd, (uint64_t)4, &width))
                    return fail(400, "size overflow");
            } else return fail(400, "unknown kind");
            uint64_t exp;
            if (__builtin_mul_overflow(rows, width, &exp)) return fail(400, "size overflow");
            if (exp > raw_len) return fail(400, "byte count mismatch");
            if ((uint64_t)bytd != exp) return fail(400, "byte count mismatch");
            if ((uint64_t)offd != expect_off) return fail(400, "non-contiguous offset");
            uint64_t next;
            if (__builtin_add_overflow(expect_off, exp, &next) || next > raw_len)
                return fail(400, "size overflow");
            expect_off = next;
        }
        if (expect_off != raw_len) return fail(400, "raw length mismatch");

        // ---- register / create table, then load under its lock ----
        std::shared_ptr<M12Table> table;
        {
            std::lock_guard<std::mutex> lk(tables_mu_);
            auto it = tables_.find(name);
            if (it == tables_.end()) table = tables_[name] = std::make_shared<M12Table>();
            else                    table = it->second;
        }
        std::lock_guard<std::mutex> tlk(table->mu);
#if !defined(MATRIX_USE_CUDA)
        (void)body;
        return fail(501, "cuda required");
#endif
        // F5: replace-not-merge on reload. B4: dtype pre-validated above; clear WAL
        // FIRST (compactor holds refs into meta/dict columns), then dicts/meta/vecs.
        table->meta_wal.clear();
        table->dicts.clear();
        table->meta.clear();
        table->vecs.clear();
        table->vec_metric.clear();
#if defined(MATRIX_USE_CUDA)
        if (table->ivf_centroids_d) { cudaFree(table->ivf_centroids_d); table->ivf_centroids_d = nullptr; }
        if (table->ivf_ids_d)       { cudaFree(table->ivf_ids_d);       table->ivf_ids_d = nullptr; }
        if (table->ivf_off_d)       { cudaFree(table->ivf_off_d);       table->ivf_off_d = nullptr; }
#endif
        table->ivf_built = false;
        table->ivf_nlist = 0;
        table->ivf_dim = 0;
        table->load_has_total_rows = false;
        table->load_total_rows = 0;
        table->rows = rows;
        const unsigned char* raw = reinterpret_cast<const unsigned char*>(body.data()) + raw_off;
        size_t nvec = 0, nmeta = 0, ndict = 0;
        uint32_t colIndex = 0;   // descriptor index across meta+dict columns (WAL col_id)
        for (const JVal& c : cols) {
            const std::string cn = jstr(jget(c, "name"));
            const std::string ck = jstr(jget(c, "kind"));
            const uint64_t off = (uint64_t)jnum(jget(c, "offset"));
            const uint64_t byts = (uint64_t)jnum(jget(c, "bytes"));
            const unsigned char* p = raw + off;
            const uint64_t id = (uint64_t)std::hash<std::string>{}(cn);
            if (ck == "vec") {
                const size_t dim = (size_t)jnum(jget(c, "dim"));
                const float* data = reinterpret_cast<const float*>(p);
                // M15E: per-vec metric (default "dot"). For "cosine", L2-normalize each
                // row here so the resident column (and its snapshot) is unit-length.
                std::string metric = jstr(jget(c, "metric"));
                if (metric.empty()) metric = "dot";
                std::vector<float> normbuf;
                const float* vdata = data;
                if (metric == "cosine") {
                    const size_t total = (size_t)rows * dim;
                    normbuf.assign(data, data + total);
                    for (size_t r = 0; r < (size_t)rows; ++r) {
                        float* row = normbuf.data() + r * dim;
                        double nrm = 0.0;
                        for (size_t d = 0; d < dim; ++d) nrm += (double)row[d] * row[d];
                        nrm = std::sqrt(nrm);
                        if (nrm > 0.0)
                            for (size_t d = 0; d < dim; ++d) row[d] = (float)(row[d] / nrm);
                    }
                    vdata = normbuf.data();
                }
                auto vc = std::make_unique<VectorColumn>(id, vdata, (size_t)rows, dim);
                std::string dt = jstr(jget(c, "dtype"));
                for (char& ch : dt) ch = (char)std::toupper((unsigned char)ch);
                if      (dt == "FP16" || dt == "FLOAT16") vc->set_dtype(VectorColumn::DType::FP16);
                else if (dt == "INT8") vc->set_dtype(VectorColumn::DType::INT8);
                else if (dt == "FP32" || dt == "FLOAT32") vc->set_dtype(VectorColumn::DType::FP32);
                else return fail(400, "unknown dtype");
                vc->migrate_to(MemorySpace::DEVICE);
                table->vecs[cn] = std::move(vc);
                table->vec_metric[cn] = metric;
                ++nvec;
            } else if (ck == "dict") {
                auto d = std::make_unique<DictStringColumn>();
                const JVal* strs = jget(c, "strings");
                if (strs && strs->t == JVal::ARR) {
                    uint32_t di = 0;
                    for (const JVal& s : strs->a) if (s.t == JVal::STR) {
                        d->str2id[s.s] = di; d->id2str.push_back(s.s); ++di;
                    }
                }
                d->codes.append_bytes(p, (size_t)byts);
                d->codes.migrate_to(MemorySpace::DEVICE);
                // M12: dict codes get a MetaWal (comp over dict.codes) + WAL replay on reload.
                {
                    auto mw = std::make_unique<M12Table::MetaWal>();
                    mw->col_idx = colIndex;
                    if (!wal_dir_.empty()) {
                        // B6: one dir per table -> no cross-table join collisions.
                        std::string tdir = wal_dir_ + "/" + name;
                        ::mkdir(wal_dir_.c_str(), 0755); ::mkdir(tdir.c_str(), 0755);
                        auto w = std::make_unique<WAL>();
                        if (!w->open(tdir + "/" + cn + ".wal", WalSync::GROUP_COMMIT))
                            return fail(500, "wal open failed");   // B13
                        mw->wal = std::move(w);
                    }
                    if (mw->wal) {
                        TieredColumn* colp = &d->codes;
                        // B10: collect per-row last value, then append with compact+retry (no silent drop).
                        std::unordered_map<uint64_t, uint64_t> replay;
                        mw->wal->replay([&](const WalRecord& r) {
                            if (r.row_id < rows) replay[r.row_id] = r.value;
                        });
                        for (auto& rp : replay) {
                            if (!colp->append_delta(rp.first, rp.second)) {
#if defined(MATRIX_USE_CUDA)
                                if (mw->comp) mw->comp->compact_once((uint32_t*)colp->device_ptr(), rows);
#endif
                                if (!colp->append_delta(rp.first, rp.second))
                                    return fail(500, "replay delta cap");
                            }
                        }
                    }
#if defined(MATRIX_USE_CUDA)
                    mw->comp = std::make_unique<Compactor>(d->codes, nullptr, 2000, std::chrono::milliseconds(100)); // no WAL truncate: base not persisted, WAL is source of replay
#endif
                    table->meta_wal[cn] = std::move(mw);
                }
                ++colIndex;
                table->dicts[cn] = std::move(d);
                ++ndict;
            } else { // u32 / i64 / f64
                auto col = std::make_unique<TieredColumn>(id, p, (size_t)byts);
                col->migrate_to(MemorySpace::DEVICE);
                const uint32_t myIdx = colIndex++;
                if (ck == "u32") {
                    auto mw = std::make_unique<M12Table::MetaWal>();
                    mw->col_idx = myIdx;
                    if (!wal_dir_.empty()) {
                        // B6: one dir per table -> no cross-table join collisions.
                        std::string tdir = wal_dir_ + "/" + name;
                        ::mkdir(wal_dir_.c_str(), 0755); ::mkdir(tdir.c_str(), 0755);
                        auto w = std::make_unique<WAL>();
                        if (!w->open(tdir + "/" + cn + ".wal", WalSync::GROUP_COMMIT))
                            return fail(500, "wal open failed");   // B13
                        mw->wal = std::move(w);
                    }
                    // M12: replay committed WAL records into the column's delta buffer on reload.
                    if (mw->wal) {
                        TieredColumn* colp = col.get();
                        // B10: collect per-row last value, then append with compact+retry (no silent drop).
                        std::unordered_map<uint64_t, uint64_t> replay;
                        mw->wal->replay([&](const WalRecord& r) {
                            if (r.row_id < rows) replay[r.row_id] = r.value;
                        });
                        // DEBT(B2): torn tail not auto-truncated; needs WAL repair API
                        for (auto& rp : replay) {
                            if (!colp->append_delta(rp.first, rp.second)) {
#if defined(MATRIX_USE_CUDA)
                                if (mw->comp) mw->comp->compact_once((uint32_t*)colp->device_ptr(), rows);
#endif
                                if (!colp->append_delta(rp.first, rp.second))
                                    return fail(500, "replay delta cap");
                            }
                        }
                    }
#if defined(MATRIX_USE_CUDA)
                    mw->comp = std::make_unique<Compactor>(*col, nullptr, 2000, std::chrono::milliseconds(100)); // no WAL truncate: base not persisted, WAL is source of replay
#endif
                    table->meta_wal[cn] = std::move(mw);
                }
                table->meta[cn] = std::move(col);
                ++nmeta;
            }
        }
        persist_table_locked(*table, name);
        // M18.5: OOM check after successful commit (before 200)
        for (auto& kv : table->vecs)  { if (kv.second && kv.second->oom()) return fail(400, "cudaMalloc failed"); }
        for (auto& kv : table->meta)  { if (kv.second && kv.second->oom()) return fail(400, "cudaMalloc failed"); }
        for (auto& kv : table->dicts) { if (kv.second && kv.second->codes.oom()) return fail(400, "cudaMalloc failed"); }
        table->load_has_total_rows = false;
        table->load_total_rows = 0;
        status = 200;
        return std::string("{\"ok\":true,\"rows\":") + std::to_string(rows) +
               ",\"vectors\":" + std::to_string(nvec) +
               ",\"meta\":" + std::to_string(nmeta) +
               ",\"dicts\":" + std::to_string(ndict) +
               ",\"cold_borrows\":" + std::to_string(eng_.stats().cold_borrows) + "}";
    }

    std::string build_ivf_route(const std::string& name, const std::string& body, int& status) {
        auto fail = [&](int st, const char* msg) -> std::string { status = st; return http_error_json(msg); };
        JVal root;
        if (!jparse(body.data(), body.size(), root) || root.t != JVal::OBJ) return fail(400, "bad json");
        const JVal* nv = jget(root, "nlist");
        if (!nv || nv->t != JVal::NUM) return fail(400, "missing nlist");
        const int nlist = (int)jnum(nv);
        if (nlist < 1 || nlist > 4096) return fail(400, "bad nlist");
        std::shared_ptr<M12Table> table;
        {
            std::lock_guard<std::mutex> lk(tables_mu_);
            auto it = tables_.find(name);
            if (it == tables_.end()) return fail(404, "table not found");
            table = it->second;
        }
        std::lock_guard<std::mutex> tlk(table->mu);
        auto vit = table->vecs.find("v");
        if (vit == table->vecs.end() || !vit->second) return fail(400, "missing vec v");
        if ((int64_t)table->rows < (int64_t)nlist) return fail(400, "rows < nlist");
        std::string err;
        if (!m18_build_ivf(*table, nlist, err)) return fail(400, err.empty() ? "build_ivf failed" : err.c_str());
        // M18.5: defensive OOM check on involved vec column
        {
            auto vit2 = table->vecs.find("v");
            if (vit2 != table->vecs.end() && vit2->second && vit2->second->oom())
                return fail(400, "cudaMalloc failed");
        }
        status = 200;
        return std::string("{\"ok\":true,\"nlist\":") + std::to_string(nlist) + ",\"iters\":10}";
    }

    std::string load_chunk(const std::string& name, const std::string& body, int& status) {
        const long long kJsonCap = 1024LL * 1024LL;
        auto fail = [&](int st, const char* msg) -> std::string { status = st; return http_error_json(msg); };
        if (body.size() < 4) return fail(400, "envelope too short");
        uint32_t json_len = (uint32_t)(unsigned char)body[0] |
                            ((uint32_t)(unsigned char)body[1] << 8) |
                            ((uint32_t)(unsigned char)body[2] << 16) |
                            ((uint32_t)(unsigned char)body[3] << 24);
        if ((long long)json_len > kJsonCap) return fail(413, "json too large");
        if ((size_t)4 + json_len > body.size()) return fail(400, "truncated json");
        JVal root;
        if (!jparse(body.data() + 4, json_len, root) || root.t != JVal::OBJ) return fail(400, "bad json");
        const size_t raw_off = (size_t)4 + json_len;
        const size_t raw_len = body.size() - raw_off;
        const JVal* rowsv = jget(root, "rows");
        const JVal* colsv = jget(root, "columns");
        if (!rowsv || rowsv->t != JVal::NUM || !colsv || colsv->t != JVal::ARR) return fail(400, "missing rows/columns");
        const JVal* appv = jget(root, "append");
        if (!appv || appv->t != JVal::BOOL || !appv->b) return fail(400, "append must be true");
        const JVal* roffv = jget(root, "row_offset");
        if (!roffv || roffv->t != JVal::NUM) return fail(400, "bad row_offset");
        const double roffd = roffv->num;
        if (!std::isfinite(roffd) || roffd < 0.0 || roffd > 20000000.0 || roffd != std::floor(roffd))
            return fail(400, "bad row_offset");
        const uint64_t row_offset = (uint64_t)roffd;
        const double rowsd = jnum(rowsv);
        if (!std::isfinite(rowsd) || rowsd < 1.0 || rowsd > 20000000.0 || rowsd != std::floor(rowsd))
            return fail(400, "bad rows");
        const uint64_t chunk_rows = (uint64_t)rowsd;
        // M18.5: optional total_rows (reserve on row_offset==0) + finalize flag.
        const JVal* trv = jget(root, "total_rows");
        bool has_total_rows = false;
        uint64_t total_rows = 0;
        if (trv && trv->t != JVal::NUL) {
            if (trv->t != JVal::NUM) return fail(400, "bad total_rows");
            const double trd = trv->num;
            if (!std::isfinite(trd) || trd < 1.0 || trd > 20000000.0 || trd != std::floor(trd))
                return fail(400, "bad total_rows");
            total_rows = (uint64_t)trd;
            has_total_rows = true;
        }
        const JVal* finv = jget(root, "finalize");
        bool finalize = !has_total_rows; // default true when total_rows omitted
        if (finv) {
            if (finv->t != JVal::BOOL) return fail(400, "bad finalize");
            finalize = finv->b;
        }
        const std::vector<JVal>& cols = colsv->a;
        if (cols.size() > 32) return fail(400, "too many columns");
        // ---- validate column table identically to load_raw ----
        const double kGiB = 1073741824.0;
        uint64_t expect_off = 0;
        std::unordered_set<std::string> seen;
        struct ColInfo { std::string name, kind, metric, dt; size_t dim=0; uint64_t off=0, byts=0; };
        std::vector<ColInfo> infos;
        for (const JVal& c : cols) {
            const std::string cn = jstr(jget(c, "name"));
            const std::string ck = jstr(jget(c, "kind"));
            if (!valid_table_name(cn)) return fail(400, "bad column name");
            if (!seen.insert(cn).second) return fail(400, "duplicate column");
            const double offd = jnum(jget(c, "offset"));
            const double bytd = jnum(jget(c, "bytes"));
            if (!std::isfinite(offd) || offd < 0.0 || offd != std::floor(offd) || offd > kGiB)
                return fail(400, "bad offset");
            if (!std::isfinite(bytd) || bytd < 0.0 || bytd != std::floor(bytd) || bytd > kGiB)
                return fail(400, "bad bytes");
            uint64_t width;
            size_t dim = 0;
            std::string metric, dt;
            if      (ck == "u32" || ck == "dict") width = 4;
            else if (ck == "i64" || ck == "f64")  width = 8;
            else if (ck == "vec") {
                const double dimd = jnum(jget(c, "dim"));
                if (!std::isfinite(dimd) || dimd < 1.0 || dimd > 4096.0 || dimd != std::floor(dimd))
                    return fail(400, "bad dim");
                dim = (size_t)dimd;
                dt = jstr(jget(c, "dtype"));
                for (char& ch : dt) ch = (char)std::toupper((unsigned char)ch);
                if (!(dt == "FP16" || dt == "FLOAT16" || dt == "INT8" ||
                      dt == "FP32" || dt == "FLOAT32"))
                    return fail(400, "unknown dtype");
                metric = jstr(jget(c, "metric"));
                if (metric.empty()) metric = "dot";
                if (__builtin_mul_overflow((uint64_t)dim, (uint64_t)4, &width))
                    return fail(400, "size overflow");
            } else return fail(400, "unknown kind");
            uint64_t exp;
            if (__builtin_mul_overflow(chunk_rows, width, &exp)) return fail(400, "size overflow");
            if (exp > raw_len) return fail(400, "byte count mismatch");
            if ((uint64_t)bytd != exp) return fail(400, "byte count mismatch");
            if ((uint64_t)offd != expect_off) return fail(400, "non-contiguous offset");
            uint64_t next;
            if (__builtin_add_overflow(expect_off, exp, &next) || next > raw_len)
                return fail(400, "size overflow");
            expect_off = next;
            infos.push_back({cn, ck, metric, dt, dim, (uint64_t)offd, (uint64_t)bytd});
        }
        if (expect_off != raw_len) return fail(400, "raw length mismatch");
        // M18.5: row_offset==0 + no total_rows => legacy replace path (backward-compat).
        if (row_offset == 0 && !has_total_rows) return load_raw(name, body, status);
#if !defined(MATRIX_USE_CUDA)
        (void)body;
        return fail(501, "cuda required");
#endif
        std::shared_ptr<M12Table> table;
        {
            std::lock_guard<std::mutex> lk(tables_mu_);
            auto it = tables_.find(name);
            if (it == tables_.end()) table = tables_[name] = std::make_shared<M12Table>();
            else                    table = it->second;
        }
        std::lock_guard<std::mutex> tlk(table->mu);
        const unsigned char* raw = reinterpret_cast<const unsigned char*>(body.data()) + raw_off;
        uint64_t total = 0;

        // Legacy full-rebuild append: row_offset>0, no total_rows (verify_m18_chunk.py path).
        // M18.5b: D2H-free append path (grow-as-needed + append_device_chunk), no HOST materialization.
        if (row_offset > 0 && !has_total_rows) {
            if (!table->load_has_total_rows && table->rows == 0) return fail(400, "bad row_offset");
            if (table->load_has_total_rows) return fail(400, "total_rows required for appends");
            if (table->rows == 0 || row_offset != table->rows) return fail(400, "bad row_offset");
            uint64_t total2 = 0;
            if (__builtin_add_overflow(table->rows, (uint64_t)chunk_rows, &total2) || total2 > 20000000ULL)
                return fail(400, "row limit exceeded");
            // (validation of columns/dicts/strings identical to streaming path — reuse the same checks already present below by NOT duplicating: perform minimal kind/name/dtype/metric + strings equality checks inline)
            for (const auto& cii : infos) {
                if (cii.kind == "vec") {
                    auto itv = table->vecs.find(cii.name);
                    if (itv == table->vecs.end()) return fail(400, "column mismatch");
                    VectorColumn* old = itv->second.get();
                    auto mit = table->vec_metric.find(cii.name);
                    std::string emetric = (mit == table->vec_metric.end()) ? "dot" : mit->second;
                    VectorColumn::DType want = VectorColumn::DType::FP32;
                    if      (cii.dt == "FP16" || cii.dt == "FLOAT16") want = VectorColumn::DType::FP16;
                    else if (cii.dt == "INT8") want = VectorColumn::DType::INT8;
                    if (old->dim() != cii.dim || old->dtype() != want || emetric != cii.metric) return fail(400, "column mismatch");
                } else if (cii.kind == "dict") {
                    auto itd = table->dicts.find(cii.name);
                    if (itd == table->dicts.end()) return fail(400, "column mismatch");
                    const JVal* cjson = nullptr;
                    for (const JVal& c : cols) { if (jstr(jget(c, "name")) == cii.name) { cjson = &c; break; } }
                    const JVal* strs = cjson ? jget(*cjson, "strings") : nullptr;
                    if (!strs || strs->t != JVal::ARR) return fail(400, "missing strings");
                    std::vector<std::string> in;
                    for (const JVal& s : strs->a) if (s.t == JVal::STR) in.push_back(s.s);
                    if (in != itd->second->id2str) return fail(400, "dict strings mismatch");
                } else {
                    if (table->meta.find(cii.name) == table->meta.end()) return fail(400, "column mismatch");
                }
            }
            // Pre-grow before ANY column mutation (atomic: on failure return 400, no data mutations).
            for (const auto& cii : infos) {
                if (cii.kind == "vec") {
                    auto itv = table->vecs.find(cii.name);
                    if (itv == table->vecs.end()) return fail(400, "column mismatch");
                    if (!itv->second->grow_device((size_t)total2)) return fail(400, "cuda reserve failed");
                } else if (cii.kind == "dict") {
                    auto itd = table->dicts.find(cii.name);
                    if (itd == table->dicts.end()) return fail(400, "column mismatch");
                    TieredColumn* col = &itd->second->codes;
                    const size_t need_bytes = col->size_bytes() + (size_t)cii.byts;
                    if (!col->grow_device_bytes(need_bytes)) return fail(400, "cuda reserve failed");
                } else {
                    auto itm = table->meta.find(cii.name);
                    if (itm == table->meta.end()) return fail(400, "column mismatch");
                    TieredColumn* col = itm->second.get();
                    const size_t need_bytes = col->size_bytes() + (size_t)cii.byts;
                    if (!col->grow_device_bytes(need_bytes)) return fail(400, "cuda reserve failed");
                }
            }
            // Record entry state for rollback safety net (mirrors has_total_rows streaming path).
            struct _LEntryState { std::string kind; std::string name; size_t rows_or_bytes = 0; };
            std::vector<_LEntryState> _lentry;
            _lentry.reserve(infos.size());
            for (const auto& cii : infos) {
                if (cii.kind == "vec") {
                    auto itv = table->vecs.find(cii.name);
                    if (itv == table->vecs.end()) return fail(400, "column mismatch");
                    _lentry.push_back({"vec", cii.name, itv->second->rows()});
                } else if (cii.kind == "dict") {
                    auto it = table->dicts.find(cii.name);
                    if (it == table->dicts.end()) return fail(400, "column mismatch");
                    _lentry.push_back({"dict", cii.name, it->second->codes.size_bytes()});
                } else {
                    auto it = table->meta.find(cii.name);
                    if (it == table->meta.end()) return fail(400, "column mismatch");
                    _lentry.push_back({"meta", cii.name, it->second->size_bytes()});
                }
            }
            auto rollback_legacy = [&]() {
                for (const auto& e : _lentry) {
                    if (e.kind == "vec") {
                        auto itv = table->vecs.find(e.name);
                        if (itv != table->vecs.end() && itv->second) itv->second->truncate_rows(e.rows_or_bytes);
                    } else if (e.kind == "dict") {
                        auto it = table->dicts.find(e.name);
                        if (it != table->dicts.end() && it->second) it->second->codes.truncate_bytes(e.rows_or_bytes);
                    } else {
                        auto it = table->meta.find(e.name);
                        if (it != table->meta.end() && it->second) it->second->truncate_bytes(e.rows_or_bytes);
                    }
                }
            };
            for (const auto& cii : infos) {
                const unsigned char* pp = raw + cii.off;
                if (cii.kind == "vec") {
                    auto itv = table->vecs.find(cii.name);
                    if (itv == table->vecs.end()) { rollback_legacy(); return fail(400, "column mismatch"); }
                    const float* cdata = reinterpret_cast<const float*>(pp);
                    if (!itv->second->append_device_chunk(cdata, (size_t)chunk_rows, cii.metric == "cosine")) {
                        rollback_legacy();
                        return fail(400, "cuda append failed");
                    }
                } else if (cii.kind == "dict") {
                    auto it = table->dicts.find(cii.name);
                    if (it == table->dicts.end()) { rollback_legacy(); return fail(400, "column mismatch"); }
                    if (!it->second->codes.append_device_bytes(pp, (size_t)cii.byts)) {
                        rollback_legacy();
                        return fail(400, "cuda append failed");
                    }
                } else {
                    auto itm = table->meta.find(cii.name);
                    if (itm == table->meta.end()) { rollback_legacy(); return fail(400, "column mismatch"); }
                    if (!itm->second->append_device_bytes(pp, (size_t)cii.byts)) {
                        rollback_legacy();
                        return fail(400, "cuda append failed");
                    }
                }
            }
            table->rows = total2;
            #if defined(MATRIX_USE_CUDA)
            if (table->ivf_centroids_d) { cudaFree(table->ivf_centroids_d); table->ivf_centroids_d = nullptr; }
            if (table->ivf_ids_d)       { cudaFree(table->ivf_ids_d);       table->ivf_ids_d = nullptr; }
            if (table->ivf_off_d)       { cudaFree(table->ivf_off_d);       table->ivf_off_d = nullptr; }
            #endif
            table->ivf_built = false; table->ivf_nlist = 0; table->ivf_dim = 0;
            persist_table_locked(*table, name);
            status = 200;
            return std::string("{\"ok\":true,\"rows\":") + std::to_string(total2) +
                   ",\"appended\":" + std::to_string(chunk_rows) +
                   ",\"cold_borrows\":" + std::to_string(eng_.stats().cold_borrows) + "}";
        }

        if (row_offset == 0) {
            // ---- M18.5 streaming init: reserve once, then append first chunk (no D2H). ----
            if (total_rows < chunk_rows) return fail(400, "bad total_rows");
            // Reset table for a fresh streaming load.
            table->vecs.clear();
            table->meta.clear();
            table->dicts.clear();
            table->vec_metric.clear();
            table->meta_wal.clear();
            table->tombstones.clear();
            table->rows = 0;
#if defined(MATRIX_USE_CUDA)
            if (table->ivf_centroids_d) { cudaFree(table->ivf_centroids_d); table->ivf_centroids_d = nullptr; }
            if (table->ivf_ids_d)       { cudaFree(table->ivf_ids_d);       table->ivf_ids_d = nullptr; }
            if (table->ivf_off_d)       { cudaFree(table->ivf_off_d);       table->ivf_off_d = nullptr; }
#endif
            table->ivf_built = false; table->ivf_nlist = 0; table->ivf_dim = 0;
            table->load_has_total_rows = true;
            table->load_total_rows = total_rows;
            uint32_t colIndex = 0;  // descriptor index across meta+dict cols (WAL col_id), mirrors load_raw

            for (const auto& ci : infos) {
                if (ci.kind == "vec") {
                    VectorColumn::DType want = VectorColumn::DType::FP32;
                    if      (ci.dt == "FP16" || ci.dt == "FLOAT16") want = VectorColumn::DType::FP16;
                    else if (ci.dt == "INT8") want = VectorColumn::DType::INT8;
                    float dummy = 0.0f;
                    const uint64_t id = (uint64_t)std::hash<std::string>{}(ci.name);
                    auto vc = std::make_unique<VectorColumn>(id, &dummy, 0, ci.dim);
                    vc->set_dtype(want);
                    if (!vc->reserve_device((size_t)total_rows)) return fail(400, "cudaMalloc failed");
                    table->vec_metric[ci.name] = ci.metric.empty() ? "dot" : ci.metric;
                    table->vecs[ci.name] = std::move(vc);
                } else if (ci.kind == "dict") {
                    auto dc = std::make_unique<DictStringColumn>();
                    const JVal* cjson = nullptr;
                    for (const JVal& c : cols) { if (jstr(jget(c, "name")) == ci.name) { cjson = &c; break; } }
                    const JVal* strs = cjson ? jget(*cjson, "strings") : nullptr;
                    if (!strs || strs->t != JVal::ARR) return fail(400, "missing strings");
                    {
                        uint32_t di = 0;
                        for (const JVal& s : strs->a) if (s.t == JVal::STR) {
                            dc->str2id[s.s] = di; dc->id2str.push_back(s.s); ++di;
                        }
                    }
                    if (!dc->codes.reserve_device_bytes((size_t)total_rows * 4)) return fail(400, "cudaMalloc failed");
                    // M12: dict codes get a MetaWal (comp over dict.codes) + WAL replay on reload.
                    {
                        auto mw = std::make_unique<M12Table::MetaWal>();
                        mw->col_idx = colIndex++;
                        if (!wal_dir_.empty()) {
                            std::string tdir = wal_dir_ + "/" + name;
                            ::mkdir(wal_dir_.c_str(), 0755); ::mkdir(tdir.c_str(), 0755);
                            auto w = std::make_unique<WAL>();
                            if (!w->open(tdir + "/" + ci.name + ".wal", WalSync::GROUP_COMMIT))
                                return fail(500, "wal open failed");
                            mw->wal = std::move(w);
                        }
                        if (mw->wal) {
                            TieredColumn* colp = &dc->codes;
                            std::unordered_map<uint64_t, uint64_t> replay;
                            mw->wal->replay([&](const WalRecord& r) {
                                if (r.row_id < total_rows) replay[r.row_id] = r.value;
                            });
                            for (auto& rp : replay) {
                                if (!colp->append_delta(rp.first, rp.second)) {
#if defined(MATRIX_USE_CUDA)
                                    if (mw->comp) mw->comp->compact_once((uint32_t*)colp->device_ptr(), total_rows);
#endif
                                    if (!colp->append_delta(rp.first, rp.second))
                                        return fail(500, "replay delta cap");
                                }
                            }
                        }
#if defined(MATRIX_USE_CUDA)
                        mw->comp = std::make_unique<Compactor>(dc->codes, nullptr, 2000, std::chrono::milliseconds(100));
#endif
                        table->meta_wal[ci.name] = std::move(mw);
                    }
                    table->dicts[ci.name] = std::move(dc);
                } else { // u32/i64/f64
                    uint64_t width = (ci.kind == "u32") ? 4 : 8;
                    const uint64_t id = (uint64_t)std::hash<std::string>{}(ci.name);
                    unsigned char dummy = 0;
                    auto col = std::make_unique<TieredColumn>(id, &dummy, 0);
                    if (!col->reserve_device_bytes((size_t)total_rows * (size_t)width)) return fail(400, "cudaMalloc failed");
                    const uint32_t myIdx = colIndex++;
                    if (ci.kind == "u32") {
                        auto mw = std::make_unique<M12Table::MetaWal>();
                        mw->col_idx = myIdx;
                        if (!wal_dir_.empty()) {
                            std::string tdir = wal_dir_ + "/" + name;
                            ::mkdir(wal_dir_.c_str(), 0755); ::mkdir(tdir.c_str(), 0755);
                            auto w = std::make_unique<WAL>();
                            if (!w->open(tdir + "/" + ci.name + ".wal", WalSync::GROUP_COMMIT))
                                return fail(500, "wal open failed");
                            mw->wal = std::move(w);
                        }
                        if (mw->wal) {
                            TieredColumn* colp = col.get();
                            std::unordered_map<uint64_t, uint64_t> replay;
                            mw->wal->replay([&](const WalRecord& r) {
                                if (r.row_id < total_rows) replay[r.row_id] = r.value;
                            });
                            for (auto& rp : replay) {
                                if (!colp->append_delta(rp.first, rp.second)) {
#if defined(MATRIX_USE_CUDA)
                                    if (mw->comp) mw->comp->compact_once((uint32_t*)colp->device_ptr(), total_rows);
#endif
                                    if (!colp->append_delta(rp.first, rp.second))
                                        return fail(500, "replay delta cap");
                                }
                            }
                        }
#if defined(MATRIX_USE_CUDA)
                        mw->comp = std::make_unique<Compactor>(*col, nullptr, 2000, std::chrono::milliseconds(100));
#endif
                        table->meta_wal[ci.name] = std::move(mw);
                    }
                    table->meta[ci.name] = std::move(col);
                }
            }
            // fall through to append below (row_offset==0)
        } else {
            // ---- streaming append: validate against existing reserved/loaded columns. ----
            if (table->rows == 0 && table->vecs.empty() && table->meta.empty() && table->dicts.empty())
                return fail(400, "bad row_offset");
            if (!table->load_has_total_rows || table->load_total_rows != total_rows)
                return fail(400, "total_rows mismatch");
            if (row_offset != table->rows) return fail(400, "bad row_offset");
            if (infos.size() != table->vecs.size() + table->meta.size() + table->dicts.size())
                return fail(400, "column mismatch");
            for (const auto& ci : infos) {
                if (ci.kind == "vec") {
                    auto it = table->vecs.find(ci.name);
                    if (it == table->vecs.end()) return fail(400, "column mismatch");
                    VectorColumn* old = it->second.get();
                    auto mit = table->vec_metric.find(ci.name);
                    std::string emetric = (mit == table->vec_metric.end()) ? "dot" : mit->second;
                    if (old->dim() != ci.dim) return fail(400, "column mismatch");
                    VectorColumn::DType want = VectorColumn::DType::FP32;
                    if      (ci.dt == "FP16" || ci.dt == "FLOAT16") want = VectorColumn::DType::FP16;
                    else if (ci.dt == "INT8") want = VectorColumn::DType::INT8;
                    else want = VectorColumn::DType::FP32;
                    if (old->dtype() != want) return fail(400, "column mismatch");
                    if (emetric != ci.metric) return fail(400, "column mismatch");
                } else if (ci.kind == "dict") {
                    auto it = table->dicts.find(ci.name);
                    if (it == table->dicts.end()) return fail(400, "column mismatch");
                    const JVal* cjson = nullptr;
                    for (const JVal& c : cols) { if (jstr(jget(c, "name")) == ci.name) { cjson = &c; break; } }
                    const JVal* strs = cjson ? jget(*cjson, "strings") : nullptr;
                    if (!strs || strs->t != JVal::ARR) return fail(400, "missing strings");
                    std::vector<std::string> in;
                    for (const JVal& s : strs->a) if (s.t == JVal::STR) in.push_back(s.s);
                    if (in != it->second->id2str) return fail(400, "dict strings mismatch");
                } else {
                    auto it = table->meta.find(ci.name);
                    if (it == table->meta.end()) return fail(400, "column mismatch");
                }
            }
        }

        if (__builtin_add_overflow(table->rows, chunk_rows, &total) || total > 20000000ULL)
            return fail(400, "row limit exceeded");
        if (has_total_rows && total > total_rows) return fail(400, "chunk exceeds total_rows");

        // Pre-grow ALL involved columns before ANY column mutation.
        // On any grow failure -> 400 immediately, zero data mutations.
        for (const auto& ci : infos) {
            if (ci.kind == "vec") {
                auto itv = table->vecs.find(ci.name);
                if (itv == table->vecs.end()) return fail(400, "column mismatch");
                if (!itv->second->grow_device((size_t)total)) return fail(400, "cuda reserve failed");
            } else if (ci.kind == "dict") {
                auto it = table->dicts.find(ci.name);
                if (it == table->dicts.end()) return fail(400, "column mismatch");
                TieredColumn* col = &it->second->codes;
                const size_t need_bytes = col->size_bytes() + (size_t)ci.byts;
                if (!col->grow_device_bytes(need_bytes)) return fail(400, "cuda reserve failed");
            } else { // u32/i64/f64
                auto it = table->meta.find(ci.name);
                if (it == table->meta.end()) return fail(400, "column mismatch");
                TieredColumn* col = it->second.get();
                const size_t need_bytes = col->size_bytes() + (size_t)ci.byts;
                if (!col->grow_device_bytes(need_bytes)) return fail(400, "cuda reserve failed");
            }
        }

        // ---- append chunk (D2H-free). Record entry state for rollback safety net. ----
        struct _EntryState { std::string kind; std::string name; size_t rows_or_bytes = 0; };
        std::vector<_EntryState> _entry;
        _entry.reserve(infos.size());
        for (const auto& ci : infos) {
            if (ci.kind == "vec") {
                auto itv = table->vecs.find(ci.name);
                if (itv == table->vecs.end()) return fail(400, "column mismatch");
                _entry.push_back({"vec", ci.name, itv->second->rows()});
            } else if (ci.kind == "dict") {
                auto it = table->dicts.find(ci.name);
                if (it == table->dicts.end()) return fail(400, "column mismatch");
                _entry.push_back({"dict", ci.name, it->second->codes.size_bytes()});
            } else {
                auto it = table->meta.find(ci.name);
                if (it == table->meta.end()) return fail(400, "column mismatch");
                _entry.push_back({"meta", ci.name, it->second->size_bytes()});
            }
        }
        auto rollback_entry = [&]() {
            for (const auto& e : _entry) {
                if (e.kind == "vec") {
                    auto itv = table->vecs.find(e.name);
                    if (itv != table->vecs.end() && itv->second) itv->second->truncate_rows(e.rows_or_bytes);
                } else if (e.kind == "dict") {
                    auto it = table->dicts.find(e.name);
                    if (it != table->dicts.end() && it->second) it->second->codes.truncate_bytes(e.rows_or_bytes);
                } else {
                    auto it = table->meta.find(e.name);
                    if (it != table->meta.end() && it->second) it->second->truncate_bytes(e.rows_or_bytes);
                }
            }
        };
        for (const auto& ci : infos) {
            const unsigned char* p = raw + ci.off;
            if (ci.kind == "vec") {
                auto itv = table->vecs.find(ci.name);
                if (itv == table->vecs.end()) { rollback_entry(); return fail(400, "column mismatch"); }
                VectorColumn* vc = itv->second.get();
                const float* cdata = reinterpret_cast<const float*>(p);
                if (!vc->append_device_chunk(cdata, (size_t)chunk_rows, ci.metric == "cosine")) {
                    rollback_entry();
                    return fail(400, "cuda append failed");
                }
            } else if (ci.kind == "dict") {
                auto it = table->dicts.find(ci.name);
                if (it == table->dicts.end()) { rollback_entry(); return fail(400, "column mismatch"); }
                if (!it->second->codes.append_device_bytes(p, (size_t)ci.byts)) {
                    rollback_entry();
                    return fail(400, "cuda append failed");
                }
            } else { // u32/i64/f64
                auto it = table->meta.find(ci.name);
                if (it == table->meta.end()) { rollback_entry(); return fail(400, "column mismatch"); }
                if (!it->second->append_device_bytes(p, (size_t)ci.byts)) {
                    rollback_entry();
                    return fail(400, "cuda append failed");
                }
            }
        }
        table->rows = total;
#if defined(MATRIX_USE_CUDA)
        if (table->ivf_built) {
            if (table->ivf_centroids_d) { cudaFree(table->ivf_centroids_d); table->ivf_centroids_d = nullptr; }
            if (table->ivf_ids_d)       { cudaFree(table->ivf_ids_d);       table->ivf_ids_d = nullptr; }
            if (table->ivf_off_d)       { cudaFree(table->ivf_off_d);       table->ivf_off_d = nullptr; }
            table->ivf_built = false; table->ivf_nlist = 0; table->ivf_dim = 0;
        }
#endif
        // M18.5: OOM check after appends (each chunk, incl. finalizing)
        for (const auto& ci : infos) {
            if (ci.kind == "vec") {
                auto itv = table->vecs.find(ci.name);
                if (itv != table->vecs.end() && itv->second && itv->second->oom()) return fail(400, "cudaMalloc failed");
            } else if (ci.kind == "dict") {
                auto it = table->dicts.find(ci.name);
                if (it != table->dicts.end() && it->second && it->second->codes.oom()) return fail(400, "cudaMalloc failed");
            } else {
                auto it = table->meta.find(ci.name);
                if (it != table->meta.end() && it->second && it->second->oom()) return fail(400, "cudaMalloc failed");
            }
        }

        if (finalize) {
            if (has_total_rows && total != total_rows) return fail(400, "incomplete: rows != total_rows");
            persist_table_locked(*table, name);
        }

        status = 200;
        return std::string("{\"ok\":true,\"rows\":") + std::to_string(total) +
               ",\"appended\":" + std::to_string(chunk_rows) +
               ",\"finalized\":" + (finalize ? "true" : "false") +
               ",\"cold_borrows\":" + std::to_string(eng_.stats().cold_borrows) + "}";
    }

    // M12 T1c: POST /tables/{name}/aggregate. Scalar or grouped GPU reduce over a u32 meta
    // column with an optional same-column predicate. No commit; D4-compacts dirty u32 meta first.
    std::string aggregate(const std::string& name, const std::string& body, int& status) {
        auto fail = [&](int st, const char* msg) -> std::string { status = st; return http_error_json(msg); };
        JVal root;
        if (!jparse(body.data(), body.size(), root) || root.t != JVal::OBJ) return fail(400, "bad json");
        std::shared_ptr<M12Table> table;
        {
            std::lock_guard<std::mutex> lk(tables_mu_);
            auto it = tables_.find(name);
            if (it == tables_.end()) return fail(404, "no such table");
            table = it->second;
        }
        std::lock_guard<std::mutex> tlk(table->mu);
#if defined(MATRIX_USE_CUDA)
        // D4: fold dirty u32 meta columns on-device before the scan (zero HOST borrow).
        for (auto& kv : table->meta_wal) {
            auto& mw = *kv.second;
            if (!mw.comp) continue;
            auto colit = table->meta.find(kv.first);
            if (colit != table->meta.end()) {
                if (colit->second->delta_count() > 0) {
                    auto r = mw.comp->compact_once((uint32_t*)colit->second->device_ptr(), table->rows);
                    if (!r.ok) return fail(500, ("compaction failed: " + r.error).c_str());
                }
            } else {
                auto dit = table->dicts.find(kv.first);
                if (dit != table->dicts.end() && dit->second->codes.delta_count() > 0) {
                    auto r = mw.comp->compact_once((uint32_t*)dit->second->codes.device_ptr(), table->rows);
                    if (!r.ok) return fail(500, ("compaction failed: " + r.error).c_str());
                }
            }
        }
        // Fix4: aggregate column must be a u32 meta column (meta_wal marks u32/dict WAL cols).
        const std::string colname = jstr(jget(root, "col"));
        if (!table->meta_wal.count(colname)) return fail(400, "no such meta column");
        auto colit = table->meta.find(colname);
        if (colit == table->meta.end()) return fail(400, "no such meta column");
        TieredColumn* col = colit->second.get();
        // op: sum -> AGG_SUM, count -> AGG_COUNT
        const std::string opname = jstr(jget(root, "op"));
        MatrixAggOp op;
        if      (opname == "sum")   op = AGG_SUM;
        else if (opname == "count") op = AGG_COUNT;
        else return fail(400, "bad op");
        // where: {col,kind,value|lo,hi}. col may differ from the aggregate column; it is a
        // dict column (string value -> code) or a u32 meta column (raw value). Rows failing
        // the predicate are merged into the reduce exclusion list (predicate stays unset).
        MatrixPredicate pred{};
        const JVal* wv = jget(root, "where");
        if (wv && wv->t != JVal::NUL && wv->t != JVal::OBJ) return fail(400, "bad where");
        bool has_where = false;
        std::string wkind;
        uint32_t wa = 0, wb = 0;
        TieredColumn* wcol = nullptr;
        DictStringColumn* wdict = nullptr;
        if (wv && wv->t == JVal::OBJ) {
            has_where = true;
            const std::string wcolname = jstr(jget(*wv, "col"));
            wkind = jstr(jget(*wv, "kind"));
            if (wkind != "eq" && wkind != "le" && wkind != "between") return fail(400, "bad where kind");
            auto wdit = table->dicts.find(wcolname);
            auto wmit = table->meta.find(wcolname);
            if (wdit != table->dicts.end() && table->meta_wal.count(wcolname)) {
                wdict = wdit->second.get();
                wcol  = &wdit->second->codes;
            } else if (wmit != table->meta.end() && table->meta_wal.count(wcolname)) {
                wcol = wmit->second.get();
            } else return fail(400, "bad where column");
            auto resolve = [&](const char* key, uint32_t& out) -> bool {
                const JVal* jv = jget(*wv, key);
                if (wdict) {
                    if (!jv || jv->t != JVal::STR) return false;
                    const uint32_t code = wdict->id_of(jv->s);
                    if (code == UINT32_MAX) return false;
                    out = code; return true;
                }
                return j_u32(jv, out);
            };
            if (wkind == "eq" || wkind == "le") {
                uint32_t v = 0; if (!resolve("value", v)) return fail(400, "bad where value");
                wa = wb = v;
            } else {
                uint32_t lo = 0, hi = 0;
                if (!resolve("lo", lo) || !resolve("hi", hi)) return fail(400, "bad where range");
                if (lo > hi) return fail(400, "bad where range");
                wa = lo; wb = hi;
            }
        }
        const size_t rows = table->rows;
        // M15B/M15D: exclude tombstoned rows plus rows failing the optional where predicate
        // (sorted ascending, deduped) from both reduce paths.
        std::vector<uint32_t> excl_h = dead_rows_locked(*table);
        if (has_where) {
            wcol->migrate_to(MemorySpace::HOST);
            const unsigned char* wp = wcol->host_ptr();
            std::vector<uint32_t> vals((size_t)rows);
            if (rows && wp) std::memcpy(vals.data(), wp, (size_t)rows * sizeof(uint32_t));
            wcol->migrate_to(MemorySpace::DEVICE);
            for (size_t i = 0; i < (size_t)rows; ++i) {
                const uint32_t v = vals[i];
                bool ok;
                if (wkind == "eq")            ok = (v == wa);
                else if (wkind == "le")       ok = (v <= wa);
                else                          ok = (v >= wa && v <= wb);
                if (!ok) excl_h.push_back((uint32_t)i);
            }
            std::sort(excl_h.begin(), excl_h.end());
            excl_h.erase(std::unique(excl_h.begin(), excl_h.end()), excl_h.end());
        }
        uint32_t* d_excl = nullptr;
        if (!excl_h.empty()) {
            cudaError_t ce = cudaMalloc((void**)&d_excl, excl_h.size() * sizeof(uint32_t));
            if (ce != cudaSuccess) return fail(400, "cudaMalloc failed");
            ce = cudaMemcpy(d_excl, excl_h.data(), excl_h.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
            if (ce != cudaSuccess) { cudaFree(d_excl); return fail(400, "cudaMemcpy failed"); }
        }
        const size_t excl_n = excl_h.size();
        uint64_t deltas = 0;
        for (auto& kv : table->meta) deltas += kv.second->delta_count();
        const auto t0 = std::chrono::high_resolution_clock::now();
        const JVal* gbv = jget(root, "group_by");
        std::string out;
        if (!gbv || gbv->t == JVal::NUL) {
            // scalar reduce
            const uint64_t value = matrix_gpu_reduce_dev_u32(col->device_ptr(), rows, pred, op, false, nullptr, d_excl, excl_n, nullptr);
            cudaDeviceSynchronize();
            const auto t1 = std::chrono::high_resolution_clock::now();
            const double gpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            out = "{\"ok\":true,\"value\":" + std::to_string(value) + ",\"gpu_ms\":";
            { char b[32]; std::snprintf(b, sizeof(b), "%g", gpu_ms); out += b; }
            out += ",\"cold_borrows\":" + std::to_string(eng_.stats().cold_borrows) +
                   ",\"deltas\":" + std::to_string(deltas) + "}";
        } else {
            // Fix5 (M12): group_by is DICT ONLY (u32 1024 hardcode removed).
            const std::string gbname = jstr(gbv);
            const void* keys_dev;
            uint32_t num_groups;
            auto dit  = table->dicts.find(gbname);
            if (dit != table->dicts.end()) {
                keys_dev   = dit->second->codes.device_ptr();
                num_groups = (uint32_t)dit->second->id2str.size();
            } else return fail(400, "group_by requires dict column");
            // Pre-validate all group keys < num_groups before any GPU group work (defensive).
            {
                std::vector<uint32_t> hkeys((size_t)rows);
                cudaError_t ce = cudaMemcpy(hkeys.data(), keys_dev, (size_t)rows * sizeof(uint32_t), cudaMemcpyDeviceToHost);
                if (ce != cudaSuccess) return fail(500, "cudaMemcpy keys");
                for (size_t i = 0; i < (size_t)rows; ++i) {
                    if (hkeys[i] >= num_groups) return fail(400, "group key out of range");
                }
            }
            std::vector<uint64_t> g(num_groups);
            matrix_gpu_group_reduce_dev(keys_dev, col->device_ptr(), rows, num_groups, op, pred, false, g.data(), nullptr, d_excl, excl_n, nullptr);
            cudaDeviceSynchronize();
            const auto t1 = std::chrono::high_resolution_clock::now();
            const double gpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            out = "{\"ok\":true,\"groups\":[";
            for (uint32_t i = 0; i < num_groups; ++i) {
                if (i) out += ',';
                out += "{\"id\":" + std::to_string(i) + ",\"value\":" + std::to_string(g[i]) + "}";
            }
            out += "],\"gpu_ms\":"; { char b[32]; std::snprintf(b, sizeof(b), "%g", gpu_ms); out += b; }
            out += ",\"cold_borrows\":" + std::to_string(eng_.stats().cold_borrows) +
                   ",\"deltas\":" + std::to_string(deltas) + "}";
        }
        if (d_excl) cudaFree(d_excl);
        status = 200;
        return out;
#else
        (void)body;
        return fail(400, "cuda required");
#endif
    }

    // M18.5: batched core. Table mu held, meta compacted, filters resolved/uploaded.
    // Fills out_hits[qi] with top-k (score desc,row asc). Returns "" on success.
    // Fallbacks: nprobe==0+int8 and nprobe==0+fp32 use serial run_one_search loop.
    std::string run_batched_core(M12Table& table, VectorColumn* vec, size_t dim, size_t rows,
                                 const std::vector<std::vector<float>>& queries_in, int k,
                                 const std::string& quant, bool cosine, int nprobe_req,
                                 const std::vector<const uint32_t*>& fptrs,
                                 const std::vector<M10Filter>& fs,
                                 const uint32_t* const* d_fptrs, const M10Filter* d_fs, int fM,
                                 int* d_mask,
                                 std::vector<std::vector<std::pair<float,uint32_t>>>& out_hits,
                                 double& total_gpu_ms_out,
                                 int& nprobe_out, bool& use_ivf_out) {
#if defined(MATRIX_USE_CUDA)
        const int B = (int)queries_in.size();
        out_hits.assign((size_t)B, {});
        total_gpu_ms_out = 0.0;
        int nprobe = nprobe_req;
        bool use_ivf = (nprobe > 0 && table.ivf_built);
        if (use_ivf) {
            if (quant != "fp16" && quant != "int8") return "ivf requires fp16/int8 table";
            if (nprobe > table.ivf_nlist) nprobe = table.ivf_nlist;
        }
        nprobe_out = nprobe;
        use_ivf_out = use_ivf;

        // Normalize queries for cosine (copy). Same rule as run_one_search.
        std::vector<std::vector<float>> queries = queries_in;
        if (cosine) {
            for (auto& q : queries) {
                double nrm = 0.0;
                for (float v : q) nrm += (double)v * v;
                nrm = std::sqrt(nrm);
                if (nrm > 0.0) for (float& v : q) v = (float)(v / nrm);
            }
        }

        // Documented fallback: INT8 exact batch deferred; fp32 exact unchanged.
        // fp16 exact batched path does not apply mask/filters in-kernel; fall back when present.
        if (!use_ivf && (quant == "int8" || quant == "fp32" || d_mask != nullptr || fM > 0)) {
            for (int qi = 0; qi < B; ++qi) {
                double gpu_ms = 0.0;
                std::string serr = run_one_search(table, vec, dim, rows, queries[qi], k, quant, cosine, nprobe_req,
                                                  fptrs, fs, d_fptrs, d_fs, fM, d_mask, out_hits[(size_t)qi], gpu_ms);
                if (!serr.empty()) return serr;
                total_gpu_ms_out += gpu_ms;
            }
            return "";
        }

        // Upload d_queries B×D once (row-major).
        std::vector<float> hq((size_t)B * dim, 0.0f);
        for (int qi = 0; qi < B; ++qi)
            for (size_t d = 0; d < dim; ++d) hq[(size_t)qi * dim + d] = queries[(size_t)qi][d];
        float* d_queries = nullptr;
        cudaError_t _cq = cudaMalloc(&d_queries, (size_t)B * dim * sizeof(float));
        if (_cq != cudaSuccess || d_queries == nullptr) {
            if (d_queries) cudaFree(d_queries);
            return std::string("batched_core: cudaMalloc d_queries failed err=") + std::to_string((int)_cq);
        }
        cudaError_t _cq2 = cudaMemcpy(d_queries, hq.data(), (size_t)B * dim * sizeof(float), cudaMemcpyHostToDevice);
        if (_cq2 != cudaSuccess) {
            cudaFree(d_queries);
            return std::string("batched_core: cudaMemcpy d_queries failed err=") + std::to_string((int)_cq2);
        }

        cublasHandle_t tl_h = nullptr;
        cublasStatus_t _cb = cublasCreate(&tl_h);
        if (_cb != CUBLAS_STATUS_SUCCESS || tl_h == nullptr) {
            if (tl_h) cublasDestroy(tl_h);
            cudaFree(d_queries);
            return std::string("batched_core: cublasCreate failed st=") + std::to_string((int)_cb);
        }
        cublasSetMathMode(tl_h, CUBLAS_DEFAULT_MATH);

        const auto t0 = std::chrono::high_resolution_clock::now();

        if (use_ivf) {
            // ONE sgemm centroids(Nlist×D)×queries(D×B)→Nlist×B
            const int nlist = table.ivf_nlist;
            const int ivfD = table.ivf_dim;
            float* d_cscores = nullptr;
            cudaError_t _ec = cudaMalloc(&d_cscores, (size_t)nlist * (size_t)B * sizeof(float));
            if (_ec != cudaSuccess || d_cscores == nullptr) {
                if (d_cscores) cudaFree(d_cscores);
                cublasDestroy(tl_h);
                cudaFree(d_queries);
                return std::string("batched_core: cudaMalloc d_cscores failed err=") + std::to_string((int)_ec);
            }
            const float alpha = 1.0f, beta0 = 0.0f;
            // scores_col(nlist x B) = centroids_cm(ivfD x nlist)^T ? we want (nlist x B)
            // centroids stored as (nlist x ivfD) row-major on device = (ivfD x nlist) col-major, lda=ivfD
            // queries (B x ivfD) row-major = (ivfD x B) col-major, ldb=ivfD
            // result (nlist x B) col-major ldc=nlist => row-major (B x nlist)
            cublasStatus_t _sg = cublasSgemm(tl_h, CUBLAS_OP_T, CUBLAS_OP_N,
                        nlist, B, ivfD,
                        &alpha,
                        (const float*)table.ivf_centroids_d, ivfD,
                        d_queries, ivfD,
                        &beta0,
                        d_cscores, nlist);
            if (_sg != CUBLAS_STATUS_SUCCESS) {
                cudaFree(d_cscores);
                cublasDestroy(tl_h);
                cudaFree(d_queries);
                return std::string("batched_core: cublasSgemm centroids failed st=") + std::to_string((int)_sg);
            }
            std::vector<float> h_cs((size_t)nlist * (size_t)B);
            cudaError_t _ec2 = cudaMemcpy(h_cs.data(), d_cscores, h_cs.size() * sizeof(float), cudaMemcpyDeviceToHost);
            cudaFree(d_cscores);
            if (_ec2 != cudaSuccess) {
                cublasDestroy(tl_h);
                cudaFree(d_queries);
                return std::string("batched_core: cudaMemcpy d_cscores D2H failed err=") + std::to_string((int)_ec2);
            }

            // host top-nprobe per query (B small)
            const int np = std::min(nprobe, nlist);
            std::vector<uint32_t> h_probe((size_t)B * (size_t)np, 0);
            std::vector<int> cidx((size_t)nlist);
            for (int qi = 0; qi < B; ++qi) {
                for (int i = 0; i < nlist; ++i) cidx[(size_t)i] = i;
                const float* row = h_cs.data() + (size_t)qi * (size_t)nlist;
                std::partial_sort(cidx.begin(), cidx.begin() + np, cidx.end(),
                                  [&](int a, int b) { return row[a] > row[b]; });
                for (int i = 0; i < np; ++i) h_probe[(size_t)qi * (size_t)np + (size_t)i] = (uint32_t)cidx[(size_t)i];
            }
            uint32_t* d_probe_all = nullptr;
            cudaError_t _ep = cudaMalloc(&d_probe_all, h_probe.size() * sizeof(uint32_t));
            if (_ep != cudaSuccess || d_probe_all == nullptr) {
                if (d_probe_all) cudaFree(d_probe_all);
                cublasDestroy(tl_h);
                cudaFree(d_queries);
                return std::string("batched_core: cudaMalloc d_probe_all failed err=") + std::to_string((int)_ep);
            }
            cudaError_t _ep2 = cudaMemcpy(d_probe_all, h_probe.data(), h_probe.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
            if (_ep2 != cudaSuccess) {
                cudaFree(d_probe_all);
                cublasDestroy(tl_h);
                cudaFree(d_queries);
                return std::string("batched_core: cudaMemcpy d_probe_all failed err=") + std::to_string((int)_ep2);
            }

            const int grid0 = (int)(((size_t)rows + 255) / 256);
            int g = grid0 < 1024 ? grid0 : 1024; if (g < 1) g = 1;
            const size_t cand = (size_t)g * (size_t)k;
            std::vector<VectorTopKHit> out((size_t)B * cand);
            std::vector<int> out_n((size_t)B, 0);

            if (quant == "fp16") {
                if (!matrix_gpu_vector_topk_dev_fp16_clist_batched(
                    (const __half*)vec->device_fp16(), d_queries, B, np,
                    d_mask, (const uint32_t* const*)d_fptrs, d_fs, fM,
                    rows, dim, k, out.data(), out_n.data(),
                    nullptr, nullptr, nullptr, true, cand,
                    d_probe_all, np, table.ivf_off_d, table.ivf_ids_d)) {
                    cudaFree(d_probe_all); cudaFree(d_queries); cublasDestroy(tl_h);
                    return "batched_core: fp16_clist_batched cudaMalloc/cudaMemcpy failed";
                }
            } else {
                if (!matrix_gpu_vector_topk_dev_int8_clist_batched(
                    (const int8_t*)vec->device_int8(), vec->scale(), vec->global_scale(),
                    d_queries, B, np,
                    d_mask, (const uint32_t* const*)d_fptrs, d_fs, fM,
                    rows, dim, k, out.data(), out_n.data(),
                    nullptr, nullptr, nullptr, true, cand,
                    d_probe_all, np, table.ivf_off_d, table.ivf_ids_d)) {
                    cudaFree(d_probe_all); cudaFree(d_queries); cublasDestroy(tl_h);
                    return "batched_core: int8_clist_batched cudaMalloc/cudaMemcpy failed";
                }
            }
            cudaFree(d_probe_all);
            cudaFree(d_queries);

            for (int qi = 0; qi < B; ++qi) {
                auto& hv = out_hits[(size_t)qi];
                hv.clear();
                const int n = out_n[(size_t)qi];
                hv.reserve((size_t)n);
                for (int i = 0; i < n; ++i) {
                    const auto& h = out[(size_t)qi * cand + (size_t)i];
                    if (h.row_id == 0xFFFFFFFFu) continue;
                    hv.emplace_back(h.score, h.row_id);
                }
                std::sort(hv.begin(), hv.end(), [](const auto& a, const auto& b) {
                    if (a.first != b.first) return a.first > b.first;
                    return a.second < b.second;
                });
                if ((int)hv.size() > k) hv.resize((size_t)k);
            }
            const auto t1 = std::chrono::high_resolution_clock::now();
            total_gpu_ms_out = std::chrono::duration<double, std::milli>(t1 - t0).count();
            cublasDestroy(tl_h);
            return "";
        }

        // nprobe==0 + fp16: row tiles of 1M rows, dequant FP16->FP32 + sgemm FP32, batched_row_topk_kernel per tile, host merge.
        // (fp32/int8 exact handled by serial fallback above)
        {
            size_t tile_rows = 1000000;
            // Query free VRAM once before tiling loop / any tile allocs.
            size_t _fr_vram = 0, _tot_vram = 0;
            cudaError_t _mi_vram = cudaMemGetInfo(&_fr_vram, &_tot_vram);
            if (_mi_vram != cudaSuccess) {
                cudaFree(d_queries); cublasDestroy(tl_h);
                return std::string("batched_exact_topk: cudaMemGetInfo failed err=") + std::to_string((int)_mi_vram);
            }
            const size_t floor_rows = 16384;
            const size_t floor_bytes = floor_rows * (size_t)dim * 4 * 4; // floor: free_bytes/4/dim/4 >= floor_rows
            if (_fr_vram < floor_bytes) {
                cudaFree(d_queries); cublasDestroy(tl_h);
                return "insufficient GPU memory";
            }
            size_t vram_tile_rows = _fr_vram / 4 / (size_t)dim / 4; // tile bytes <= free/4
            if (vram_tile_rows < floor_rows) vram_tile_rows = floor_rows;
            if (vram_tile_rows > 1048576) vram_tile_rows = 1048576;
            tile_rows = vram_tile_rows;
            // 1GiB absolute cap (take min of both).
            while (tile_rows > 250000 && ((size_t)B * tile_rows * sizeof(float)) > (size_t)1024 * 1024 * 1024) {
                tile_rows /= 2;
                if (tile_rows < 250000) tile_rows = 250000;
            }
            if (tile_rows > rows) tile_rows = rows;
            if (tile_rows == 0) tile_rows = 1;

            float* d_vec_fp32 = nullptr;
            float* d_scores = nullptr;
            VectorTopKHit* d_out = nullptr;
            int* d_out_n = nullptr;
            cudaError_t _ce = cudaMalloc(&d_vec_fp32, tile_rows * dim * sizeof(float));
            if (_ce != cudaSuccess) { cudaFree(d_queries); cublasDestroy(tl_h); return std::string("batched_exact_topk: cudaMalloc d_vec_fp32 failed err=") + std::to_string((int)_ce); }
            _ce = cudaMalloc(&d_scores, (size_t)B * tile_rows * sizeof(float));
            if (_ce != cudaSuccess) { cudaFree(d_vec_fp32); cudaFree(d_queries); cublasDestroy(tl_h); return std::string("batched_exact_topk: cudaMalloc d_scores failed err=") + std::to_string((int)_ce); }
            _ce = cudaMalloc(&d_out, (size_t)B * (size_t)k * sizeof(VectorTopKHit));
            if (_ce != cudaSuccess) { cudaFree(d_scores); cudaFree(d_vec_fp32); cudaFree(d_queries); cublasDestroy(tl_h); return std::string("batched_exact_topk: cudaMalloc d_out failed err=") + std::to_string((int)_ce); }
            _ce = cudaMalloc(&d_out_n, (size_t)B * sizeof(int));
            if (_ce != cudaSuccess) { cudaFree(d_out); cudaFree(d_scores); cudaFree(d_vec_fp32); cudaFree(d_queries); cublasDestroy(tl_h); return std::string("batched_exact_topk: cudaMalloc d_out_n failed err=") + std::to_string((int)_ce); }

            std::vector<VectorTopKHit> h_out((size_t)B * (size_t)k);
            std::vector<int> h_n((size_t)B, 0);
            // per-query best-k accumulators
            std::vector<std::vector<std::pair<float,uint32_t>>> acc((size_t)B);

            for (size_t row_off = 0; row_off < rows; row_off += tile_rows) {
                int cur = (int)std::min(tile_rows, rows - row_off);
                const int tpb = 256;
                const int total = cur * (int)dim;
                const int blocks_deq = (total + tpb - 1) / tpb;
                m18_dequant_rows_to_fp32<<<blocks_deq, tpb>>>(
                    nullptr,
                    static_cast<const __half*>(vec->device_fp16()),
                    nullptr, nullptr,
                    1 /*FP16*/, d_vec_fp32, (int)dim, cur, (int)row_off);
                cudaError_t deq_err = cudaGetLastError();
                if (deq_err != cudaSuccess) {
                    size_t _fr=0,_tot=0; cudaError_t _mi = cudaMemGetInfo(&_fr,&_tot);
                    std::string _ms = (_mi==cudaSuccess)?(" freeMb="+std::to_string((unsigned long long)(_fr/(1024*1024)))+" totalMb="+std::to_string((unsigned long long)(_tot/(1024*1024)))):(" memInfoErr="+std::to_string((int)_mi));
                    cudaFree(d_out_n); cudaFree(d_out); cudaFree(d_scores); cudaFree(d_vec_fp32); cudaFree(d_queries); cublasDestroy(tl_h);
                    return std::string("batched_exact_topk: dequant failed err=") + std::to_string((int)deq_err) + _ms;
                }

                const float alpha = 1.0f, beta0 = 0.0f;
                // scores(cur x B) col-major = row-major (B x cur)
                cublasStatus_t st = cublasSgemm(tl_h, CUBLAS_OP_T, CUBLAS_OP_N,
                                                /*m=*/cur, /*n=*/B, /*k=*/(int)dim,
                                                &alpha,
                                                d_vec_fp32, (int)dim,
                                                d_queries, (int)dim,
                                                &beta0,
                                                d_scores, /*ldc=*/cur);
                if (st != CUBLAS_STATUS_SUCCESS) {
                    size_t _fr=0,_tot=0; cudaError_t _mi = cudaMemGetInfo(&_fr,&_tot);
                    std::string _ms = (_mi==cudaSuccess)?(" freeMb="+std::to_string((unsigned long long)(_fr/(1024*1024)))+" totalMb="+std::to_string((unsigned long long)(_tot/(1024*1024)))):(" memInfoErr="+std::to_string((int)_mi));
                    cudaFree(d_out_n); cudaFree(d_out); cudaFree(d_scores); cudaFree(d_vec_fp32); cudaFree(d_queries); cublasDestroy(tl_h);
                    return std::string("batched_exact_topk: cublasSgemm failed st=") + std::to_string((int)st) + _ms;
                }
                cudaError_t _me = cudaMemset(d_out_n, 0, (size_t)B * sizeof(int));
                if (_me != cudaSuccess) {
                    cudaFree(d_out_n); cudaFree(d_out); cudaFree(d_scores); cudaFree(d_vec_fp32); cudaFree(d_queries); cublasDestroy(tl_h);
                    return std::string("batched_exact_topk: cudaMemset d_out_n failed err=") + std::to_string((int)_me);
                }
                const int TPB = 256;
                batched_row_topk_kernel<<<B, TPB>>>(d_scores, cur, B, k, d_out, d_out_n);
                cudaError_t _ke = cudaGetLastError();
                if (_ke != cudaSuccess) {
                    cudaFree(d_out_n); cudaFree(d_out); cudaFree(d_scores); cudaFree(d_vec_fp32); cudaFree(d_queries); cublasDestroy(tl_h);
                    return std::string("batched_exact_topk: batched_row_topk_kernel failed err=") + std::to_string((int)_ke);
                }
                cudaError_t _sy = cudaDeviceSynchronize();
                if (_sy != cudaSuccess) {
                    cudaFree(d_out_n); cudaFree(d_out); cudaFree(d_scores); cudaFree(d_vec_fp32); cudaFree(d_queries); cublasDestroy(tl_h);
                    return std::string("batched_exact_topk: cudaDeviceSynchronize failed err=") + std::to_string((int)_sy);
                }
                cudaError_t _cp1 = cudaMemcpy(h_out.data(), d_out, (size_t)B * (size_t)k * sizeof(VectorTopKHit), cudaMemcpyDeviceToHost);
                if (_cp1 != cudaSuccess) {
                    cudaFree(d_out_n); cudaFree(d_out); cudaFree(d_scores); cudaFree(d_vec_fp32); cudaFree(d_queries); cublasDestroy(tl_h);
                    return std::string("batched_exact_topk: cudaMemcpy d_out failed err=") + std::to_string((int)_cp1);
                }
                cudaError_t _cp2 = cudaMemcpy(h_n.data(), d_out_n, (size_t)B * sizeof(int), cudaMemcpyDeviceToHost);
                if (_cp2 != cudaSuccess) {
                    cudaFree(d_out_n); cudaFree(d_out); cudaFree(d_scores); cudaFree(d_vec_fp32); cudaFree(d_queries); cublasDestroy(tl_h);
                    return std::string("batched_exact_topk: cudaMemcpy d_out_n failed err=") + std::to_string((int)_cp2);
                }
                for (int qi = 0; qi < B; ++qi) {
                    int n = h_n[(size_t)qi]; if (n > k) n = k;
                    auto& a = acc[(size_t)qi];
                    for (int i = 0; i < n; ++i) {
                        const auto& h = h_out[(size_t)qi * (size_t)k + (size_t)i];
                        if (h.row_id == 0xFFFFFFFFu) continue;
                        a.emplace_back(h.score, (uint32_t)((size_t)h.row_id + row_off));
                    }
                    if ((int)a.size() > k * 2) {
                        std::partial_sort(a.begin(), a.begin() + k, a.end(), [](const auto& x, const auto& y){
                            if (x.first != y.first) return x.first > y.first; return x.second < y.second; });
                        a.resize((size_t)k);
                    }
                }
            }

            for (int qi = 0; qi < B; ++qi) {
                auto& a = acc[(size_t)qi];
                std::sort(a.begin(), a.end(), [](const auto& x, const auto& y){
                    if (x.first != y.first) return x.first > y.first; return x.second < y.second; });
                if ((int)a.size() > k) a.resize((size_t)k);
                out_hits[(size_t)qi] = std::move(a);
            }

            cudaFree(d_out_n); cudaFree(d_out); cudaFree(d_scores); cudaFree(d_vec_fp32); cudaFree(d_queries);
            cublasDestroy(tl_h);
            const auto t1 = std::chrono::high_resolution_clock::now();
            total_gpu_ms_out = std::chrono::duration<double, std::milli>(t1 - t0).count();
            return "";
        }
#else
        (void)table; (void)vec; (void)dim; (void)rows; (void)queries_in; (void)k; (void)quant; (void)cosine; (void)nprobe_req;
        (void)fptrs; (void)fs; (void)d_fptrs; (void)d_fs; (void)fM; (void)d_mask; (void)out_hits; (void)total_gpu_ms_out; (void)nprobe_out; (void)use_ivf_out;
        return "cuda required";
#endif
    }

    // M18: per-query search core. Table mu held, meta compacted, filters resolved/uploaded.
    // Moves the original vector_search execution body (no logic change). Returns "" on success.
    std::string run_one_search(M12Table& table, VectorColumn* vec, size_t dim, size_t rows,
                               std::vector<float> query, int k, const std::string& quant,
                               bool cosine, int nprobe_req,
                               const std::vector<const uint32_t*>& fptrs,
                               const std::vector<M10Filter>& fs,
                               const uint32_t* const* d_fptrs, const M10Filter* d_fs, int fM,
                               int* d_mask,
                               std::vector<std::pair<float,uint32_t>>& hits,
                               double& gpu_ms_out) {
#if defined(MATRIX_USE_CUDA)
        int nprobe = nprobe_req;
        bool use_ivf = (nprobe > 0 && table.ivf_built);
        if (use_ivf) {
            if (quant != "fp16" && quant != "int8") return "ivf requires fp16/int8 table";
            if (nprobe > table.ivf_nlist) nprobe = table.ivf_nlist;
        }
        // M15E: cosine is served by a normalized-on-load column. Require the column's
        // stored metric to be "cosine", then normalize the host query; the kernels keep
        // their plain dot path (unit query · unit rows == cosine). cosine=false stays dot.
        if (cosine) {
            double nrm = 0.0;
            for (float v : query) nrm += (double)v * v;
            nrm = std::sqrt(nrm);
            if (nrm > 0.0)
                for (float& v : query) v = (float)(v / nrm);
        }
        int grid = (int)((rows + 255) / 256); if (grid > 1024) grid = 1024; if (grid < 1) grid = 1;
        const size_t cand = (size_t)grid * (size_t)(k > 1 ? k : 1);
        // Per-request query buffer (no thread_local state).
        float* d_query = nullptr;
        cudaError_t _dqe = cudaMalloc(&d_query, dim * sizeof(float));
        if (_dqe != cudaSuccess || d_query == nullptr) {
            if (d_query) cudaFree(d_query);
            return std::string("vector_search: cudaMalloc d_query failed err=") + std::to_string((int)_dqe);
        }
        cudaError_t _dqe2 = cudaMemcpy(d_query, query.data(), dim * sizeof(float), cudaMemcpyHostToDevice);
        if (_dqe2 != cudaSuccess) {
            cudaFree(d_query);
            return std::string("vector_search: cudaMemcpy d_query failed err=") + std::to_string((int)_dqe2);
        }
        cublasHandle_t tl_h = nullptr;
        float* d_cscores = nullptr;
        uint32_t* d_probe = nullptr;
        auto cleanup_all = [&]() {
            if (d_probe) cudaFree(d_probe);
            if (d_cscores) cudaFree(d_cscores);
            if (tl_h) cublasDestroy(tl_h);
            if (d_query) cudaFree(d_query);
        };
        hits.clear();
        const auto t0 = std::chrono::high_resolution_clock::now();
        if (quant == "fp16" || quant == "int8") {
            // M18.5 IVF: GPU-native cluster selection via clist kernels (no host row mask).
            const uint32_t* d_probe_clusters = nullptr;
            int np = 0;
            if (use_ivf) {
                const int nlist = table.ivf_nlist;
                const int ivfD = table.ivf_dim;
                // Per-request cuBLAS handle (no thread_local state).
                cublasStatus_t _cb = cublasCreate(&tl_h);
                if (_cb != CUBLAS_STATUS_SUCCESS || tl_h == nullptr) {
                    if (tl_h) { cublasDestroy(tl_h); tl_h = nullptr; }
                    cleanup_all();
                    return std::string("vector_search: cublasCreate failed st=") + std::to_string((int)_cb);
                }
                // Per-request centroid-score buffer.
                cudaError_t _ce = cudaMalloc(&d_cscores, (size_t)nlist * sizeof(float));
                if (_ce != cudaSuccess || d_cscores == nullptr) {
                    if (d_cscores) { cudaFree(d_cscores); d_cscores = nullptr; }
                    cleanup_all();
                    return std::string("vector_search: cudaMalloc d_cscores failed err=") + std::to_string((int)_ce);
                }
                const float alpha = 1.0f, beta0 = 0.0f;
                // ONE cublasSgemm: scores(1xnlist) = query(1xD) x centroids(Dxnlist)
                cublasStatus_t _sg = cublasSgemm(tl_h, CUBLAS_OP_T, CUBLAS_OP_N,
                            nlist, 1, ivfD,
                            &alpha,
                            (const float*)table.ivf_centroids_d, ivfD,
                            d_query, ivfD,
                            &beta0,
                            d_cscores, nlist);
                if (_sg != CUBLAS_STATUS_SUCCESS) {
                    cleanup_all();
                    return std::string("vector_search: cublasSgemm centroids failed st=") + std::to_string((int)_sg);
                }
                // D2H ONLY centroid scores (nlist*4B).
                std::vector<float> h_cscores((size_t)nlist);
                cudaError_t _cp = cudaMemcpy(h_cscores.data(), d_cscores, (size_t)nlist * sizeof(float), cudaMemcpyDeviceToHost);
                if (_cp != cudaSuccess) {
                    cleanup_all();
                    return std::string("vector_search: cudaMemcpy d_cscores D2H failed err=") + std::to_string((int)_cp);
                }
                // top-nprobe centroid indices by score (desc)
                std::vector<int> cidx((size_t)nlist);
                for (int i = 0; i < nlist; ++i) cidx[i] = i;
                np = std::min(nprobe, nlist);
                std::partial_sort(cidx.begin(), cidx.begin() + np, cidx.end(),
                                  [&](int a, int b) { return h_cscores[a] > h_cscores[b]; });
                // Upload probe cluster ids (nprobe u32, ONE H2D ≤512B).
                if (np > 0) {
                    cudaError_t _pe = cudaMalloc(&d_probe, (size_t)np * sizeof(uint32_t));
                    if (_pe != cudaSuccess || d_probe == nullptr) {
                        if (d_probe) { cudaFree(d_probe); d_probe = nullptr; }
                        cleanup_all();
                        return std::string("vector_search: cudaMalloc d_probe failed err=") + std::to_string((int)_pe);
                    }
                    std::vector<uint32_t> h_probe((size_t)np);
                    for (int i = 0; i < np; ++i) h_probe[(size_t)i] = (uint32_t)cidx[(size_t)i];
                    cudaError_t _pp = cudaMemcpy(d_probe, h_probe.data(), (size_t)np * sizeof(uint32_t), cudaMemcpyHostToDevice);
                    if (_pp != cudaSuccess) {
                        cleanup_all();
                        return std::string("vector_search: cudaMemcpy d_probe H2D failed err=") + std::to_string((int)_pp);
                    }
                }
                d_probe_clusters = d_probe;
            }
            std::vector<VectorTopKHit> out(cand); int on = 0;
            if (quant == "fp16") {
                if (use_ivf) {
                    if (!matrix_gpu_vector_topk_dev_fp16_clist((const __half*)vec->device_fp16(), d_query, d_mask, (const uint32_t* const*)d_fptrs, d_fs, fM, rows, dim, k, out.data(), &on, nullptr, nullptr, nullptr, true, cand, d_probe_clusters, np, table.ivf_off_d, table.ivf_ids_d)) { cleanup_all(); return "vector_search: fp16_clist cudaMalloc/cudaMemcpy failed"; }
                } else {
                    if (!matrix_gpu_vector_topk_dev_fp16_devfilt((const __half*)vec->device_fp16(), d_query, d_mask, (const uint32_t* const*)d_fptrs, d_fs, fM, rows, dim, k, out.data(), &on, nullptr, nullptr, nullptr, true, cand)) { cleanup_all(); return "vector_search: fp16_devfilt cudaMalloc/cudaMemcpy failed"; }
                }
            } else {
                if (use_ivf) {
                    if (!matrix_gpu_vector_topk_dev_int8_clist((const int8_t*)vec->device_int8(), vec->scale(), vec->global_scale(), d_query, d_mask, (const uint32_t* const*)d_fptrs, d_fs, fM, rows, dim, k, out.data(), &on, nullptr, nullptr, nullptr, true, cand, d_probe_clusters, np, table.ivf_off_d, table.ivf_ids_d)) { cleanup_all(); return "vector_search: int8_clist cudaMalloc/cudaMemcpy failed"; }
                } else {
                    if (!matrix_gpu_vector_topk_dev_int8_devfilt((const int8_t*)vec->device_int8(), vec->scale(), vec->global_scale(), d_query, d_mask, (const uint32_t* const*)d_fptrs, d_fs, fM, rows, dim, k, out.data(), &on, nullptr, nullptr, nullptr, true, cand)) { cleanup_all(); return "vector_search: int8_devfilt cudaMalloc/cudaMemcpy failed"; }
                }
            }
            hits.reserve((size_t)on);
            for (int i = 0; i < on; ++i) hits.emplace_back(out[i].score, out[i].row_id);
        } else {
            uint32_t* d_ids = nullptr; float* d_scores = nullptr; unsigned* d_n = nullptr;
            cudaError_t _ae = cudaMalloc(&d_ids, cand * sizeof(uint32_t));
            if (_ae != cudaSuccess) { cleanup_all(); return std::string("vector_search: cudaMalloc d_ids failed err=") + std::to_string((int)_ae); }
            _ae = cudaMalloc(&d_scores, cand * sizeof(float));
            if (_ae != cudaSuccess) { cudaFree(d_ids); cleanup_all(); return std::string("vector_search: cudaMalloc d_scores failed err=") + std::to_string((int)_ae); }
            _ae = cudaMalloc(&d_n, sizeof(unsigned));
            if (_ae != cudaSuccess) { cudaFree(d_scores); cudaFree(d_ids); cleanup_all(); return std::string("vector_search: cudaMalloc d_n failed err=") + std::to_string((int)_ae); }
            if (!matrix_gpu_vector_topk_dev_mand_devfilt(vec->device_ptr(), rows, dim,
                                                    (const uint32_t* const*)d_fptrs, d_fs, fM,
                                                    d_query, k, false, d_ids, d_scores, d_n, d_mask)) {
                cudaFree(d_ids); cudaFree(d_scores); cudaFree(d_n); cleanup_all();
                return "vector_search: mand_devfilt cudaMalloc/cudaMemcpy failed";
            }
            cudaError_t _sy = cudaDeviceSynchronize();
            if (_sy != cudaSuccess) { cudaFree(d_ids); cudaFree(d_scores); cudaFree(d_n); cleanup_all(); return std::string("vector_search: cudaDeviceSynchronize failed err=") + std::to_string((int)_sy); }
            unsigned n = 0;
            cudaError_t _cpn = cudaMemcpy(&n, d_n, sizeof(unsigned), cudaMemcpyDeviceToHost);
            if (_cpn != cudaSuccess) { cudaFree(d_ids); cudaFree(d_scores); cudaFree(d_n); cleanup_all(); return std::string("vector_search: cudaMemcpy d_n failed err=") + std::to_string((int)_cpn); }
            if (n > cand) n = (unsigned)cand;
            std::vector<uint32_t> h_ids(n);
            std::vector<float> h_scores(n);
            if (n > 0) {
                cudaError_t _cpi = cudaMemcpy(h_ids.data(), d_ids, (size_t)n * sizeof(uint32_t), cudaMemcpyDeviceToHost);
                if (_cpi != cudaSuccess) { cudaFree(d_ids); cudaFree(d_scores); cudaFree(d_n); cleanup_all(); return std::string("vector_search: cudaMemcpy d_ids failed err=") + std::to_string((int)_cpi); }
                cudaError_t _cps = cudaMemcpy(h_scores.data(), d_scores, (size_t)n * sizeof(float), cudaMemcpyDeviceToHost);
                if (_cps != cudaSuccess) { cudaFree(d_ids); cudaFree(d_scores); cudaFree(d_n); cleanup_all(); return std::string("vector_search: cudaMemcpy d_scores failed err=") + std::to_string((int)_cps); }
            }
            cudaFree(d_ids); cudaFree(d_scores); cudaFree(d_n);
            hits.reserve(n);
            for (unsigned i = 0; i < n; ++i) hits.emplace_back(h_scores[i], h_ids[i]);
        }
        cudaError_t _sy2 = cudaDeviceSynchronize();
        if (_sy2 != cudaSuccess) { cleanup_all(); return std::string("vector_search: cudaDeviceSynchronize tail failed err=") + std::to_string((int)_sy2); }
        const auto t1 = std::chrono::high_resolution_clock::now();
        // d_query is per-request (freed by cleanup_all); no thread_local state.
        std::sort(hits.begin(), hits.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;   // score desc
            return a.second < b.second;                          // row asc
        });
        if ((int)hits.size() > k) hits.resize((size_t)k);
        gpu_ms_out = std::chrono::duration<double, std::milli>(t1 - t0).count();
        cleanup_all();
        return "";
#else
        (void)table; (void)vec; (void)dim; (void)rows; (void)query; (void)k; (void)quant;
        (void)cosine; (void)nprobe_req; (void)fptrs; (void)fs; (void)d_fptrs; (void)d_fs; (void)fM; (void)d_mask; (void)hits; (void)gpu_ms_out;
        return "cuda required";
#endif
    }

    // M12 T1c: POST /tables/{name}/vector_search. Parses the query, compacts dirty u32
    // meta columns (D4), uploads query + filter column pointers + M10Filters, runs the
    // fused FP32 mand_devfilt top-K kernel, and returns ids/scores (score desc, row asc).
    // M18: adaptive micro-batch hook (leader-executes, same-key only, solo fallback).
    std::string vector_search(const std::string& name, const std::string& body, int& status) {
        auto fail = [&](int st, const char* msg) -> std::string { status = st; return http_error_json(msg); };
        JVal root;
        if (!jparse(body.data(), body.size(), root) || root.t != JVal::OBJ) return fail(400, "bad json");

        // --- M18 micro-batch gate: after parse/basic-validate, before table lock ---
        // Extract key fields (no table-dependent validation). Build batch key.
        const std::string vecname0 = jstr(jget(root, "vec"));
        const JVal* qv0 = jget(root, "query");
        if (!qv0 || qv0->t != JVal::ARR) return fail(400, "missing query");
        std::vector<float> query0;
        query0.reserve(qv0->a.size());
        for (const JVal& e : qv0->a) query0.push_back((float)jnum(&e));
        const int k0 = (int)jnum(jget(root, "k"));
        if (k0 < 1 || k0 > 128) return fail(400, "k must be 1..128");
        const std::string quant0 = jstr(jget(root, "quant")); // raw; may be empty (resolved later)
        const JVal* npv0 = jget(root, "nprobe");
        int nprobe_req0 = 0;
        bool nprobe_bad_shape = false;
        if (npv0 && npv0->t != JVal::NUL) {
            const double npd = jnum(npv0);
            if (!std::isfinite(npd) || npd < 0.0 || npd != std::floor(npd)) nprobe_bad_shape = true;
            else nprobe_req0 = (int)npd;
        }
        const JVal* cosv0 = jget(root, "cosine");
        const bool cosine0 = cosv0 && cosv0->t == JVal::BOOL && cosv0->b;
        const JVal* fv0 = jget(root, "filters");
        std::string filters_key = "[]";
        if (fv0 && fv0->t == JVal::ARR) {
            filters_key = "[";
            for (size_t i = 0; i < fv0->a.size(); ++i) {
                if (i) filters_key += ',';
                const JVal& f = fv0->a[i];
                filters_key += "{col=" + jstr(jget(f, "col"));
                filters_key += ",kind=" + jstr(jget(f, "kind"));
                const JVal* vv = jget(f, "value");
                if (vv && vv->t == JVal::NUM) { char nb[64]; std::snprintf(nb,sizeof(nb),"%.17g",jnum(vv)); filters_key += ",v="; filters_key += nb; }
                else if (vv && vv->t == JVal::STR) { filters_key += ",v=s:" + vv->s; }
                const JVal* lo = jget(f, "lo"); const JVal* hi = jget(f, "hi");
                if (lo && lo->t == JVal::NUM) { char nb[64]; std::snprintf(nb,sizeof(nb),"%.17g",jnum(lo)); filters_key += ",lo="; filters_key += nb; }
                if (hi && hi->t == JVal::NUM) { char nb[64]; std::snprintf(nb,sizeof(nb),"%.17g",jnum(hi)); filters_key += ",hi="; filters_key += nb; }
                filters_key += "}";
            }
            filters_key += "]";
        } else if (fv0 && fv0->t != JVal::NUL) {
            filters_key = "[bad]";
        }
        const std::string mb_key = name + "|" + vecname0 + "|" + std::to_string(k0) + "|" + quant0 + "|" + (cosine0?"1":"0") + "|" + std::to_string(nprobe_req0) + "|" + filters_key;

        bool mb_is_leader = false;
        bool mb_is_follower = false;
        std::future<MBResult> mb_my_fut;
        std::vector<MicroBatch::Job> mb_batch;
        // Only attempt batching for well-shaped basic requests; malformed ones go solo (and fail there).
        const bool mb_eligible = !nprobe_bad_shape && (filters_key != "[bad]");
        if (mb_eligible) {
            std::unique_lock<std::mutex> lk(mbatch_.m);
            if (mbatch_.pend.empty()) {
                MicroBatch::Job j; j.key = mb_key; j.q = query0;
                mb_my_fut = j.pr.get_future();
                mbatch_.pend.push_back(std::move(j));
                mb_is_leader = true;
                mbatch_.cv.wait_for(lk, std::chrono::microseconds(500));
                mb_batch.swap(mbatch_.pend);
            } else if (mbatch_.pend.back().key == mb_key) {
                MicroBatch::Job j; j.key = mb_key; j.q = query0;
                mb_my_fut = j.pr.get_future();
                mbatch_.pend.push_back(std::move(j));
                mb_is_follower = true;
                mbatch_.cv.notify_all();
            }
            // else different key -> solo (do not push, do not wait)
        }

        if (mb_is_follower) {
            if (mb_my_fut.wait_for(std::chrono::seconds(5)) == std::future_status::ready) {
                try {
                    MBResult r = mb_my_fut.get();
                    status = r.status;
                    return r.body;
                } catch (...) {
                    // exception from leader -> fall back to solo
                }
            } else {
                // timeout -> fall back to solo
            }
        }

        if (mb_is_leader) {
            auto make_err = [&](int st, const char* msg) -> MBResult {
                MBResult r; r.status = st; r.body = http_error_json(msg); return r;
            };
            std::vector<MBResult> results(mb_batch.size());
            bool mb_done = false;
            try {
                auto mb_exec = [&]() {
#if defined(MATRIX_USE_CUDA)
                    // Mirror search_batch locking: table lookup + table lock + compaction + resolve + loop.
                    std::shared_ptr<M12Table> table;
                    {
                        std::lock_guard<std::mutex> lk(tables_mu_);
                        auto it = tables_.find(name);
                        if (it == tables_.end()) {
                            MBResult e = make_err(404, "no such table");
                            for (auto& r : results) r = e;
                            return;
                        }
                        table = it->second;
                    }
                    std::lock_guard<std::mutex> tlk(table->mu);
                    // D4: fold dirty u32 meta columns on-device before the scan.
                    for (auto& kv : table->meta_wal) {
                        auto& mw = *kv.second;
                        if (!mw.comp) continue;
                        auto colit = table->meta.find(kv.first);
                        if (colit != table->meta.end()) {
                            if (colit->second->delta_count() > 0) {
                                auto rr = mw.comp->compact_once((uint32_t*)colit->second->device_ptr(), table->rows);
                                if (!rr.ok) { MBResult e = make_err(500, ("compaction failed: " + rr.error).c_str()); for (auto& r : results) r = e; return; }
                            }
                        } else {
                            auto dit = table->dicts.find(kv.first);
                            if (dit != table->dicts.end() && dit->second->codes.delta_count() > 0) {
                                auto rr = mw.comp->compact_once((uint32_t*)dit->second->codes.device_ptr(), table->rows);
                                if (!rr.ok) { MBResult e = make_err(500, ("compaction failed: " + rr.error).c_str()); for (auto& r : results) r = e; return; }
                            }
                        }
                    }
                    auto vit = table->vecs.find(vecname0);
                    if (vit == table->vecs.end()) { MBResult e = make_err(400, "no such vector column"); for (auto& r : results) r = e; return; }
                    VectorColumn* vec = vit->second.get();
                    const size_t dim = vec->dim();
                    for (auto& j : mb_batch) { if (j.q.size() != dim) { MBResult e = make_err(400, "query dim mismatch"); for (auto& r : results) r = e; return; } }
                    std::string quant = quant0;
                    if (quant.empty()) {
                        switch (vec->dtype()) {
                            case VectorColumn::DType::FP16: quant = "fp16"; break;
                            case VectorColumn::DType::INT8: quant = "int8"; break;
                            default:                        quant = "fp32"; break;
                        }
                    }
                    if (quant != "fp32" && quant != "fp16" && quant != "int8") { MBResult e = make_err(400, "unknown quant"); for (auto& r : results) r = e; return; }
                    if (quant == "fp16" && vec->dtype() != VectorColumn::DType::FP16) { MBResult e = make_err(400, "quant dtype mismatch"); for (auto& r : results) r = e; return; }
                    if (quant == "int8" && vec->dtype() != VectorColumn::DType::INT8) { MBResult e = make_err(400, "quant dtype mismatch"); for (auto& r : results) r = e; return; }
                    int nprobe_req = nprobe_req0;
                    if (npv0 && npv0->t != JVal::NUL) {
                        const double npd = jnum(npv0);
                        if (!std::isfinite(npd) || npd < 0.0 || npd != std::floor(npd)) { MBResult e = make_err(400, "bad nprobe"); for (auto& r : results) r = e; return; }
                        if (table->ivf_built) {
                            if (npd > (double)table->ivf_nlist) { MBResult e = make_err(400, "bad nprobe"); for (auto& r : results) r = e; return; }
                        } else {
                            if (npd > 0.0) { MBResult e = make_err(400, "ivf not built"); for (auto& r : results) r = e; return; }
                        }
                        nprobe_req = (int)npd;
                    }
                    int nprobe = nprobe_req;
                    bool use_ivf = (nprobe > 0 && table->ivf_built);
                    if (use_ivf) {
                        if (quant != "fp16" && quant != "int8") { MBResult e = make_err(400, "ivf requires fp16/int8 table"); for (auto& r : results) r = e; return; }
                        if (nprobe > table->ivf_nlist) nprobe = table->ivf_nlist;
                    }
                    const bool cosine = cosine0;
                    if (cosine) {
                        auto mit = table->vec_metric.find(vecname0);
                        if (mit == table->vec_metric.end() || mit->second != "cosine") { MBResult e = make_err(400, "metric mismatch"); for (auto& r : results) r = e; return; }
                    }
                    // normalize queries for cosine (per-query copy)
                    std::vector<std::vector<float>> qnorms;
                    qnorms.reserve(mb_batch.size());
                    for (auto& j : mb_batch) {
                        std::vector<float> qq = j.q;
                        if (cosine) {
                            double nrm = 0.0; for (float v : qq) nrm += (double)v * v; nrm = std::sqrt(nrm);
                            if (nrm > 0.0) for (float& v : qq) v = (float)(v / nrm);
                        }
                        qnorms.push_back(std::move(qq));
                    }
                    // filters
                    std::vector<const uint32_t*> fptrs;
                    std::vector<M10Filter> fs;
                    if (fv0 && fv0->t != JVal::NUL && fv0->t != JVal::ARR) { MBResult e = make_err(400, "bad filters"); for (auto& r : results) r = e; return; }
                    if (fv0 && fv0->t == JVal::ARR) {
                        if (fv0->a.size() > 4) { MBResult e = make_err(400, "too many filters"); for (auto& r : results) r = e; return; }
                        for (const JVal& f : fv0->a) {
                            if (f.t != JVal::OBJ) { MBResult e = make_err(400, "bad filter"); for (auto& r : results) r = e; return; }
                            const std::string col = jstr(jget(f, "col"));
                            const std::string kind = jstr(jget(f, "kind"));
                            M10Filter mf{}; mf.col = (uint32_t)fs.size();
                            const uint32_t* colptr = nullptr;
                            auto dit = table->dicts.find(col);
                            auto mit = table->meta_wal.find(col);
                            if (dit != table->dicts.end()) {
                                if (kind != "eq") { MBResult e = make_err(400, "dict filter eq only"); for (auto& r : results) r = e; return; }
                                const uint32_t code = dit->second->id_of(jstr(jget(f, "value")));
                                if (code == UINT32_MAX) { MBResult e = make_err(400, "unknown dict value"); for (auto& r : results) r = e; return; }
                                mf.kind = M10Filter::EQ; mf.lo = code; mf.hi = code;
                                colptr = (const uint32_t*)dit->second->codes.device_ptr();
                            } else if (mit != table->meta_wal.end()) {
                                colptr = (const uint32_t*)table->meta[col]->device_ptr();
                                if (kind == "eq") {
                                    uint32_t v = 0; if (!j_u32(jget(f, "value"), v)) { MBResult e = make_err(400, "bad filter value"); for (auto& r : results) r = e; return; }
                                    mf.kind = M10Filter::EQ; mf.lo = v; mf.hi = v;
                                } else if (kind == "le") {
                                    uint32_t v = 0; if (!j_u32(jget(f, "value"), v)) { MBResult e = make_err(400, "bad filter value"); for (auto& r : results) r = e; return; }
                                    mf.kind = M10Filter::LE; mf.lo = 0; mf.hi = v;
                                } else if (kind == "between") {
                                    uint32_t lo = 0, hi = 0;
                                    if (!j_u32(jget(f, "lo"), lo) || !j_u32(jget(f, "hi"), hi)) { MBResult e = make_err(400, "bad filter range"); for (auto& r : results) r = e; return; }
                                    if (lo > hi) { MBResult e = make_err(400, "bad filter range"); for (auto& r : results) r = e; return; }
                                    mf.kind = M10Filter::BETWEEN; mf.lo = lo; mf.hi = hi;
                                } else { MBResult e = make_err(400, "bad filter kind"); for (auto& r : results) r = e; return; }
                            } else { MBResult e = make_err(400, "unknown filter column"); for (auto& r : results) r = e; return; }
                            fptrs.push_back(colptr);
                            fs.push_back(mf);
                        }
                    }
                    const size_t rows = table->rows;
                    const int fM = (int)fptrs.size();
                    int* d_mask = nullptr;
                    if (!table->tombstones.empty()) {
                        if (!sync_tombstone_mask_locked(*table, &d_mask)) { MBResult e = make_err(400, "cudaMalloc failed"); for (auto& r : results) r = e; return; }
                    }
                    uint32_t** d_fptrs = nullptr; M10Filter* d_fs = nullptr;
                    if (fM > 0) {
                        cudaError_t ce = cudaMalloc(&d_fptrs, (size_t)fM * sizeof(uint32_t*));
                        if (ce != cudaSuccess) { if (d_mask) cudaFree(d_mask); MBResult e = make_err(400, "cudaMalloc failed"); for (auto& r : results) r = e; return; }
                        ce = cudaMemcpy(d_fptrs, fptrs.data(), (size_t)fM * sizeof(uint32_t*), cudaMemcpyHostToDevice);
                        if (ce != cudaSuccess) { cudaFree(d_fptrs); if (d_mask) cudaFree(d_mask); MBResult e = make_err(400, "cudaMemcpy failed"); for (auto& r : results) r = e; return; }
                        ce = cudaMalloc(&d_fs, (size_t)fM * sizeof(M10Filter));
                        if (ce != cudaSuccess) { cudaFree(d_fptrs); if (d_mask) cudaFree(d_mask); MBResult e = make_err(400, "cudaMalloc failed"); for (auto& r : results) r = e; return; }
                        ce = cudaMemcpy(d_fs, fs.data(), (size_t)fM * sizeof(M10Filter), cudaMemcpyHostToDevice);
                        if (ce != cudaSuccess) { cudaFree(d_fs); cudaFree(d_fptrs); if (d_mask) cudaFree(d_mask); MBResult e = make_err(400, "cudaMemcpy failed"); for (auto& r : results) r = e; return; }
                    }
                    std::vector<std::vector<std::pair<float,uint32_t>>> batched_hits;
                    double total_gpu_ms = 0.0;
                    int nprobe_out = 0; bool use_ivf_out = false;
                    // qnorms already cosine-normalized; pass cosine=false to avoid double-normalize.
                    std::string serr = run_batched_core(*table, vec, dim, rows, qnorms, k0, quant, false, nprobe_req,
                                                        fptrs, fs, (const uint32_t* const*)d_fptrs, d_fs, fM, d_mask,
                                                        batched_hits, total_gpu_ms, nprobe_out, use_ivf_out);
                    if (!serr.empty()) {
                        MBResult e = make_err(400, serr.c_str());
                        for (auto& r : results) r = e;
                    } else {
                        uint64_t deltas = 0;
                        for (auto& kv : table->meta) deltas += kv.second->delta_count();
                        const double per_gpu_ms = mb_batch.empty() ? 0.0 : (total_gpu_ms / (double)mb_batch.size());
                        for (size_t qi = 0; qi < mb_batch.size(); ++qi) {
                            const auto& hits = batched_hits[qi];
                            std::string out = "{\"ok\":true,\"ids\":[";
                            for (size_t i = 0; i < hits.size(); ++i) { if (i) out += ','; out += std::to_string(hits[i].second); }
                            out += "],\"scores\":[";
                            for (size_t i = 0; i < hits.size(); ++i) { if (i) out += ','; char b[32]; std::snprintf(b, sizeof(b), "%g", hits[i].first); out += b; }
                            out += "],\"gpu_ms\":"; { char b[32]; std::snprintf(b, sizeof(b), "%g", per_gpu_ms); out += b; }
                            out += ",\"deltas\":" + std::to_string(deltas);
                            out += ",\"cold_borrows\":" + std::to_string(eng_.stats().cold_borrows);
                            if (use_ivf_out) {
                                out += ",\"nprobe\":" + std::to_string(nprobe_out);
                                out += ",\"ivf\":true";
                            }
                            out += "}";
                            results[qi].body = out; results[qi].status = 200;
                        }
                    }
                    if (d_mask) cudaFree(d_mask);
                    if (fM > 0) { cudaFree(d_fptrs); cudaFree(d_fs); }
#else
                    MBResult e = make_err(400, "cuda required");
                    for (auto& r : results) r = e;
#endif
                };
                mb_exec();
                mb_done = true;
            } catch (...) {
                // never leave followers hanging: set exception so they fall back solo
                for (size_t i = 0; i < mb_batch.size(); ++i) {
                    try { mb_batch[i].pr.set_exception(std::current_exception()); } catch (...) {}
                }
                mb_done = false;
            }
            if (mb_done) {
                for (size_t i = 0; i < mb_batch.size(); ++i) {
                    try { mb_batch[i].pr.set_value(results[i]); } catch (...) {}
                }
                // return leader's own result (index 0)
                try {
                    if (mb_my_fut.wait_for(std::chrono::milliseconds(0)) == std::future_status::ready) {
                        MBResult r = mb_my_fut.get();
                        status = r.status;
                        return r.body;
                    }
                } catch (...) {}
            }
            // fall through to solo on any leader failure
        }

        // SOLO path (existing, unchanged behavior) — also used as follower timeout/fallback.
        std::shared_ptr<M12Table> table;
        {
            std::lock_guard<std::mutex> lk(tables_mu_);
            auto it = tables_.find(name);
            if (it == tables_.end()) return fail(404, "no such table");
            table = it->second;
        }
        std::lock_guard<std::mutex> tlk(table->mu);
#if defined(MATRIX_USE_CUDA)
        // D4: fold dirty u32 meta columns on-device before the scan (zero HOST borrow).
        for (auto& kv : table->meta_wal) {
            auto& mw = *kv.second;
            if (!mw.comp) continue;
            auto colit = table->meta.find(kv.first);
            if (colit != table->meta.end()) {
                if (colit->second->delta_count() > 0) {
                    auto r = mw.comp->compact_once((uint32_t*)colit->second->device_ptr(), table->rows);
                    if (!r.ok) return fail(500, ("compaction failed: " + r.error).c_str());
                }
            } else {
                auto dit = table->dicts.find(kv.first);
                if (dit != table->dicts.end() && dit->second->codes.delta_count() > 0) {
                    auto r = mw.comp->compact_once((uint32_t*)dit->second->codes.device_ptr(), table->rows);
                    if (!r.ok) return fail(500, ("compaction failed: " + r.error).c_str());
                }
            }
        }
        // vector column
        const std::string vecname = jstr(jget(root, "vec"));
        auto vit = table->vecs.find(vecname);
        if (vit == table->vecs.end()) return fail(400, "no such vector column");
        VectorColumn* vec = vit->second.get();
        const size_t dim = vec->dim();
        // query (size must equal dim)
        const JVal* qv = jget(root, "query");
        if (!qv || qv->t != JVal::ARR) return fail(400, "missing query");
        std::vector<float> query;
        query.reserve(qv->a.size());
        for (const JVal& e : qv->a) query.push_back((float)jnum(&e));
        if (query.size() != dim) return fail(400, "query dim mismatch");
        // B7/M17: k in 1..128 (server cap raised for recall@100; kernel KMAX is separate).
        const int k = (int)jnum(jget(root, "k"));
        if (k < 1 || k > 128) return fail(400, "k must be 1..128");
        // quant: fp16/int8 select the quantized device kernels; fp32 (default) is unchanged.
        // F6: when omitted, derive from the column dtype so quantized columns get a valid device_ptr.
        std::string quant = jstr(jget(root, "quant"));
        if (quant.empty()) {
            switch (vec->dtype()) {
                case VectorColumn::DType::FP16: quant = "fp16"; break;
                case VectorColumn::DType::INT8: quant = "int8"; break;
                default:                        quant = "fp32"; break;
            }
        }
        if (quant != "fp32" && quant != "fp16" && quant != "int8") return fail(400, "unknown quant");
        if (quant == "fp16" && vec->dtype() != VectorColumn::DType::FP16) return fail(400, "quant dtype mismatch");
        if (quant == "int8" && vec->dtype() != VectorColumn::DType::INT8) return fail(400, "quant dtype mismatch");
        // M18 IVF: optional nprobe (default 0 = exact path). 0 or !ivf_built => existing path untouched.
        const JVal* npv = jget(root, "nprobe");
        int nprobe_req = 0;
        if (npv && npv->t != JVal::NUL) {
            const double npd = jnum(npv);
            if (!std::isfinite(npd) || npd < 0.0 || npd != std::floor(npd)) return fail(400, "bad nprobe");
            if (table->ivf_built) {
                if (npd > (double)table->ivf_nlist) return fail(400, "bad nprobe");
            } else {
                if (npd > 0.0) return fail(400, "ivf not built");
            }
            nprobe_req = (int)npd;
        }
        int nprobe = nprobe_req;
        bool use_ivf = (nprobe > 0 && table->ivf_built);
        if (use_ivf) {
            if (quant != "fp16" && quant != "int8") return fail(400, "ivf requires fp16/int8 table");
            if (nprobe > table->ivf_nlist) nprobe = table->ivf_nlist;
        }
        const JVal* cosv = jget(root, "cosine");
        const bool cosine = cosv && cosv->t == JVal::BOOL && cosv->b;
        // M15E: cosine is served by a normalized-on-load column. Require the column's
        // stored metric to be "cosine", then normalize the host query; the kernels keep
        // their plain dot path (unit query · unit rows == cosine). cosine=false stays dot.
        if (cosine) {
            auto mit = table->vec_metric.find(vecname);
            if (mit == table->vec_metric.end() || mit->second != "cosine")
                return fail(400, "metric mismatch");
            double nrm = 0.0;
            for (float v : query) nrm += (double)v * v;
            nrm = std::sqrt(nrm);
            if (nrm > 0.0)
                for (float& v : query) v = (float)(v / nrm);
        }
        // filters (<=4): each resolves to a device u32 column pointer + M10Filter
        std::vector<const uint32_t*> fptrs;
        std::vector<M10Filter> fs;
        const JVal* fv = jget(root, "filters");
        if (fv && fv->t != JVal::NUL && fv->t != JVal::ARR) return fail(400, "bad filters");
        if (fv && fv->t == JVal::ARR) {
            if (fv->a.size() > 4) return fail(400, "too many filters");
            for (const JVal& f : fv->a) {
                if (f.t != JVal::OBJ) return fail(400, "bad filter");
                const std::string col = jstr(jget(f, "col"));
                const std::string kind = jstr(jget(f, "kind"));
                M10Filter mf{}; mf.col = (uint32_t)fs.size();
                const uint32_t* colptr = nullptr;
                auto dit = table->dicts.find(col);
                auto mit = table->meta_wal.find(col);
                if (dit != table->dicts.end()) {
                    if (kind != "eq") return fail(400, "dict filter eq only");
                    const uint32_t code = dit->second->id_of(jstr(jget(f, "value")));
                    if (code == UINT32_MAX) return fail(400, "unknown dict value");
                    mf.kind = M10Filter::EQ; mf.lo = code; mf.hi = code;
                    colptr = (const uint32_t*)dit->second->codes.device_ptr();
                } else if (mit != table->meta_wal.end()) {
                    colptr = (const uint32_t*)table->meta[col]->device_ptr();
                    if (kind == "eq") {
                        uint32_t v = 0; if (!j_u32(jget(f, "value"), v)) return fail(400, "bad filter value");
                        mf.kind = M10Filter::EQ; mf.lo = v; mf.hi = v;
                    } else if (kind == "le") {
                        uint32_t v = 0; if (!j_u32(jget(f, "value"), v)) return fail(400, "bad filter value");
                        mf.kind = M10Filter::LE; mf.lo = 0; mf.hi = v;
                    } else if (kind == "between") {
                        uint32_t lo = 0, hi = 0;
                        if (!j_u32(jget(f, "lo"), lo) || !j_u32(jget(f, "hi"), hi)) return fail(400, "bad filter range");
                        if (lo > hi) return fail(400, "bad filter range");
                        mf.kind = M10Filter::BETWEEN; mf.lo = lo; mf.hi = hi;
                    } else return fail(400, "bad filter kind");
                } else return fail(400, "unknown filter column");
                fptrs.push_back(colptr);
                fs.push_back(mf);
            }
        }
        const size_t rows = table->rows;
        const int fM = (int)fptrs.size();
        int* d_mask = nullptr;
        if (!table->tombstones.empty()) {
            if (!sync_tombstone_mask_locked(*table, &d_mask)) return fail(400, "cudaMalloc failed");
        }
        uint32_t** d_fptrs = nullptr; M10Filter* d_fs = nullptr;
        if (fM > 0) {
            cudaError_t ce = cudaMalloc(&d_fptrs, (size_t)fM * sizeof(uint32_t*));
            if (ce != cudaSuccess) { if (d_mask) cudaFree(d_mask); return fail(400, "cudaMalloc failed"); }
            ce = cudaMemcpy(d_fptrs, fptrs.data(), (size_t)fM * sizeof(uint32_t*), cudaMemcpyHostToDevice);
            if (ce != cudaSuccess) { cudaFree(d_fptrs); if (d_mask) cudaFree(d_mask); return fail(400, "cudaMemcpy failed"); }
            ce = cudaMalloc(&d_fs, (size_t)fM * sizeof(M10Filter));
            if (ce != cudaSuccess) { cudaFree(d_fptrs); if (d_mask) cudaFree(d_mask); return fail(400, "cudaMalloc failed"); }
            ce = cudaMemcpy(d_fs, fs.data(), (size_t)fM * sizeof(M10Filter), cudaMemcpyHostToDevice);
            if (ce != cudaSuccess) { cudaFree(d_fs); cudaFree(d_fptrs); if (d_mask) cudaFree(d_mask); return fail(400, "cudaMemcpy failed"); }
        }
        std::vector<std::pair<float, uint32_t>> hits;
        double gpu_ms = 0.0;
        std::string serr = run_one_search(*table, vec, dim, rows, query, k, quant, cosine, nprobe_req,
                                          fptrs, fs, (const uint32_t* const*)d_fptrs, d_fs, fM, d_mask, hits, gpu_ms);
        if (d_mask) cudaFree(d_mask);
        if (fM > 0) { cudaFree(d_fptrs); cudaFree(d_fs); }
        if (!serr.empty()) return fail(400, serr.c_str());
        uint64_t deltas = 0;
        for (auto& kv : table->meta) deltas += kv.second->delta_count();
        std::string out = "{\"ok\":true,\"ids\":[";
        for (size_t i = 0; i < hits.size(); ++i) { if (i) out += ','; out += std::to_string(hits[i].second); }
        out += "],\"scores\":[";
        for (size_t i = 0; i < hits.size(); ++i) { if (i) out += ','; char b[32]; std::snprintf(b, sizeof(b), "%g", hits[i].first); out += b; }
        out += "],\"gpu_ms\":"; { char b[32]; std::snprintf(b, sizeof(b), "%g", gpu_ms); out += b; }
        out += ",\"deltas\":" + std::to_string(deltas);
        out += ",\"cold_borrows\":" + std::to_string(eng_.stats().cold_borrows);
        if (use_ivf) {
            out += ",\"nprobe\":" + std::to_string(nprobe);
            out += ",\"ivf\":true";
        }
        out += "}";
        status = 200;
        return out;
#else
        (void)body;
        return fail(400, "cuda required");
#endif
    }

    // M18: POST /tables/{name}/search_batch. Shared lock/filters/mask; per-query helper calls.
    std::string search_batch(const std::string& name, const std::string& body, int& status) {
        auto fail = [&](int st, const char* msg) -> std::string { status = st; return http_error_json(msg); };
        JVal root;
        if (!jparse(body.data(), body.size(), root) || root.t != JVal::OBJ) return fail(400, "bad json");
        std::shared_ptr<M12Table> table;
        {
            std::lock_guard<std::mutex> lk(tables_mu_);
            auto it = tables_.find(name);
            if (it == tables_.end()) return fail(404, "no such table");
            table = it->second;
        }
        std::lock_guard<std::mutex> tlk(table->mu);
#if defined(MATRIX_USE_CUDA)
        // D4: fold dirty u32 meta columns on-device before the scan (zero HOST borrow).
        for (auto& kv : table->meta_wal) {
            auto& mw = *kv.second;
            if (!mw.comp) continue;
            auto colit = table->meta.find(kv.first);
            if (colit != table->meta.end()) {
                if (colit->second->delta_count() > 0) {
                    auto r = mw.comp->compact_once((uint32_t*)colit->second->device_ptr(), table->rows);
                    if (!r.ok) return fail(500, ("compaction failed: " + r.error).c_str());
                }
            } else {
                auto dit = table->dicts.find(kv.first);
                if (dit != table->dicts.end() && dit->second->codes.delta_count() > 0) {
                    auto r = mw.comp->compact_once((uint32_t*)dit->second->codes.device_ptr(), table->rows);
                    if (!r.ok) return fail(500, ("compaction failed: " + r.error).c_str());
                }
            }
        }
        const std::string vecname = jstr(jget(root, "vec"));
        auto vit = table->vecs.find(vecname);
        if (vit == table->vecs.end()) return fail(400, "no such vector column");
        VectorColumn* vec = vit->second.get();
        const size_t dim = vec->dim();
        const JVal* qsv = jget(root, "queries");
        if (!qsv || qsv->t != JVal::ARR) return fail(400, "missing queries");
        if (qsv->a.size() < 1 || qsv->a.size() > 128) return fail(400, "batch size must be 1..128");
        const int k = (int)jnum(jget(root, "k"));
        if (k < 1 || k > 128) return fail(400, "k must be 1..128");
        std::string quant = jstr(jget(root, "quant"));
        if (quant.empty()) {
            switch (vec->dtype()) {
                case VectorColumn::DType::FP16: quant = "fp16"; break;
                case VectorColumn::DType::INT8: quant = "int8"; break;
                default:                        quant = "fp32"; break;
            }
        }
        if (quant != "fp32" && quant != "fp16" && quant != "int8") return fail(400, "unknown quant");
        if (quant == "fp16" && vec->dtype() != VectorColumn::DType::FP16) return fail(400, "quant dtype mismatch");
        if (quant == "int8" && vec->dtype() != VectorColumn::DType::INT8) return fail(400, "quant dtype mismatch");
        const JVal* npv = jget(root, "nprobe");
        int nprobe_req = 0;
        if (npv && npv->t != JVal::NUL) {
            const double npd = jnum(npv);
            if (!std::isfinite(npd) || npd < 0.0 || npd != std::floor(npd)) return fail(400, "bad nprobe");
            if (table->ivf_built) {
                if (npd > (double)table->ivf_nlist) return fail(400, "bad nprobe");
            } else {
                if (npd > 0.0) return fail(400, "ivf not built");
            }
            nprobe_req = (int)npd;
        }
        int nprobe = nprobe_req;
        bool use_ivf = (nprobe > 0 && table->ivf_built);
        if (use_ivf) {
            if (quant != "fp16" && quant != "int8") return fail(400, "ivf requires fp16/int8 table");
            if (nprobe > table->ivf_nlist) nprobe = table->ivf_nlist;
        }
        const JVal* cosv = jget(root, "cosine");
        const bool cosine = cosv && cosv->t == JVal::BOOL && cosv->b;
        if (cosine) {
            auto mit = table->vec_metric.find(vecname);
            if (mit == table->vec_metric.end() || mit->second != "cosine")
                return fail(400, "metric mismatch");
        }
        std::vector<const uint32_t*> fptrs;
        std::vector<M10Filter> fs;
        const JVal* fv = jget(root, "filters");
        if (fv && fv->t != JVal::NUL && fv->t != JVal::ARR) return fail(400, "bad filters");
        if (fv && fv->t == JVal::ARR) {
            if (fv->a.size() > 4) return fail(400, "too many filters");
            for (const JVal& f : fv->a) {
                if (f.t != JVal::OBJ) return fail(400, "bad filter");
                const std::string col = jstr(jget(f, "col"));
                const std::string kind = jstr(jget(f, "kind"));
                M10Filter mf{}; mf.col = (uint32_t)fs.size();
                const uint32_t* colptr = nullptr;
                auto dit = table->dicts.find(col);
                auto mit = table->meta_wal.find(col);
                if (dit != table->dicts.end()) {
                    if (kind != "eq") return fail(400, "dict filter eq only");
                    const uint32_t code = dit->second->id_of(jstr(jget(f, "value")));
                    if (code == UINT32_MAX) return fail(400, "unknown dict value");
                    mf.kind = M10Filter::EQ; mf.lo = code; mf.hi = code;
                    colptr = (const uint32_t*)dit->second->codes.device_ptr();
                } else if (mit != table->meta_wal.end()) {
                    colptr = (const uint32_t*)table->meta[col]->device_ptr();
                    if (kind == "eq") {
                        uint32_t v = 0; if (!j_u32(jget(f, "value"), v)) return fail(400, "bad filter value");
                        mf.kind = M10Filter::EQ; mf.lo = v; mf.hi = v;
                    } else if (kind == "le") {
                        uint32_t v = 0; if (!j_u32(jget(f, "value"), v)) return fail(400, "bad filter value");
                        mf.kind = M10Filter::LE; mf.lo = 0; mf.hi = v;
                    } else if (kind == "between") {
                        uint32_t lo = 0, hi = 0;
                        if (!j_u32(jget(f, "lo"), lo) || !j_u32(jget(f, "hi"), hi)) return fail(400, "bad filter range");
                        if (lo > hi) return fail(400, "bad filter range");
                        mf.kind = M10Filter::BETWEEN; mf.lo = lo; mf.hi = hi;
                    } else return fail(400, "bad filter kind");
                } else return fail(400, "unknown filter column");
                fptrs.push_back(colptr);
                fs.push_back(mf);
            }
        }
        // parse all queries up front (validate dims)
        std::vector<std::vector<float>> queries;
        queries.reserve(qsv->a.size());
        for (const JVal& qv : qsv->a) {
            if (qv.t != JVal::ARR) return fail(400, "bad query");
            std::vector<float> q;
            q.reserve(qv.a.size());
            for (const JVal& e : qv.a) q.push_back((float)jnum(&e));
            if (q.size() != dim) return fail(400, "query dim mismatch");
            queries.push_back(std::move(q));
        }
        const size_t rows = table->rows;
        const int fM = (int)fptrs.size();
        int* d_mask = nullptr;
        if (!table->tombstones.empty()) {
            if (!sync_tombstone_mask_locked(*table, &d_mask)) return fail(400, "cudaMalloc failed");
        }
        uint32_t** d_fptrs = nullptr; M10Filter* d_fs = nullptr;
        if (fM > 0) {
            cudaError_t ce = cudaMalloc(&d_fptrs, (size_t)fM * sizeof(uint32_t*));
            if (ce != cudaSuccess) { if (d_mask) cudaFree(d_mask); return fail(400, "cudaMalloc failed"); }
            ce = cudaMemcpy(d_fptrs, fptrs.data(), (size_t)fM * sizeof(uint32_t*), cudaMemcpyHostToDevice);
            if (ce != cudaSuccess) { cudaFree(d_fptrs); if (d_mask) cudaFree(d_mask); return fail(400, "cudaMemcpy failed"); }
            ce = cudaMalloc(&d_fs, (size_t)fM * sizeof(M10Filter));
            if (ce != cudaSuccess) { cudaFree(d_fptrs); if (d_mask) cudaFree(d_mask); return fail(400, "cudaMalloc failed"); }
            ce = cudaMemcpy(d_fs, fs.data(), (size_t)fM * sizeof(M10Filter), cudaMemcpyHostToDevice);
            if (ce != cudaSuccess) { cudaFree(d_fs); cudaFree(d_fptrs); if (d_mask) cudaFree(d_mask); return fail(400, "cudaMemcpy failed"); }
        }
        std::vector<std::vector<std::pair<float,uint32_t>>> batched_hits;
        double total_gpu_ms = 0.0;
        int nprobe_out = 0; bool use_ivf_out = false;
        std::string serr = run_batched_core(*table, vec, dim, rows, queries, k, quant, cosine, nprobe_req,
                                            fptrs, fs, (const uint32_t* const*)d_fptrs, d_fs, fM, d_mask,
                                            batched_hits, total_gpu_ms, nprobe_out, use_ivf_out);
        if (!serr.empty()) {
            if (d_mask) cudaFree(d_mask);
            if (fM > 0) { cudaFree(d_fptrs); cudaFree(d_fs); }
            return fail(400, serr.c_str());
        }
        if (d_mask) cudaFree(d_mask);
        if (fM > 0) { cudaFree(d_fptrs); cudaFree(d_fs); }
        const uint64_t cold_borrows = eng_.stats().cold_borrows;
        std::string out = "{\"ok\":true,\"results\":[";
        for (size_t qi = 0; qi < batched_hits.size(); ++qi) {
            if (qi) out += ',';
            out += "{\"ids\":[";
            for (size_t i = 0; i < batched_hits[qi].size(); ++i) { if (i) out += ','; out += std::to_string(batched_hits[qi][i].second); }
            out += "],\"scores\":[";
            for (size_t i = 0; i < batched_hits[qi].size(); ++i) { if (i) out += ','; char b[32]; std::snprintf(b, sizeof(b), "%g", batched_hits[qi][i].first); out += b; }
            out += "]}";
        }
        out += "],\"gpu_ms\":"; { char b[32]; std::snprintf(b, sizeof(b), "%g", total_gpu_ms); out += b; }
        out += ",\"cold_borrows\":" + std::to_string(cold_borrows);
        out += "}";
        status = 200;
        return out;
#else
        (void)body;
        return fail(400, "cuda required");
#endif
    }

    // M15B: POST /tables/{name}/delete  {"row":N} -> tombstone=1, persist, reply.
    std::string delete_rows(const std::string& name, const std::string& body, int& status) {
        auto fail = [&](int st, const char* msg) -> std::string { status = st; return http_error_json(msg); };
        JVal root;
        if (!jparse(body.data(), body.size(), root) || root.t != JVal::OBJ) return fail(400, "bad json");
        std::shared_ptr<M12Table> table;
        {
            std::lock_guard<std::mutex> lk(tables_mu_);
            auto it = tables_.find(name);
            if (it == tables_.end()) return fail(404, "no such table");
            table = it->second;
        }
        std::lock_guard<std::mutex> tlk(table->mu);
        const JVal* rowv = jget(root, "row");
        const double rowd = jnum(rowv);
        if (!rowv || rowv->t != JVal::NUM || !std::isfinite(rowd) || rowd < 0.0 ||
            rowd != std::floor(rowd) || rowd >= (double)table->rows)
            return fail(400, "row out of range");
        const uint64_t row = (uint64_t)rowd;
        table->tombstones.resize((size_t)table->rows, 0);
        table->tombstones[(size_t)row] = 1;
        persist_table_locked(*table, name);
        status = 200;
        return std::string("{\"ok\":true,\"row\":") + std::to_string(row) + "}";
    }

    // M15C: POST /tables/{name}/insert — append one row from JSON fields.
    // {"vec":[dim floats],"price":N,"tenant":"acme","acl":"public"}. vec is required;
    // every meta col (u32) defaults to 0 when absent; every dict col requires a known string.
    std::string insert_row(const std::string& name, const std::string& body, int& status) {
        auto fail = [&](int st, const char* msg) -> std::string { status = st; return http_error_json(msg); };
        JVal root;
        if (!jparse(body.data(), body.size(), root) || root.t != JVal::OBJ) return fail(400, "bad json");
        const JVal* vecv = jget(root, "vec");
        if (!vecv || vecv->t != JVal::ARR) return fail(400, "vec array required");
        for (const JVal& x : vecv->a)
            if (x.t != JVal::NUM || !std::isfinite(x.num)) return fail(400, "vec must be finite numbers");

        std::shared_ptr<M12Table> table;
        {
            std::lock_guard<std::mutex> lk(tables_mu_);
            auto it = tables_.find(name);
            if (it == tables_.end()) return fail(404, "no such table");
            table = it->second;
        }
        std::lock_guard<std::mutex> tlk(table->mu);
#if !defined(MATRIX_USE_CUDA)
        return fail(501, "cuda required");
#endif
        // Resolve the target vector column (single column, or explicit "vec_name").
        if (table->vecs.empty()) return fail(400, "no vector column");
        std::string vname;
        if (table->vecs.size() == 1) {
            vname = table->vecs.begin()->first;
        } else {
            vname = jstr(jget(root, "vec_name"));
            if (vname.empty()) return fail(400, "vec_name required");
        }
        auto vit = table->vecs.find(vname);
        if (vit == table->vecs.end()) return fail(400, "no such vector column");
        VectorColumn* vc = vit->second.get();
        const size_t dim = vc->dim();
        if (vecv->a.size() != dim) return fail(400, "vec dim mismatch");

        // Reject unknown fields; validate every meta/dict value before mutating.
        for (const auto& p : root.o) {
            const std::string& k = p.first;
            if (k == "vec" || k == "vec_name") continue;
            if (!table->meta.count(k) && !table->dicts.count(k)) return fail(400, "unknown field");
        }
        std::unordered_map<std::string, uint32_t> meta_vals;
        for (auto& kv : table->meta) {
            if (!table->meta_wal.count(kv.first)) return fail(400, "unsupported meta column");
            const JVal* v = jget(root, kv.first.c_str());
            uint32_t u = 0;
            if (v && !j_u32(v, u)) return fail(400, "meta value must be u32");
            meta_vals[kv.first] = u;
        }
        std::unordered_map<std::string, uint32_t> dict_vals;
        for (auto& kv : table->dicts) {
            const JVal* v = jget(root, kv.first.c_str());
            if (!v || v->t != JVal::STR) return fail(400, "dict value required");
            const uint32_t id = kv.second->id_of(v->s);
            if (id == UINT32_MAX) return fail(400, "unknown dict value");
            dict_vals[kv.first] = id;
        }

        // VECTOR: rebuild with the appended row (dtype preserved).
        {
            const uint64_t vid = vc->id();
            const VectorColumn::DType dt = vc->dtype();
            vc->migrate_to(MemorySpace::HOST);
            if (vc->oom()) return fail(400, "cuda append failed");
            std::vector<float> floats;
            const size_t old_n = (size_t)table->rows * dim;
            if (old_n) floats.assign(vc->host_ptr(), vc->host_ptr() + old_n);
            for (const JVal& x : vecv->a) floats.push_back((float)x.num);
            auto nv = std::make_unique<VectorColumn>(vid, floats.data(), (size_t)table->rows + 1, dim);
            nv->set_dtype(dt);
            nv->migrate_to(MemorySpace::DEVICE);
            if (nv->oom()) return fail(400, "cudaMalloc failed");
            table->vecs[vname] = std::move(nv);
        }
        // META: fold deltas, append 4-byte LE value, rebuild column + Compactor.
        for (auto& kv : table->meta) {
            TieredColumn& c = *kv.second;
            const uint64_t cid = c.id();
            if (c.tier() != MemorySpace::HOST) c.migrate_to(MemorySpace::HOST);
            if (c.oom()) return fail(400, "cuda append failed");
            c.compact_u32_deltas();
            std::vector<unsigned char> bytes(c.host_ptr(), c.host_ptr() + c.size_bytes());
            const uint32_t val = meta_vals[kv.first];
            for (int b = 0; b < 4; ++b) bytes.push_back((unsigned char)(val >> (8 * b)));
            auto nc = std::make_unique<TieredColumn>(cid, bytes.data(), bytes.size());
            nc->migrate_to(MemorySpace::DEVICE);
            if (nc->oom()) return fail(400, "cudaMalloc failed");
#if defined(MATRIX_USE_CUDA)
            M12Table::MetaWal& mw = *table->meta_wal.find(kv.first)->second;
            mw.comp.reset();
#endif
            kv.second = std::move(nc);
#if defined(MATRIX_USE_CUDA)
            mw.comp = std::make_unique<Compactor>(*kv.second, nullptr, 2000, std::chrono::milliseconds(50));
#endif
        }
        // DICT: fold deltas, append 4-byte LE code in place (codes is a value member).
        for (auto& kv : table->dicts) {
            TieredColumn& c = kv.second->codes;
            if (c.tier() != MemorySpace::HOST) c.migrate_to(MemorySpace::HOST);
            if (c.oom()) return fail(400, "cuda append failed");
            c.compact_u32_deltas();
            const uint32_t val = dict_vals[kv.first];
            unsigned char p[4];
            for (int b = 0; b < 4; ++b) p[b] = (unsigned char)(val >> (8 * b));
            c.append_bytes(p, sizeof(p));
            c.migrate_to(MemorySpace::DEVICE);
            if (c.oom()) return fail(400, "cudaMalloc failed");
        }

        table->rows += 1;
        table->tombstones.resize((size_t)table->rows, 0);
#if defined(MATRIX_USE_CUDA)
        if (table->ivf_centroids_d) { cudaFree(table->ivf_centroids_d); table->ivf_centroids_d = nullptr; }
        if (table->ivf_ids_d)       { cudaFree(table->ivf_ids_d);       table->ivf_ids_d = nullptr; }
        if (table->ivf_off_d)       { cudaFree(table->ivf_off_d);       table->ivf_off_d = nullptr; }
#endif
        table->ivf_built = false; table->ivf_nlist = 0; table->ivf_dim = 0;
        persist_table_locked(*table, name);
        status = 200;
        return std::string("{\"ok\":true,\"row\":") + std::to_string(table->rows - 1) + "}";
    }

    // M12: POST /tables/{name}/upsert. WAL append (col_idx,row,val) -> commit -> publish delta.
    // ACK only after commit; comp.note/notify after the delta is published.
    std::string upsert(const std::string& name, const std::string& body, int& status) {
        auto fail = [&](int st, const char* msg) -> std::string { status = st; return http_error_json(msg); };
        JVal root;
        if (!jparse(body.data(), body.size(), root) || root.t != JVal::OBJ) return fail(400, "bad json");
        std::shared_ptr<M12Table> table;
        {
            std::lock_guard<std::mutex> lk(tables_mu_);
            auto it = tables_.find(name);
            if (it == tables_.end()) return fail(404, "no such table");
            table = it->second;
        }
        std::lock_guard<std::mutex> tlk(table->mu);
        // resolve column -> meta_wal entry (u32 meta or dict)
        const std::string colname = jstr(jget(root, "col"));
        auto mwit = table->meta_wal.find(colname);
        if (mwit == table->meta_wal.end()) return fail(404, "no such column");
        M12Table::MetaWal& mw = *mwit->second;
        if (!mw.wal) return fail(500, "no wal");
        // Fix12: dict column requires value_str (reject numeric); numeric value must be <= UINT32_MAX.
        const bool is_dict = table->dicts.count(colname) > 0;
        uint64_t val = 0;
        const JVal* vv = jget(root, "value");
        const JVal* vs = jget(root, "value_str");
        if (is_dict) {
            if (!(vs && vs->t == JVal::STR)) return fail(400, "dict column requires value_str");
            auto dit = table->dicts.find(colname);
            auto iit = dit->second->str2id.find(vs->s);
            if (iit == dit->second->str2id.end()) return fail(404, "unknown dict value");
            val = iit->second;
        } else if (vv && vv->t == JVal::NUM) {
            if (!std::isfinite(vv->num) || vv->num < 0.0 || vv->num > (double)UINT32_MAX)
                return fail(400, "value out of range");
            val = (uint64_t)(uint32_t)vv->num;
        } else return fail(400, "missing value");
        // Fix12: row must be an exact integer in [0, rows).
        const JVal* rowv = jget(root, "row");
        const double rowd = jnum(rowv);
        if (!rowv || rowv->t != JVal::NUM || !std::isfinite(rowd) || rowd < 0.0 ||
            rowd != std::floor(rowd) || rowd >= (double)table->rows)
            return fail(400, "row out of range");
        const uint64_t row = (uint64_t)rowd;
        // resolve target column (u32 meta or dict.codes)
        TieredColumn* col = nullptr;
        auto mit = table->meta.find(colname);
        if (mit != table->meta.end()) col = mit->second.get();
        else {
            auto dit = table->dicts.find(colname);
            if (dit == table->dicts.end()) return fail(500, "column missing");
            col = &dit->second->codes;
        }
        // 1. durable log first; 2. commit (ACK only after this)
        uint64_t lsn = mw.wal->append(mw.col_idx, row, val);
        if (!lsn) return fail(500, "wal append failed");
        if (!mw.wal->commit()) return fail(500, "wal commit failed");
        // 3. publish delta (compact + retry once on cap)
        if (!col->append_delta(row, val)) {
#if defined(MATRIX_USE_CUDA)
            if (mw.comp) mw.comp->compact_once((uint32_t*)col->device_ptr(), table->rows);
#endif
            if (!col->append_delta(row, val)) return fail(500, "delta cap full");
        }
        // 4. record durable lsn + wake worker
#if defined(MATRIX_USE_CUDA)
        if (mw.comp) { mw.comp->note(lsn); mw.comp->notify(); }
#endif
        persist_table_locked(*table, name);
        status = 200;
        return std::string("{\"ok\":true,\"lsn\":") + std::to_string(lsn) +
               ",\"delta_count\":" + std::to_string(col->delta_count()) + "}";
    }

    // M13: POST /tables/{name}/upsert_batch. Validate all updates before mutating, then apply.
    // Request: {"updates":[{"col":"c","row":N,"value":V | "value_str":"s"}, ...]}
    // Cap: <=100k updates and JSON body <=1MiB (server cap) else 413. ACK after commit.
    std::string upsert_batch(const std::string& name, const std::string& body, int& status) {
        auto fail = [&](int st, const char* msg) -> std::string { status = st; return http_error_json(msg); };
        JVal root;
        if (!jparse(body.data(), body.size(), root) || root.t != JVal::OBJ) return fail(400, "bad json");
        const JVal* ups = jget(root, "updates");
        if (!ups || ups->t != JVal::ARR) return fail(400, "missing updates");
        if (ups->a.size() > 100000) return fail(413, "too many updates");

        std::shared_ptr<M12Table> table;
        {
            std::lock_guard<std::mutex> lk(tables_mu_);
            auto it = tables_.find(name);
            if (it == tables_.end()) return fail(404, "no such table");
            table = it->second;
        }
        std::lock_guard<std::mutex> tlk(table->mu);

        struct Resolved { M12Table::MetaWal* mw; TieredColumn* col; uint64_t row; uint64_t val; uint64_t lsn; };
        std::vector<Resolved> plan;
        plan.reserve(ups->a.size());

        // Validate ALL before mutating (no append/delta/note/commit/notify).
        for (const auto& u : ups->a) {
            if (u.t != JVal::OBJ) return fail(400, "bad update");
            const std::string colname = jstr(jget(u, "col"));
            auto mwit = table->meta_wal.find(colname);
            if (mwit == table->meta_wal.end()) return fail(404, "no such column");
            M12Table::MetaWal& mw = *mwit->second;
            if (!mw.wal) return fail(500, "no wal");
            const bool is_dict = table->dicts.count(colname) > 0;
            uint64_t val = 0;
            const JVal* vv = jget(u, "value");
            const JVal* vs = jget(u, "value_str");
            if (is_dict) {
                if (!(vs && vs->t == JVal::STR)) return fail(400, "dict column requires value_str");
                auto dit = table->dicts.find(colname);
                if (dit == table->dicts.end()) return fail(500, "column missing");
                auto iit = dit->second->str2id.find(vs->s);
                if (iit == dit->second->str2id.end()) return fail(404, "unknown dict value");
                val = iit->second;
            } else if (vv && vv->t == JVal::NUM) {
                if (!std::isfinite(vv->num) || vv->num < 0.0 || vv->num > (double)UINT32_MAX)
                    return fail(400, "value out of range");
                val = (uint64_t)(uint32_t)vv->num;
            } else {
                return fail(400, "missing value");
            }
            const JVal* rowv = jget(u, "row");
            const double rowd = jnum(rowv);
            if (!rowv || rowv->t != JVal::NUM || !std::isfinite(rowd) || rowd < 0.0 ||
                rowd != std::floor(rowd) || rowd >= (double)table->rows)
                return fail(400, "row out of range");
            TieredColumn* col = nullptr;
            auto mit = table->meta.find(colname);
            if (mit != table->meta.end()) col = mit->second.get();
            else {
                auto dit = table->dicts.find(colname);
                if (dit == table->dicts.end()) return fail(500, "column missing");
                col = &dit->second->codes;
            }
            plan.push_back(Resolved{&mw, col, (uint64_t)rowd, val, 0});
        }

        // Append all to WALs (durable log) before publishing deltas.
        std::vector<M12Table::MetaWal*> wals;
        wals.reserve(plan.size());
        uint64_t lsn_max = 0;
        for (auto& r : plan) {
            r.lsn = r.mw->wal->append(r.mw->col_idx, r.row, r.val);
            if (!r.lsn) return fail(500, "wal append failed");
            bool seenw = false; for (auto* w : wals) if (w == r.mw) { seenw = true; break; }
            if (!seenw) wals.push_back(r.mw);
            if (r.lsn > lsn_max) lsn_max = r.lsn;
        }

        // Commit each distinct WAL before publishing deltas. ACK durability boundary.
        for (auto* w : wals) {
            if (!w->wal->commit()) return fail(500, "wal commit failed");
        }

        // Publish deltas (compact + retry once on cap), then note; collect distinct comps.
#if defined(MATRIX_USE_CUDA)
        std::vector<M12Table::MetaWal*> comps;
        comps.reserve(plan.size());
#endif
        for (auto& r : plan) {
            if (!r.col->append_delta(r.row, r.val)) {
#if defined(MATRIX_USE_CUDA)
                if (r.mw->comp) r.mw->comp->compact_once((uint32_t*)r.col->device_ptr(), table->rows);
#endif
                if (!r.col->append_delta(r.row, r.val)) return fail(500, "delta cap full");
            }
#if defined(MATRIX_USE_CUDA)
            if (r.mw->comp) {
                r.mw->comp->note(r.lsn);
                bool seen = false; for (auto* c : comps) if (c == r.mw) { seen = true; break; }
                if (!seen) comps.push_back(r.mw);
            }
#endif
        }

        // Notify after publish+note.
#if defined(MATRIX_USE_CUDA)
        for (auto* c : comps) { if (c->comp) c->comp->notify(); }
#endif
        persist_table_locked(*table, name);
        status = 200;
        return std::string("{\"ok\":true,\"count\":") + std::to_string(plan.size()) +
               ",\"lsn_max\":" + std::to_string(lsn_max) + "}";
    }

    // M15 Step-1a: write `n` bytes to `path` atomically (tmp + fsync + rename + dir fsync).
    static bool write_atomic(const std::string& path, const void* data, size_t n) {
        std::string tmp = path + ".tmp";
        int fd = ::open(tmp.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
        if (fd < 0) return false;
        const char* p = (const char*)data;
        size_t off = 0;
        while (off < n) {
            ssize_t w = ::write(fd, p + off, n - off);
            if (w <= 0) { ::close(fd); ::unlink(tmp.c_str()); return false; }
            off += (size_t)w;
        }
        ::fsync(fd);
        ::close(fd);
        if (::rename(tmp.c_str(), path.c_str()) != 0) return false;
        std::string dir = path.substr(0, path.find_last_of('/'));
        if (!dir.empty()) {
            int dfd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY);
            if (dfd >= 0) { ::fsync(dfd); ::close(dfd); }
        }
        return true;
    }

    // M15 Step-2: read an entire file into `out` (best-effort; false on any error).
    static bool read_all(const std::string& path, std::vector<unsigned char>& out) {
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size < 0) { ::close(fd); return false; }
        out.resize((size_t)st.st_size);
        size_t off = 0;
        while (off < out.size()) {
            ssize_t r = ::read(fd, out.data() + off, out.size() - off);
            if (r <= 0) { ::close(fd); return false; }
            off += (size_t)r;
        }
        ::close(fd);
        return true;
    }

    // M15 Step-2: rehydrate every persisted table under data_dir_ at startup, replaying
    // committed WAL deltas on top of the durable base (mirrors load_raw's construction).
    void load_all_tables() {
        if (data_dir_.empty()) return;
        DIR* d = ::opendir(data_dir_.c_str());
        if (!d) return;
        struct dirent* ent;
        while ((ent = ::readdir(d)) != nullptr) {
            const std::string name = ent->d_name;
            if (name == "." || name == "..") continue;
            if (!valid_table_name(name)) continue;
            const std::string root = data_dir_ + "/" + name;

            std::vector<unsigned char> metabuf;
            if (!read_all(root + "/meta.json", metabuf)) continue;
            JVal root_j;
            if (!jparse(reinterpret_cast<const char*>(metabuf.data()), metabuf.size(), root_j) ||
                root_j.t != JVal::OBJ) continue;

            auto t = std::make_shared<M12Table>();
            t->rows = (uint64_t)jnum(jget(root_j, "rows"));
            {
                std::vector<unsigned char> tb;
                if (read_all(root + "/tombstones.bin", tb)) {
                    t->tombstones.assign(tb.begin(), tb.end());
                    if (t->tombstones.size() < (size_t)t->rows)
                        t->tombstones.resize((size_t)t->rows, 0);
                }
            }
            uint32_t colIndex = 0;

            // meta columns: meta_<c>.bin -> TieredColumn on DEVICE (+ MetaWal)
            if (const JVal* mv = jget(root_j, "meta"); mv && mv->t == JVal::ARR) {
                for (const JVal& c : mv->a) {
                    if (c.t != JVal::STR) continue;
                    const std::string cn = c.s;
                    std::vector<unsigned char> bytes;
                    if (!read_all(root + "/meta_" + cn + ".bin", bytes)) continue;
                    const uint64_t id = (uint64_t)std::hash<std::string>{}(cn);
                    auto col = std::make_unique<TieredColumn>(id, bytes.data(), bytes.size());
                    col->migrate_to(MemorySpace::DEVICE);
                    auto mw = std::make_unique<M12Table::MetaWal>();
                    mw->col_idx = colIndex++;
                    if (!wal_dir_.empty()) {
                        std::string tdir = wal_dir_ + "/" + name;
                        ::mkdir(wal_dir_.c_str(), 0755); ::mkdir(tdir.c_str(), 0755);
                        auto w = std::make_unique<WAL>();
                        if (w->open(tdir + "/" + cn + ".wal", WalSync::GROUP_COMMIT))
                            mw->wal = std::move(w);
                    }
#if defined(MATRIX_USE_CUDA)
                    mw->comp = std::make_unique<Compactor>(*col, nullptr, 2000, std::chrono::milliseconds(50));
#endif
                    t->meta_wal[cn] = std::move(mw);
                    t->meta[cn] = std::move(col);
                }
            }

            // dict columns: dict_<c>.u32 -> codes TieredColumn on DEVICE (+ MetaWal)
            if (const JVal* dv = jget(root_j, "dicts"); dv && dv->t == JVal::ARR) {
                for (const JVal& c : dv->a) {
                    if (c.t != JVal::OBJ) continue;
                    const std::string cn = jstr(jget(c, "name"));
                    std::vector<unsigned char> bytes;
                    if (!read_all(root + "/dict_" + cn + ".u32", bytes)) continue;
                    auto dc = std::make_unique<DictStringColumn>();
                    if (const JVal* sv = jget(c, "strings"); sv && sv->t == JVal::ARR) {
                        uint32_t di = 0;
                        for (const JVal& s : sv->a) if (s.t == JVal::STR) {
                            dc->str2id[s.s] = di; dc->id2str.push_back(s.s); ++di;
                        }
                    }
                    dc->codes.append_bytes(bytes.data(), bytes.size());
                    dc->codes.migrate_to(MemorySpace::DEVICE);
                    auto mw = std::make_unique<M12Table::MetaWal>();
                    mw->col_idx = colIndex++;
                    if (!wal_dir_.empty()) {
                        std::string tdir = wal_dir_ + "/" + name;
                        ::mkdir(wal_dir_.c_str(), 0755); ::mkdir(tdir.c_str(), 0755);
                        auto w = std::make_unique<WAL>();
                        if (w->open(tdir + "/" + cn + ".wal", WalSync::GROUP_COMMIT))
                            mw->wal = std::move(w);
                    }
#if defined(MATRIX_USE_CUDA)
                    mw->comp = std::make_unique<Compactor>(dc->codes, nullptr, 2000, std::chrono::milliseconds(50));
#endif
                    t->meta_wal[cn] = std::move(mw);
                    t->dicts[cn] = std::move(dc);
                }
            }

            // vector columns: vec_<c>.f32 -> VectorColumn on DEVICE
            if (const JVal* vv = jget(root_j, "vecs"); vv && vv->t == JVal::ARR) {
                for (const JVal& c : vv->a) {
                    if (c.t != JVal::OBJ) continue;
                    const std::string cn = jstr(jget(c, "name"));
                    const uint64_t dim = (uint64_t)jnum(jget(c, "dim"));
                    std::vector<unsigned char> bytes;
                    if (!read_all(root + "/vec_" + cn + ".f32", bytes)) continue;
                    const uint64_t id = (uint64_t)std::hash<std::string>{}(cn);
                    auto vc = std::make_unique<VectorColumn>(
                        id, reinterpret_cast<const float*>(bytes.data()), (size_t)t->rows, (size_t)dim);
                    vc->set_dtype((VectorColumn::DType)(int)jnum(jget(c, "dtype")));
                    std::string metric = jstr(jget(c, "metric"));
                    if (metric.empty()) metric = "dot";
                    t->vec_metric[cn] = metric;
                    vc->migrate_to(MemorySpace::DEVICE);
                    t->vecs[cn] = std::move(vc);
                }
            }

            // Replay committed WAL deltas onto the loaded bases, then fold them in.
            for (auto& kv : t->meta_wal) {
                M12Table::MetaWal& mw = *kv.second;
                if (!mw.wal) continue;
                TieredColumn* col = nullptr;
                auto mi = t->meta.find(kv.first);
                if (mi != t->meta.end()) col = mi->second.get();
                else {
                    auto di = t->dicts.find(kv.first);
                    if (di != t->dicts.end()) col = &di->second->codes;
                }
                if (!col) continue;
                mw.wal->replay([&](const WalRecord& r) {
                    if (r.row_id < t->rows) col->append_delta(r.row_id, r.value);
                });
#if defined(MATRIX_USE_CUDA)
                if (mw.comp && col->delta_count() > 0)
                    mw.comp->compact_once((uint32_t*)col->device_ptr(), t->rows);
#endif
            }

            std::lock_guard<std::mutex> lk(tables_mu_);
            tables_[name] = std::move(t);
        }
        ::closedir(d);
    }

    // M18.5: stream one vector column to an open fd as raw FP32 (rows*dim floats),
    // preserving on-disk format so reload is unchanged. No migrate_to: DEVICE stays on DEVICE.
    static bool persist_vec_streaming(VectorColumn& vc, int fd) {
        const size_t rows = vc.rows();
        const size_t dim  = vc.dim();
        const size_t slice_rows = 65536;
        std::vector<float> hbuf(std::min(slice_rows, rows > 0 ? rows : (size_t)1) * dim);
#if defined(MATRIX_USE_CUDA)
        float* d_scratch = nullptr;
        if (vc.tier() == MemorySpace::DEVICE && vc.dtype() != VectorColumn::DType::FP32) {
            const size_t scratch_floats = std::min(slice_rows, rows > 0 ? rows : (size_t)1) * dim;
            if (cudaMalloc(&d_scratch, scratch_floats * sizeof(float)) != cudaSuccess) return false;
        }
#endif
        size_t done = 0;
        bool ok = true;
        while (done < rows) {
            const size_t n = std::min(slice_rows, rows - done);
            const size_t nf = n * dim;
            const float* src_ptr = nullptr;
#if defined(MATRIX_USE_CUDA)
            if (vc.tier() == MemorySpace::DEVICE) {
                if (vc.dtype() == VectorColumn::DType::FP32) {
                    if (cudaMemcpy(hbuf.data(),
                                   static_cast<const float*>(vc.device_ptr()) + done * dim,
                                   nf * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) { ok = false; break; }
                    src_ptr = hbuf.data();
                } else {
                    const int tpb = 256;
                    const int blocks = (int)((nf + tpb - 1) / tpb);
                    m18_dequant_rows_to_fp32<<<blocks, tpb>>>(
                        static_cast<const float*>(vc.device_ptr()),
                        static_cast<const __half*>(vc.device_fp16()),
                        static_cast<const int8_t*>(vc.device_int8()),
                        vc.scale(), (int)vc.dtype(), d_scratch, (int)dim, (int)n, (int)done);
                    if (cudaGetLastError() != cudaSuccess ||
                        cudaMemcpy(hbuf.data(), d_scratch, nf * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) { ok = false; break; }
                    src_ptr = hbuf.data();
                }
            } else
#endif
            {
                src_ptr = vc.host_ptr() + done * dim; // HOST tier: FP32
            }
            const char* p = reinterpret_cast<const char*>(src_ptr);
            size_t bytes = nf * sizeof(float);
            size_t off = 0;
            while (off < bytes) {
                ssize_t w = ::write(fd, p + off, bytes - off);
                if (w <= 0) { ok = false; break; }
                off += (size_t)w;
            }
            if (!ok) break;
            done += n;
        }
#if defined(MATRIX_USE_CUDA)
        if (d_scratch) cudaFree(d_scratch);
#endif
        return ok;
    }

    // M15 Step-1a: snapshot one table (caller holds t.mu and tables_mu_ as needed).
    // Fold dirty deltas first, then write every column + meta.json under data_dir_/<name>/.
    bool persist_table_locked(M12Table& t, const std::string& name) {
        if (data_dir_.empty()) return true;
        const std::string root = data_dir_ + "/" + name;
        if (::mkdir(root.c_str(), 0755) != 0 && errno != EEXIST) return false;

        // Fold pending deltas into the device base before materialising bytes.
#if defined(MATRIX_USE_CUDA)
        for (auto& kv : t.meta) {
            auto it = t.meta_wal.find(kv.first);
            if (it != t.meta_wal.end() && it->second->comp && kv.second->delta_count() > 0)
                it->second->comp->compact_once((uint32_t*)kv.second->device_ptr(), t.rows);
        }
        for (auto& kv : t.dicts) {
            auto it = t.meta_wal.find(kv.first);
            if (it != t.meta_wal.end() && it->second->comp && kv.second->codes.delta_count() > 0)
                it->second->comp->compact_once((uint32_t*)kv.second->codes.device_ptr(), t.rows);
        }
#endif

        // meta columns: bytes -> meta_<name>.bin (whole-download; bounded: u32 <= ~80MB at 10M rows)
        for (auto& kv : t.meta) {
            TieredColumn& c = *kv.second;
            const MemorySpace orig = c.tier();
            if (orig != MemorySpace::HOST) c.migrate_to(MemorySpace::HOST);
            const bool ok = write_atomic(root + "/meta_" + kv.first + ".bin", c.host_ptr(), c.size_bytes());
            if (orig != MemorySpace::HOST) c.migrate_to(orig);
            if (!ok) return false;
        }
        // dict columns: code bytes -> dict_<name>.u32 (whole-download; bounded: u32 <= ~80MB at 10M rows)
        for (auto& kv : t.dicts) {
            TieredColumn& c = kv.second->codes;
            const MemorySpace orig = c.tier();
            if (orig != MemorySpace::HOST) c.migrate_to(MemorySpace::HOST);
            const bool ok = write_atomic(root + "/dict_" + kv.first + ".u32", c.host_ptr(), c.size_bytes());
            if (orig != MemorySpace::HOST) c.migrate_to(orig);
            if (!ok) return false;
        }
        // vector columns: fp32 bytes -> vec_<name>.f32 (streamed; no migrate_to, vecs stay on DEVICE)
        for (auto& kv : t.vecs) {
            const std::string path = root + "/vec_" + kv.first + ".f32";
            const std::string tmp  = path + ".tmp";
            int fd = ::open(tmp.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
            if (fd < 0) return false;
            bool ok = persist_vec_streaming(*kv.second, fd);
            if (ok && ::fsync(fd) != 0) ok = false;
            ::close(fd);
            if (!ok) { ::unlink(tmp.c_str()); return false; }
            if (::rename(tmp.c_str(), path.c_str()) != 0) { ::unlink(tmp.c_str()); return false; }
            std::string dir = path.substr(0, path.find_last_of('/'));
            if (!dir.empty()) { int dfd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY); if (dfd >= 0) { ::fsync(dfd); ::close(dfd); } }
        }

        // M15B: tombstone bitmap (written only when non-empty).
        const bool has_tomb = !t.tombstones.empty();
        if (has_tomb) {
            if (!write_atomic(root + "/tombstones.bin", t.tombstones.data(), t.tombstones.size()))
                return false;
        }

        // meta.json: hand-built descriptor (escape " and \ in every string).
        auto esc = [](const std::string& in) {
            std::string o; o.reserve(in.size());
            for (char c : in) {
                if (c == '"' || c == '\\') o += '\\';
                o += c;
            }
            return o;
        };
        std::string s = "{\"version\":1,\"name\":\"";
        s += esc(name);
        s += "\",\"rows\":";
        s += std::to_string(t.rows);
        if (has_tomb) s += ",\"tombstones\":\"tombstones.bin\"";
        s += ",\"vecs\":[";
        bool first = true;
        for (auto& kv : t.vecs) {
            if (!first) s += ',';
            first = false;
            auto mit = t.vec_metric.find(kv.first);
            const std::string metric =
                (mit != t.vec_metric.end() && !mit->second.empty()) ? mit->second : "dot";
            s += "{\"name\":\"" + esc(kv.first) + "\",\"dim\":" + std::to_string(kv.second->dim()) +
                 ",\"dtype\":" + std::to_string((int)kv.second->dtype()) +
                 ",\"metric\":\"" + esc(metric) + "\"}";
        }
        s += "],\"meta\":[";
        first = true;
        for (auto& kv : t.meta) {
            if (!first) s += ',';
            first = false;
            s += "\"" + esc(kv.first) + "\"";
        }
        s += "],\"dicts\":[";
        first = true;
        for (auto& kv : t.dicts) {
            if (!first) s += ',';
            first = false;
            s += "{\"name\":\"" + esc(kv.first) + "\",\"strings\":[";
            for (size_t i = 0; i < kv.second->id2str.size(); ++i) {
                if (i) s += ',';
                s += "\"" + esc(kv.second->id2str[i]) + "\"";
            }
            s += "]}";
        }
        s += "]}";
        if (!write_atomic(root + "/meta.json", s.data(), s.size())) return false;

        // WAL checkpoint: durable base now covers every record up to next_lsn()-1.
        for (auto& kv : t.meta_wal) {
            if (kv.second->wal) {
                const uint64_t lsn = kv.second->wal->next_lsn();
                if (lsn > 1) kv.second->wal->truncate_checkpoint(lsn - 1);
            }
        }
        return true;
    }

    // M15 Step-1a: snapshot a table by name (locks the registry + the table).
    void persist_table(const std::string& name) {
        if (data_dir_.empty()) return;
        std::shared_ptr<M12Table> table;
        {
            std::lock_guard<std::mutex> lk(tables_mu_);
            auto it = tables_.find(name);
            if (it == tables_.end()) return;
            table = it->second;
        }
        std::lock_guard<std::mutex> tlk(table->mu);
        persist_table_locked(*table, name);
    }

    // M15B: sorted row ids with tombstone=1.
    std::vector<uint32_t> dead_rows_locked(M12Table& t) {
        std::vector<uint32_t> out;
        for (size_t i = 0; i < t.tombstones.size(); ++i)
            if (t.tombstones[i]) out.push_back((uint32_t)i);
        return out;
    }

    // M15B: build device mask (1=alive, 0=deleted). Caller cudaFree()s *d_mask.
    bool sync_tombstone_mask_locked(M12Table& t, int** d_mask) {
#if defined(MATRIX_USE_CUDA)
        *d_mask = nullptr;
        if (t.rows == 0) return true;
        std::vector<int> mask((size_t)t.rows, 1);
        for (size_t i = 0; i < t.tombstones.size() && i < (size_t)t.rows; ++i)
            if (t.tombstones[i]) mask[i] = 0;
        cudaError_t ce = cudaMalloc((void**)d_mask, (size_t)t.rows * sizeof(int));
        if (ce != cudaSuccess) { *d_mask = nullptr; return false; }
        ce = cudaMemcpy(*d_mask, mask.data(), (size_t)t.rows * sizeof(int), cudaMemcpyHostToDevice);
        if (ce != cudaSuccess) { cudaFree(*d_mask); *d_mask = nullptr; return false; }
        return true;
#else
        (void)t;
        *d_mask = nullptr;
        return true;
#endif
    }

    CPUMockEngine& eng_;
    std::string       wal_dir_;   // M12 T1b: per-table WAL directory (empty -> no WAL)
    int listen_fd_ = -1;
    std::atomic<bool> running_{ false };
    std::atomic<int>  conn_count_{ 0 };
    std::atomic<int>  active_workers_{ 0 };   // B8: detached worker counter
    std::thread       accept_thread_;

    std::unordered_map<std::string, std::shared_ptr<M12Table>> tables_;   // M12 table registry (placeholder)
    std::mutex tables_mu_;

    // M18: adaptive micro-batch for concurrent /vector_search (same-key, leader-executes).
    struct MBResult { std::string body; int status = 200; };
    struct MicroBatch {
        std::mutex m;
        std::condition_variable cv;
        struct Job {
            std::string key;
            std::vector<float> q;
            std::promise<MBResult> pr;
        };
        std::vector<Job> pend;
    };
    MicroBatch mbatch_;
};