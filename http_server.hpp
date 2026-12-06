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
    // 1 GiB raw envelope, so its cap is raw+json; every other route stays at 1 MiB JSON.
    if (req.method == "POST" || req.method == "PUT") {
        if (content_length < 0) return 400;
        const bool load_raw = ends_with(req.path, "/load_raw");
        const long long cap = load_raw ? (kRawCap + kJsonCap + 8) : kJsonCap;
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
};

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
        status = 200;
        return std::string("{\"ok\":true,\"rows\":") + std::to_string(rows) +
               ",\"vectors\":" + std::to_string(nvec) +
               ",\"meta\":" + std::to_string(nmeta) +
               ",\"dicts\":" + std::to_string(ndict) +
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
            cudaMalloc((void**)&d_excl, excl_h.size() * sizeof(uint32_t));
            cudaMemcpy(d_excl, excl_h.data(), excl_h.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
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

    // M12 T1c: POST /tables/{name}/vector_search. Parses the query, compacts dirty u32
    // meta columns (D4), uploads query + filter column pointers + M10Filters, runs the
    // fused FP32 mand_devfilt top-K kernel, and returns ids/scores (score desc, row asc).
    std::string vector_search(const std::string& name, const std::string& body, int& status) {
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
        int grid = (int)((rows + 255) / 256); if (grid > 1024) grid = 1024; if (grid < 1) grid = 1;
        const size_t cand = (size_t)grid * (size_t)(k > 1 ? k : 1);
        const int fM = (int)fptrs.size();
        int* d_mask = nullptr;
        if (!table->tombstones.empty()) sync_tombstone_mask_locked(*table, &d_mask);
        float* d_query = nullptr; uint32_t** d_fptrs = nullptr; M10Filter* d_fs = nullptr;
        cudaMalloc(&d_query, dim * sizeof(float));
        cudaMemcpy(d_query, query.data(), dim * sizeof(float), cudaMemcpyHostToDevice);
        if (fM > 0) {
            cudaMalloc(&d_fptrs, (size_t)fM * sizeof(uint32_t*));
            cudaMemcpy(d_fptrs, fptrs.data(), (size_t)fM * sizeof(uint32_t*), cudaMemcpyHostToDevice);
            cudaMalloc(&d_fs, (size_t)fM * sizeof(M10Filter));
            cudaMemcpy(d_fs, fs.data(), (size_t)fM * sizeof(M10Filter), cudaMemcpyHostToDevice);
        }
        std::vector<std::pair<float, uint32_t>> hits;
        const auto t0 = std::chrono::high_resolution_clock::now();
        if (quant == "fp16" || quant == "int8") {
            std::vector<VectorTopKHit> out(cand); int on = 0;
            if (quant == "fp16")
                matrix_gpu_vector_topk_dev_fp16_devfilt((const __half*)vec->device_fp16(), d_query, d_mask, (const uint32_t* const*)d_fptrs, d_fs, fM, rows, dim, k, out.data(), &on, nullptr, nullptr, nullptr, true, cand);
            else
                matrix_gpu_vector_topk_dev_int8_devfilt((const int8_t*)vec->device_int8(), vec->scale(), vec->global_scale(), d_query, d_mask, (const uint32_t* const*)d_fptrs, d_fs, fM, rows, dim, k, out.data(), &on, nullptr, nullptr, nullptr, true, cand);
            hits.reserve((size_t)on);
            for (int i = 0; i < on; ++i) hits.emplace_back(out[i].score, out[i].row_id);
        } else {
            uint32_t* d_ids = nullptr; float* d_scores = nullptr; unsigned* d_n = nullptr;
            cudaMalloc(&d_ids, cand * sizeof(uint32_t));
            cudaMalloc(&d_scores, cand * sizeof(float));
            cudaMalloc(&d_n, sizeof(unsigned));
            matrix_gpu_vector_topk_dev_mand_devfilt(vec->device_ptr(), rows, dim,
                                                    (const uint32_t* const*)d_fptrs, d_fs, fM,
                                                    d_query, k, false, d_ids, d_scores, d_n, d_mask);
            cudaDeviceSynchronize();
            unsigned n = 0;
            cudaMemcpy(&n, d_n, sizeof(unsigned), cudaMemcpyDeviceToHost);
            if (n > cand) n = (unsigned)cand;
            std::vector<uint32_t> h_ids(n);
            std::vector<float> h_scores(n);
            if (n > 0) {
                cudaMemcpy(h_ids.data(), d_ids, (size_t)n * sizeof(uint32_t), cudaMemcpyDeviceToHost);
                cudaMemcpy(h_scores.data(), d_scores, (size_t)n * sizeof(float), cudaMemcpyDeviceToHost);
            }
            cudaFree(d_ids); cudaFree(d_scores); cudaFree(d_n);
            hits.reserve(n);
            for (unsigned i = 0; i < n; ++i) hits.emplace_back(h_scores[i], h_ids[i]);
        }
        cudaDeviceSynchronize();
        const auto t1 = std::chrono::high_resolution_clock::now();
        cudaFree(d_query);
        if (d_mask) cudaFree(d_mask);
        if (fM > 0) { cudaFree(d_fptrs); cudaFree(d_fs); }
        std::sort(hits.begin(), hits.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;   // score desc
            return a.second < b.second;                          // row asc
        });
        if ((int)hits.size() > k) hits.resize((size_t)k);
        const double gpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        uint64_t deltas = 0;
        for (auto& kv : table->meta) deltas += kv.second->delta_count();
        std::string out = "{\"ok\":true,\"ids\":[";
        for (size_t i = 0; i < hits.size(); ++i) { if (i) out += ','; out += std::to_string(hits[i].second); }
        out += "],\"scores\":[";
        for (size_t i = 0; i < hits.size(); ++i) { if (i) out += ','; char b[32]; std::snprintf(b, sizeof(b), "%g", hits[i].first); out += b; }
        out += "],\"gpu_ms\":"; { char b[32]; std::snprintf(b, sizeof(b), "%g", gpu_ms); out += b; }
        out += ",\"deltas\":" + std::to_string(deltas);
        out += ",\"cold_borrows\":" + std::to_string(eng_.stats().cold_borrows) + "}";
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
            std::vector<float> floats;
            const size_t old_n = (size_t)table->rows * dim;
            if (old_n) floats.assign(vc->host_ptr(), vc->host_ptr() + old_n);
            for (const JVal& x : vecv->a) floats.push_back((float)x.num);
            auto nv = std::make_unique<VectorColumn>(vid, floats.data(), (size_t)table->rows + 1, dim);
            nv->set_dtype(dt);
            nv->migrate_to(MemorySpace::DEVICE);
            table->vecs[vname] = std::move(nv);
        }
        // META: fold deltas, append 4-byte LE value, rebuild column + Compactor.
        for (auto& kv : table->meta) {
            TieredColumn& c = *kv.second;
            const uint64_t cid = c.id();
            if (c.tier() != MemorySpace::HOST) c.migrate_to(MemorySpace::HOST);
            c.compact_u32_deltas();
            std::vector<unsigned char> bytes(c.host_ptr(), c.host_ptr() + c.size_bytes());
            const uint32_t val = meta_vals[kv.first];
            for (int b = 0; b < 4; ++b) bytes.push_back((unsigned char)(val >> (8 * b)));
            auto nc = std::make_unique<TieredColumn>(cid, bytes.data(), bytes.size());
            nc->migrate_to(MemorySpace::DEVICE);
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
            c.compact_u32_deltas();
            const uint32_t val = dict_vals[kv.first];
            unsigned char p[4];
            for (int b = 0; b < 4; ++b) p[b] = (unsigned char)(val >> (8 * b));
            c.append_bytes(p, sizeof(p));
            c.migrate_to(MemorySpace::DEVICE);
        }

        table->rows += 1;
        table->tombstones.resize((size_t)table->rows, 0);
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

        // meta columns: bytes -> meta_<name>.bin
        for (auto& kv : t.meta) {
            TieredColumn& c = *kv.second;
            const MemorySpace orig = c.tier();
            if (orig != MemorySpace::HOST) c.migrate_to(MemorySpace::HOST);
            const bool ok = write_atomic(root + "/meta_" + kv.first + ".bin", c.host_ptr(), c.size_bytes());
            if (orig != MemorySpace::HOST) c.migrate_to(orig);
            if (!ok) return false;
        }
        // dict columns: code bytes -> dict_<name>.u32
        for (auto& kv : t.dicts) {
            TieredColumn& c = kv.second->codes;
            const MemorySpace orig = c.tier();
            if (orig != MemorySpace::HOST) c.migrate_to(MemorySpace::HOST);
            const bool ok = write_atomic(root + "/dict_" + kv.first + ".u32", c.host_ptr(), c.size_bytes());
            if (orig != MemorySpace::HOST) c.migrate_to(orig);
            if (!ok) return false;
        }
        // vector columns: fp32 bytes -> vec_<name>.f32
        for (auto& kv : t.vecs) {
            VectorColumn& vc = *kv.second;
            const MemorySpace orig = vc.tier();
            if (orig != MemorySpace::HOST) vc.migrate_to(MemorySpace::HOST);
            const bool ok = write_atomic(root + "/vec_" + kv.first + ".f32",
                                         vc.host_ptr(), vc.rows() * vc.dim() * sizeof(float));
            if (orig != MemorySpace::HOST) vc.migrate_to(orig);
            if (!ok) return false;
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
    void sync_tombstone_mask_locked(M12Table& t, int** d_mask) {
#if defined(MATRIX_USE_CUDA)
        *d_mask = nullptr;
        if (t.rows == 0) return;
        std::vector<int> mask((size_t)t.rows, 1);
        for (size_t i = 0; i < t.tombstones.size() && i < (size_t)t.rows; ++i)
            if (t.tombstones[i]) mask[i] = 0;
        cudaMalloc((void**)d_mask, (size_t)t.rows * sizeof(int));
        cudaMemcpy(*d_mask, mask.data(), (size_t)t.rows * sizeof(int), cudaMemcpyHostToDevice);
#else
        (void)t;
        *d_mask = nullptr;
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
};