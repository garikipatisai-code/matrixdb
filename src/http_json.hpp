#pragma once
// http_json.hpp — JSON + HTTP/1.1 framing + auth helper (extracted from http_server.hpp, T1b-1).
// Zero behavior change: identical parsing/serialization/framing/auth semantics.
// No deps beyond C++17 stdlib + POSIX sockets.

#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "http_tls.hpp"  // ConnIo/TlsContext (M23 TLS wiring; stubs when !MATRIX_USE_TLS)

// ============================== Minimal JSON ==============================

struct JPair;

struct JVal {
    enum T { NUL, NUM, STR, BOOL, ARR, OBJ } t = NUL;
    double num = 0;
    bool   b   = false;
    std::string s;
    std::vector<JVal> a;
    std::vector<JPair> o;

    JVal();
    JVal(const JVal&);
    JVal(JVal&&) noexcept;
    JVal& operator=(const JVal&);
    JVal& operator=(JVal&&) noexcept;
    ~JVal();
};

struct JPair {
    std::string first;
    JVal second;
    JPair() = default;
    JPair(std::string k, JVal v) : first(std::move(k)), second(std::move(v)) {}
};

inline JVal::JVal() = default;
inline JVal::JVal(const JVal&) = default;
inline JVal::JVal(JVal&&) noexcept = default;
inline JVal& JVal::operator=(const JVal&) = default;
inline JVal& JVal::operator=(JVal&&) noexcept = default;
inline JVal::~JVal() = default;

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
    // 1 GiB raw envelope, so its cap is raw+json; search_batch_raw carries a raw
    // query batch capped at 16MiB+json overhead; search_batch carries B<=128 queries
    // (worst case ~1.6MB) so 4MiB+json overhead; every other route stays at 1 MiB JSON.
    if (req.method == "POST" || req.method == "PUT") {
        if (content_length < 0) return 400;
        const bool load_raw = ends_with(req.path, "/load_raw");
        const bool search_batch_raw = ends_with(req.path, "/search_batch_raw");
        const bool load_chunk = ends_with(req.path, "/load_chunk");
        const bool search_batch = ends_with(req.path, "/search_batch");
        const long long cap = load_raw ? (kRawCap + kJsonCap + 8)
                            : load_chunk ? (kRawCap + kJsonCap + 8)
                            : search_batch_raw ? (16LL * 1024LL * 1024LL + kJsonCap + 8)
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

// M23 TLS: ConnIo overload (mirrors fd version; only read transport differs).
inline int http_read_request(ConnIo& io, Req& req, std::string& buf) {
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
        int got = 0;
        if (!io.read_some(tmp, (int)sizeof(tmp), got)) return buf.empty() ? -1 : 400;   // -1 = idle close/timeout, no bytes read
        buf.append(tmp, (size_t)got);
        if (buf.size() > kHeaderCap) return 431;
    }
    const std::string head = buf.substr(0, hdr_end);
    std::string rest       = buf.substr(hdr_end + 4);

    // split head into CRLF-separated lines
    std::vector<std::string> lines;
    size_t s2 = 0;
    while (s2 < head.size()) {
        const size_t e = head.find("\r\n", s2);
        if (e == std::string::npos) { lines.push_back(head.substr(s2)); break; }
        lines.push_back(head.substr(s2, e - s2));
        s2 = e + 2;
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
    // 1 GiB raw envelope, so its cap is raw+json; search_batch_raw carries a raw
    // query batch capped at 16MiB+json overhead; search_batch carries B<=128 queries
    // (worst case ~1.6MB) so 4MiB+json overhead; every other route stays at 1 MiB JSON.
    if (req.method == "POST" || req.method == "PUT") {
        if (content_length < 0) return 400;
        const bool load_raw = ends_with(req.path, "/load_raw");
        const bool search_batch_raw = ends_with(req.path, "/search_batch_raw");
        const bool load_chunk = ends_with(req.path, "/load_chunk");
        const bool search_batch = ends_with(req.path, "/search_batch");
        const long long cap = load_raw ? (kRawCap + kJsonCap + 8)
                            : load_chunk ? (kRawCap + kJsonCap + 8)
                            : search_batch_raw ? (16LL * 1024LL * 1024LL + kJsonCap + 8)
                            : search_batch ? (4LL * 1024LL * 1024LL + kJsonCap + 8)
                            : kJsonCap;
        if (content_length > cap) return 413;
        std::string body = rest;
        while ((long long)body.size() < content_length) {
            int got = 0;
            if (!io.read_some(tmp, (int)sizeof(tmp), got)) return 400;
            body.append(tmp, (size_t)got);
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

// Constant-time Bearer auth check. Returns true when authorized.
// Semantics preserved from handle_conn: empty api_key => open (authorized);
// /health is exempt (unauthenticated probes); otherwise compare "Bearer " + api_key.
inline bool http_auth_ok(const std::string& api_key,
                         const std::string& auth_header,
                         const std::string& path) {
    if (api_key.empty() || path == "/health") return true;
    const std::string expected = "Bearer " + api_key;
    const std::string& provided = auth_header;
    const size_t n = std::max(expected.size(), provided.size());
    unsigned char d = (expected.size() != provided.size()) ? 1u : 0u;
    for (size_t i = 0; i < n; ++i) {
        const unsigned char a = (i < expected.size()) ? (unsigned char)expected[i] : 0u;
        const unsigned char b = (i < provided.size()) ? (unsigned char)provided[i] : 0u;
        d |= (unsigned char)(a ^ b);
    }
    return d == 0;
}
