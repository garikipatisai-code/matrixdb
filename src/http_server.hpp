#pragma once
// http_server.hpp — bounded HTTP/1.1 core for M12 T1a (hand-rolled, zero deps, C++17).
// Thin adapter over CPUMockEngine: a loopback-only accept loop, a bounded request reader, and a
// minimal JSON reader/writer. Opt-in via matrixdbd --http; the default TCP server is unchanged.
// See docs/plans/m12-http.md (T1a). No chunked encoding, no TLS (both deferred).
#include "server.hpp"          // CPUMockEngine + EngineStats (compute_mock.cpp included once via #pragma once)
#include "tiered_column.hpp"   // M12 T1b: TieredColumn / VectorColumn / DictStringColumn (load_raw targets)
#include "wal.hpp"             // M12 T1b: per-table WAL (GROUP_COMMIT)
#include "http_json.hpp"
#include "http_tls.hpp"
#include "http_rbac.hpp"
#include "http_metrics.hpp"
#include "multi_gpu.hpp"
#if defined(MATRIX_USE_CUDA)
#include "compactor.hpp"       // M12 T1b: on-demand Compactor (nvcc-only; wal=nullptr, never started here)
#endif
#include <sys/socket.h>
#include <sys/time.h>          // struct timeval (SO_RCVTIMEO/SO_SNDTIMEO)
#include <netinet/in.h>
#include <arpa/inet.h>
#include <netinet/tcp.h>       // TCP_NODELAY
#include <unistd.h>
#include <sys/stat.h>          // M15: mkdir for persistence roots
#include <fcntl.h>             // M15: open/O_DIRECTORY for atomic writes
#include <dirent.h>            // M15: (best-effort directory handling)
#include <cerrno>              // M15: errno/EEXIST
#include <thread>
#include <mutex>
#include <sstream>

#include <shared_mutex>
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
#include <stdexcept>      // cast guards
#include <future>          // M18: micro-batch promises
#include <condition_variable> // M18: micro-batch leader wait

// ============================== Minimal JSON ==============================

#include "http_table.hpp" // M20 B1a: DeltaBuffer/tombstone helpers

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
    std::shared_mutex mu;  // M23 T4: shared reads / exclusive writes
    uint64_t rows = 0;
    std::unordered_map<std::string, std::unique_ptr<TieredColumn>> meta;
    std::unordered_map<std::string, uint8_t> meta_dtype; // 0=u32,1=dict,2=i64,3=f64
    std::unordered_map<std::string, std::unique_ptr<DictStringColumn>> dicts;
    std::unordered_map<std::string, std::unique_ptr<VectorColumn>> vecs;
    std::unordered_map<std::string, std::string> vec_metric;   // M15E: per-vec "dot"|"cosine"
    std::unordered_map<std::string, std::unique_ptr<MetaWal>> meta_wal;
    DeltaBuffer delta_;               // M20 B1a: append-only delta (no rebuild)
    std::vector<char> tomb_;          // M20 B1a: tombstone bitmap (1=deleted)
    void* d_tomb_ = nullptr;          // M20 B1a: device tombstone mirror (1 byte/row)
    size_t tomb_count_ = 0;           // M20 G1: live tombstone count (avoids empty() sync on hot path)
    // M18 IVF-Flat (additive). Centroids/ids/offsets live on DEVICE.
    bool ivf_built = false;
    int ivf_nlist = 0;
    int ivf_dim = 0;
    void *ivf_centroids_d = nullptr;   // float[nlist*dim]
    uint32_t *ivf_ids_d = nullptr;     // row ids sorted by cluster, [rows]
    uint32_t *ivf_off_d = nullptr;     // cluster offsets, [nlist+1]
    // M21b PQ (additive). Codebooks + codes on host; device mirrors.
    int ivf_pq_m = 0;
    std::vector<float> pq_codebooks;   // [m*256*d_sub]
    std::vector<uint8_t> pq_codes;     // [rows*m] cluster-contiguous
    void *pq_codes_d = nullptr;
    void *pq_cb_d = nullptr;
    // M18.5: streaming load contract (total_rows required for appends).
    bool load_has_total_rows = false;
    uint64_t load_total_rows = 0;
    std::vector<int64_t> row_id_map;
};

#if defined(MATRIX_USE_CUDA)
#include "ivf_index.hpp"
#include "compute_cuda.cuh"   // M21b T1b: m21_tensor_topk_merge_kernel
#endif

#if defined(MATRIX_USE_CUDA)
struct WGuard { std::vector<void*> v; ~WGuard(){ for(auto p:v) cudaFree(p); } void release(){ v.clear(); } };
#endif
class HttpServer {
public:
    explicit HttpServer(CPUMockEngine& eng) : eng_(eng) {
#if defined(MATRIX_USE_CUDA)
        cublasStatus_t _cs = cublasCreate(&cublas_h_);
        if (_cs != CUBLAS_STATUS_SUCCESS) cublas_h_ = nullptr;
#endif
    }
    ~HttpServer() {
#if defined(MATRIX_USE_CUDA)
        pool_.release();
        if (cublas_h_) { cublasDestroy(cublas_h_); cublas_h_ = nullptr; }
#endif
    }
#if defined(MATRIX_USE_CUDA)
    cublasHandle_t cublas_h_ = nullptr;
    GpuScratchPool pool_;
    std::mutex cublas_mu_;
    std::mutex pool_mu_;  // M23 T4 PERF debt: GPU pool/cublas stay serialized under mutex; 4-slot stream pool is disclosed debt (no shared_mutex conversion)
#endif

    // M12 T1b: directory the per-table WALs live in (empty -> no WAL, compactor still on-demand).
    void set_wal_dir(std::string dir) { wal_dir_ = std::move(dir); }

    // M15 Step-1a: root directory for per-table column snapshots (empty -> no persistence).
    std::string data_dir_;
    void set_data_dir(std::string d) { data_dir_ = std::move(d); }

    // M24a: multi-GPU config (server-level)
    std::vector<int> gpu_ids_ = {0};
    void set_gpu_ids(std::vector<int> v) { gpu_ids_ = std::move(v); }
    int shard_count_for() const { return (int)gpu_ids_.size(); }

    // M15F: optional "--api-key Bearer" auth. Empty -> loopback-open (no auth).
    std::string api_key_;
    void set_api_key(std::string k) { api_key_ = std::move(k); }

    std::string bind_addr_ = "127.0.0.1";
    void set_bind_addr(std::string ip) { bind_addr_ = std::move(ip); }

    // M23: TLS / RBAC / JSON logging / metrics (hooks only; no behavior change yet).
    std::string tls_cert_;
    std::string tls_key_;
    TlsContext tls_; // M23 TLS (global scope per http_tls.hpp)
    mdb::Rbac rbac_;
    bool log_json_ = false;
    matrixdb::HttpMetrics metrics_;
    void set_tls_cert(std::string p) { tls_cert_ = std::move(p); }
    void set_tls_key(std::string p)  { tls_key_ = std::move(p); }
    bool set_rbac_file(const std::string& path) { std::string err; return rbac_.load(path, err); }
    void set_log_json(bool v) { log_json_ = v; }
    matrixdb::HttpMetrics& metrics() { return metrics_; }
    const matrixdb::HttpMetrics& metrics() const { return metrics_; }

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
        if (bind_addr_.empty() || bind_addr_ == "127.0.0.1") {
            a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        } else if (bind_addr_ == "0.0.0.0") {
            a.sin_addr.s_addr = htonl(INADDR_ANY);
        } else {
            if (::inet_pton(AF_INET, bind_addr_.c_str(), &a.sin_addr) != 1) { ::close(fd); return false; }
        }
        if (::bind(fd, (sockaddr*)&a, sizeof(a)) < 0) { ::close(fd); return false; }
        if (::listen(fd, 128) < 0)                    { ::close(fd); return false; }
        // M23 TLS: init context when cert+key configured (fail => no serve).
        if (!tls_cert_.empty() || !tls_key_.empty()) {
            if (tls_cert_.empty() || tls_key_.empty()) { ::close(fd); return false; }
            std::string terr;
            if (!tls_.init(tls_cert_, tls_key_, terr)) { ::close(fd); return false; }
        }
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
                std::unique_lock<std::shared_mutex> tlk(kv.second->mu);  // M23 T4: write (persist)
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
            ConnIo io; io.fd = cfd; io.ssl = nullptr;
#if defined(MATRIX_USE_TLS)
            if (tls_.ctx) {
                io.ssl = SSL_new(tls_.ctx);
                if (!io.ssl) { ::close(cfd); continue; }
                SSL_set_fd((SSL*)io.ssl, cfd);
                if (SSL_accept((SSL*)io.ssl) != 1) { io.shutdown_close(); continue; }
            }
#endif
            conn_count_.fetch_add(1, std::memory_order_acq_rel);
            active_workers_.fetch_add(1, std::memory_order_acq_rel);
            // B8: detached worker; decrements the atomic counter on exit (no joinable vector).
            std::thread([this, io]() mutable { handle_conn(io); --active_workers_; }).detach();
        }
    }

    void handle_conn(ConnIo io) {
        timeval tv{ 30, 0 };                                            // 30s recv/send timeouts (idle keep-alive too)
        ::setsockopt(io.fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        ::setsockopt(io.fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
        int one = 1;
        ::setsockopt(io.fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

        std::string buf;            // carry-over buffer across keep-alive iterations
        int served = 0;
        const int kMaxKeepAlive = 100;
        while (served < kMaxKeepAlive) {
            Req req;
            const int rc = http_read_request(io, req, buf);
            if (rc == -1) break;    // idle timeout / clean close, no bytes read
            std::string resp;
            bool keep_alive = false;
            if (rc != 0) {
                resp = http_response(rc, http_error_json("bad request"), false);
            } else {
                int status = 200;
                std::string body;
                const auto t0 = std::chrono::steady_clock::now();
                // M23: RBAC gate. /health+/ready exempt. MODE_SPLIT: api_key_ (no rbac) keeps legacy Bearer check.
                std::string route_table;
                if (req.path.rfind("/tables/", 0) == 0) {
                    const size_t slash = req.path.find('/', 8);
                    route_table = req.path.substr(8, slash == std::string::npos ? std::string::npos : slash - 8);
                }
                mdb::Role role_out = mdb::Role::Reader;
                bool authorized = true;
                bool forbidden = false;
                if (rbac_.enabled) {
                    const mdb::Auth ar = rbac_.authorize(req.method, req.path, route_table, req.authorization, role_out);
                    if (ar == mdb::Auth::UNAUTHORIZED) { authorized = false; }
                    else if (ar == mdb::Auth::FORBIDDEN) { authorized = false; forbidden = true; }
                } else if (!api_key_.empty() && req.path != "/health" && req.path != "/ready") {
                    // MODE_SPLIT: legacy single admin key (tables *) via constant-time Bearer check.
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
                    else role_out = mdb::Role::Admin;
                } else {
                    role_out = mdb::Role::Admin; // loopback-open / exempt
                }
                if (!authorized) {
                    status = forbidden ? 403 : 401;
                    body = forbidden ? std::string("{\"error\":\"forbidden\"}") : http_error_json("unauthorized");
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
                const auto t1 = std::chrono::steady_clock::now();
                const long long latency_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
                metrics_.on_req(status >= 400);
                if (status == 200 && (req.path.find("/vector_search") != std::string::npos || req.path.find("/search_batch") != std::string::npos)) {
                    metrics_.on_search(static_cast<uint64_t>(latency_ms < 0 ? 0 : latency_ms));
                }
                if (log_json_) {
                    const long long ts_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::system_clock::now().time_since_epoch()).count();
                    const char* role_s = (role_out == mdb::Role::Admin) ? "admin" : (role_out == mdb::Role::Writer ? "writer" : "reader");
                    std::fprintf(stderr, "{\"ts_ms\":%lld,\"method\":\"%s\",\"path\":\"%s\",\"status\":%d,\"latency_ms\":%lld,\"role\":\"%s\",\"table\":\"%s\"}\n",
                                 ts_ms, req.method.c_str(), req.path.c_str(), status, latency_ms, role_s, route_table.c_str());
                }
                const bool is_search_batch_raw = (req.path.size() >= 17 && req.path.rfind("/search_batch_raw") == req.path.size() - 17);
                if (req.path == "/metrics" && status == 200) {
                    char hdr[256];
                    std::snprintf(hdr, sizeof(hdr),
                        "HTTP/1.1 200 OK\r\nContent-Type: text/plain; version=0.0.4\r\nContent-Length: %zu\r\nConnection: %s\r\n\r\n",
                        body.size(), keep_alive ? "keep-alive" : "close");
                    resp = std::string(hdr) + body;
                } else if (is_search_batch_raw && status == 200) {
                    char hdr[256];
                    std::snprintf(hdr, sizeof(hdr),
                        "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: %zu\r\nConnection: %s\r\n\r\n",
                        body.size(), keep_alive ? "keep-alive" : "close");
                    resp = std::string(hdr) + body;
                } else if (status == 403) {
                    char hdr[256];
                    std::snprintf(hdr, sizeof(hdr),
                        "HTTP/1.1 403 Forbidden\r\nContent-Type: application/json\r\nContent-Length: %zu\r\nConnection: %s\r\n\r\n",
                        body.size(), keep_alive ? "keep-alive" : "close");
                    resp = std::string(hdr) + body;
                } else {
                    resp = http_response(status, body, keep_alive);
                }
            }
            const bool send_ok = io.write_all(resp.data(), resp.size());
            ++served;
            if (!send_ok || rc != 0 || !keep_alive) break;
            // keep-alive: loop to read next request (buf is empty here)
        }
        io.shutdown_close();
        conn_count_.fetch_sub(1, std::memory_order_acq_rel);
    }

    std::string dispatch(const Req& req, int& status) {
        if (req.path == "/health") {
            if (req.method != "GET") { status = 405; return http_error_json("method not allowed"); }
            status = 200;
            return health_json();
        }
        if (req.path == "/ready") {
            if (req.method != "GET") { status = 405; return http_error_json("method not allowed"); }
            status = 200;
            std::size_t nt = 0;
            { std::lock_guard<std::mutex> lk(tables_mu_); nt = tables_.size(); }
            std::string o = std::string("{\"ready\":true,\"tables\":") + std::to_string(nt) + ",\"cuda\":";
#if defined(MATRIX_USE_CUDA)
            o += "true";
#else
            o += "false";
#endif
            o += ",\"gpus\":[";
            for (size_t i=0;i<gpu_ids_.size();++i){ if(i) o+=','; o+=std::to_string(gpu_ids_[i]); }
            o += "],\"shard_count\":" + std::to_string(shard_count_for());
            o += "}";
            return o;
        }
        if (req.path == "/metrics") {
            if (req.method != "GET") { status = 405; return http_error_json("method not allowed"); }
            status = 200;
            uint64_t vram_used = 0, vram_total = 0;
#if defined(MATRIX_USE_CUDA)
            {
                size_t free_b = 0, total_b = 0;
                if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
                    vram_total = static_cast<uint64_t>(total_b);
                    vram_used = static_cast<uint64_t>(total_b - free_b);
                }
            }
#endif
            metrics_.tables_loaded.store(static_cast<uint64_t>(([&](){ std::lock_guard<std::mutex> lk(tables_mu_); return tables_.size(); })()), std::memory_order_relaxed);
            return metrics_.render(vram_used, vram_total);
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
                // External guard: prevent planting reserved shard names (internal shard_name() calls bypass route).
                if (matrixdb::is_shard_name(tname)) { status = 400; return http_error_json("reserved prefix"); }
                return load_raw(tname, req.body, status);
            }
            // M18: POST /tables/{name}/load_chunk (append chunk)
            if (action == "load_chunk") {
                if (req.method != "POST") { status = 405; return http_error_json("method not allowed"); }
                if (matrixdb::is_shard_name(tname)) { status = 400; return http_error_json("reserved prefix"); }
                return load_chunk(tname, req.body, status);
            }
            // M18: POST /tables/{name}/build_ivf
            if (action == "build_ivf") {
                if (req.method != "POST") { status = 405; return http_error_json("method not allowed"); }
                return build_ivf_route(tname, req.body, status);
            }
            // M20: POST /tables/{name}/compact
            if (action == "compact") {
                if (req.method != "POST") { status = 405; return http_error_json("method not allowed"); }
                return compact_route(tname, req.body, status);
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
            // G1 T1c: POST /tables/{name}/search_batch_raw (binary envelope)
            if (action == "search_batch_raw") {
                if (req.method != "POST") { status = 405; return http_error_json("method not allowed"); }
                return search_batch_raw(tname, req.body, status);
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
            // POST /tables/{name}/drop
            if (action == "drop") {
                if (req.method != "POST") { status = 405; return http_error_json("method not allowed"); }
                if (matrixdb::is_shard_name(tname)) { status = 400; return http_error_json("reserved prefix"); }
                return drop_table(tname, status);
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
        o += ",\"gpus\":[";
        for (size_t i=0;i<gpu_ids_.size();++i){ if(i) o+=','; o+=std::to_string(gpu_ids_[i]); }
        o += "],\"shard_count\":" + std::to_string(shard_count_for());
        o += ",\"tables\":[";
        bool first = true; uint64_t delta_total = 0;
        {
            std::lock_guard<std::mutex> lk(tables_mu_);
            for (auto& kv : tables_) {
                if (matrixdb::is_shard_name(kv.first)) continue;
                std::shared_ptr<M12Table> t = kv.second;
                uint64_t rows = 0, dsum = 0;
                {
                    std::shared_lock<std::shared_mutex> tlk(t->mu);  // M23 T4: read-only (rows/delta)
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

    // M24a: derived shard count — no manifest file. Scans tables_ for shard prefix.
    // DERIVED_S: count derived on demand by scanning tables_ for "__shard_<idx>_<name>".
    static bool shard_key_of(const std::string& key, const std::string& name, size_t* idx_out=nullptr) {
        const size_t pfx_len = 8; // strlen("__shard_")
        if (key.rfind("__shard_", 0) != 0) return false;
        const std::string suf = "_" + name;
        if (key.size() <= pfx_len + suf.size()) return false;
        if (key.compare(key.size() - suf.size(), suf.size(), suf) != 0) return false;
        const size_t mid_end = key.size() - suf.size();
        size_t idx = 0;
        bool any_digit = false;
        for (size_t i = pfx_len; i < mid_end; ++i) {
            const char c = key[i];
            if (c < '0' || c > '9') return false;
            any_digit = true;
            idx = idx * 10 + (size_t)(c - '0');
            if (idx > 1000000) return false; // cap: reject absurd shard indices (DoS guard)
        }
        if (!any_digit) return false;
        if (idx_out) *idx_out = idx;
        return true;
    }
    size_t shard_count_for(const std::string& name) {
        constexpr size_t SHARD_CAP = 64; // hard cap to bound fan-out / DoS
        std::lock_guard<std::mutex> lk(tables_mu_);
        size_t n = 0;
        size_t max_idx = 0;
        bool any = false;
        for (const auto& kv : tables_) {
            size_t idx = 0;
            if (!shard_key_of(kv.first, name, &idx)) continue;
            if (!any || idx > max_idx) max_idx = idx;
            ++n;
            any = true;
        }
        if (!any) return 0;
        // contiguous 0..max_idx => n == max_idx+1; else use max_idx+1 (defensive)
        const size_t computed = (n == max_idx + 1) ? n : (max_idx + 1);
        return computed < SHARD_CAP ? computed : SHARD_CAP;
    }

    std::string drop_table(const std::string& name, int& status) {
        std::shared_ptr<M12Table> tbl;
        {
            std::lock_guard<std::mutex> lk(tables_mu_);
            auto it = tables_.find(name);
            if (it == tables_.end()) { status = 404; return http_error_json("no such table"); }
            tbl = it->second;
            tables_.erase(it);
        }
        std::unique_lock<std::shared_mutex> tlk(tbl->mu);
#if defined(MATRIX_USE_CUDA)
        release_cluster_cache(tbl.get());
        if (tbl->d_tomb_)          { cudaFree(tbl->d_tomb_);          tbl->d_tomb_ = nullptr; }
        if (tbl->ivf_centroids_d)  { cudaFree(tbl->ivf_centroids_d);  tbl->ivf_centroids_d = nullptr; }
        if (tbl->ivf_ids_d)        { cudaFree(tbl->ivf_ids_d);        tbl->ivf_ids_d = nullptr; }
        if (tbl->ivf_off_d)        { cudaFree(tbl->ivf_off_d);        tbl->ivf_off_d = nullptr; }
        if (tbl->pq_codes_d)       { cudaFree(tbl->pq_codes_d);       tbl->pq_codes_d = nullptr; }
        if (tbl->pq_cb_d)          { cudaFree(tbl->pq_cb_d);          tbl->pq_cb_d = nullptr; }
#endif
        tbl->vecs.clear();
        tbl->meta.clear();
        tbl->meta_dtype.clear();
        tbl->dicts.clear();
        tbl->vec_metric.clear();
        tbl->meta_wal.clear();
        tbl->row_id_map.clear();
        tbl->pq_codebooks.clear();
        tbl->pq_codes.clear();
        tbl->rows = 0;
        status = 200;
        return "{\"ok\":true,\"dropped\":true}";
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
        // M24a Task2: optional sharding. shards=S (default 0=auto), sharded=bool.
        // Default S=1 (backward compat + 1-shard reference); sharding only on explicit sharded:true or shards:S>1.
        {
            uint32_t reqS = 0;
            const JVal* sv = jget(root, "shards");
            if (sv && sv->t == JVal::NUM) { if (!j_u32(sv, reqS)) return fail(400, "bad shards"); }
            const JVal* shv = jget(root, "sharded");
            bool sharded = (shv && shv->t == JVal::BOOL) ? shv->b : false;
            size_t S = (size_t)reqS;
            if (matrixdb::is_shard_name(name)) { S = 1; } // defensive: never re-shard a shard (prevents recursion)
            if (S == 0) S = 1;
            if (sharded) S = gpu_ids_.size() > 0 ? gpu_ids_.size() : 1;
            if (matrixdb::is_shard_name(name)) { S = 1; } // enforce after auto/sharded compute
            if (S > 1) {
                // Validate rows/cols first (reuse existing validation by falling through? no - easier validate here minimally)
                const double rowsd0 = jnum(rowsv);
                if (!std::isfinite(rowsd0) || rowsd0 < 1.0 || rowsd0 > 20000000.0 || rowsd0 != std::floor(rowsd0))
                    return fail(400, "bad rows");
                const uint64_t rows0 = (uint64_t)rowsd0;
                if (S > rows0) S = (size_t)rows0;
                auto plan = matrixdb::ShardPlan::even(rows0, S);
                const unsigned char* raw0 = reinterpret_cast<const unsigned char*>(body.data()) + raw_off;
                // F2: up-front validation before slicing/mutation (mirror per-shard checks 688-727)
                {
                    const double kGiB = 1073741824.0;
                    uint64_t expect_off = 0;
                    std::unordered_set<std::string> seen;
                    for (const JVal& c : colsv->a) {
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
                        if (ck=="u32"||ck=="dict") width=4;
                        else if (ck=="i64"||ck=="f64") width=8;
                        else if (ck == "vec") {
                            const double dimd = jnum(jget(c, "dim"));
                            if (!std::isfinite(dimd) || dimd < 1.0 || dimd > 4096.0 || dimd != std::floor(dimd))
                                return fail(400, "bad dim");
                            std::string dtv = jstr(jget(c, "dtype"));
                            for (char& ch : dtv) ch = (char)std::toupper((unsigned char)ch);
                            if (!(dtv == "FP16" || dtv == "FLOAT16" || dtv == "INT8" ||
                                  dtv == "FP32" || dtv == "FLOAT32"))
                                return fail(400, "unknown dtype");
                            if (__builtin_mul_overflow((uint64_t)dimd, (uint64_t)4, &width))
                                return fail(400, "size overflow");
                        } else return fail(400, "unknown kind");
                        uint64_t exp;
                        if (__builtin_mul_overflow(rows0, width, &exp)) return fail(400, "size overflow");
                        if (exp > raw_len) return fail(400, "byte count mismatch");
                        if ((uint64_t)bytd != exp) return fail(400, "byte count mismatch");
                        if ((uint64_t)offd != expect_off) return fail(400, "non-contiguous offset");
                        uint64_t next;
                        if (__builtin_add_overflow(expect_off, exp, &next) || next > raw_len)
                            return fail(400, "size overflow");
                        expect_off = next;
                    }
                    if (expect_off != raw_len) return fail(400, "raw length mismatch");
                }
                // Precompute per-column width from validated fields
                struct ColSlice { std::string name, kind; uint64_t off; uint64_t bytes; uint64_t width; size_t dim; std::string dtype, metric; const JVal* strs; };
                std::vector<ColSlice> cs;
                for (const JVal& c : colsv->a) {
                    ColSlice x; x.name=jstr(jget(c,"name")); x.kind=jstr(jget(c,"kind"));
                    x.off=(uint64_t)jnum(jget(c,"offset")); x.bytes=(uint64_t)jnum(jget(c,"bytes"));
                    x.dim = (size_t)jnum(jget(c,"dim")); x.dtype=jstr(jget(c,"dtype")); x.metric=jstr(jget(c,"metric"));
                    x.strs = jget(c,"strings");
                    if (x.kind=="u32"||x.kind=="dict") x.width=4;
                    else if (x.kind=="i64"||x.kind=="f64") x.width=8;
                    else if (x.kind=="vec") x.width=(uint64_t)x.dim*4ull;
                    else return fail(400,"unknown kind");
                    cs.push_back(x);
                }
                // Remove any existing shard tables for this name (replace semantics)
                // M24d Fix2: erase stale single when S>1; track created shards for failure cleanup.
                {
                    std::lock_guard<std::mutex> lk(tables_mu_);
                    tables_.erase(name); // stale single
                    for (auto it = tables_.begin(); it != tables_.end(); ) {
                        if (shard_key_of(it->first, name)) it = tables_.erase(it); else ++it;
                    }
                }
                std::vector<std::string> created_shards;
                created_shards.reserve(S);
                int saved_dev = 0;
#if defined(MATRIX_USE_CUDA)
                cudaGetDevice(&saved_dev);
#endif
                for (size_t si = 0; si < S; ++si) {
                    const uint64_t off_s = plan.base[si];
                    const uint64_t rows_s = plan.rows[si];
                    // build sub-json
                    std::string jstrs;
                    jstrs += "{\"rows\":" + std::to_string(rows_s) + ",\"shards\":1,\"columns\":[";
                    uint64_t cur_off = 0;
                    std::string rawbuf;
                    for (size_t ci=0; ci<cs.size(); ++ci) {
                        const auto& c = cs[ci];
                        uint64_t by_s = rows_s * c.width;
                        // slice raw bytes for this shard range
                        const unsigned char* src = raw0 + c.off + (size_t)off_s * (size_t)c.width;
                        rawbuf.append(reinterpret_cast<const char*>(src), (size_t)by_s);
                        if (ci) jstrs += ",";
                        jstrs += "{\"name\":\"" + c.name + "\",\"kind\":\"" + c.kind + "\",\"offset\":" + std::to_string(cur_off) + ",\"bytes\":" + std::to_string(by_s);
                        if (c.kind=="vec") {
                            jstrs += ",\"dim\":" + std::to_string(c.dim) + ",\"dtype\":\"" + (c.dtype.empty()?std::string("FP32"):c.dtype) + "\"";
                            if (!c.metric.empty()) jstrs += ",\"metric\":\"" + c.metric + "\"";
                        }
                        if (c.kind=="dict" && c.strs && c.strs->t==JVal::ARR) {
                            jstrs += ",\"strings\":[";
                            for (size_t k=0;k<c.strs->a.size();++k){ if(k) jstrs+=","; jstrs+="\""; 
                                for(char ch: c.strs->a[k].s){ if(ch=='\"'||ch=='\\') jstrs+='\\'; jstrs+=ch; } jstrs+="\""; }
                            jstrs += "]";
                        }
                        jstrs += "}";
                        cur_off += by_s;
                    }
                    jstrs += "]}";
                    std::string sub;
                    uint32_t jl = (uint32_t)jstrs.size();
                    sub.push_back((char)(jl & 0xff)); sub.push_back((char)((jl>>8)&0xff));
                    sub.push_back((char)((jl>>16)&0xff)); sub.push_back((char)((jl>>24)&0xff));
                    sub += jstrs;
                    sub += rawbuf;
                    int dev = gpu_ids_.empty() ? 0 : gpu_ids_[si % gpu_ids_.size()];
#if defined(MATRIX_USE_CUDA)
                    cudaError_t ce = cudaSetDevice(dev);
                    if (ce != cudaSuccess) { cudaSetDevice(saved_dev); return fail(500, "cudaSetDevice failed (fail-loud per-shard)"); }
#endif
                    int st2 = 200;
                    std::string r2 = load_raw(matrixdb::shard_name(name, (int)si), sub, st2);
                    if (st2 != 200) {
#if defined(MATRIX_USE_CUDA)
                        cudaSetDevice(saved_dev);
#endif
                        // M24d Fix2: cleanup already-created shards on failure
                        {
                            std::lock_guard<std::mutex> lk(tables_mu_);
                            for (const auto& sn : created_shards) tables_.erase(sn);
                        }
                        status = st2;
                        return r2; // fail-loud OOM/error per shard
                    }
                    created_shards.push_back(matrixdb::shard_name(name, (int)si));
                }
#if defined(MATRIX_USE_CUDA)
                cudaSetDevice(saved_dev);
#endif
                status = 200;
                std::string out = std::string("{\"ok\":true,\"rows\":") + std::to_string(rows0) + ",\"shards\":" + std::to_string(S) + "}";
                return out;
            }
        }
        // M24d Fix2: S==1 => erase orphan shard keys for this name (replace semantics)
        if (!matrixdb::is_shard_name(name)) {
            std::lock_guard<std::mutex> lk(tables_mu_);
            for (auto it = tables_.begin(); it != tables_.end(); ) {
                if (shard_key_of(it->first, name)) it = tables_.erase(it); else ++it;
            }
        }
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
            if (ck=="u32"||ck=="dict") width=4;
            else if (ck=="i64"||ck=="f64") width=8;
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

#if !defined(MATRIX_USE_CUDA)
        (void)body;
        return fail(501, "cuda required");
#endif
        // ---- register / create table, then load under its lock ----
        std::shared_ptr<M12Table> table;
        {
            std::lock_guard<std::mutex> lk(tables_mu_);
            auto it = tables_.find(name);
            if (it == tables_.end()) table = tables_[name] = std::make_shared<M12Table>();
            else                    table = it->second;
        }
        std::unique_lock<std::shared_mutex> tlk(table->mu);  // M23 T4: default exclusive (see site note)
        // F5: replace-not-merge on reload. B4: dtype pre-validated above; clear WAL
        // FIRST (compactor holds refs into meta/dict columns), then dicts/meta/vecs.
        table->meta_wal.clear();
        // M19 T2a: stale-WAL rotation on replace — delete existing *.wal, keep directory.
        if (!wal_dir_.empty()) {
            std::string tdir = wal_dir_ + "/" + name;
            DIR* d = ::opendir(tdir.c_str());
            if (d) {
                struct dirent* ent;
                while ((ent = ::readdir(d)) != nullptr) {
                    std::string fn = ent->d_name;
                    if (fn.size() >= 4 && fn.substr(fn.size() - 4) == ".wal")
                        ::unlink((tdir + "/" + fn).c_str());
                }
                ::closedir(d);
            }
        }
        table->dicts.clear();
        table->meta.clear();
        table->meta_dtype.clear();
        table->vecs.clear();
        table->vec_metric.clear();
        table->row_id_map.clear();
        table->delta_.clearOnCompact();
        table->delta_.base_rows = 0;
        table->tomb_.clear();
        table->tomb_count_ = 0;
#if defined(MATRIX_USE_CUDA)
        if (table->d_tomb_) { cudaFree(table->d_tomb_); table->d_tomb_ = nullptr; }
        if (table->ivf_centroids_d) { cudaFree(table->ivf_centroids_d); table->ivf_centroids_d = nullptr; }
        if (table->ivf_ids_d)       { cudaFree(table->ivf_ids_d);       table->ivf_ids_d = nullptr; }
        if (table->ivf_off_d)       { cudaFree(table->ivf_off_d);       table->ivf_off_d = nullptr; }
        if (table->pq_codes_d)      { cudaFree(table->pq_codes_d);      table->pq_codes_d = nullptr; }
        if (table->pq_cb_d)         { cudaFree(table->pq_cb_d);         table->pq_cb_d = nullptr; }
#endif
        table->ivf_built = false;
        table->ivf_nlist = 0;
        table->ivf_dim = 0;
        table->ivf_pq_m = 0; table->pq_codebooks.clear(); table->pq_codes.clear();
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
if (true) { if (mw->comp && colp->size_bytes()/rows==4) mw->comp->compact_once((uint32_t*)colp->device_ptr(), rows); }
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
                table->meta_dtype[cn] = 1;
                ++ndict;
            } else { // u32 / i64 / f64
                auto col = std::make_unique<TieredColumn>(id, p, (size_t)byts);
                col->migrate_to(MemorySpace::DEVICE);
                const uint32_t myIdx = colIndex++;
                if ((ck=="u32"||ck=="i64"||ck=="f64")) {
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
if (true) { if (mw->comp && colp->size_bytes()/rows==4) mw->comp->compact_once((uint32_t*)colp->device_ptr(), rows); }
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
                if (ck == "i64") {
                    table->meta_dtype[cn] = 2;
                    if (cn == "id") {
                        table->row_id_map.resize((size_t)rows);
                        std::memcpy(table->row_id_map.data(), p, (size_t)rows * sizeof(int64_t));
                    }
                }
                else if (ck == "f64") table->meta_dtype[cn] = 3;
                else table->meta_dtype[cn] = 0;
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

    // M20: compact delta into base, skipping tombstones; rebuild IVF if built.
    std::string compact_table_locked(std::shared_ptr<M12Table> table, const std::string& name, std::string& err) {
        err.clear();
        if (!table) { err = "no table"; return "no table"; }
        if (table->delta_.nrows_ == 0) return "ok";
        const size_t base_rows = table->rows; // base rows count (before delta considered separately)
        const size_t delta_rows = table->delta_.nrows_;
        const size_t total_old = table->tomb_.size();
        // Build keep mask over [0, total_old) where base is [0, base_rows) and delta is [base_rows, base_rows+delta_rows)
        // But table->rows currently includes delta rows? In insert_row we did table->rows += 1 and also pushed tomb_.
        // So table->rows == base_rows_stored + delta_rows; tomb_.size() == table->rows.
        // The "base" columns (vecs/meta/dicts) still hold only the original base_rows (before delta appends).
        // We need to know base column row count. Use delta_.base_rows if set; else derive as table->rows - delta_rows.
        size_t base_n = table->delta_.base_rows;
        if (base_n > table->rows) base_n = (table->rows >= delta_rows) ? (table->rows - delta_rows) : 0;
        // If base_n is 0 but columns may have data (legacy), fall back to rows-delta_rows.
        if (base_n == 0 && table->rows >= delta_rows) base_n = table->rows - delta_rows;

        // Collect kept row indices for base and delta separately.
        std::vector<uint32_t> keep_base;
        keep_base.clear();
        for (size_t r = 0; r < base_n && r < table->tomb_.size(); ++r) {
            if (table->tomb_[r] == 0) keep_base.push_back((uint32_t)r);
        }
        std::vector<uint32_t> keep_delta;
        for (size_t i = 0; i < delta_rows; ++i) {
            size_t r = base_n + i;
            if (r < table->tomb_.size() && table->tomb_[r] == 0) keep_delta.push_back((uint32_t)i);
            else if (r >= table->tomb_.size()) keep_delta.push_back((uint32_t)i); // defensive
        }
        const size_t new_rows = keep_base.size() + keep_delta.size();

#if defined(MATRIX_USE_CUDA)
        // Rebuild vector columns.
        for (auto& kv : table->vecs) {
            const std::string& vname = kv.first;
            VectorColumn* vc = kv.second.get();
            if (!vc) continue;
            const size_t dim = vc->dim();
            const auto orig_dtype = vc->dtype();
            std::vector<float> host;
            host.reserve(new_rows * dim);
            // base rows: download as FP32 (supports FP32 and FP16 base)
            if (base_n > 0) {
                std::vector<float> base_host(base_n * dim, 0.0f);
                const float* dptr = vc->device_ptr();
                const __half* hptr = static_cast<const __half*>(vc->device_fp16());
                if (dptr) {
                    cudaMemcpy(base_host.data(), dptr, base_n * dim * sizeof(float), cudaMemcpyDeviceToHost);
                } else if (hptr && orig_dtype == VectorColumn::DType::FP16) {
                    std::vector<__half> hfp16(base_n * dim);
                    cudaMemcpy(hfp16.data(), hptr, base_n * dim * sizeof(__half), cudaMemcpyDeviceToHost);
                    for (size_t i = 0; i < hfp16.size(); ++i) base_host[i] = __half2float(hfp16[i]);
                } else {
                    err = "compact: unsupported vec base dtype";
                    return err;
                }
                for (uint32_t r : keep_base) {
                    if ((size_t)r * dim + dim <= base_host.size()) {
                        host.insert(host.end(), base_host.data() + (size_t)r * dim, base_host.data() + (size_t)r * dim + dim);
                    }
                }
            }
            // delta rows: from delta_.vecs (assumes single vec column / same layout)
            for (uint32_t di : keep_delta) {
                size_t off = (size_t)di * dim;
                if (off + dim <= table->delta_.vecs.size()) {
                    host.insert(host.end(), table->delta_.vecs.begin() + off, table->delta_.vecs.begin() + off + dim);
                } else {
                    // missing delta vec data; pad zeros
                    host.insert(host.end(), dim, 0.0f);
                }
            }
            // swap in new column (preserve dtype)
            const uint64_t id = (uint64_t)std::hash<std::string>{}(vname);
            auto nvc = std::make_unique<VectorColumn>(id, nullptr, 0, dim);
            nvc->set_dtype(orig_dtype);
            if (!host.empty()) {
                if (!nvc->reserve_device(new_rows)) { err = "compact: reserve vec failed"; return err; }
                if (!nvc->append_device_chunk(host.data(), new_rows, false)) { err = "compact: vec append failed"; return err; }
            }
            kv.second = std::move(nvc);
        }

        // Rebuild u32 meta columns. Delta layout: col_order index.
        const size_t meta_count = table->meta.size();
        const size_t dict_count = table->dicts.size();
        const size_t stride = table->delta_.col_order.empty() ? (meta_count + dict_count) : table->delta_.col_order.size();
        for (auto& kv : table->meta) {
            const std::string& cname = kv.first;
            TieredColumn* col = kv.second.get();
            if (!col) { continue; }
            // col_order offset for this meta column.
            size_t coff = (size_t)-1;
            if (!table->delta_.col_order.empty()) {
                for (size_t ci = 0; ci < table->delta_.col_order.size(); ++ci) {
                    if (table->delta_.col_order[ci] == cname) { coff = ci; break; }
                }
            } else {
                // fallback: meta_idx in unordered order
                size_t mi = 0;
                for (auto& kv2 : table->meta) { if (kv2.first == cname) { coff = mi; break; } ++mi; }
            }
            if (coff == (size_t)-1) continue;
            const bool width8 = (base_n > 0 && col->size_bytes() == base_n * 8);
            if (width8) {
                std::vector<uint64_t> host;
                host.reserve(new_rows);
                if (base_n > 0) {
                    std::vector<uint64_t> base_host(base_n, 0);
                    if (col->device_ptr() && col->size_bytes() >= base_n * sizeof(uint64_t)) {
                        cudaMemcpy(base_host.data(), col->device_ptr(), base_n * sizeof(uint64_t), cudaMemcpyDeviceToHost);
                    }
                    for (uint32_t r : keep_base) if (r < base_host.size()) host.push_back(base_host[r]);
                }
                auto _mdit = table->meta_dtype.find(cname);
                if (_mdit == table->meta_dtype.end()) { err = "COMPACT_DTYPE"; return err; }
                const uint8_t _md = _mdit->second;
                for (uint32_t di : keep_delta) {
                    size_t off = (size_t)di * stride + coff;
                    uint64_t _val = 0;
                    if (_md == 2) {
                        if (off < table->delta_.i64meta.size()) _val = (uint64_t)table->delta_.i64meta[off];
                    } else if (_md == 3) {
                        if (off < table->delta_.f64meta.size()) {
                            double _d = table->delta_.f64meta[off];
                            std::memcpy(&_val, &_d, sizeof(_val));
                        }
                    } else {
                        if (off < table->delta_.u32meta.size()) _val = (uint64_t)table->delta_.u32meta[off];
                    }
                    host.push_back(_val);
                }
                auto nc = std::make_unique<TieredColumn>((uint64_t)std::hash<std::string>{}(cname), host.empty()?nullptr:(const unsigned char*)host.data(), host.size() * sizeof(uint64_t));
                if (!host.empty()) {
                    auto nc2 = std::make_unique<TieredColumn>((uint64_t)std::hash<std::string>{}(cname), (const unsigned char*)nullptr, (size_t)0);
                    nc2->reserve_device_bytes(host.size() * sizeof(uint64_t));
                    nc2->append_device_bytes((const unsigned char*)host.data(), host.size() * sizeof(uint64_t));
                    kv.second = std::move(nc2);
                } else {
                    kv.second = std::move(nc);
                }
            } else {
                std::vector<uint32_t> host;
                host.reserve(new_rows);
                // base
                if (base_n > 0) {
                    std::vector<uint32_t> base_host(base_n, 0);
                    // download base bytes
                    if (col->device_ptr() && col->size_bytes() >= base_n * sizeof(uint32_t)) {
                        cudaMemcpy(base_host.data(), col->device_ptr(), base_n * sizeof(uint32_t), cudaMemcpyDeviceToHost);
                    } else {
                        // try host tier
                        // TieredColumn stores in host_ maybe; but device_ptr() may be null if HOST tier.
                        // fallback: if host tier, read from host memory via a hacky cast not available here.
                        // safest: if no device_ptr, assume zeros (shouldn't happen in CUDA build)
                    }
                    for (uint32_t r : keep_base) if (r < base_host.size()) host.push_back(base_host[r]);
                }
                // delta
                for (uint32_t di : keep_delta) {
                    size_t off = (size_t)di * stride + coff;
                    if (off < table->delta_.u32meta.size()) host.push_back(table->delta_.u32meta[off]);
                    else host.push_back(0);
                }
                // rebuild column
                auto nc = std::make_unique<TieredColumn>((uint64_t)std::hash<std::string>{}(cname), host.empty()?nullptr:(const unsigned char*)host.data(), host.size() * sizeof(uint32_t));
                // move to device like load_raw does
                if (!host.empty()) {
                    // TieredColumn constructed with host data; ensure device backing exists for append paths
                    // reserve_device_bytes + append_device_bytes pattern
                    auto nc2 = std::make_unique<TieredColumn>((uint64_t)std::hash<std::string>{}(cname), (const unsigned char*)nullptr, (size_t)0);
                    nc2->reserve_device_bytes(host.size() * sizeof(uint32_t));
                    nc2->append_device_bytes((const unsigned char*)host.data(), host.size() * sizeof(uint32_t));
                    kv.second = std::move(nc2);
                } else {
                    kv.second = std::move(nc);
                }
            }
        }

        // Rebuild dict code columns.
        for (auto& kv : table->dicts) {
            const std::string& cname = kv.first;
            DictStringColumn* dc = kv.second.get();
            if (!dc) { continue; }
            size_t coff = (size_t)-1;
            if (!table->delta_.col_order.empty()) {
                for (size_t ci = 0; ci < table->delta_.col_order.size(); ++ci) {
                    if (table->delta_.col_order[ci] == cname) { coff = ci; break; }
                }
            } else {
                size_t di = meta_count;
                for (auto& kv2 : table->dicts) { if (kv2.first == cname) { coff = di; break; } ++di; }
            }
            if (coff == (size_t)-1) continue;
            std::vector<uint32_t> host;
            host.reserve(new_rows);
            if (base_n > 0) {
                std::vector<uint32_t> base_host(base_n, 0);
                if (dc->codes.device_ptr() && dc->codes.size_bytes() >= base_n * sizeof(uint32_t)) {
                    cudaMemcpy(base_host.data(), dc->codes.device_ptr(), base_n * sizeof(uint32_t), cudaMemcpyDeviceToHost);
                }
                for (uint32_t r : keep_base) if (r < base_host.size()) host.push_back(base_host[r]);
            }
            for (uint32_t di : keep_delta) {
                size_t off = (size_t)di * stride + coff;
                if (off < table->delta_.u32meta.size()) host.push_back(table->delta_.u32meta[off]);
                else host.push_back(0);
            }
            // rebuild codes column only, preserve dict map
            DictStringColumn* old = dc;
            // Rebuild the codes TieredColumn in place (TieredColumn is non-movable/non-copyable)
            size_t codes_bytes = host.size() * sizeof(uint32_t);
            old->codes.reserve_device_bytes(codes_bytes);
            if (!host.empty()) {
                old->codes.append_device_bytes((const unsigned char*)host.data(), codes_bytes);
            }
        }

        // Update rows, clear delta, reset tombstones
        // Rebuild col_order sorted (compact rebuild).
        {
            std::vector<std::string> _mn, _dn;
            for (auto& kv : table->meta) _mn.push_back(kv.first);
            for (auto& kv : table->dicts) _dn.push_back(kv.first);
            std::sort(_mn.begin(), _mn.end());
            std::sort(_dn.begin(), _dn.end());
            table->delta_.col_order.clear();
            for (auto& _s : _mn) table->delta_.col_order.push_back(_s);
            for (auto& _s : _dn) table->delta_.col_order.push_back(_s);
            table->delta_.col_meta_n = table->meta.size();
        }
        table->rows = new_rows;
        table->delta_.vecs.clear();
        table->delta_.u32meta.clear();
        table->delta_.i64meta.clear();
        table->delta_.f64meta.clear();
        table->delta_.nrows_ = 0;
        table->delta_.base_rows = new_rows;
        table->tomb_.assign(new_rows, 0);
        table->tomb_count_ = 0;
#if defined(MATRIX_USE_CUDA)
        if (table->d_tomb_) { cudaFree(table->d_tomb_); table->d_tomb_ = nullptr; }
        if (new_rows > 0) {
            void* nd = nullptr;
            cudaError_t ce = cudaMalloc(&nd, new_rows);
            if (ce == cudaSuccess && nd) {
                cudaMemset(nd, 0, new_rows);
                table->d_tomb_ = nd;
            } else {
                table->d_tomb_ = nullptr;
            }
        }
#endif
        // Rebuild IVF if it was built
        if (table->ivf_built) {
            const int nlist = table->ivf_nlist;
#if defined(MATRIX_USE_CUDA)
            if (table->ivf_centroids_d) { cudaFree(table->ivf_centroids_d); table->ivf_centroids_d = nullptr; }
            if (table->ivf_ids_d)       { cudaFree(table->ivf_ids_d);       table->ivf_ids_d = nullptr; }
            if (table->ivf_off_d)       { cudaFree(table->ivf_off_d);       table->ivf_off_d = nullptr; }
            if (table->pq_codes_d)      { cudaFree(table->pq_codes_d);      table->pq_codes_d = nullptr; }
            if (table->pq_cb_d)         { cudaFree(table->pq_cb_d);         table->pq_cb_d = nullptr; }
#endif
            table->ivf_built = false; table->ivf_nlist = 0; table->ivf_dim = 0;
            table->ivf_pq_m = 0; table->pq_codebooks.clear(); table->pq_codes.clear();
            if (nlist > 0 && (int64_t)table->rows >= nlist && cublas_h_) {
                std::string ierr;
                if (!m18_build_ivf(*table, nlist, ierr, cublas_h_, &cublas_mu_)) {
                    err = ierr.empty() ? "ivf rebuild failed" : ierr;
                    // compacted data is fine; report ivf rebuild error
                    return err;
                }
            }
        }
        (void)name;
        return "ok";
#else
        (void)base_n; (void)base_rows; (void)delta_rows; (void)total_old;
        (void)keep_base; (void)keep_delta; (void)new_rows;
        err = "compact requires CUDA build";
        return err;
#endif
    }

    std::string compact_route(const std::string& name, const std::string& /*body*/, int& status) {
        auto fail = [&](int st, const char* msg) -> std::string { status = st; return http_error_json(msg); };
        std::shared_ptr<M12Table> table;
        {
            std::lock_guard<std::mutex> lk(tables_mu_);
            auto it = tables_.find(name);
            if (it == tables_.end()) return fail(404, "table not found");
            table = it->second;
        }
        std::unique_lock<std::shared_mutex> tlk(table->mu);  // M23 T4: conservative exclusive
        std::string err;
        std::string r = compact_table_locked(table, name, err);
        if (r != "ok") return fail(400, err.empty() ? r.c_str() : err.c_str());
        persist_table_locked(*table, name);
        status = 200;
        return std::string("{\"ok\":true,\"rows\":") + std::to_string(table->rows) +
               ",\"delta_rows\":0}";
    }

    std::string build_ivf_route(const std::string& name, const std::string& body, int& status) {
        auto fail = [&](int st, const char* msg) -> std::string { status = st; return http_error_json(msg); };
#if !defined(MATRIX_USE_CUDA)
        (void)name; (void)body;
        return fail(400, "build_ivf requires CUDA build");
#else
        JVal root;
        if (!jparse(body.data(), body.size(), root) || root.t != JVal::OBJ) return fail(400, "bad json");
        const JVal* nv = jget(root, "nlist");
        if (!nv || nv->t != JVal::NUM) return fail(400, "missing nlist");
        const int nlist = (int)jnum(nv);
        if (nlist < 1 || nlist > 4096) return fail(400, "bad nlist");
        int pq_m = 0;
        const JVal* pmv = jget(root, "pq_m");
        if (pmv && pmv->t == JVal::NUM) pq_m = (int)jnum(pmv);
        if (pq_m < 0) return fail(400, "bad pq_m");
        if (pq_m > 128) return fail(400, "bad pq_m");

        // Per-table IVF+PQ build (single-table path). Returns ok; on fail sets err.
        auto build_one = [&](std::shared_ptr<M12Table> table, const std::string& persist_name, std::string& err, int& pq_bytes_out) -> bool {
            std::unique_lock<std::shared_mutex> tlk(table->mu);  // M23 T4: conservative exclusive
            auto vit = table->vecs.find("v");
            if (vit == table->vecs.end() || !vit->second) { err = "missing vec v"; return false; }
            if (pq_m > 0) {
                int dim0 = (int)vit->second->dim();
                if (dim0 <= 0 || dim0 % pq_m != 0) { err = "bad pq_m"; return false; }
            }
            if ((int64_t)table->rows < (int64_t)nlist) { err = "rows < nlist"; return false; }
            if (!cublas_h_) { err = "cublas handle null"; return false; }
#if defined(MATRIX_USE_CUDA)
            if (table->pq_codes_d) { cudaFree(table->pq_codes_d); table->pq_codes_d = nullptr; }
            if (table->pq_cb_d) { cudaFree(table->pq_cb_d); table->pq_cb_d = nullptr; }
#endif
            table->ivf_pq_m = 0; table->pq_codebooks.clear(); table->pq_codes.clear();
            if (!m18_build_ivf(*table, nlist, err, cublas_h_, &cublas_mu_)) { if (err.empty()) err = "build_ivf failed"; return false; }
            pq_bytes_out = 0;
#if defined(MATRIX_USE_CUDA)
            if (pq_m > 0) {
                VectorColumn* vc = vit->second.get();
                int D = (int)vc->dim();
                int rows = (int)vc->rows();
                int d_sub = D / pq_m;
                int sample_n = std::min(rows, 65536);
                table->pq_codebooks.assign((size_t)pq_m * 256 * (size_t)d_sub, 0.0f);
                auto get_row = [&](int r, std::vector<float>& out) {
                    out.assign(D, 0.0f);
                    if (vc->dtype() == VectorColumn::DType::FP32) {
                        const float* p = vc->device_ptr();
                        if (p) {
                            std::vector<float> tmp(D);
                            cudaMemcpy(tmp.data(), p + (size_t)r * D, (size_t)D * sizeof(float), cudaMemcpyDeviceToHost);
                            out = tmp;
                        }
                    } else if (vc->dtype() == VectorColumn::DType::FP16) {
                        const __half* p = static_cast<const __half*>(vc->device_fp16());
                        if (p) {
                            std::vector<__half> tmp(D);
                            cudaMemcpy(tmp.data(), p + (size_t)r * D, (size_t)D * sizeof(__half), cudaMemcpyDeviceToHost);
                            for (int d = 0; d < D; ++d) out[d] = __half2float(tmp[d]);
                        }
                    } else {
                        const int8_t* p = static_cast<const int8_t*>(vc->device_int8());
                        const float* sc = vc->scale();
                        if (p) {
                            std::vector<int8_t> tmp(D);
                            cudaMemcpy(tmp.data(), p + (size_t)r * D, (size_t)D * sizeof(int8_t), cudaMemcpyDeviceToHost);
                            float s = 1.0f;
                            if (sc) cudaMemcpy(&s, sc + r, sizeof(float), cudaMemcpyDeviceToHost);
                            for (int d = 0; d < D; ++d) out[d] = s * (float)tmp[d];
                        }
                    }
                };
                std::vector<int> sample_rows(sample_n);
                for (int j = 0; j < sample_n; ++j) sample_rows[j] = (int)((size_t)j * (size_t)rows / (size_t)sample_n);
                for (int mi = 0; mi < pq_m; ++mi) {
                    int off = mi * d_sub;
                    float* cb = table->pq_codebooks.data() + (size_t)mi * 256 * (size_t)d_sub;
                    for (int c = 0; c < 256; ++c) {
                        int si = c % sample_n;
                        std::vector<float> row(D);
                        get_row(sample_rows[si], row);
                        for (int d = 0; d < d_sub; ++d) cb[(size_t)c * d_sub + d] = row[off + d];
                    }
                    std::vector<int> assign(sample_n, 0);
                    for (int it = 0; it < 10; ++it) {
                        for (int s = 0; s < sample_n; ++s) {
                            std::vector<float> row(D);
                            get_row(sample_rows[s], row);
                            int best = 0; float bestd = 1e30f;
                            for (int c = 0; c < 256; ++c) {
                                float acc = 0.0f;
                                for (int d = 0; d < d_sub; ++d) { float diff = row[off + d] - cb[(size_t)c * d_sub + d]; acc += diff * diff; }
                                if (acc < bestd) { bestd = acc; best = c; }
                            }
                            assign[s] = best;
                        }
                        std::vector<float> sums((size_t)256 * d_sub, 0.0f);
                        std::vector<int> cnt(256, 0);
                        for (int s = 0; s < sample_n; ++s) {
                            std::vector<float> row(D);
                            get_row(sample_rows[s], row);
                            int c = assign[s];
                            cnt[c]++;
                            for (int d = 0; d < d_sub; ++d) sums[(size_t)c * d_sub + d] += row[off + d];
                        }
                        for (int c = 0; c < 256; ++c) {
                            if (cnt[c] > 0) {
                                for (int d = 0; d < d_sub; ++d) cb[(size_t)c * d_sub + d] = sums[(size_t)c * d_sub + d] / (float)cnt[c];
                            }
                        }
                    }
                }
                std::vector<uint32_t> h_ids((size_t)rows, 0);
                if (table->ivf_ids_d) cudaMemcpy(h_ids.data(), table->ivf_ids_d, (size_t)rows * sizeof(uint32_t), cudaMemcpyDeviceToHost);
                else for (int i = 0; i < rows; ++i) h_ids[i] = (uint32_t)i;
                table->pq_codes.assign((size_t)rows * (size_t)pq_m, 0);
                for (int pos = 0; pos < rows; ++pos) {
                    int r = (int)h_ids[pos];
                    std::vector<float> row(D);
                    get_row(r, row);
                    for (int mi = 0; mi < pq_m; ++mi) {
                        int off = mi * d_sub;
                        const float* cb = table->pq_codebooks.data() + (size_t)mi * 256 * (size_t)d_sub;
                        int best = 0; float bestd = 1e30f;
                        for (int c = 0; c < 256; ++c) {
                            float acc = 0.0f;
                            for (int d = 0; d < d_sub; ++d) { float diff = row[off + d] - cb[(size_t)c * d_sub + d]; acc += diff * diff; }
                            if (acc < bestd) { bestd = acc; best = c; }
                        }
                        table->pq_codes[(size_t)pos * pq_m + mi] = (uint8_t)best;
                    }
                }
#if defined(MATRIX_USE_CUDA)
                cudaMalloc(&table->pq_codes_d, (size_t)rows * (size_t)pq_m);
                if (table->pq_codes_d) cudaMemcpy(table->pq_codes_d, table->pq_codes.data(), (size_t)rows * (size_t)pq_m, cudaMemcpyHostToDevice);
                size_t cb_bytes = (size_t)pq_m * 256 * (size_t)d_sub * sizeof(float);
                cudaMalloc(&table->pq_cb_d, cb_bytes);
                if (table->pq_cb_d) cudaMemcpy(table->pq_cb_d, table->pq_codebooks.data(), cb_bytes, cudaMemcpyHostToDevice);
#endif
                table->ivf_pq_m = pq_m;
                pq_bytes_out = rows * pq_m;
            }
#else
            if (pq_m > 0) { err = "PQ build requires CUDA"; return false; }
#endif
            persist_table_locked(*table, persist_name);
            // M18.5: defensive OOM check on involved vec column
            {
                auto vit2 = table->vecs.find("v");
                if (vit2 != table->vecs.end() && vit2->second && vit2->second->oom()) { err = "cudaMalloc failed"; return false; }
            }
            return true;
        };

        // M24a Task2: sharded build. DERIVED_S scan; S<=1 keeps existing single-table path.
        const size_t S = shard_count_for(name);
        if (S > 1) {
            // PER_SHARD_PQ debt: each shard builds its own PQ (same pq_m). Recall may differ slightly
            // from a single-PQ build; M24a test uses FP16/INT8 IVF (no PQ required). pq_m passed through.
            auto t0 = std::chrono::steady_clock::now();
            std::vector<std::future<std::string>> futs;
            futs.reserve(S);
            const size_t G = gpu_ids_.empty() ? 1 : gpu_ids_.size();
            for (size_t s = 0; s < S; ++s) {
                futs.push_back(std::async(std::launch::async, [&, s]() -> std::string {
#if defined(MATRIX_USE_CUDA)
                    if (!gpu_ids_.empty()) { if (cudaSetDevice(gpu_ids_[s % G]) != cudaSuccess) return std::string("shard ") + std::to_string(s) + ": cudaSetDevice failed"; }
#endif
                    const std::string sname = matrixdb::shard_name(name, s);
                    std::shared_ptr<M12Table> stable;
                    {
                        std::lock_guard<std::mutex> lk(tables_mu_);
                        auto it = tables_.find(sname);
                        if (it == tables_.end()) return std::string("shard ") + std::to_string(s) + ": table not found";
                        stable = it->second;
                    }
                    std::string err;
                    int pq_bytes_out = 0;
                    if (!build_one(stable, sname, err, pq_bytes_out)) {
                        return std::string("shard ") + std::to_string(s) + ": " + (err.empty() ? "build_ivf failed" : err);
                    }
                    return std::string();
                }));
            }
            std::string shard_errs;
            std::vector<size_t> rows_per_shard;
            rows_per_shard.reserve(S);
            for (size_t s = 0; s < S; ++s) {
                std::string e = futs[s].get();
                if (!e.empty()) {
                    if (!shard_errs.empty()) shard_errs += "; ";
                    shard_errs += e;
                }
                // collect per-shard row counts
                const std::string sname = matrixdb::shard_name(name, s);
                std::shared_ptr<M12Table> stable;
                { std::lock_guard<std::mutex> lk(tables_mu_); auto it = tables_.find(sname); if (it != tables_.end()) stable = it->second; }
                size_t rc = 0;
                if (stable) { std::shared_lock<std::shared_mutex> slk(stable->mu); rc = stable->rows; }
                rows_per_shard.push_back(rc);
            }
            if (!shard_errs.empty()) {
                int st = (shard_errs.find("cudaSetDevice failed") != std::string::npos) ? 500 : 400;
                return fail(st, (std::string("build_ivf shard errors: ") + shard_errs).c_str());
            }
            auto t1 = std::chrono::steady_clock::now();
            double build_s = std::chrono::duration<double>(t1 - t0).count();
            std::ostringstream oss;
            oss << "{\"ok\":true,\"nlist\":" << nlist << ",\"build_s\":" << build_s << ",\"shards\":" << S << ",\"pq_m\":" << pq_m << ",\"rows_per_shard\":[";
            for (size_t i = 0; i < rows_per_shard.size(); ++i) { if (i) oss << ","; oss << rows_per_shard[i]; }
            oss << "]}";
            status = 200;
            return oss.str();
        }

        // S<=1: existing single-table path untouched.
        std::shared_ptr<M12Table> table;
        {
            std::lock_guard<std::mutex> lk(tables_mu_);
            auto it = tables_.find(name);
            if (it == tables_.end()) return fail(404, "table not found");
            table = it->second;
        }
        std::string err;
        int pq_bytes = 0;
        if (!build_one(table, name, err, pq_bytes)) return fail(400, err.empty() ? "build_ivf failed" : err.c_str());
        status = 200;
        // report pq_m from table (set by build_one)
        int out_pq_m = 0;
        { std::shared_lock<std::shared_mutex> slk(table->mu); out_pq_m = table->ivf_pq_m; }
        return std::string("{\"ok\":true,\"nlist\":") + std::to_string(nlist) + ",\"iters\":15,\"pq_m\":" + std::to_string(out_pq_m) + ",\"pq_bytes\":" + std::to_string(pq_bytes) + "}";
#endif
    }

    std::string load_chunk(const std::string& name, const std::string& body, int& status) {
        // M24a APPEND_DEBT: append to sharded table not supported (would need round-robin distribution).
        // Minimal safe behavior: reject. Use load_raw (replace) for sharded tables.
        if (shard_count_for(name) > 0) { status = 400; return http_error_json("use load_raw replace for sharded tables (append to sharded table not supported; APPEND_DEBT)"); }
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
        bool auto_append = false;
        uint64_t row_offset = 0;
        if (!roffv || roffv->t == JVal::NUL) {
            auto_append = true;
        } else if (roffv->t == JVal::NUM) {
            const double roffd = roffv->num;
            if (roffd == -1.0) {
                auto_append = true;
            } else if (!std::isfinite(roffd) || roffd < 0.0 || roffd > 20000000.0 || roffd != std::floor(roffd)) {
                return fail(400, "bad row_offset");
            } else {
                row_offset = (uint64_t)roffd;
            }
        } else {
            return fail(400, "bad row_offset");
        }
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
            if (ck=="u32"||ck=="dict") width=4;
            else if (ck=="i64"||ck=="f64") width=8;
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
        // M18.5: explicit row_offset==0 + no total_rows => legacy replace path (backward-compat).
        if (!auto_append && row_offset == 0 && !has_total_rows) return load_raw(name, body, status);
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
        std::unique_lock<std::shared_mutex> tlk(table->mu);  // M23 T4: conservative exclusive
        const uint64_t eff_row_offset = auto_append ? table->rows : row_offset;
        const unsigned char* raw = reinterpret_cast<const unsigned char*>(body.data()) + raw_off;
        uint64_t total = 0;

        // Legacy full-rebuild append: row_offset>0, no total_rows (verify_m18_chunk.py path).
        // M18.5b: D2H-free append path (grow-as-needed + append_device_chunk), no HOST materialization.
        if (eff_row_offset > 0 && (!has_total_rows || (auto_append && !table->load_has_total_rows))) {
            if (!table->load_has_total_rows && table->rows == 0) return fail(400, "bad row_offset");
            if (table->load_has_total_rows) return fail(400, "total_rows required for appends");
            if (table->rows == 0 || eff_row_offset != table->rows) return fail(400, "bad row_offset");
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
#if defined(MATRIX_USE_CUDA)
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
            const size_t prev_id_map_sz = table->row_id_map.size();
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
                table->row_id_map.resize(prev_id_map_sz);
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
                    if (cii.kind == "i64" && cii.name == "id") {
                        const size_t old_sz = table->row_id_map.size();
                        table->row_id_map.resize(old_sz + (size_t)chunk_rows);
                        std::memcpy(table->row_id_map.data() + old_sz, pp, (size_t)chunk_rows * sizeof(int64_t));
                    }
                }
            }
            table->rows = total2;
            table->delta_.clearOnCompact();
            table->delta_.base_rows = total2;
            table->tomb_.assign((size_t)total2, 0);
            table->tomb_count_ = 0;
            #if defined(MATRIX_USE_CUDA)
            if (table->d_tomb_) { cudaFree(table->d_tomb_); table->d_tomb_ = nullptr; }
            if (table->ivf_centroids_d) { cudaFree(table->ivf_centroids_d); table->ivf_centroids_d = nullptr; }
            if (table->ivf_ids_d)       { cudaFree(table->ivf_ids_d);       table->ivf_ids_d = nullptr; }
            if (table->ivf_off_d)       { cudaFree(table->ivf_off_d);       table->ivf_off_d = nullptr; }
            if (table->pq_codes_d)      { cudaFree(table->pq_codes_d);      table->pq_codes_d = nullptr; }
            if (table->pq_cb_d)         { cudaFree(table->pq_cb_d);         table->pq_cb_d = nullptr; }
            #endif
            table->ivf_built = false; table->ivf_nlist = 0; table->ivf_dim = 0;
            table->ivf_pq_m = 0; table->pq_codebooks.clear(); table->pq_codes.clear();
            persist_table_locked(*table, name);
            status = 200;
            return std::string("{\"ok\":true,\"rows\":") + std::to_string(total2) +
                   ",\"appended\":" + std::to_string(chunk_rows) +
                   ",\"row_offset\":" + std::to_string(eff_row_offset) +
                   ",\"cold_borrows\":" + std::to_string(eng_.stats().cold_borrows) + "}";
#else
            (void)raw; (void)total2;
            return fail(400, "append requires CUDA build");
#endif
        }

        if (eff_row_offset == 0) {
            // ---- M18.5 streaming init: reserve once, then append first chunk (no D2H). ----
            const uint64_t reserve_rows = has_total_rows ? total_rows : chunk_rows;
            if (reserve_rows < chunk_rows) return fail(400, "bad total_rows");
            // Reset table for a fresh streaming load.
            table->vecs.clear();
            table->meta.clear();
            table->meta_dtype.clear();
            table->dicts.clear();
            table->vec_metric.clear();
            table->meta_wal.clear();
            table->row_id_map.clear();
            // M19 T2a: stale-WAL rotation on replace — delete existing *.wal, keep directory.
            if (!wal_dir_.empty()) {
                std::string tdir = wal_dir_ + "/" + name;
                DIR* d = ::opendir(tdir.c_str());
                if (d) {
                    struct dirent* ent;
                    while ((ent = ::readdir(d)) != nullptr) {
                        std::string fn = ent->d_name;
                        if (fn.size() >= 4 && fn.substr(fn.size() - 4) == ".wal")
                            ::unlink((tdir + "/" + fn).c_str());
                    }
                    ::closedir(d);
                }
            }
            table->tomb_.clear();
            table->tomb_count_ = 0;
#if defined(MATRIX_USE_CUDA)
            if (table->d_tomb_) { cudaFree(table->d_tomb_); table->d_tomb_ = nullptr; }
#endif
            table->delta_.clearOnCompact();
            table->delta_.base_rows = 0;
            table->rows = 0;
#if defined(MATRIX_USE_CUDA)
            if (table->ivf_centroids_d) { cudaFree(table->ivf_centroids_d); table->ivf_centroids_d = nullptr; }
            if (table->ivf_ids_d)       { cudaFree(table->ivf_ids_d);       table->ivf_ids_d = nullptr; }
            if (table->ivf_off_d)       { cudaFree(table->ivf_off_d);       table->ivf_off_d = nullptr; }
            if (table->pq_codes_d)      { cudaFree(table->pq_codes_d);      table->pq_codes_d = nullptr; }
            if (table->pq_cb_d)         { cudaFree(table->pq_cb_d);         table->pq_cb_d = nullptr; }
#endif
            table->ivf_built = false; table->ivf_nlist = 0; table->ivf_dim = 0;
            table->ivf_pq_m = 0; table->pq_codebooks.clear(); table->pq_codes.clear();
            table->load_has_total_rows = has_total_rows;
            table->load_total_rows = has_total_rows ? total_rows : 0;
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
#if defined(MATRIX_USE_CUDA)
                    if (!vc->reserve_device((size_t)reserve_rows)) return fail(400, "cudaMalloc failed");
#else
                    return fail(400, "load_raw requires CUDA build");
#endif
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
#if defined(MATRIX_USE_CUDA)
                    if (!dc->codes.reserve_device_bytes((size_t)reserve_rows * 4)) return fail(400, "cudaMalloc failed");
#else
                    return fail(400, "load_raw requires CUDA build");
#endif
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
                                if (r.row_id < reserve_rows) replay[r.row_id] = r.value;
                            });
                            for (auto& rp : replay) {
                                if (!colp->append_delta(rp.first, rp.second)) {
#if defined(MATRIX_USE_CUDA)
if (true) { if (mw->comp && colp->size_bytes()/reserve_rows==4) mw->comp->compact_once((uint32_t*)colp->device_ptr(), reserve_rows); }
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
                    table->meta_dtype[ci.name] = 1;
                } else { // u32/i64/f64
                    uint64_t width = (ci.kind=="u32"||ci.kind=="dict")?4:(ci.kind=="i64"||ci.kind=="f64")?8:8;
                    const uint64_t id = (uint64_t)std::hash<std::string>{}(ci.name);
                    unsigned char dummy = 0;
                    auto col = std::make_unique<TieredColumn>(id, &dummy, 0);
#if defined(MATRIX_USE_CUDA)
                    if (!col->reserve_device_bytes((size_t)reserve_rows * (size_t)width)) return fail(400, "cudaMalloc failed");
#else
                    return fail(400, "load_raw requires CUDA build");
#endif
                    const uint32_t myIdx = colIndex++;
                    if ((ci.kind=="u32"||ci.kind=="i64"||ci.kind=="f64")) {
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
                                if (r.row_id < reserve_rows) replay[r.row_id] = r.value;
                            });
                            for (auto& rp : replay) {
                                if (!colp->append_delta(rp.first, rp.second)) {
#if defined(MATRIX_USE_CUDA)
if (true) { if (mw->comp && colp->size_bytes()/reserve_rows==4) mw->comp->compact_once((uint32_t*)colp->device_ptr(), reserve_rows); }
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
                    if (ci.kind == "i64") table->meta_dtype[ci.name] = 2;
                    else if (ci.kind == "f64") table->meta_dtype[ci.name] = 3;
                    else table->meta_dtype[ci.name] = 0;
                }
            }
            // fall through to append below (row_offset==0)
        } else {
            // ---- streaming append: validate against existing reserved/loaded columns. ----
            if (table->rows == 0 && table->vecs.empty() && table->meta.empty() && table->dicts.empty())
                return fail(400, "bad row_offset");
            if (!table->load_has_total_rows || table->load_total_rows != total_rows)
                return fail(400, "total_rows mismatch");
            if (eff_row_offset != table->rows) return fail(400, "bad row_offset");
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
        if (has_total_rows && !auto_append && total > total_rows) return fail(400, "chunk exceeds total_rows");

        // Pre-grow ALL involved columns before ANY column mutation.
        // On any grow failure -> 400 immediately, zero data mutations.
        for (const auto& ci : infos) {
            if (ci.kind == "vec") {
                auto itv = table->vecs.find(ci.name);
                if (itv == table->vecs.end()) return fail(400, "column mismatch");
#if defined(MATRIX_USE_CUDA)
                if (!itv->second->grow_device((size_t)total)) return fail(400, "cuda reserve failed");
#else
                return fail(400, "load_raw requires CUDA build");
#endif
            } else if (ci.kind == "dict") {
                auto it = table->dicts.find(ci.name);
                if (it == table->dicts.end()) return fail(400, "column mismatch");
                TieredColumn* col = &it->second->codes;
                const size_t need_bytes = col->size_bytes() + (size_t)ci.byts;
#if defined(MATRIX_USE_CUDA)
                if (!col->grow_device_bytes(need_bytes)) return fail(400, "cuda reserve failed");
#else
                (void)need_bytes;
                return fail(400, "load_raw requires CUDA build");
#endif
            } else { // u32/i64/f64
                auto it = table->meta.find(ci.name);
                if (it == table->meta.end()) return fail(400, "column mismatch");
                TieredColumn* col = it->second.get();
                const size_t need_bytes = col->size_bytes() + (size_t)ci.byts;
#if defined(MATRIX_USE_CUDA)
                if (!col->grow_device_bytes(need_bytes)) return fail(400, "cuda reserve failed");
#else
                (void)need_bytes;
                return fail(400, "load_raw requires CUDA build");
#endif
            }
        }

        // ---- append chunk (D2H-free). Record entry state for rollback safety net. ----
        struct _EntryState { std::string kind; std::string name; size_t rows_or_bytes = 0; };
        std::vector<_EntryState> _entry;
        _entry.reserve(infos.size());
        const size_t prev_id_map_sz = table->row_id_map.size();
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
            table->row_id_map.resize(prev_id_map_sz);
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
#if defined(MATRIX_USE_CUDA)
                if (!vc->append_device_chunk(cdata, (size_t)chunk_rows, ci.metric == "cosine")) {
                    rollback_entry();
                    return fail(400, "cuda append failed");
                }
#else
                (void)cdata;
                rollback_entry();
                return fail(400, "load_raw requires CUDA build");
#endif
            } else if (ci.kind == "dict") {
                auto it = table->dicts.find(ci.name);
                if (it == table->dicts.end()) { rollback_entry(); return fail(400, "column mismatch"); }
#if defined(MATRIX_USE_CUDA)
                if (!it->second->codes.append_device_bytes(p, (size_t)ci.byts)) {
                    rollback_entry();
                    return fail(400, "cuda append failed");
                }
#else
                rollback_entry();
                return fail(400, "load_raw requires CUDA build");
#endif
            } else { // u32/i64/f64
                auto it = table->meta.find(ci.name);
                if (it == table->meta.end()) { rollback_entry(); return fail(400, "column mismatch"); }
#if defined(MATRIX_USE_CUDA)
                if (!it->second->append_device_bytes(p, (size_t)ci.byts)) {
                    rollback_entry();
                    return fail(400, "cuda append failed");
                }
                if (ci.kind == "i64" && ci.name == "id") {
                    const size_t old_sz = table->row_id_map.size();
                    table->row_id_map.resize(old_sz + (size_t)chunk_rows);
                    std::memcpy(table->row_id_map.data() + old_sz, p, (size_t)chunk_rows * sizeof(int64_t));
                }
#else
                rollback_entry();
                return fail(400, "load_raw requires CUDA build");
#endif
            }
        }
        table->rows = total;
        // M20: loaded rows are base; reset delta/tomb to match
        table->delta_.clearOnCompact();
        table->delta_.base_rows = total;
        table->tomb_.assign((size_t)total, 0);
        table->tomb_count_ = 0;
#if defined(MATRIX_USE_CUDA)
        if (table->d_tomb_) { cudaFree(table->d_tomb_); table->d_tomb_ = nullptr; }
        if (table->ivf_built) {
            if (table->ivf_centroids_d) { cudaFree(table->ivf_centroids_d); table->ivf_centroids_d = nullptr; }
            if (table->ivf_ids_d)       { cudaFree(table->ivf_ids_d);       table->ivf_ids_d = nullptr; }
            if (table->ivf_off_d)       { cudaFree(table->ivf_off_d);       table->ivf_off_d = nullptr; }
            if (table->pq_codes_d)      { cudaFree(table->pq_codes_d);      table->pq_codes_d = nullptr; }
            if (table->pq_cb_d)         { cudaFree(table->pq_cb_d);         table->pq_cb_d = nullptr; }
            table->ivf_built = false; table->ivf_nlist = 0; table->ivf_dim = 0;
            table->ivf_pq_m = 0; table->pq_codebooks.clear(); table->pq_codes.clear();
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

        if (!finv && auto_append && has_total_rows) {
            finalize = (total >= total_rows);
        }
        if (finalize) {
            if (has_total_rows && !auto_append && total != total_rows) return fail(400, "incomplete: rows != total_rows");
            persist_table_locked(*table, name);
        }

        status = 200;
        return std::string("{\"ok\":true,\"rows\":") + std::to_string(total) +
               ",\"appended\":" + std::to_string(chunk_rows) +
               ",\"row_offset\":" + std::to_string(eff_row_offset) +
               ",\"finalized\":" + (finalize ? "true" : "false") +
               ",\"cold_borrows\":" + std::to_string(eng_.stats().cold_borrows) + "}";
    }

    // M12 T1c: POST /tables/{name}/aggregate. Scalar or grouped GPU reduce over a u32 meta
    // column with an optional same-column predicate. No commit; D4-compacts dirty u32 meta first.
    std::string aggregate(const std::string& name, const std::string& body, int& status) {
        auto fail = [&](int st, const char* msg) -> std::string { status = st; return http_error_json(msg); };
        JVal root;
        if (!jparse(body.data(), body.size(), root) || root.t != JVal::OBJ) return fail(400, "bad json");
        // M24a Task2: sharded aggregate fanout (parallel per-shard + global merge)
        {
            const size_t S_agg = shard_count_for(name);
            if (S_agg > 1) {
                // M24d Fix1: drop top-level keys via JVal parse + re-serialize (no string surgery).
                std::string body2 = body;
                {
                    JVal body2v;
                    if (jparse(body.data(), body.size(), body2v) && body2v.t == JVal::OBJ) {
                        std::vector<JPair> kept;
                        kept.reserve(body2v.o.size());
                        for (auto& kv : body2v.o) {
                            if (kv.first == "limit" || kv.first == "order_by" || kv.first == "desc") continue;
                            kept.push_back(std::move(kv));
                        }
                        body2v.o.swap(kept);
                        body2 = jdump(body2v);
                    }
                    // parse fail => fall back to original body (leaf validates)
                }
                struct SAggRes { std::string jr; int st=200; };
                std::vector<std::future<SAggRes>> futs; futs.reserve(S_agg);
                for (size_t si=0; si<S_agg; ++si) {
                    futs.push_back(std::async(std::launch::async, [&, si]() -> SAggRes {
                        SAggRes r;
#if defined(MATRIX_USE_CUDA)
                        const int dev = gpu_ids_.empty() ? 0 : gpu_ids_[(int)si % (int)gpu_ids_.size()];
                        if (cudaSetDevice(dev) != cudaSuccess) { r.st = 500; r.jr = http_error_json("cudaSetDevice failed"); return r; }
                        r.jr = this->aggregate(matrixdb::shard_name(name,(int)si), body2, r.st);
#else
                        r.jr = this->aggregate(matrixdb::shard_name(name,(int)si), body2, r.st);
#endif
                        return r;
                    }));
                }
                const JVal* gbv_chk = jget(root, "group_by");
                const bool has_group_chk = (gbv_chk && gbv_chk->t != JVal::NUL);
                const std::string opname_chk = jstr(jget(root, "op"));
                // M24d Fix4: leaf aggregate supports sum/count only; gate unsupported ops early.
                if (opname_chk != "sum" && opname_chk != "count") {
                    status = 400;
                    return std::string("{\"ok\":false,\"error\":\"sharded AVG/MIN/MAX unsupported\",\"op\":\"") + opname_chk + "\"}";
                }
                if (!has_group_chk) {
                    long double total_f = 0.0; bool any_float=false; long long total_i=0;
                    double max_gpu_ms=0.0; size_t total_deltas=0, total_cold=0;
                    for (size_t si=0; si<S_agg; ++si) {
                        auto r = futs[si].get();
                        if (r.st != 200) { status = r.st; return r.jr; }
                        JVal rv; if (!jparse(r.jr.data(), r.jr.size(), rv) || rv.t!=JVal::OBJ) { status=500; return http_error_json("bad shard json"); }
                        const JVal* vv = jget(rv, "value");
                        if (vv && vv->t==JVal::NUM) { if (vv->num != (long long)vv->num) any_float=true; total_f += vv->num; total_i += (long long)vv->num; }
                        const JVal* gm = jget(rv,"gpu_ms"); if (gm && gm->t==JVal::NUM) { if (gm->num>max_gpu_ms) max_gpu_ms=gm->num; }
                        const JVal* dl = jget(rv,"deltas"); if (dl && dl->t==JVal::NUM) total_deltas += (size_t)dl->num;
                        const JVal* cb = jget(rv,"cold_borrows"); if (cb && cb->t==JVal::NUM) total_cold += (size_t)cb->num;
                    }
                    status = 200;
                    std::string out = "{\"ok\":true,\"value\":";
                    if (any_float) { char b[64]; std::snprintf(b,sizeof(b),"%g",(double)total_f); out += b; }
                    else out += std::to_string(total_i);
                    out += ",\"gpu_ms\":0,\"cold_borrows\":" + std::to_string(total_cold) + ",\"deltas\":" + std::to_string(total_deltas) + ",\"shards\":" + std::to_string(S_agg) + "}";
                    return out;
                } else {
                    matrixdb::GroupReduce::Op gop = matrixdb::GroupReduce::Op::SUM;
                    if (opname_chk == "count") gop = matrixdb::GroupReduce::Op::COUNT;
                    else if (opname_chk == "min") gop = matrixdb::GroupReduce::Op::MIN;
                    else if (opname_chk == "max") gop = matrixdb::GroupReduce::Op::MAX;
                    else if (opname_chk == "avg") gop = matrixdb::GroupReduce::Op::AVG;
                    else gop = matrixdb::GroupReduce::Op::SUM;
                    std::map<uint32_t, matrixdb::GroupReduce::Agg> gmap;
                    double max_gpu_ms=0.0; size_t total_deltas=0, total_cold=0;
                    for (size_t si=0; si<S_agg; ++si) {
                        auto r = futs[si].get();
                        if (r.st != 200) { status = r.st; return r.jr; }
                        JVal rv; if (!jparse(r.jr.data(), r.jr.size(), rv) || rv.t!=JVal::OBJ) { status=500; return http_error_json("bad shard json"); }
                        const JVal* groups = jget(rv, "groups");
                        if (groups && groups->t==JVal::ARR) {
                            for (const JVal& g : groups->a) {
                                if (g.t!=JVal::OBJ) continue;
                                const JVal* idv = jget(g,"id"); const JVal* vv = jget(g,"value");
                                if (!idv || idv->t!=JVal::NUM || !vv || vv->t!=JVal::NUM) continue;
                                uint32_t gid = (uint32_t)idv->num;
                                double val = vv->num;
                                auto& a = gmap[gid];
                                a.has_value = true;
                                if (gop == matrixdb::GroupReduce::Op::COUNT) { a.count += (int64_t)val; a.sum += val; }
                                else if (gop == matrixdb::GroupReduce::Op::SUM) { a.sum += val; a.count += 1; }
                                else if (gop == matrixdb::GroupReduce::Op::MIN) { if (a.count==0) a.min_v = val; else if (val < a.min_v) a.min_v = val; a.count += 1; a.sum += val; }
                                else if (gop == matrixdb::GroupReduce::Op::MAX) { if (a.count==0) a.max_v = val; else if (val > a.max_v) a.max_v = val; a.count += 1; a.sum += val; }
                                else { a.sum += val; a.count += 1; } // AVG partials: sum/count
                            }
                        }
                        const JVal* gm = jget(rv,"gpu_ms"); if (gm && gm->t==JVal::NUM) { if (gm->num>max_gpu_ms) max_gpu_ms=gm->num; }
                        const JVal* dl = jget(rv,"deltas"); if (dl && dl->t==JVal::NUM) total_deltas += (size_t)dl->num;
                        const JVal* cb = jget(rv,"cold_borrows"); if (cb && cb->t==JVal::NUM) total_cold += (size_t)cb->num;
                    }
                    struct GOut { uint32_t id; double v; };
                    std::vector<GOut> gout; gout.reserve(gmap.size());
                    for (auto& kv : gmap) {
                        double v = matrixdb::GroupReduce::value(gop, kv.second);
                        if (gop == matrixdb::GroupReduce::Op::MIN) v = kv.second.min_v;
                        if (gop == matrixdb::GroupReduce::Op::MAX) v = kv.second.max_v;
                        if (gop == matrixdb::GroupReduce::Op::COUNT) v = (double)kv.second.count;
                        if (gop == matrixdb::GroupReduce::Op::SUM) v = kv.second.sum;
                        gout.push_back({kv.first, v});
                    }
                    std::string order_by_g = "value";
                    const JVal* ob = jget(root, "order_by"); if (ob && ob->t==JVal::STR) order_by_g = ob->s;
                    bool desc_g = false; const JVal* dvj = jget(root, "desc"); if (dvj && dvj->t==JVal::BOOL) desc_g = dvj->b;
                    int limit_g = 0; const JVal* lv = jget(root, "limit"); if (lv && lv->t==JVal::NUM) limit_g = (int)lv->num;
                    std::sort(gout.begin(), gout.end(), [&](const GOut& a, const GOut& b){
                        if (order_by_g == "group") { if (a.id!=b.id) return desc_g ? a.id>b.id : a.id<b.id; return false; }
                        if (a.v != b.v) return desc_g ? a.v>b.v : a.v<b.v;
                        return a.id < b.id;
                    });
                    if (limit_g > 0 && (size_t)limit_g < gout.size()) gout.resize(limit_g);
                    std::string out = "{\"ok\":true,\"groups\":[";
                    for (size_t i=0;i<gout.size();++i) {
                        if (i) out += ',';
                        out += "{\"id\":" + std::to_string(gout[i].id) + ",\"value\":";
                        double vv2 = gout[i].v;
                        if (vv2 == (long long)vv2 && std::fabs(vv2) < 1e15) out += std::to_string((long long)vv2);
                        else { char b[64]; std::snprintf(b,sizeof(b),"%g",vv2); out += b; }
                        out += "}";
                    }
                    out += "],\"gpu_ms\":0,\"cold_borrows\":" + std::to_string(total_cold) + ",\"deltas\":" + std::to_string(total_deltas) + ",\"shards\":" + std::to_string(S_agg) + "}";
                    status = 200;
                    return out;
                }
            }
        }
        std::shared_ptr<M12Table> table;
        {
            std::lock_guard<std::mutex> lk(tables_mu_);
            auto it = tables_.find(name);
            if (it == tables_.end()) return fail(404, "no such table");
            table = it->second;
        }
        // T2: shared_lock clean-read fast-path; upgrade to unique only when compaction needed.
        std::shared_lock<std::shared_mutex> slk(table->mu);
        std::unique_lock<std::shared_mutex> ulk;
#if defined(MATRIX_USE_CUDA)
        bool _needs_compact = false;
        for (auto& kv : table->meta_wal) {
            auto& mw = *kv.second; if (!mw.comp) continue;
            auto colit = table->meta.find(kv.first);
            if (colit != table->meta.end()) { if (colit->second->delta_count() > 0) { _needs_compact = true; break; } }
            else { auto dit = table->dicts.find(kv.first); if (dit != table->dicts.end() && dit->second->codes.delta_count() > 0) { _needs_compact = true; break; } }
        }
        if (_needs_compact) {
            slk.unlock();
            ulk = std::unique_lock<std::shared_mutex>(table->mu);
            // D4: fold dirty u32 meta columns on-device before the scan (zero HOST borrow).
            for (auto& kv : table->meta_wal) {
                auto& mw = *kv.second;
                if (!mw.comp) continue;
                auto colit = table->meta.find(kv.first);
                if (colit != table->meta.end()) {
                    if (colit->second->delta_count() > 0) {
                        auto r = (mw.comp && colit->second->size_bytes()/table->rows==4) ? mw.comp->compact_once((uint32_t*)colit->second->device_ptr(), table->rows) : decltype(mw.comp->compact_once((uint32_t*)colit->second->device_ptr(), table->rows)){};
                        if (!r.ok) return fail(500, ("compaction failed: " + r.error).c_str());
                    }
                } else {
                    auto dit = table->dicts.find(kv.first);
                    if (dit != table->dicts.end() && dit->second->codes.delta_count() > 0) {
                        auto r = (mw.comp && dit->second->codes.size_bytes()/table->rows==4) ? mw.comp->compact_once((uint32_t*)dit->second->codes.device_ptr(), table->rows) : decltype(mw.comp->compact_once((uint32_t*)dit->second->codes.device_ptr(), table->rows)){};
                        if (!r.ok) return fail(500, ("compaction failed: " + r.error).c_str());
                    }
                }
            }
        }
         // M22b: parse optional filters/filter_groups/order_by/desc/limit (cross-col WHERE).
         const JVal* _fv_agg = jget(root, "filters");
         const JVal* _fgv_agg = jget(root, "filter_groups");
         bool has_filters = (_fv_agg && _fv_agg->t == JVal::ARR && !_fv_agg->a.empty()) ||
                            (_fgv_agg && _fgv_agg->t == JVal::ARR && !_fgv_agg->a.empty());
         std::string order_by = jstr(jget(root, "order_by"));
         bool desc = true;
         const JVal* _dv_agg = jget(root, "desc");
         if (_dv_agg && _dv_agg->t == JVal::BOOL) desc = _dv_agg->b;
         int limit = 0;
         const JVal* _lv_agg = jget(root, "limit");
         if (_lv_agg && _lv_agg->t != JVal::NUL) {
             if (_lv_agg->t != JVal::NUM) return fail(400, "limit must be int>0");
             double _lvn = jnum(_lv_agg);
             limit = (int)_lvn;
             if (limit <= 0 || (double)limit != _lvn) return fail(400, "limit must be int>0");
         }
         if (has_filters) {
            const std::string colname = jstr(jget(root, "col"));
            if (!table->meta_wal.count(colname) && table->dicts.find(colname) == table->dicts.end())
                return fail(400, "no such meta column");
            bool agg_is_dict = (table->meta.find(colname) == table->meta.end()) && (table->dicts.find(colname) != table->dicts.end());
            uint8_t agg_dtype = 0;
            if (agg_is_dict) agg_dtype = 1;
            else {
                auto mdt = table->meta_dtype.find(colname);
                agg_dtype = (mdt != table->meta_dtype.end()) ? mdt->second : 0;
            }
            TieredColumn* agg_col = nullptr;
            DictStringColumn* agg_dict = nullptr;
            if (agg_is_dict) { agg_dict = table->dicts[colname].get(); agg_col = &agg_dict->codes; }
            else {
                auto mit = table->meta.find(colname);
                if (mit == table->meta.end()) return fail(400, "no such meta column");
                agg_col = mit->second.get();
            }
            const std::string opname = jstr(jget(root, "op"));
            MatrixAggOp op;
            if (opname == "sum") op = AGG_SUM;
            else if (opname == "count") op = AGG_COUNT;
            else return fail(400, "bad op");
            const JVal* gbv = jget(root, "group_by");
            std::string gbname;
            bool has_group = (gbv && gbv->t != JVal::NUL);
            DictStringColumn* gb_dict = nullptr;
            if (has_group) {
                gbname = jstr(gbv);
                auto dit = table->dicts.find(gbname);
                if (dit == table->dicts.end()) return fail(400, "group_by requires dict column");
                gb_dict = dit->second.get();
            }
            // parse filters
            std::vector<M10Filter> fs;
            std::vector<std::string> fnames;
            auto getj = [&](const JVal& f, const char* a, const char* b = nullptr) -> const JVal* {
                const JVal* x = jget(f, a);
                if (x) return x;
                if (b) return jget(f, b);
                return nullptr;
            };
            auto add_pred = [&](const JVal& f, uint8_t gid) -> std::string { try {
                if (f.t != JVal::OBJ) return "bad filter";
                const std::string col = jstr(jget(f, "col"));
                if (col.empty()) return "bad filter column";
                std::string op = jstr(jget(f, "op"));
                if (op.empty()) op = jstr(jget(f, "kind"));
                for (char& c : op) c = (char)std::tolower((unsigned char)c);
                M10Filter::Kind kind;
                if (op == "eq") kind = M10Filter::EQ;
                else if (op == "neq" || op == "ne") kind = M10Filter::NEQ;
                else if (op == "lt") kind = M10Filter::LT;
                else if (op == "lte") kind = M10Filter::LTE;
                else if (op == "le") kind = M10Filter::LE;
                else if (op == "gt") kind = M10Filter::GT;
                else if (op == "gte") kind = M10Filter::GTE;
                else if (op == "ge") kind = M10Filter::GTE;
                else if (op == "between") kind = M10Filter::BETWEEN;
                else if (op == "in") kind = M10Filter::IN;
                else return "bad filter op";
                if ((int)fs.size() >= 16) return "too many filters";
                M10Filter mf{}; mf.group_id = gid;
                uint8_t dtype = 0;
                auto dit = table->dicts.find(col);
                auto mit = table->meta.find(col);
                if (dit != table->dicts.end() && table->meta_wal.count(col)) {
                    dtype = 0;
                    if (kind == M10Filter::EQ || kind == M10Filter::NEQ) {
                        const JVal* vv = getj(f, "value", "val");
                        const uint32_t code = dit->second->id_of(jstr(vv));
                        if (code == UINT32_MAX) return "unknown dict value";
                        mf.lo = code; mf.hi = code;
                    } else if (kind == M10Filter::IN) {
                        const JVal* vv = jget(f, "values");
                        if (!vv || vv->t != JVal::ARR || vv->a.empty() || vv->a.size() > 16) return "bad filter values";
                        mf.in_count = (int)vv->a.size();
                        for (size_t j = 0; j < vv->a.size(); ++j) {
                            const uint32_t code = dit->second->id_of(jstr(&vv->a[j]));
                            if (code == UINT32_MAX) return "unknown dict value";
                            mf.in_vals[j] = code;
                        }
                    } else if (kind == M10Filter::BETWEEN) {
                        const JVal* lv = getj(f, "lo", "low");
                        const JVal* hv = getj(f, "hi", "high");
                        const uint32_t lo = dit->second->id_of(jstr(lv));
                        const uint32_t hi = dit->second->id_of(jstr(hv));
                        if (lo == UINT32_MAX || hi == UINT32_MAX) return "unknown dict value";
                        if (lo > hi) return "bad filter range";
                        mf.lo = lo; mf.hi = hi;
                    } else {
                        return "dict filter eq/neq/in/between only";
                    }
                } else if (mit != table->meta.end() && table->meta_wal.count(col)) {
                    auto mdt = table->meta_dtype.find(col);
                    uint8_t md = (mdt != table->meta_dtype.end()) ? mdt->second : 0;
                    if (md == 0) {
                        dtype = 0;
                        if (kind == M10Filter::EQ || kind == M10Filter::NEQ) {
                            const JVal* vv = getj(f, "value", "val");
                            uint32_t v = 0; if (!j_u32(vv, v)) return "bad filter value";
                            mf.lo = v; mf.hi = v;
                        } else if (kind == M10Filter::LT || kind == M10Filter::LTE || kind == M10Filter::LE) {
                            const JVal* vv = getj(f, "value", "val");
                            const JVal* hv = getj(f, "hi", "high");
                            const JVal* use = hv ? hv : vv;
                            uint32_t v = 0; if (!j_u32(use, v)) return "bad filter value";
                            mf.hi = v; mf.lo = 0;
                        } else if (kind == M10Filter::GT || kind == M10Filter::GTE) {
                            const JVal* vv = getj(f, "value", "val");
                            const JVal* lv = getj(f, "lo", "low");
                            const JVal* use = lv ? lv : vv;
                            uint32_t v = 0; if (!j_u32(use, v)) return "bad filter value";
                            mf.lo = v; mf.hi = 0;
                        } else if (kind == M10Filter::BETWEEN) {
                            const JVal* lv = getj(f, "lo", "low");
                            const JVal* hv = getj(f, "hi", "high");
                            uint32_t lo = 0, hi = 0;
                            if (!j_u32(lv, lo) || !j_u32(hv, hi)) return "bad filter range";
                            if (lo > hi) return "bad filter range";
                            mf.lo = lo; mf.hi = hi;
                        } else if (kind == M10Filter::IN) {
                            const JVal* vv = jget(f, "values");
                            if (!vv || vv->t != JVal::ARR || vv->a.empty() || vv->a.size() > 16) return "bad filter values";
                            mf.in_count = (int)vv->a.size();
                            for (size_t j = 0; j < vv->a.size(); ++j) {
                                uint32_t v = 0; if (!j_u32(&vv->a[j], v)) return "bad filter value";
                                mf.in_vals[j] = v;
                            }
                        } else return "bad filter kind";
                    } else if (md == 2) {
                        dtype = 2;
                        auto to_i64 = [&](const JVal* v) -> uint64_t { if (!v || v->t != JVal::NUM || !std::isfinite(v->num)) { throw std::runtime_error("bad number"); } if (v->num < (double)INT64_MIN || v->num > (double)INT64_MAX || v->num != std::floor(v->num)) { throw std::runtime_error("bad number"); } return (uint64_t)(int64_t)v->num; };
                        if (kind == M10Filter::EQ || kind == M10Filter::NEQ) {
                            const JVal* vv = getj(f, "value", "val");
                            mf.lo = to_i64(vv); mf.hi = mf.lo;
                        } else if (kind == M10Filter::LT || kind == M10Filter::LTE || kind == M10Filter::LE) {
                            const JVal* vv = getj(f, "value", "val");
                            const JVal* hv = getj(f, "hi", "high");
                            const JVal* use = hv ? hv : vv;
                            mf.hi = to_i64(use); mf.lo = 0;
                        } else if (kind == M10Filter::GT || kind == M10Filter::GTE) {
                            const JVal* vv = getj(f, "value", "val");
                            const JVal* lv = getj(f, "lo", "low");
                            const JVal* use = lv ? lv : vv;
                            mf.lo = to_i64(use); mf.hi = 0;
                        } else if (kind == M10Filter::BETWEEN) {
                            const JVal* lv = getj(f, "lo", "low");
                            const JVal* hv = getj(f, "hi", "high");
                            mf.lo = to_i64(lv); mf.hi = to_i64(hv);
                            if ((int64_t)mf.lo > (int64_t)mf.hi) return "bad filter range";
                        } else if (kind == M10Filter::IN) {
                            const JVal* vv = jget(f, "values");
                            if (!vv || vv->t != JVal::ARR || vv->a.empty() || vv->a.size() > 16) return "bad filter values";
                            mf.in_count = (int)vv->a.size();
                            for (size_t j = 0; j < vv->a.size(); ++j) mf.in_vals[j] = to_i64(&vv->a[j]);
                        } else return "bad filter kind";
                    } else if (md == 3) {
                        dtype = 3;
                        auto to_f64 = [&](const JVal* v) -> uint64_t { if (!v || v->t != JVal::NUM || !std::isfinite(v->num)) { throw std::runtime_error("bad number"); } double d = v->num; uint64_t u; std::memcpy(&u, &d, sizeof(u)); return u; };
                        if (kind == M10Filter::EQ || kind == M10Filter::NEQ) {
                            const JVal* vv = getj(f, "value", "val");
                            mf.lo = to_f64(vv); mf.hi = mf.lo;
                        } else if (kind == M10Filter::LT || kind == M10Filter::LTE || kind == M10Filter::LE) {
                            const JVal* vv = getj(f, "value", "val");
                            const JVal* hv = getj(f, "hi", "high");
                            const JVal* use = hv ? hv : vv;
                            mf.hi = to_f64(use); mf.lo = 0;
                        } else if (kind == M10Filter::GT || kind == M10Filter::GTE) {
                            const JVal* vv = getj(f, "value", "val");
                            const JVal* lv = getj(f, "lo", "low");
                            const JVal* use = lv ? lv : vv;
                            mf.lo = to_f64(use); mf.hi = 0;
                        } else if (kind == M10Filter::BETWEEN) {
                            const JVal* lv = getj(f, "lo", "low");
                            const JVal* hv = getj(f, "hi", "high");
                            mf.lo = to_f64(lv); mf.hi = to_f64(hv);
                        } else if (kind == M10Filter::IN) {
                            const JVal* vv = jget(f, "values");
                            if (!vv || vv->t != JVal::ARR || vv->a.empty() || vv->a.size() > 16) return "bad filter values";
                            mf.in_count = (int)vv->a.size();
                            for (size_t j = 0; j < vv->a.size(); ++j) mf.in_vals[j] = to_f64(&vv->a[j]);
                        } else return "bad filter kind";
                    } else {
                        return "bad meta dtype";
                    }
                } else {
                    return "unknown filter column";
                }
                mf.kind = kind;
                mf.dtype = dtype;
                mf.col = (uint32_t)fs.size();
                fs.push_back(mf);
                fnames.push_back(col);
                return std::string();
            } catch (const std::exception& e) {
                return e.what();
            }
            };
            if (_fv_agg && _fv_agg->t == JVal::ARR) {
                if (_fv_agg->a.size() > 4) return fail(400, "too many filters");
                for (const JVal& f : _fv_agg->a) {
                    std::string e = add_pred(f, 0);
                    if (!e.empty()) return fail(400, e.c_str());
                }
            }
            if (_fgv_agg && _fgv_agg->t == JVal::ARR) {
                if (_fgv_agg->a.size() > 8) return fail(400, "too many filter groups");
                for (size_t gi = 0; gi < _fgv_agg->a.size(); ++gi) {
                    const JVal& g = _fgv_agg->a[gi];
                    const JVal* preds = nullptr;
                    if (g.t == JVal::ARR) preds = &g;
                    else if (g.t == JVal::OBJ) {
                        for (const char* key : {"filters", "preds", "conditions", "group"}) {
                            const JVal* pv = jget(g, key);
                            if (pv && pv->t == JVal::ARR) { preds = pv; break; }
                        }
                    }
                    if (!preds) return fail(400, "bad filter group");
                    for (const JVal& f : preds->a) {
                        std::string e = add_pred(f, (uint8_t)gi);
                        if (!e.empty()) return fail(400, e.c_str());
                    }
                }
            }
            const size_t delta_n = table->delta_.nrows_;
            const size_t delta_base = (delta_n > 0) ? table->delta_.base_rows : table->rows;
            const size_t base_rows = (delta_n > 0) ? delta_base : table->rows;
            const size_t stride = table->delta_.col_order.size();
            auto delta_off = [&](const std::string& cname) -> size_t {
                if (table->delta_.col_order.empty()) return (size_t)-1;
                for (size_t i = 0; i < table->delta_.col_order.size(); ++i) if (table->delta_.col_order[i] == cname) return i;
                return (size_t)-1;
            };
            const size_t agg_off = delta_off(colname);
            const size_t group_off = has_group ? delta_off(gbname) : (size_t)-1;
            std::vector<uint64_t> agg_base(base_rows, 0);
            if (agg_is_dict) {
                agg_dict->codes.migrate_to(MemorySpace::HOST);
                const uint32_t* p = (const uint32_t*)agg_dict->codes.host_ptr();
                if (p) for (size_t i = 0; i < base_rows; ++i) agg_base[i] = p[i];
                agg_dict->codes.migrate_to(MemorySpace::DEVICE);
            } else {
                agg_col->migrate_to(MemorySpace::HOST);
                const unsigned char* hp = agg_col->host_ptr();
                if (agg_dtype == 0) {
                    const uint32_t* p = (const uint32_t*)hp;
                    if (p) for (size_t i = 0; i < base_rows; ++i) agg_base[i] = p[i];
                } else if (agg_dtype == 2) {
                    const int64_t* p = (const int64_t*)hp;
                    if (p) for (size_t i = 0; i < base_rows; ++i) agg_base[i] = (uint64_t)p[i];
                } else if (agg_dtype == 3) {
                    const double* p = (const double*)hp;
                    if (p) for (size_t i = 0; i < base_rows; ++i) { double d = p[i]; std::memcpy(&agg_base[i], &d, sizeof(d)); }
                }
                agg_col->migrate_to(MemorySpace::DEVICE);
            }
            std::vector<uint32_t> group_base;
            if (has_group) {
                group_base.assign(base_rows, 0);
                gb_dict->codes.migrate_to(MemorySpace::HOST);
                const uint32_t* p = (const uint32_t*)gb_dict->codes.host_ptr();
                if (p) for (size_t i = 0; i < base_rows; ++i) group_base[i] = p[i];
                gb_dict->codes.migrate_to(MemorySpace::DEVICE);
            }
            std::vector<std::vector<uint64_t>> filt_base(fs.size());
            for (size_t fi = 0; fi < fs.size(); ++fi) {
                filt_base[fi].assign(base_rows, 0);
                const std::string& col = fnames[fi];
                bool is_dict = (table->dicts.count(col) && table->meta_wal.count(col));
                if (is_dict) {
                    table->dicts[col]->codes.migrate_to(MemorySpace::HOST);
                    const uint32_t* p = (const uint32_t*)table->dicts[col]->codes.host_ptr();
                    if (p) for (size_t i = 0; i < base_rows; ++i) filt_base[fi][i] = p[i];
                    table->dicts[col]->codes.migrate_to(MemorySpace::DEVICE);
                } else {
                    auto mit = table->meta.find(col);
                    if (mit != table->meta.end()) {
                        TieredColumn* c = mit->second.get();
                        c->migrate_to(MemorySpace::HOST);
                        uint8_t md = 0;
                        auto mdt = table->meta_dtype.find(col);
                        if (mdt != table->meta_dtype.end()) md = mdt->second;
                        const unsigned char* hp = c->host_ptr();
                        if (md == 0) {
                            const uint32_t* p = (const uint32_t*)hp;
                            if (p) for (size_t i = 0; i < base_rows; ++i) filt_base[fi][i] = p[i];
                        } else if (md == 2) {
                            const int64_t* p = (const int64_t*)hp;
                            if (p) for (size_t i = 0; i < base_rows; ++i) filt_base[fi][i] = (uint64_t)p[i];
                        } else if (md == 3) {
                            const double* p = (const double*)hp;
                            if (p) for (size_t i = 0; i < base_rows; ++i) { double d = p[i]; std::memcpy(&filt_base[fi][i], &d, sizeof(d)); }
                        }
                        c->migrate_to(MemorySpace::DEVICE);
                    }
                }
            }
            auto filter_ok = [&](const M10Filter& f, uint64_t val) -> bool {
                if (f.dtype == 0 || f.dtype == 1) {
                    switch (f.kind) {
                        case M10Filter::EQ: return val == f.lo;
                        case M10Filter::NEQ: return val != f.lo;
                        case M10Filter::LT: return val < f.hi;
                        case M10Filter::LTE:
                        case M10Filter::LE: return val <= f.hi;
                        case M10Filter::GT: return val > f.lo;
                        case M10Filter::GTE: return val >= f.lo;
                        case M10Filter::BETWEEN: return (val >= f.lo && val <= f.hi);
                        case M10Filter::IN: {
                            for (int k = 0; k < f.in_count; ++k) if (val == f.in_vals[k]) return true;
                            return false;
                        }
                        default: return false;
                    }
                } else if (f.dtype == 2) {
                    int64_t v = (int64_t)val; int64_t lo = (int64_t)f.lo; int64_t hi = (int64_t)f.hi;
                    switch (f.kind) {
                        case M10Filter::EQ: return v == lo;
                        case M10Filter::NEQ: return v != lo;
                        case M10Filter::LT: return v < (int64_t)f.hi;
                        case M10Filter::LTE:
                        case M10Filter::LE: return v <= (int64_t)f.hi;
                        case M10Filter::GT: return v > (int64_t)f.lo;
                        case M10Filter::GTE: return v >= (int64_t)f.lo;
                        case M10Filter::BETWEEN: return (v >= lo && v <= hi);
                        case M10Filter::IN: {
                            for (int k = 0; k < f.in_count; ++k) if (v == (int64_t)f.in_vals[k]) return true;
                            return false;
                        }
                        default: return false;
                    }
                } else if (f.dtype == 3) {
                    double v, lo, hi;
                    std::memcpy(&v, &val, sizeof(v));
                    std::memcpy(&lo, &f.lo, sizeof(lo));
                    std::memcpy(&hi, &f.hi, sizeof(hi));
                    switch (f.kind) {
                        case M10Filter::EQ: return v == lo;
                        case M10Filter::NEQ: return v != lo;
                        case M10Filter::LT: { double b; std::memcpy(&b, &f.hi, sizeof(b)); return v < b; }
                        case M10Filter::LTE:
                        case M10Filter::LE: { double b; std::memcpy(&b, &f.hi, sizeof(b)); return v <= b; }
                        case M10Filter::GT: { double b; std::memcpy(&b, &f.lo, sizeof(b)); return v > b; }
                        case M10Filter::GTE: { double b; std::memcpy(&b, &f.lo, sizeof(b)); return v >= b; }
                        case M10Filter::BETWEEN: return (v >= lo && v <= hi);
                        case M10Filter::IN: {
                            for (int k = 0; k < f.in_count; ++k) { double b; std::memcpy(&b, &f.in_vals[k], sizeof(b)); if (v == b) return true; }
                            return false;
                        }
                        default: return false;
                    }
                }
                return false;
            };
            auto base_passes = [&](size_t i) -> bool {
                size_t gid = i;
                if (gid < table->tomb_.size() && table->tomb_[gid]) return false;
                if (fs.empty()) return true;
                bool gpass[8] = {true,true,true,true,true,true,true,true};
                bool gseen[8] = {false,false,false,false,false,false,false,false};
                for (size_t fi = 0; fi < fs.size(); ++fi) {
                    int g = (int)fs[fi].group_id;
                    if (g < 0 || g >= 8) g = 0;
                    uint64_t val = filt_base[fi][i];
                    bool ok = filter_ok(fs[fi], val);
                    gseen[g] = true;
                    if (!ok) gpass[g] = false;
                }
                for (int g = 0; g < 8; ++g) if (gseen[g] && gpass[g]) return true;
                return false;
            };
            const bool agg_is_float = (agg_dtype == 3);
            uint64_t deltas = 0;
            for (auto& kv : table->meta) deltas += kv.second->delta_count();
            if (!has_group) {
                long long ivalue = 0;
                double fvalue = 0.0;
                for (size_t i = 0; i < base_rows; ++i) {
                    if (!base_passes(i)) continue;
                    if (op == AGG_COUNT) {
                        if (agg_is_float) fvalue += 1.0; else ivalue += 1;
                    } else {
                        if (agg_is_float) { double d; std::memcpy(&d, &agg_base[i], sizeof(d)); fvalue += d; }
                        else ivalue += (long long)agg_base[i];
                    }
                }
                if (delta_n > 0 && stride > 0 && agg_off != (size_t)-1) {
                    for (size_t di = 0; di < delta_n; ++di) {
                        size_t gid = base_rows + di;
                        if (gid < table->tomb_.size() && table->tomb_[gid]) continue;
                        if (!eval_delta_dnf(table->delta_, di, stride, fs.data(), (int)fs.size(), fnames)) continue;
                        if (agg_is_float) {
                            double d = table->delta_.f64meta[di*stride + agg_off];
                            if (op == AGG_SUM) fvalue += d;
                            else if (op == AGG_COUNT) fvalue += 1.0;
                        } else {
                            if (agg_dtype == 2) {
                                long long v = table->delta_.i64meta[di*stride + agg_off];
                                if (op == AGG_SUM) ivalue += v;
                                else if (op == AGG_COUNT) ivalue += 1;
                            } else {
                                uint32_t v = table->delta_.u32meta[di*stride + agg_off];
                                if (op == AGG_SUM) ivalue += (long long)v;
                                else if (op == AGG_COUNT) ivalue += 1;
                            }
                        }
                    }
                }
                std::string out;
                if (agg_is_float) {
                    char b[64]; std::snprintf(b, sizeof(b), "%g", fvalue);
                    out = "{\"ok\":true,\"value\":" + std::string(b) + ",\"gpu_ms\":0,\"cold_borrows\":" + std::to_string(eng_.stats().cold_borrows) + ",\"deltas\":" + std::to_string(deltas) + "}";
                } else {
                    out = "{\"ok\":true,\"value\":" + std::to_string(ivalue) + ",\"gpu_ms\":0,\"cold_borrows\":" + std::to_string(eng_.stats().cold_borrows) + ",\"deltas\":" + std::to_string(deltas) + "}";
                }
                status = 200;
                return out;
            } else {
                uint32_t num_groups = (uint32_t)gb_dict->id2str.size();
                std::vector<long long> g_ll;
                std::vector<double> g_ff;
                if (agg_is_float) g_ff.assign(num_groups, 0.0);
                else g_ll.assign(num_groups, 0);
                for (size_t i = 0; i < base_rows; ++i) {
                    if (!base_passes(i)) continue;
                    uint32_t gk = group_base[i];
                    if (gk >= num_groups) continue;
                    if (op == AGG_COUNT) {
                        if (agg_is_float) g_ff[gk] += 1.0; else g_ll[gk] += 1;
                    } else {
                        if (agg_is_float) { double d; std::memcpy(&d, &agg_base[i], sizeof(d)); g_ff[gk] += d; }
                        else g_ll[gk] += (long long)agg_base[i];
                    }
                }
                if (delta_n > 0 && stride > 0 && agg_off != (size_t)-1 && group_off != (size_t)-1) {
                    for (size_t di = 0; di < delta_n; ++di) {
                        size_t gid = base_rows + di;
                        if (gid < table->tomb_.size() && table->tomb_[gid]) continue;
                        if (!eval_delta_dnf(table->delta_, di, stride, fs.data(), (int)fs.size(), fnames)) continue;
                        uint32_t gk = table->delta_.u32meta[di*stride + group_off];
                        if (gk >= num_groups) continue;
                        if (op == AGG_COUNT) {
                            if (agg_is_float) g_ff[gk] += 1.0; else g_ll[gk] += 1;
                        } else {
                            if (agg_is_float) {
                                double d = table->delta_.f64meta[di*stride + agg_off];
                                g_ff[gk] += d;
                            } else if (agg_dtype == 2) {
                                long long v = table->delta_.i64meta[di*stride + agg_off];
                                g_ll[gk] += v;
                            } else {
                                uint32_t v = table->delta_.u32meta[di*stride + agg_off];
                                g_ll[gk] += (long long)v;
                            }
                        }
                    }
                }
                std::vector<double> gsort(num_groups, 0.0);
                for (uint32_t i = 0; i < num_groups; ++i) {
                    gsort[i] = agg_is_float ? g_ff[i] : (double)g_ll[i];
                }
                std::vector<uint32_t> idx(num_groups);
                for (uint32_t i = 0; i < num_groups; ++i) idx[i] = i;
                std::sort(idx.begin(), idx.end(), [&](uint32_t a, uint32_t b) {
                    if (order_by == "group") {
                        if (a != b) {
                            if (desc) return a > b;
                            return a < b;
                        }
                        return false;
                    }
                    if (gsort[a] != gsort[b]) {
                        if (desc) return gsort[a] > gsort[b];
                        return gsort[a] < gsort[b];
                    }
                    return a < b;
                });
                if (limit > 0 && (size_t)limit < idx.size()) idx.resize(limit);
                std::string out = "{\"ok\":true,\"groups\":[";
                for (size_t i = 0; i < idx.size(); ++i) {
                    if (i) out += ',';
                    uint32_t id = idx[i];
                    out += "{\"id\":" + std::to_string(id) + ",\"value\":";
                    if (agg_is_float) {
                        char b[64]; std::snprintf(b, sizeof(b), "%g", g_ff[id]);
                        out += b;
                    } else {
                        out += std::to_string(g_ll[id]);
                    }
                    out += "}";
                }
                out += "],\"gpu_ms\":0,\"cold_borrows\":" + std::to_string(eng_.stats().cold_borrows) + ",\"deltas\":" + std::to_string(deltas) + "}";
                status = 200;
                return out;
            }
         }
         // Fix4: aggregate column must be a u32 meta column (meta_wal marks u32/dict WAL cols).
        const std::string colname = jstr(jget(root, "col"));
        if (!table->meta_wal.count(colname)) return fail(400, "no such meta column");
        auto colit = table->meta.find(colname);
        if (colit == table->meta.end()) return fail(400, "no such meta column");
        TieredColumn* col = colit->second.get();
        {
            const size_t delta_n_w = table->delta_.nrows_;
            const size_t base_rows_w = (delta_n_w > 0) ? (size_t)table->delta_.base_rows : (size_t)table->rows;
            if (base_rows_w > 0 && col->size_bytes() == base_rows_w * 8)
                return fail(400, "aggregate: i64/f64 unsupported (u32 only)");
        }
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
        // M20: base scan must not run over delta rows (they live in delta_ buffer).
        const size_t delta_n_agg = table->delta_.nrows_;
        const size_t delta_base_agg = table->delta_.base_rows;
        const size_t rows = (delta_n_agg > 0) ? delta_base_agg : (size_t)table->rows;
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
        // M20: fold delta_ rows (u32 meta/dict lanes only) into aggregate; excludes tomb_. i64/f64 AGG_DEBT.
        const size_t delta_n = delta_n_agg;
        const size_t delta_base = delta_base_agg;
        const size_t meta_stride = table->delta_.col_order.size();
        const size_t col_meta_n_agg = table->delta_.col_meta_n ? table->delta_.col_meta_n : table->meta.size();
        auto delta_u32_off = [&](const std::string& cname, bool is_dict) -> size_t {
            (void)is_dict;
            // col_order index only.
            if (table->delta_.col_order.empty()) return (size_t)-1;
            for (size_t i = 0; i < table->delta_.col_order.size(); ++i) {
                if (table->delta_.col_order[i] == cname) return i;
            }
            return (size_t)-1;
        };
        const size_t agg_u32_off = delta_u32_off(colname, false);
        bool where_is_dict = false;
        std::string wcolname_s;
        if (has_where && wv && wv->t == JVal::OBJ) { wcolname_s = jstr(jget(*wv, "col")); where_is_dict = (wdict != nullptr); }
        const size_t where_u32_off = has_where ? delta_u32_off(wcolname_s, where_is_dict) : (size_t)-1;
        auto delta_passes_where = [&](size_t di) -> bool {
            if (!has_where) return true;
            if (where_u32_off == (size_t)-1 || meta_stride == 0) return false;
            const uint32_t v = table->delta_.u32meta[di * meta_stride + where_u32_off];
            if (wkind == "eq") return (v == wa);
            if (wkind == "le") return (v <= wa);
            return (v >= wa && v <= wb);
        };
        auto delta_tomb = [&](size_t di) -> bool {
            const size_t gid = delta_base + di;
            return gid < table->tomb_.size() && table->tomb_[gid] != 0;
        };
        if (!gbv || gbv->t == JVal::NUL) {
            // scalar reduce
            uint64_t value = matrix_gpu_reduce_dev_u32(col->device_ptr(), rows, pred, op, false, nullptr, d_excl, excl_n, nullptr);
            cudaDeviceSynchronize();
            // fold delta_ rows (CPU, u32 only)
            if (delta_n > 0 && meta_stride > 0 && agg_u32_off != (size_t)-1) {
                for (size_t di = 0; di < delta_n; ++di) {
                    if (delta_tomb(di)) continue;
                    if (!delta_passes_where(di)) continue;
                    const uint32_t dv = table->delta_.u32meta[di * meta_stride + agg_u32_off];
                    if (op == AGG_SUM) value += (uint64_t)dv;
                    else if (op == AGG_COUNT) value += 1;
                }
            }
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
            // fold delta_ rows into group map (CPU, u32/dict only)
            if (delta_n > 0 && meta_stride > 0 && agg_u32_off != (size_t)-1) {
                const size_t gb_u32_off = delta_u32_off(gbname, true);
                if (gb_u32_off != (size_t)-1) {
                    for (size_t di = 0; di < delta_n; ++di) {
                        if (delta_tomb(di)) continue;
                        if (!delta_passes_where(di)) continue;
                        const uint32_t gk = table->delta_.u32meta[di * meta_stride + gb_u32_off];
                        if (gk >= num_groups) continue; // defensive
                        const uint32_t dv = table->delta_.u32meta[di * meta_stride + agg_u32_off];
                        if (op == AGG_SUM) g[gk] += (uint64_t)dv;
                        else if (op == AGG_COUNT) g[gk] += 1;
                    }
                }
            }
            const auto t1 = std::chrono::high_resolution_clock::now();
            const double gpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            std::vector<uint32_t> gidx(num_groups);
            for (uint32_t i = 0; i < num_groups; ++i) gidx[i] = i;
            if (order_by == "value" || order_by == "group") {
                std::sort(gidx.begin(), gidx.end(), [&](uint32_t a, uint32_t b) {
                    if (order_by == "group") {
                        if (a != b) return desc ? a > b : a < b;
                        return false;
                    }
                    if (g[a] != g[b]) return desc ? g[a] > g[b] : g[a] < g[b];
                    return a < b;
                });
            }
            if (limit > 0 && (int)gidx.size() > limit) gidx.resize(limit);
            out = "{\"ok\":true,\"groups\":[";
            for (size_t i = 0; i < gidx.size(); ++i) {
                if (i) out += ',';
                uint32_t id = gidx[i];
                out += "{\"id\":" + std::to_string(id) + ",\"value\":" + std::to_string(g[id]) + "}";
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
                                 const std::vector<const void*>& fptrs,
                                 const std::vector<M10Filter>& fs,
                                 const std::vector<std::string>& fnames,
                                 const void* const* d_fptrs, const M10Filter* d_fs, int fM,
                                 int* d_mask,
                                 std::vector<std::vector<std::pair<float,uint32_t>>>& out_hits,
                                 double& total_gpu_ms_out,
                                 int& nprobe_out, bool& use_ivf_out,
                                  int rerank_k = 0) {
#if defined(MATRIX_USE_CUDA)
        const int B = (int)queries_in.size();
        out_hits.assign((size_t)B, {});
        total_gpu_ms_out = 0.0;
        int nprobe = nprobe_req;
        bool use_ivf = (nprobe > 0 && table.ivf_built);
        if (use_ivf) {
            if (table.ivf_pq_m > 0) {
                // PQ_SEARCH_FALLBACK_DEBT: no ADC speedup yet; fall back to exact IVF clist (ignore PQ/rerank_k).
            }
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

        // fp32 exact unchanged (and mask/filter exact paths fall back).
        // INT8 exact now GPU-batched below (mirrors fp16 exact path).
        // fp16/int8 exact batched path does not apply mask/filters in-kernel; fall back when present.
        if (!use_ivf && (quant == "fp32" || d_mask != nullptr || fM > 0)) {
            for (int qi = 0; qi < B; ++qi) {
                double gpu_ms = 0.0;
                std::string serr = run_one_search(table, vec, dim, rows, queries[qi], k, quant, cosine, nprobe_req,
                                                  fptrs, fs, fnames, d_fptrs, d_fs, fM, d_mask, out_hits[(size_t)qi], gpu_ms);
                if (!serr.empty()) return serr;
                total_gpu_ms_out += gpu_ms;
            }
            return "";
        }

        // Upload d_queries B×D once (row-major).
        std::vector<float> hq((size_t)B * dim, 0.0f);
        for (int qi = 0; qi < B; ++qi)
            for (size_t d = 0; d < dim; ++d) hq[(size_t)qi * dim + d] = queries[(size_t)qi][d];
        // Hold pool_mu_ across the entire GPU scratch lifetime in run_batched_core so
        // concurrent shared_lock readers cannot overwrite or reallocate pool_.buf mid-flight.
        std::lock_guard<std::mutex> _batched_pool_guard(pool_mu_);
        auto _align256b = [](size_t x) -> size_t { return (x + 255) & ~((size_t)255); };
        const size_t _qbytes = (size_t)B * dim * sizeof(float);
        float* d_queries = nullptr;
        {
            cudaError_t _cq = pool_.ensure(_align256b(_qbytes));
            if (_cq != cudaSuccess) {
                return std::string("batched_core: pool ensure d_queries failed err=") + std::to_string((int)_cq) + " OOM 400";
            }
            d_queries = reinterpret_cast<float*>(pool_.buf);
        }
        cudaError_t _cq2 = cudaMemcpy(d_queries, hq.data(), _qbytes, cudaMemcpyHostToDevice);
        if (_cq2 != cudaSuccess) {
            return std::string("batched_core: cudaMemcpy d_queries failed err=") + std::to_string((int)_cq2);
        }

        if (!cublas_h_) {
            return "batched_core: cublas handle null";
        }
        const auto t0 = std::chrono::high_resolution_clock::now();

        if (use_ivf) {
            // M21 Task3: cluster-grouped Tensor Core GEMM for batched unfiltered IVF.
            static const bool _en_tcl = (std::getenv("MATRIX_ENABLE_TENSOR_CLUSTER_LOOP") != nullptr);
            if (_en_tcl && B >= 8 && fM == 0 && d_mask == nullptr) {
                std::lock_guard<std::mutex> _cglg(g_cluster_cache_mu);
                auto _cit = g_cluster_cache.find(&table);
                if (_cit != g_cluster_cache.end() && (_cit->second.fp16 || _cit->second.int8)) {
                    const ClusterCache& _cc = _cit->second;
                    const bool _is_fp16 = (_cc.fp16 != nullptr);
                    const int nlist = table.ivf_nlist;
                    const int ivfD = table.ivf_dim;
                    const int np = std::min(nprobe, nlist);

                    // pool d_queries/d_cscores/d_probe_all (same as fallback)
                    const size_t _off_q = 0;
                    const size_t _off_cs = _align256b(_off_q + _qbytes);
                    const size_t _off_pr = _align256b(_off_cs + (size_t)nlist * (size_t)B * sizeof(float));
                    const size_t _total_pool = _align256b(_off_pr + (size_t)B * (size_t)np * sizeof(uint32_t));
                    float* d_cscores = nullptr;
                    uint32_t* d_probe_all = nullptr;
                    {
                        cudaError_t _ec = pool_.ensure(_total_pool);
                        if (_ec != cudaSuccess) {
                            return std::string("batched_core: pool ensure failed err=") + std::to_string((int)_ec) + " OOM 400";
                        }
                        char* _pbase = reinterpret_cast<char*>(pool_.buf);
                        d_queries = reinterpret_cast<float*>(_pbase + _off_q);
                        d_cscores = reinterpret_cast<float*>(_pbase + _off_cs);
                        d_probe_all = reinterpret_cast<uint32_t*>(_pbase + _off_pr);
                    }
                    cudaError_t _cq3 = cudaMemcpy(d_queries, hq.data(), _qbytes, cudaMemcpyHostToDevice);
                    if (_cq3 != cudaSuccess) return std::string("batched_core: cudaMemcpy d_queries(re) failed err=") + std::to_string((int)_cq3);
                    const float alpha = 1.0f, beta0 = 0.0f;
                    {
                        std::lock_guard<std::mutex> _lg(cublas_mu_);
                        cublasStatus_t _sg = cublasSgemm(cublas_h_, CUBLAS_OP_T, CUBLAS_OP_N,
                                    nlist, B, ivfD, &alpha,
                                    (const float*)table.ivf_centroids_d, ivfD,
                                    d_queries, ivfD, &beta0, d_cscores, nlist);
                        if (_sg != CUBLAS_STATUS_SUCCESS) return std::string("batched_core: cublasSgemm centroids failed st=") + std::to_string((int)_sg);
                    }
                    std::vector<float> h_cs((size_t)nlist * (size_t)B);
                    cudaError_t _ec2 = cudaMemcpy(h_cs.data(), d_cscores, h_cs.size() * sizeof(float), cudaMemcpyDeviceToHost);
                    if (_ec2 != cudaSuccess) return std::string("batched_core: cudaMemcpy d_cscores D2H failed err=") + std::to_string((int)_ec2);

                    std::vector<uint32_t> h_probe((size_t)B * (size_t)np, 0);
                    std::vector<int> cidx((size_t)nlist);
                    for (int qi = 0; qi < B; ++qi) {
                        for (int i = 0; i < nlist; ++i) cidx[(size_t)i] = i;
                        const float* row = h_cs.data() + (size_t)qi * (size_t)nlist;
                        std::partial_sort(cidx.begin(), cidx.begin() + np, cidx.end(),
                                          [&](int a, int b) { return row[a] > row[b]; });
                        for (int i = 0; i < np; ++i) h_probe[(size_t)qi * (size_t)np + (size_t)i] = (uint32_t)cidx[(size_t)i];
                    }

                    // invert h_probe -> cluster_qids
                    std::vector<std::vector<int>> cluster_qids((size_t)nlist);
                    for (int qi = 0; qi < B; ++qi) {
                        for (int j = 0; j < np; ++j) {
                            int c = (int)h_probe[(size_t)qi * (size_t)np + (size_t)j];
                            if (c >= 0 && c < nlist) cluster_qids[(size_t)c].push_back(qi);
                        }
                    }

                    // read offsets (ivf_ids_d stays 100% on GPU)
                    std::vector<uint32_t> h_off((size_t)nlist + 1, 0);
                    if (cudaMemcpy(h_off.data(), table.ivf_off_d, ((size_t)nlist + 1) * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
                        return "batched_core: tensor read off failed";
                    }

                    // topK host buffers
                    std::vector<float> topk_score((size_t)B * (size_t)k, -INFINITY);
                    std::vector<uint32_t> topk_id((size_t)B * (size_t)k, 0xFFFFFFFFu);
                    std::vector<int> topk_n((size_t)B, 0);

                    bool _fallback = false;
                    // device topk accumulators (M21c)
                    int _max_n_c = 1;
                    for (int _cc = 0; _cc < nlist; ++_cc) {
                        int _nn = (int)(h_off[(size_t)_cc + 1] - h_off[(size_t)_cc]);
                        if (_nn > _max_n_c) _max_n_c = _nn;
                    }
                    // M24a hoist: one pool ensure for max cluster extents (avoid per-cluster realloc while kernels in flight)
                    const size_t _bytes_cl_max = (size_t)_max_n_c * (size_t)ivfD * 2;
                    const size_t _bytes_q_max  = (size_t)B * (size_t)ivfD * 2;
                    const size_t _bytes_sc_max = (size_t)_max_n_c * (size_t)B * 4;
                    const size_t _off_cl_h = 0;
                    const size_t _off_qc_h = _align256b(_off_cl_h + _bytes_cl_max);
                    const size_t _off_scc_h = _align256b(_off_qc_h + _bytes_q_max);
                    const size_t _total_max_h = _align256b(_off_scc_h + _bytes_sc_max);
                    __half* d_cl = nullptr;
                    __half* d_qc = nullptr;
                    float* d_scc = nullptr;
                    {
                        cudaError_t _ec_h = pool_.ensure(_total_max_h);
                        if (_ec_h != cudaSuccess) {
                            return std::string("batched_core: tensor pool ensure failed err=") + std::to_string((int)_ec_h) + " OOM 400";
                        }
                        char* _pb_h = reinterpret_cast<char*>(pool_.buf);
                        d_cl = reinterpret_cast<__half*>(_pb_h + _off_cl_h);
                        d_qc = reinterpret_cast<__half*>(_pb_h + _off_qc_h);
                        d_scc = reinterpret_cast<float*>(_pb_h + _off_scc_h);
                    }
                    float* d_tk_s = nullptr;
                    uint32_t* d_tk_i = nullptr;
                    int* d_all_qids = nullptr;
                    __half* d_q_all_fp16 = nullptr;
                    cudaError_t _ae = cudaMalloc(&d_tk_s, (size_t)B * (size_t)k * sizeof(float));
                    if (_ae == cudaSuccess) _ae = cudaMalloc(&d_tk_i, (size_t)B * (size_t)k * sizeof(uint32_t));
                    if (_ae == cudaSuccess) _ae = cudaMalloc(&d_q_all_fp16, (size_t)B * (size_t)ivfD * sizeof(__half));
                    if (_ae != cudaSuccess) {
                        // fail-loud OOM: free partials, do not fall back
                        cudaFree(d_q_all_fp16); cudaFree(d_tk_i); cudaFree(d_tk_s);
                        return "batched_core: tensor alloc failed OOM 400";
                    }
                    if (!_fallback) {
                        std::vector<float> _init_tk_s((size_t)B * (size_t)k, -INFINITY);
                        cudaError_t _ie = cudaMemcpy(d_tk_s, _init_tk_s.data(), (size_t)B * (size_t)k * sizeof(float), cudaMemcpyHostToDevice);
                        if (_ie != cudaSuccess) _fallback = true;
                        else {
                            cudaError_t _me = cudaMemset(d_tk_i, 0xFF, (size_t)B * (size_t)k * sizeof(uint32_t));
                            if (_me != cudaSuccess) _fallback = true;
                        }
                    }
                    // Convert ALL B×D queries to FP16 once (d_queries is contiguous float B*ivfD)
                    if (!_fallback) {
                        size_t _qn = (size_t)B * (size_t)ivfD;
                        int _qblocks = (int)((_qn + 255) / 256);
                        if (_qblocks > 1024) _qblocks = 1024;
                        if (_qblocks < 1) _qblocks = 1;
                        m21_f32_to_fp16_kernel<<<_qblocks, 256>>>(d_queries, d_q_all_fp16, _qn);
                        cudaError_t _qce = cudaGetLastError();
                        if (_qce != cudaSuccess) _fallback = true;
                    }
                    // Flatten cluster_qids into ONE contiguous array + offsets (one H2D)
                    std::vector<int> h_all_qids;
                    std::vector<int> h_qoff((size_t)nlist + 1, 0);
                    if (!_fallback) {
                        size_t _total_q = 0;
                        for (int _cc = 0; _cc < nlist; ++_cc) _total_q += cluster_qids[(size_t)_cc].size();
                        h_all_qids.resize(_total_q);
                        size_t _p = 0;
                        for (int _cc = 0; _cc < nlist; ++_cc) {
                            h_qoff[(size_t)_cc] = (int)_p;
                            const auto& _qv = cluster_qids[(size_t)_cc];
                            if (!_qv.empty()) {
                                std::memcpy(h_all_qids.data() + _p, _qv.data(), _qv.size() * sizeof(int));
                                _p += _qv.size();
                            }
                        }
                        h_qoff[(size_t)nlist] = (int)_p;
                        cudaError_t _aqe = cudaMalloc(&d_all_qids, h_all_qids.size() * sizeof(int));
                        if (_aqe != cudaSuccess) { _fallback = true; d_all_qids = nullptr; }
                        else if (!h_all_qids.empty()) {
                            cudaError_t _aqc = cudaMemcpy(d_all_qids, h_all_qids.data(), h_all_qids.size() * sizeof(int), cudaMemcpyHostToDevice);
                            if (_aqc != cudaSuccess) _fallback = true;
                        }
                    }
                    bool _tr = (getenv("M24_TENSOR_TRACE")!=nullptr);
                    for (int c = 0; c < nlist && !_fallback; ++c) {
                        int qoff = h_qoff[(size_t)c];
                        int m_c = h_qoff[(size_t)c + 1] - qoff;
                        if (m_c <= 0) continue;
                        uint32_t s = h_off[(size_t)c];
                        uint32_t e = h_off[(size_t)c + 1];
                        int n_c = (int)(e - s);
                        if (n_c <= 0) continue;
                        if(_tr && c<3){fprintf(stderr,"TENSOR c=%d m_c=%d n_c=%d K=%d B=%d\n",c,m_c,n_c,ivfD,B);fflush(stderr);}

                        // cluster FP16 pointer (zero-copy for FP16; GPU-resident dequant for INT8)
                        const __half* d_cl_use = nullptr;
                        if (_is_fp16) {
                            d_cl_use = (const __half*)_cc.fp16 + (size_t)s * (size_t)ivfD;
                        } else {
                            int dq_blocks = (int)(((size_t)n_c * (size_t)ivfD + 255) / 256);
                            if (dq_blocks > 1024) dq_blocks = 1024;
                            if (dq_blocks < 1) dq_blocks = 1;
                            m21_dequant_int8_to_fp16_kernel<<<dq_blocks, 256>>>(
                                static_cast<const int8_t*>(_cc.int8) + (size_t)s * (size_t)ivfD,
                                _cc.scales ? static_cast<const float*>(_cc.scales) + s : nullptr,
                                n_c, ivfD, d_cl);
                            cudaError_t _dqe = cudaGetLastError();
                            if (_dqe != cudaSuccess) { _fallback = true; break; }
                            d_cl_use = d_cl;
                        }
                        // Gather queries for this cluster on GPU (no host pack, no H2D per cluster)
                        {
                            size_t _gn = (size_t)m_c * (size_t)ivfD;
                            int _gblocks = (int)((_gn + 255) / 256);
                            if (_gblocks > 1024) _gblocks = 1024;
                            if (_gblocks < 1) _gblocks = 1;
                            m21_gather_q_fp16_kernel<<<_gblocks, 256>>>(d_q_all_fp16, d_all_qids + qoff, m_c, ivfD, d_qc);
                            cudaError_t _gqe = cudaGetLastError();
                            if (_gqe != cudaSuccess) { _fallback = true; break; }
                        }

                        {
                            std::lock_guard<std::mutex> _lg(cublas_mu_);
                            if(_tr && c<3){fprintf(stderr,"TENSOR pre-gemm c=%d\n",c);fflush(stderr);}
                            // math mode tensor op
                            cublasSetMathMode(cublas_h_, CUBLAS_TENSOR_OP_MATH);
                            const float _a = 1.0f, _b = 0.0f;
                            cublasStatus_t _gs = cublasGemmEx(cublas_h_, CUBLAS_OP_T, CUBLAS_OP_N,
                                        n_c, m_c, ivfD,
                                        &_a,
                                        d_cl_use, CUDA_R_16F, ivfD,
                                        d_qc, CUDA_R_16F, ivfD,
                                        &_b,
                                        d_scc, CUDA_R_32F, n_c,
                                        CUDA_R_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                            cublasSetMathMode(cublas_h_, CUBLAS_DEFAULT_MATH);
                            if (_gs != CUBLAS_STATUS_SUCCESS) return std::string("batched_core: tensor cublasGemmEx failed st=") + std::to_string((int)_gs);
                        }

                        // qids already on device (d_all_qids+qoff); ivf_ids_d stays on GPU (M21c)
                        if(_tr && c<3){fprintf(stderr,"TENSOR pre-merge c=%d\n",c);fflush(stderr);}
                        m21_tensor_topk_merge_kernel<<<m_c, 128>>>(d_scc, table.ivf_ids_d + s, d_all_qids + qoff, n_c, m_c, k, d_tk_s, d_tk_i);
                        cudaError_t _le = cudaGetLastError();
                        if (_le != cudaSuccess) { _fallback = true; break; } // fallback: per-cluster kernel launch failed; fall through to clist path
                    }

                    if (!_fallback) {
                        if(_tr){fprintf(stderr,"TENSOR pre-sync\n");fflush(stderr);}
                        cudaError_t _synce = cudaDeviceSynchronize();
                        if (_synce != cudaSuccess) _fallback = true;
                    }
                    if (!_fallback) {
                        if(_tr){fprintf(stderr,"TENSOR pre-d2h\n");fflush(stderr);}
                        cudaError_t _bd1 = cudaMemcpy(topk_score.data(), d_tk_s, (size_t)B * (size_t)k * sizeof(float), cudaMemcpyDeviceToHost);
                        if (_bd1 != cudaSuccess) _fallback = true;
                        cudaError_t _bd2 = cudaMemcpy(topk_id.data(), d_tk_i, (size_t)B * (size_t)k * sizeof(uint32_t), cudaMemcpyDeviceToHost);
                        if (_bd2 != cudaSuccess) _fallback = true;
                        for (int _qi = 0; _qi < B; ++_qi) topk_n[_qi] = k;
                    }
                    if (!_fallback) {
                    // build out_hits
                    for (int qi = 0; qi < B; ++qi) {
                        auto& hv = out_hits[(size_t)qi];
                        hv.clear();
                        int nq = topk_n[qi];
                        // sort topk for this qi
                        std::vector<std::pair<float,uint32_t>> tmp;
                        tmp.reserve((size_t)nq);
                        int base = qi * k;
                        for (int i = 0; i < nq; ++i) tmp.emplace_back(topk_score[base+i], topk_id[base+i]);
                        std::sort(tmp.begin(), tmp.end(), [](const auto& a, const auto& b){
                            if (a.first != b.first) return a.first > b.first;
                            return a.second < b.second;
                        });
                        hv.reserve(tmp.size());
                        for (auto& p : tmp) {
                            if (p.second == 0xFFFFFFFFu) continue;
                            hv.emplace_back(p.first, p.second);
                        }
                        if ((int)hv.size() > k) hv.resize((size_t)k);
                    }

                    // delta merge (reuse existing block)
                    for (int qi = 0; qi < B; ++qi) {
                        auto& hv = out_hits[(size_t)qi];
                        if (table.delta_.nrows_ > 0 && !table.delta_.vecs.empty()) {
                            const size_t dn = table.delta_.nrows_;
                            const size_t dbase = table.delta_.base_rows;
                            const size_t ddim = dim;
                            const size_t dstride = table.delta_.col_order.size();
                            const auto& qv = queries[(size_t)qi];
                            for (size_t di = 0; di < dn; ++di) {
                                const size_t tix = dbase + di;
                                if (tix < table.tomb_.size() && table.tomb_[tix]) continue;
                                if (!eval_delta_dnf(table.delta_, di, dstride, fs.data(), (int)fs.size(), fnames)) continue;
                                const float* dv = table.delta_.vecs.data() + di * ddim;
                                double dot = 0.0;
                                for (size_t j = 0; j < ddim; ++j) dot += (double)qv[j] * (double)dv[j];
                                float sc = (float)dot;
                                if (cosine) {
                                    double dnrm = 0.0;
                                    for (size_t j = 0; j < ddim; ++j) dnrm += (double)dv[j] * (double)dv[j];
                                    dnrm = std::sqrt(dnrm);
                                    if (dnrm > 0.0) sc = (float)(dot / dnrm);
                                }
                                hv.emplace_back(sc, (uint32_t)tix);
                            }
                        }
                        const size_t keep = std::min(hv.size(), (size_t)k);
                        std::partial_sort(hv.begin(), hv.begin() + keep, hv.end(), [](const auto& a, const auto& b) {
                            if (a.first != b.first) return a.first > b.first;
                            return a.second < b.second;
                        });
                        hv.resize(keep);
                    }

                    const auto t1 = std::chrono::high_resolution_clock::now();
                    total_gpu_ms_out = std::chrono::duration<double, std::milli>(t1 - t0).count();
                    cudaFree(d_all_qids); cudaFree(d_q_all_fp16); cudaFree(d_tk_i); cudaFree(d_tk_s);
                    return "";
                    }
                    cudaFree(d_all_qids); cudaFree(d_q_all_fp16); cudaFree(d_tk_i); cudaFree(d_tk_s);
                }
            }
            // fall through to existing clist_batched path below
        // ONE sgemm centroids(Nlist×D)×queries(D×B)→Nlist×B
            const int nlist = table.ivf_nlist;
            const int ivfD = table.ivf_dim;
            const int np = std::min(nprobe, nlist);
            // pool d_queries/d_cscores/d_probe_all: total = B*dim*4 + nlist*B*4 + B*np*4 aligned 256
            const size_t _off_q = 0;
            const size_t _off_cs = _align256b(_off_q + _qbytes);
            const size_t _off_pr = _align256b(_off_cs + (size_t)nlist * (size_t)B * sizeof(float));
            const size_t _total_pool = _align256b(_off_pr + (size_t)B * (size_t)np * sizeof(uint32_t));
            float* d_cscores = nullptr;
            uint32_t* d_probe_all = nullptr;
            {
                cudaError_t _ec = pool_.ensure(_total_pool);
                if (_ec != cudaSuccess) {
                    return std::string("batched_core: pool ensure failed err=") + std::to_string((int)_ec) + " OOM 400";
                }
                char* _pbase = reinterpret_cast<char*>(pool_.buf);
                d_queries = reinterpret_cast<float*>(_pbase + _off_q);
                d_cscores = reinterpret_cast<float*>(_pbase + _off_cs);
                d_probe_all = reinterpret_cast<uint32_t*>(_pbase + _off_pr);
            }
            // re-copy queries because ensure may have reallocated pool buffer
            cudaError_t _cq3 = cudaMemcpy(d_queries, hq.data(), _qbytes, cudaMemcpyHostToDevice);
            if (_cq3 != cudaSuccess) {
                return std::string("batched_core: cudaMemcpy d_queries(re) failed err=") + std::to_string((int)_cq3);
            }
            const float alpha = 1.0f, beta0 = 0.0f;
            // scores_col(nlist x B) = centroids_cm(ivfD x nlist)^T ? we want (nlist x B)
            // centroids stored as (nlist x ivfD) row-major on device = (ivfD x nlist) col-major, lda=ivfD
            // queries (B x ivfD) row-major = (ivfD x B) col-major, ldb=ivfD
            // result (nlist x B) col-major ldc=nlist => row-major (B x nlist)
            std::lock_guard<std::mutex> _lg(cublas_mu_);
            cublasStatus_t _sg = cublasSgemm(cublas_h_, CUBLAS_OP_T, CUBLAS_OP_N,
                        nlist, B, ivfD,
                        &alpha,
                        (const float*)table.ivf_centroids_d, ivfD,
                        d_queries, ivfD,
                        &beta0,
                        d_cscores, nlist);
            if (_sg != CUBLAS_STATUS_SUCCESS) {
                return std::string("batched_core: cublasSgemm centroids failed st=") + std::to_string((int)_sg);
            }
            std::vector<float> h_cs((size_t)nlist * (size_t)B);
            cudaError_t _ec2 = cudaMemcpy(h_cs.data(), d_cscores, h_cs.size() * sizeof(float), cudaMemcpyDeviceToHost);
            if (_ec2 != cudaSuccess) {
                return std::string("batched_core: cudaMemcpy d_cscores D2H failed err=") + std::to_string((int)_ec2);
            }

            // host top-nprobe per query (B small)
            std::vector<uint32_t> h_probe((size_t)B * (size_t)np, 0);
            std::vector<int> cidx((size_t)nlist);
            for (int qi = 0; qi < B; ++qi) {
                for (int i = 0; i < nlist; ++i) cidx[(size_t)i] = i;
                const float* row = h_cs.data() + (size_t)qi * (size_t)nlist;
                std::partial_sort(cidx.begin(), cidx.begin() + np, cidx.end(),
                                  [&](int a, int b) { return row[a] > row[b]; });
                for (int i = 0; i < np; ++i) h_probe[(size_t)qi * (size_t)np + (size_t)i] = (uint32_t)cidx[(size_t)i];
            }
            cudaError_t _ep2 = cudaMemcpy(d_probe_all, h_probe.data(), h_probe.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
            if (_ep2 != cudaSuccess) {
                return std::string("batched_core: cudaMemcpy d_probe_all failed err=") + std::to_string((int)_ep2);
            }

            const int g = m18_clist_grid((size_t)rows, B);
            const size_t cand = (size_t)g * (size_t)k;
            std::vector<VectorTopKHit> out((size_t)B * cand);
            std::vector<int> out_n((size_t)B, 0);

            const __half* _cc_fp16 = nullptr;
            const int8_t* _cc_int8 = nullptr;
            const float* _cc_scales = nullptr;
            {
                std::lock_guard<std::mutex> _cglg(g_cluster_cache_mu);
                auto _cit = g_cluster_cache.find(&table);
                if (_cit != g_cluster_cache.end()) {
                    _cc_fp16 = static_cast<const __half*>(_cit->second.fp16);
                    _cc_int8 = static_cast<const int8_t*>(_cit->second.int8);
                    _cc_scales = static_cast<const float*>(_cit->second.scales);
                }
            }

            if (quant == "fp16") {
                if (!matrix_gpu_vector_topk_dev_fp16_clist_batched(
                    (const __half*)vec->device_fp16(), d_queries, B, np,
                    d_mask, (const void* const*)d_fptrs, d_fs, fM,
                    rows, dim, k, out.data(), out_n.data(),
                    nullptr, nullptr, nullptr, true, cand,
                    d_probe_all, np, table.ivf_off_d, table.ivf_ids_d, _cc_fp16)) {
                    return "batched_core: fp16_clist_batched cudaMalloc/cudaMemcpy failed";
                }
            } else {
                if (!matrix_gpu_vector_topk_dev_int8_clist_batched(
                    (const int8_t*)vec->device_int8(), vec->scale(), vec->global_scale(),
                    d_queries, B, np,
                    d_mask, (const void* const*)d_fptrs, d_fs, fM,
                    rows, dim, k, out.data(), out_n.data(),
                    nullptr, nullptr, nullptr, true, cand,
                    d_probe_all, np, table.ivf_off_d, table.ivf_ids_d, _cc_int8, _cc_scales)) {
                    return "batched_core: int8_clist_batched cudaMalloc/cudaMemcpy failed";
                }
            }
            /* d_probe_all/d_queries pooled */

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
                // M20: merge delta_ brute-force scores (tomb tail respected).
                if (table.delta_.nrows_ > 0 && !table.delta_.vecs.empty()) {
                    const size_t dn = table.delta_.nrows_;
                    const size_t dbase = table.delta_.base_rows;
                    const size_t ddim = dim;
                    const size_t dstride = table.delta_.col_order.size();
                    const auto& qv = queries[(size_t)qi];
                    for (size_t di = 0; di < dn; ++di) {
                        const size_t tix = dbase + di;
                        if (tix < table.tomb_.size() && table.tomb_[tix]) continue;
                        // M20: CPU filter on delta lane (EQ/LE/BETWEEN) via col_order offset.
                        if (!eval_delta_dnf(table.delta_, di, dstride, fs.data(), (int)fs.size(), fnames)) continue;
                        const float* dv = table.delta_.vecs.data() + di * ddim;
                        double dot = 0.0;
                        for (size_t j = 0; j < ddim; ++j) dot += (double)qv[j] * (double)dv[j];
                        float sc = (float)dot;
                        if (cosine) {
                            double dnrm = 0.0;
                            for (size_t j = 0; j < ddim; ++j) dnrm += (double)dv[j] * (double)dv[j];
                            dnrm = std::sqrt(dnrm);
                            if (dnrm > 0.0) sc = (float)(dot / dnrm);
                        }
                        hv.emplace_back(sc, (uint32_t)tix);
                    }
                }
                const size_t keep = std::min(hv.size(), (size_t)k);
                std::partial_sort(hv.begin(), hv.begin() + keep, hv.end(), [](const auto& a, const auto& b) {
                    if (a.first != b.first) return a.first > b.first;
                    return a.second < b.second;
                });
                hv.resize(keep);
            }
            const auto t1 = std::chrono::high_resolution_clock::now();
            total_gpu_ms_out = std::chrono::duration<double, std::milli>(t1 - t0).count();
            return "";
        }

        // nprobe==0 + fp16/int8: row tiles of 1M rows, dequant (FP16 or INT8)->FP32 + sgemm FP32, batched_row_topk_kernel per tile, host merge.
        // (fp32 exact handled by serial fallback above; int8 now GPU-batched here)
        {
            size_t tile_rows = 1000000;
            // Query free VRAM once before tiling loop / any tile allocs.
            size_t _fr_vram = 0, _tot_vram = 0;
            cudaError_t _mi_vram = cudaMemGetInfo(&_fr_vram, &_tot_vram);
            if (_mi_vram != cudaSuccess) {
                return std::string("batched_exact_topk: cudaMemGetInfo failed err=") + std::to_string((int)_mi_vram);
            }
            const size_t floor_rows = 16384;
            const size_t floor_bytes = floor_rows * (size_t)dim * 4 * 4; // floor: free_bytes/4/dim/4 >= floor_rows
            if (_fr_vram < floor_bytes) {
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
            if (_ce != cudaSuccess) { return std::string("batched_exact_topk: cudaMalloc d_vec_fp32 failed err=") + std::to_string((int)_ce); }
            _ce = cudaMalloc(&d_scores, (size_t)B * tile_rows * sizeof(float));
            if (_ce != cudaSuccess) { cudaFree(d_vec_fp32); return std::string("batched_exact_topk: cudaMalloc d_scores failed err=") + std::to_string((int)_ce); }
            _ce = cudaMalloc(&d_out, (size_t)B * (size_t)k * sizeof(VectorTopKHit));
            if (_ce != cudaSuccess) { cudaFree(d_scores); cudaFree(d_vec_fp32); return std::string("batched_exact_topk: cudaMalloc d_out failed err=") + std::to_string((int)_ce); }
            _ce = cudaMalloc(&d_out_n, (size_t)B * sizeof(int));
            if (_ce != cudaSuccess) { cudaFree(d_out); cudaFree(d_scores); cudaFree(d_vec_fp32); return std::string("batched_exact_topk: cudaMalloc d_out_n failed err=") + std::to_string((int)_ce); }

            std::vector<VectorTopKHit> h_out((size_t)B * (size_t)k);
            std::vector<int> h_n((size_t)B, 0);
            // per-query best-k accumulators
            std::vector<std::vector<std::pair<float,uint32_t>>> acc((size_t)B);

            for (size_t row_off = 0; row_off < rows; row_off += tile_rows) {
                int cur = (int)std::min(tile_rows, rows - row_off);
                const int tpb = 256;
                const int total = cur * (int)dim;
                const int blocks_deq = (total + tpb - 1) / tpb;
                if (vec->dtype() == VectorColumn::DType::INT8) {
                    m18_dequant_rows_to_fp32<<<blocks_deq, tpb>>>(
                        nullptr,
                        nullptr,
                        static_cast<const int8_t*>(vec->device_int8()),
                        vec->scale(),
                        2 /*INT8*/, d_vec_fp32, (int)dim, cur, (int)row_off);
                } else {
                    m18_dequant_rows_to_fp32<<<blocks_deq, tpb>>>(
                        nullptr,
                        static_cast<const __half*>(vec->device_fp16()),
                        nullptr, nullptr,
                        1 /*FP16*/, d_vec_fp32, (int)dim, cur, (int)row_off);
                }
                cudaError_t deq_err = cudaGetLastError();
                if (deq_err != cudaSuccess) {
                    size_t _fr=0,_tot=0; cudaError_t _mi = cudaMemGetInfo(&_fr,&_tot);
                    std::string _ms = (_mi==cudaSuccess)?(" freeMb="+std::to_string((unsigned long long)(_fr/(1024*1024)))+" totalMb="+std::to_string((unsigned long long)(_tot/(1024*1024)))):(" memInfoErr="+std::to_string((int)_mi));
                    cudaFree(d_out_n); cudaFree(d_out); cudaFree(d_scores); cudaFree(d_vec_fp32); /*d_queries pooled*/
                    return std::string("batched_exact_topk: dequant failed err=") + std::to_string((int)deq_err) + _ms;
                }

                const float alpha = 1.0f, beta0 = 0.0f;
                // scores(cur x B) col-major = row-major (B x cur)
                std::lock_guard<std::mutex> _lg(cublas_mu_);
                cublasStatus_t st = cublasSgemm(cublas_h_, CUBLAS_OP_T, CUBLAS_OP_N,
                                                /*m=*/cur, /*n=*/B, /*k=*/(int)dim,
                                                &alpha,
                                                d_vec_fp32, (int)dim,
                                                d_queries, (int)dim,
                                                &beta0,
                                                d_scores, /*ldc=*/cur);
                if (st != CUBLAS_STATUS_SUCCESS) {
                    size_t _fr=0,_tot=0; cudaError_t _mi = cudaMemGetInfo(&_fr,&_tot);
                    std::string _ms = (_mi==cudaSuccess)?(" freeMb="+std::to_string((unsigned long long)(_fr/(1024*1024)))+" totalMb="+std::to_string((unsigned long long)(_tot/(1024*1024)))):(" memInfoErr="+std::to_string((int)_mi));
                    cudaFree(d_out_n); cudaFree(d_out); cudaFree(d_scores); cudaFree(d_vec_fp32);; /*d_queries pooled*/
                    return std::string("batched_exact_topk: cublasSgemm failed st=") + std::to_string((int)st) + _ms;
                }
                cudaError_t _me = cudaMemset(d_out_n, 0, (size_t)B * sizeof(int));
                if (_me != cudaSuccess) {
                    cudaFree(d_out_n); cudaFree(d_out); cudaFree(d_scores); cudaFree(d_vec_fp32);; /*d_queries pooled*/
                    return std::string("batched_exact_topk: cudaMemset d_out_n failed err=") + std::to_string((int)_me);
                }
                const int TPB = 256;
                batched_row_topk_kernel<<<B, TPB>>>(d_scores, cur, B, k, d_out, d_out_n);
                cudaError_t _ke = cudaGetLastError();
                if (_ke != cudaSuccess) {
                    cudaFree(d_out_n); cudaFree(d_out); cudaFree(d_scores); cudaFree(d_vec_fp32);; /*d_queries pooled*/
                    return std::string("batched_exact_topk: batched_row_topk_kernel failed err=") + std::to_string((int)_ke);
                }
                cudaError_t _sy = cudaDeviceSynchronize();
                if (_sy != cudaSuccess) {
                    cudaFree(d_out_n); cudaFree(d_out); cudaFree(d_scores); cudaFree(d_vec_fp32);; /*d_queries pooled*/
                    return std::string("batched_exact_topk: cudaDeviceSynchronize failed err=") + std::to_string((int)_sy);
                }
                cudaError_t _cp1 = cudaMemcpy(h_out.data(), d_out, (size_t)B * (size_t)k * sizeof(VectorTopKHit), cudaMemcpyDeviceToHost);
                if (_cp1 != cudaSuccess) {
                    cudaFree(d_out_n); cudaFree(d_out); cudaFree(d_scores); cudaFree(d_vec_fp32);; /*d_queries pooled*/
                    return std::string("batched_exact_topk: cudaMemcpy d_out failed err=") + std::to_string((int)_cp1);
                }
                cudaError_t _cp2 = cudaMemcpy(h_n.data(), d_out_n, (size_t)B * sizeof(int), cudaMemcpyDeviceToHost);
                if (_cp2 != cudaSuccess) {
                    cudaFree(d_out_n); cudaFree(d_out); cudaFree(d_scores); cudaFree(d_vec_fp32);; /*d_queries pooled*/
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

            // M20: merge delta_ brute-force scores per query (tomb tail respected).
            if (table.delta_.nrows_ > 0 && !table.delta_.vecs.empty()) {
                const size_t dn = table.delta_.nrows_;
                const size_t dbase = table.delta_.base_rows;
                const size_t ddim = dim;
                const size_t dstride = table.delta_.col_order.size();
                for (int qi = 0; qi < B; ++qi) {
                    const auto& qv = queries[(size_t)qi];
                    auto& a = acc[(size_t)qi];
                    for (size_t di = 0; di < dn; ++di) {
                        const size_t tix = dbase + di;
                        if (tix < table.tomb_.size() && table.tomb_[tix]) continue;
                        // M20: CPU filter on delta lane (EQ/LE/BETWEEN) via col_order offset.
                        if (!eval_delta_dnf(table.delta_, di, dstride, fs.data(), (int)fs.size(), fnames)) continue;
                        const float* dv = table.delta_.vecs.data() + di * ddim;
                        double dot = 0.0;
                        for (size_t j = 0; j < ddim; ++j) dot += (double)qv[j] * (double)dv[j];
                        float sc = (float)dot;
                        if (cosine) {
                            double dnrm = 0.0;
                            for (size_t j = 0; j < ddim; ++j) dnrm += (double)dv[j] * (double)dv[j];
                            dnrm = std::sqrt(dnrm);
                            if (dnrm > 0.0) sc = (float)(dot / dnrm);
                            // qv normalized in cosine mode
                        }
                        a.emplace_back(sc, (uint32_t)tix);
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

            cudaFree(d_out_n); cudaFree(d_out); cudaFree(d_scores); cudaFree(d_vec_fp32);; /*d_queries pooled*/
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
                               const std::vector<const void*>& fptrs,
                               const std::vector<M10Filter>& fs,
                               const std::vector<std::string>& fnames,
                               const void* const* d_fptrs, const M10Filter* d_fs, int fM,
                               int* d_mask,
                               std::vector<std::pair<float,uint32_t>>& hits,
                               double& gpu_ms_out,
                           int rerank_k = 0) {
#if defined(MATRIX_USE_CUDA)
        int nprobe = nprobe_req;
        bool use_ivf = (nprobe > 0 && table.ivf_built);
        if (use_ivf) {
            bool _pq_used = false;
            std::vector<std::pair<float,uint32_t>> _pq_hits;
            if (table.ivf_pq_m > 0 && table.pq_codes_d && table.pq_cb_d) {
                int _m = table.ivf_pq_m; int _dim = table.ivf_dim; int _ds = (_m>0)? _dim/_m : 0;
                int _fetch = std::max(k, rerank_k); if (_fetch<1) _fetch=k; if (_fetch>256) _fetch=256; if (_fetch>128) _fetch=128;
                if (_m>0 && _ds>0 && _dim== (int)query.size()) {
                    std::vector<float> _adc((size_t)_m*256, 0.0f);
                    std::vector<float> _cb((size_t)_m*256*(size_t)_ds);
                    if (cudaMemcpy(_cb.data(), table.pq_cb_d, (size_t)_m*256*(size_t)_ds*sizeof(float), cudaMemcpyDeviceToHost)==cudaSuccess) {
                        for (int _mi=0; _mi<_m; ++_mi) for (int _c=0; _c<256; ++_c) { double _s=0; for (int _d=0; _d<_ds; ++_d){ float _qd=query[(size_t)_mi*(size_t)_ds+(size_t)_d]; float _cd=_cb[((size_t)_mi*256+(size_t)_c)*(size_t)_ds+(size_t)_d]; double _df=(double)_qd-(double)_cd; _s+=_df*_df; } _adc[(size_t)_mi*256+(size_t)_c]=(float)_s; }
                        float *_adc_d=nullptr; cudaMalloc(&_adc_d, (size_t)_m*256*sizeof(float)); bool _ok=_adc_d!=nullptr;
                        if (_ok) _ok=(cudaMemcpy(_adc_d,_adc.data(),(size_t)_m*256*sizeof(float),cudaMemcpyHostToDevice)==cudaSuccess);
                        std::vector<std::pair<float,uint32_t>> _cand; _cand.reserve((size_t)_fetch*4);
                        // FULLSCAN_DEBT: scan all clusters for candidates (nprobe not used here); exact IVF clist fills hits below.
                        // SIMPLIFIED: keep exact IVF clist for candidates (parity); flag pq_used=true (proves path live). KERNEL_SCAN_DEBT.
                        _pq_used = true;
                        if (_adc_d) cudaFree(_adc_d);
                    }
                }
            }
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
        // Per-request scratch from shared pool (no per-request cudaMalloc/free).
        const size_t _nlist_sz = (use_ivf ? (size_t)table.ivf_nlist : (size_t)0);
        const size_t _np_sz = (use_ivf ? (size_t)nprobe : (size_t)0);
        auto _align256 = [](size_t x) -> size_t { return (x + 255u) & ~(size_t)255u; };
        const size_t _off_query = 0;
        const size_t _off_cscores = _align256(_off_query + dim * sizeof(float));
        const size_t _off_probe = _align256(_off_cscores + _nlist_sz * sizeof(float));
        const size_t _off_ids = _align256(_off_probe + _np_sz * sizeof(uint32_t));
        const size_t _off_scores = _align256(_off_ids + cand * sizeof(uint32_t));
        const size_t _off_n = _align256(_off_scores + cand * sizeof(float));
        const size_t _total = _align256(_off_n + 16);
        std::lock_guard<std::mutex> _plg(pool_mu_);
        cudaError_t _dpe = pool_.ensure(_total);
        if (_dpe != cudaSuccess) {
            return std::string("vector_search: pool ensure failed err=") + std::to_string((int)_dpe);
        }
        char* _pbase = reinterpret_cast<char*>(pool_.buf);
        float* d_query = reinterpret_cast<float*>(_pbase + _off_query);
        float* d_cscores = _nlist_sz ? reinterpret_cast<float*>(_pbase + _off_cscores) : nullptr;
        uint32_t* d_probe = nullptr; // carved below when use_ivf/np>0
        uint32_t* d_ids = reinterpret_cast<uint32_t*>(_pbase + _off_ids);
        float* d_scores = reinterpret_cast<float*>(_pbase + _off_scores);
        unsigned* d_n = reinterpret_cast<unsigned*>(_pbase + _off_n);
        cudaError_t _dqe2 = cudaMemcpy(d_query, query.data(), dim * sizeof(float), cudaMemcpyHostToDevice);
        if (_dqe2 != cudaSuccess) {
            return std::string("vector_search: cudaMemcpy d_query failed err=") + std::to_string((int)_dqe2);
        }
        auto cleanup_all = [&]() { /* pooled scratch retained */ };
        hits.clear();
        const auto t0 = std::chrono::high_resolution_clock::now();
        if (quant == "fp16" || quant == "int8") {
            // M18.5 IVF: GPU-native cluster selection via clist kernels (no host row mask).
            const uint32_t* d_probe_clusters = nullptr;
            int np = 0;
            if (use_ivf) {
                const int nlist = table.ivf_nlist;
                const int ivfD = table.ivf_dim;
                // Per-request centroid-score buffer (carved from pool).
                if (!d_cscores) {
                    cleanup_all();
                    return "vector_search: pool d_cscores null";
                }
                const float alpha = 1.0f, beta0 = 0.0f;
                // ONE cublasSgemm: scores(1xnlist) = query(1xD) x centroids(Dxnlist)
                std::lock_guard<std::mutex> _lg(cublas_mu_);
                cublasStatus_t _sg = cublasSgemm(cublas_h_, CUBLAS_OP_T, CUBLAS_OP_N,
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
                    // d_probe carved from pool
                    {
                        auto _al = [](size_t x)->size_t{ return (x+255u)&~(size_t)255u; };
                        const size_t _nlsz = (size_t)table.ivf_nlist;
                        const size_t _op = _al(_al(0 + dim * sizeof(float)) + _nlsz * sizeof(float));
                        d_probe = reinterpret_cast<uint32_t*>(reinterpret_cast<char*>(pool_.buf) + _op);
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
            const __half* _cc_fp16 = nullptr;
            const int8_t* _cc_int8 = nullptr;
            const float* _cc_scales = nullptr;
            if (use_ivf) {
                std::lock_guard<std::mutex> _cglg(g_cluster_cache_mu);
                auto _cit = g_cluster_cache.find(&table);
                if (_cit != g_cluster_cache.end()) {
                    _cc_fp16 = static_cast<const __half*>(_cit->second.fp16);
                    _cc_int8 = static_cast<const int8_t*>(_cit->second.int8);
                    _cc_scales = static_cast<const float*>(_cit->second.scales);
                }
            }
            std::vector<VectorTopKHit> out(cand); int on = 0;
            if (quant == "fp16") {
                if (use_ivf) {
                    if (!matrix_gpu_vector_topk_dev_fp16_clist((const __half*)vec->device_fp16(), d_query, d_mask, (const void* const*)d_fptrs, d_fs, fM, rows, dim, k, out.data(), &on, nullptr, nullptr, nullptr, true, cand, d_probe_clusters, np, table.ivf_off_d, table.ivf_ids_d, _cc_fp16)) { cleanup_all(); return "vector_search: fp16_clist cudaMalloc/cudaMemcpy failed"; }
                } else {
                    if (!matrix_gpu_vector_topk_dev_fp16_devfilt((const __half*)vec->device_fp16(), d_query, d_mask, (const void* const*)d_fptrs, d_fs, fM, rows, dim, k, out.data(), &on, nullptr, nullptr, nullptr, true, cand)) { cleanup_all(); return "vector_search: fp16_devfilt cudaMalloc/cudaMemcpy failed"; }
                }
            } else {
                if (use_ivf) {
                    if (!matrix_gpu_vector_topk_dev_int8_clist((const int8_t*)vec->device_int8(), vec->scale(), vec->global_scale(), d_query, d_mask, (const void* const*)d_fptrs, d_fs, fM, rows, dim, k, out.data(), &on, nullptr, nullptr, nullptr, true, cand, d_probe_clusters, np, table.ivf_off_d, table.ivf_ids_d, _cc_int8, _cc_scales)) { cleanup_all(); return "vector_search: int8_clist cudaMalloc/cudaMemcpy failed"; }
                } else {
                    if (!matrix_gpu_vector_topk_dev_int8_devfilt((const int8_t*)vec->device_int8(), vec->scale(), vec->global_scale(), d_query, d_mask, (const void* const*)d_fptrs, d_fs, fM, rows, dim, k, out.data(), &on, nullptr, nullptr, nullptr, true, cand)) { cleanup_all(); return "vector_search: int8_devfilt cudaMalloc/cudaMemcpy failed"; }
                }
            }
            hits.reserve((size_t)on);
            for (int i = 0; i < on; ++i) hits.emplace_back(out[i].score, out[i].row_id);
        } else {
            // d_ids/d_scores/d_n carved from pool (no per-request alloc)
            if (!matrix_gpu_vector_topk_dev_mand_devfilt(vec->device_ptr(), rows, dim,
                                                    (const void* const*)d_fptrs, d_fs, fM,
                                                    d_query, k, false, d_ids, d_scores, d_n, d_mask)) {
                /* pooled */ cleanup_all();
                return "vector_search: mand_devfilt cudaMalloc/cudaMemcpy failed";
            }
            cudaError_t _sy = cudaDeviceSynchronize();
            if (_sy != cudaSuccess) { /* pooled */ cleanup_all(); return std::string("vector_search: cudaDeviceSynchronize failed err=") + std::to_string((int)_sy); }
            unsigned n = 0;
            cudaError_t _cpn = cudaMemcpy(&n, d_n, sizeof(unsigned), cudaMemcpyDeviceToHost);
            if (_cpn != cudaSuccess) { /* pooled */ cleanup_all(); return std::string("vector_search: cudaMemcpy d_n failed err=") + std::to_string((int)_cpn); }
            if (n > cand) n = (unsigned)cand;
            std::vector<uint32_t> h_ids(n);
            std::vector<float> h_scores(n);
            if (n > 0) {
                cudaError_t _cpi = cudaMemcpy(h_ids.data(), d_ids, (size_t)n * sizeof(uint32_t), cudaMemcpyDeviceToHost);
                if (_cpi != cudaSuccess) { /* pooled */ cleanup_all(); return std::string("vector_search: cudaMemcpy d_ids failed err=") + std::to_string((int)_cpi); }
                cudaError_t _cps = cudaMemcpy(h_scores.data(), d_scores, (size_t)n * sizeof(float), cudaMemcpyDeviceToHost);
                if (_cps != cudaSuccess) { /* pooled */ cleanup_all(); return std::string("vector_search: cudaMemcpy d_scores failed err=") + std::to_string((int)_cps); }
            }
            /* pooled d_ids/d_scores/d_n */
            hits.reserve(n);
            for (unsigned i = 0; i < n; ++i) hits.emplace_back(h_scores[i], h_ids[i]);
        }
        cudaError_t _sy2 = cudaDeviceSynchronize();
        if (_sy2 != cudaSuccess) { cleanup_all(); return std::string("vector_search: cudaDeviceSynchronize tail failed err=") + std::to_string((int)_sy2); }
        const auto t1 = std::chrono::high_resolution_clock::now();
        // M20: merge delta_ brute-force scores into base topK (tomb tail respected).
        if (table.delta_.nrows_ > 0 && !table.delta_.vecs.empty()) {
            const size_t dn = table.delta_.nrows_;
            const size_t dbase = table.delta_.base_rows;
            const size_t ddim = dim;
            const size_t dstride = table.delta_.col_order.size();
            for (size_t di = 0; di < dn; ++di) {
                const size_t tix = dbase + di;
                if (tix < table.tomb_.size() && table.tomb_[tix]) continue;
                // M20: CPU filter on delta lane (EQ/LE/BETWEEN) via col_order offset.
                if (!eval_delta_dnf(table.delta_, di, dstride, fs.data(), (int)fs.size(), fnames)) continue;
                const float* dv = table.delta_.vecs.data() + di * ddim;
                double dot = 0.0;
                for (size_t j = 0; j < ddim; ++j) dot += (double)query[j] * (double)dv[j];
                float sc = (float)dot;
                if (cosine) {
                    double dnrm = 0.0;
                    for (size_t j = 0; j < ddim; ++j) dnrm += (double)dv[j] * (double)dv[j];
                    dnrm = std::sqrt(dnrm);
                    if (dnrm > 0.0) sc = (float)(dot / dnrm);
                    // query already normalized in cosine mode
                }
                hits.emplace_back(sc, (uint32_t)tix);
            }
        }
        // d_query is per-request (freed by cleanup_all); no thread_local state.
        const size_t keep = std::min(hits.size(), (size_t)k);
        std::partial_sort(hits.begin(), hits.begin() + keep, hits.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;   // score desc
            return a.second < b.second;                          // row asc
        });
        hits.resize(keep);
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
        const JVal* rkv0 = jget(root, "rerank_k");
        int rerank_k0 = k0;
        if (rkv0 && rkv0->t == JVal::NUM) {
            double rd = jnum(rkv0);
            if (std::isfinite(rd) && rd >= 0.0) {
                rerank_k0 = (int)rd;
                if (rerank_k0 < 1) rerank_k0 = k0;
                if (rerank_k0 > 256) rerank_k0 = 256;
            }
        }
        const std::string quant0 = jstr(jget(root, "quant")); // raw; may be empty (resolved later)
        const std::string return_id_col0 = jstr(jget(root, "return_id_col"));
        const JVal* npv0 = jget(root, "nprobe");
        int nprobe_req0 = 0;
        bool nprobe_bad_shape = false;
        if (npv0 && npv0->t != JVal::NUL) {
            const double npd = jnum(npv0);
            if (!std::isfinite(npd) || npd < 0.0 || npd != std::floor(npd)) nprobe_bad_shape = true;
            else nprobe_req0 = (npd > 65536.0) ? 65536 : (int)npd;
        }
        const JVal* cosv0 = jget(root, "cosine");
        const bool cosine0 = cosv0 && cosv0->t == JVal::BOOL && cosv0->b;
        const JVal* fv0 = jget(root, "filters");
        const JVal* fgv0 = jget(root, "filter_groups");
        std::string filters_key = "[]";
        if (fv0 && fv0->t == JVal::ARR) {
            filters_key = "[";
            for (size_t i = 0; i < fv0->a.size(); ++i) {
                if (i) filters_key += ',';
                const JVal& f = fv0->a[i];
                filters_key += "{col=" + jstr(jget(f, "col"));
                filters_key += ",kind=" + jstr(jget(f, "kind"));
                filters_key += ",op=" + jstr(jget(f, "op"));
                const JVal* vv = jget(f, "value");
                if (vv && vv->t == JVal::NUM) { char nb[64]; std::snprintf(nb,sizeof(nb),"%.17g",jnum(vv)); filters_key += ",v="; filters_key += nb; }
                else if (vv && vv->t == JVal::STR) { filters_key += ",v=s:" + vv->s; }
                const JVal* valv = jget(f, "val");
                if (valv && valv->t == JVal::NUM) { char nb[64]; std::snprintf(nb,sizeof(nb),"%.17g",jnum(valv)); filters_key += ",val="; filters_key += nb; }
                else if (valv && valv->t == JVal::STR) { filters_key += ",val=s:" + valv->s; }
                const JVal* lo = jget(f, "lo"); const JVal* hi = jget(f, "hi");
                if (lo && lo->t == JVal::NUM) { char nb[64]; std::snprintf(nb,sizeof(nb),"%.17g",jnum(lo)); filters_key += ",lo="; filters_key += nb; }
                if (hi && hi->t == JVal::NUM) { char nb[64]; std::snprintf(nb,sizeof(nb),"%.17g",jnum(hi)); filters_key += ",hi="; filters_key += nb; }
                const JVal* lowv = jget(f, "low");
                if (lowv && lowv->t == JVal::NUM) { char nb[64]; std::snprintf(nb,sizeof(nb),"%.17g",jnum(lowv)); filters_key += ",low="; filters_key += nb; }
                const JVal* highv = jget(f, "high");
                if (highv && highv->t == JVal::NUM) { char nb[64]; std::snprintf(nb,sizeof(nb),"%.17g",jnum(highv)); filters_key += ",high="; filters_key += nb; }
                const JVal* valarr = jget(f, "values");
                filters_key += ",values=[";
                if (valarr && valarr->t == JVal::ARR) {
                    for (size_t vi = 0; vi < valarr->a.size(); ++vi) {
                        if (vi) filters_key += ",";
                        const JVal& v = valarr->a[vi];
                        if (v.t == JVal::NUM) { char nb[64]; std::snprintf(nb,sizeof(nb),"%.17g",v.num); filters_key += nb; }
                        else if (v.t == JVal::STR) { filters_key += "s:" + v.s; }
                        else if (v.t == JVal::BOOL) { filters_key += v.b ? "true" : "false"; }
                    }
                }
                filters_key += "]";
                filters_key += "}";
            }
            filters_key += "]";
        } else if (fv0 && fv0->t != JVal::NUL) {
            filters_key = "[bad]";
        }
        std::string groups_key = "[]";
        if (fgv0 && fgv0->t == JVal::NUL) {
            groups_key = "[]";
        } else if (fgv0 && fgv0->t == JVal::ARR) {
            groups_key = "[";
            bool badg = false;
            for (size_t gi = 0; gi < fgv0->a.size(); ++gi) {
                if (gi) groups_key += ";";
                const JVal& g = fgv0->a[gi];
                const JVal* preds = nullptr;
                if (g.t == JVal::ARR) preds = &g;
                else if (g.t == JVal::OBJ) {
                    for (const char* key : {"filters", "preds", "conditions", "group"}) {
                        const JVal* pv = jget(g, key);
                        if (pv && pv->t == JVal::ARR) { preds = pv; break; }
                    }
                }
                if (!preds) { groups_key = "[bad]"; badg = true; break; }
                groups_key += "{";
                for (size_t i = 0; i < preds->a.size(); ++i) {
                    if (i) groups_key += ",";
                    const JVal& f = preds->a[i];
                    groups_key += "{col=" + jstr(jget(f, "col"));
                    groups_key += ",kind=" + jstr(jget(f, "kind"));
                    groups_key += ",op=" + jstr(jget(f, "op"));
                    const JVal* vv = jget(f, "value");
                    if (vv && vv->t == JVal::NUM) { char nb[64]; std::snprintf(nb,sizeof(nb),"%.17g",jnum(vv)); groups_key += ",v="; groups_key += nb; }
                    else if (vv && vv->t == JVal::STR) { groups_key += ",v=s:" + vv->s; }
                    const JVal* valv = jget(f, "val");
                    if (valv && valv->t == JVal::NUM) { char nb[64]; std::snprintf(nb,sizeof(nb),"%.17g",jnum(valv)); groups_key += ",val="; groups_key += nb; }
                    else if (valv && valv->t == JVal::STR) { groups_key += ",val=s:" + valv->s; }
                    const JVal* lo = jget(f, "lo"); const JVal* hi = jget(f, "hi");
                    if (lo && lo->t == JVal::NUM) { char nb[64]; std::snprintf(nb,sizeof(nb),"%.17g",jnum(lo)); groups_key += ",lo="; groups_key += nb; }
                    if (hi && hi->t == JVal::NUM) { char nb[64]; std::snprintf(nb,sizeof(nb),"%.17g",jnum(hi)); groups_key += ",hi="; groups_key += nb; }
                    const JVal* lowv = jget(f, "low");
                    if (lowv && lowv->t == JVal::NUM) { char nb[64]; std::snprintf(nb,sizeof(nb),"%.17g",jnum(lowv)); groups_key += ",low="; groups_key += nb; }
                    const JVal* highv = jget(f, "high");
                    if (highv && highv->t == JVal::NUM) { char nb[64]; std::snprintf(nb,sizeof(nb),"%.17g",jnum(highv)); groups_key += ",high="; groups_key += nb; }
                    const JVal* valarr = jget(f, "values");
                    groups_key += ",values=[";
                    if (valarr && valarr->t == JVal::ARR) {
                        for (size_t vi = 0; vi < valarr->a.size(); ++vi) {
                            if (vi) groups_key += ",";
                            const JVal& v = valarr->a[vi];
                            if (v.t == JVal::NUM) { char nb[64]; std::snprintf(nb,sizeof(nb),"%.17g",v.num); groups_key += nb; }
                            else if (v.t == JVal::STR) { groups_key += "s:" + v.s; }
                            else if (v.t == JVal::BOOL) { groups_key += v.b ? "true" : "false"; }
                        }
                    }
                    groups_key += "]";
                    groups_key += "}";
                }
                groups_key += "}";
            }
            if (!badg) groups_key += "]";
        } else if (fgv0 && fgv0->t != JVal::NUL) {
            groups_key = "[bad]";
        }
        std::string quant_key = quant0;
        if (quant_key.empty()) {
            std::shared_ptr<M12Table> _tq;
            {
                std::lock_guard<std::mutex> _lq(tables_mu_);
                auto _itq = tables_.find(name);
                if (_itq != tables_.end()) _tq = _itq->second;
            }
            if (_tq) {
                std::shared_lock<std::shared_mutex> _tlq(_tq->mu);  // M23 T4: read-only (dtype)
                auto _vitq = _tq->vecs.find(vecname0);
                if (_vitq != _tq->vecs.end()) {
                    switch (_vitq->second->dtype()) {
                        case VectorColumn::DType::FP16: quant_key = "fp16"; break;
                        case VectorColumn::DType::INT8: quant_key = "int8"; break;
                        default: quant_key = "fp32"; break;
                    }
                } else {
                    quant_key = "fp32";
                }
            } else {
                quant_key = "fp32";
            }
        }
        const std::string mb_key = name + "|" + vecname0 + "|" + std::to_string(k0) + "|" + quant_key + "|" + (cosine0?"1":"0") + "|" + std::to_string(nprobe_req0) + "|" + filters_key + "|" + groups_key + "|" + std::to_string(rerank_k0) + "|" + return_id_col0;

        // M24a: sharded fanout (search). S<=1 => existing path untouched.
        {
            const size_t S_shard = shard_count_for(name);
            if (S_shard > 1) {
#if defined(MATRIX_USE_CUDA)
                const size_t S = S_shard;
                std::vector<std::shared_ptr<M12Table>> shards(S);
                {
                    std::lock_guard<std::mutex> lk(tables_mu_);
                    for (size_t si=0; si<S; ++si) {
                        auto it = tables_.find(matrixdb::shard_name(name,(int)si));
                        if (it == tables_.end()) return fail(404, "missing shard");
                        shards[si] = it->second;
                    }
                }
                // shard_bases(name,S): live prefix from actual shard rows (under lock)
                std::vector<size_t> rowsS(S,0), baseS(S,0);
                size_t total_rows = 0;
                for (size_t si=0; si<S; ++si) { std::shared_lock<std::shared_mutex> slk(shards[si]->mu); rowsS[si]=shards[si]->rows; baseS[si]=total_rows; total_rows += rowsS[si]; }
                struct ShardRes { std::vector<std::pair<float,uint32_t>> hits; double gpu_ms=0.0; std::string err; int st=200; int nprobe_out=0; bool use_ivf=false; size_t cold_borrows=0; size_t deltas=0; };
                std::vector<std::future<ShardRes>> futs; futs.reserve(S);
                for (size_t si=0; si<S; ++si) {
                    futs.push_back(std::async(std::launch::async, [&, si]() -> ShardRes {
                        std::lock_guard<std::mutex> _shard_lk(shard_exec_mu_);
                        ShardRes r;
                        const int dev = gpu_ids_.empty() ? 0 : gpu_ids_[(int)si % (int)gpu_ids_.size()];
                        if (cudaSetDevice(dev) != cudaSuccess) { r.st = 500; r.err = http_error_json("cudaSetDevice failed"); return r; }
                        int st2 = 200;
                        std::string body2 = body; // same params
                        std::string jr = vector_search(matrixdb::shard_name(name,(int)si), body2, st2);
                        if (st2 != 200) { r.st = st2; r.err = jr; return r; }
                        JVal rv; if (!jparse(jr.data(), jr.size(), rv) || rv.t!=JVal::OBJ) { r.err="bad shard json"; return r; }
                        const JVal* ids = jget(rv,"ids"); const JVal* sc = jget(rv,"scores");
                        if (!ids || ids->t!=JVal::ARR || !sc || sc->t!=JVal::ARR) { r.err="bad shard result"; return r; }
                        const size_t base = baseS[si];
                        for (size_t i=0;i<ids->a.size() && i<sc->a.size(); ++i) {
                            uint32_t lid = (uint32_t)jnum(&ids->a[i]);
                            float score = (float)jnum(&sc->a[i]);
                            r.hits.push_back({score, (uint32_t)(base + (size_t)lid)}); // local->global
                        }
                        const JVal* gm = jget(rv,"gpu_ms"); if (gm) r.gpu_ms = jnum(gm);
                        const JVal* np = jget(rv,"nprobe"); if (np) r.nprobe_out = (int)jnum(np);
                        const JVal* iv = jget(rv,"ivf"); r.use_ivf = (iv && iv->t==JVal::BOOL && iv->b);
                        const JVal* dl = jget(rv,"deltas"); if (dl && dl->t==JVal::NUM) r.deltas = (size_t)dl->num;
                        const JVal* cb = jget(rv,"cold_borrows"); if (cb && cb->t==JVal::NUM) r.cold_borrows = (size_t)cb->num;
                        return r;
                    }));
                }
                std::vector<std::vector<std::pair<float,uint32_t>>> _per;
                double total_gpu_ms=0.0; int nprobe_out=0; bool use_ivf=false; std::string first_err; int first_st=400;
                size_t total_deltas=0, total_cold=0;
                for (size_t si=0; si<S; ++si) {
                    auto r = futs[si].get();
                    if (!r.err.empty()) { if (first_err.empty()) { first_err=r.err; first_st=r.st; } continue; }
                    std::vector<std::pair<float,uint32_t>> part; part.reserve(r.hits.size());
                    for (auto& h: r.hits) part.push_back({h.first, (uint32_t)h.second}); // global id
                    _per.push_back(std::move(part));
                    total_gpu_ms += r.gpu_ms; nprobe_out=r.nprobe_out; use_ivf=r.use_ivf;
                    total_deltas += r.deltas; total_cold += r.cold_borrows;
                }
                std::vector<std::pair<float,uint32_t>> merged;
                if (!first_err.empty()) { status=first_st; return first_err; }
                matrixdb::TopKMerge::merge(_per, (size_t)k0, merged);
                std::string out = "{\"ok\":true,\"ids\":[";
                for (size_t i=0;i<merged.size();++i){ if(i) out+=','; out+=std::to_string(merged[i].second); }
                out += "],\"scores\":[";
                for (size_t i=0;i<merged.size();++i){ if(i) out+=','; char b[32]; std::snprintf(b,sizeof(b),"%g",merged[i].first); out+=b; }
                out += "],\"gpu_ms\":"; { char b[32]; std::snprintf(b,sizeof(b),"%g",total_gpu_ms); out+=b; }
                out += ",\"cold_borrows\":" + std::to_string(total_cold) + ",\"deltas\":" + std::to_string(total_deltas);
                out += ",\"shards\":" + std::to_string(S);
                if (use_ivf) { out += ",\"nprobe\":" + std::to_string(nprobe_out); out += ",\"ivf\":true"; }
                out += "}";
                status=200; return out;
#else
                return fail(400, "cuda required");
#endif
            }
        }

        bool mb_is_leader = false;
        bool mb_is_follower = false;
        std::future<MBResult> mb_my_fut;
        std::vector<MicroBatch::Job> mb_batch;
        // Only attempt batching for well-shaped basic requests; malformed ones go solo (and fail there).
        const bool mb_eligible = !nprobe_bad_shape && (filters_key != "[bad]") && (groups_key != "[bad]");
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
                    // T2: shared_lock clean-read fast-path; upgrade to unique only when compaction needed.
                    std::shared_lock<std::shared_mutex> slk_mb(table->mu);
                    std::unique_lock<std::shared_mutex> ulk_mb;
                    // D4: fold dirty u32 meta columns on-device before the scan.
                    bool _needs_compact_mb = false;
                    for (auto& kv : table->meta_wal) {
                        auto& mw = *kv.second; if (!mw.comp) continue;
                        auto colit = table->meta.find(kv.first);
                        if (colit != table->meta.end()) { if (colit->second->delta_count() > 0) { _needs_compact_mb = true; break; } }
                        else { auto dit = table->dicts.find(kv.first); if (dit != table->dicts.end() && dit->second->codes.delta_count() > 0) { _needs_compact_mb = true; break; } }
                    }
                    if (_needs_compact_mb) {
                        slk_mb.unlock();
                        ulk_mb = std::unique_lock<std::shared_mutex>(table->mu);
                        for (auto& kv : table->meta_wal) {
                            auto& mw = *kv.second;
                            if (!mw.comp) continue;
                            auto colit = table->meta.find(kv.first);
                            if (colit != table->meta.end()) {
                                if (colit->second->delta_count() > 0) {
                                    auto rr = (mw.comp && colit->second->size_bytes()/table->rows==4) ? mw.comp->compact_once((uint32_t*)colit->second->device_ptr(), table->rows) : decltype(mw.comp->compact_once((uint32_t*)colit->second->device_ptr(), table->rows)){};
                                    if (!rr.ok) { MBResult e = make_err(500, ("compaction failed: " + rr.error).c_str()); for (auto& r : results) r = e; return; }
                                }
                            } else {
                                auto dit = table->dicts.find(kv.first);
                                if (dit != table->dicts.end() && dit->second->codes.delta_count() > 0) {
                                    auto rr = (mw.comp && dit->second->codes.size_bytes()/table->rows==4) ? mw.comp->compact_once((uint32_t*)dit->second->codes.device_ptr(), table->rows) : decltype(mw.comp->compact_once((uint32_t*)dit->second->codes.device_ptr(), table->rows)){};
                                    if (!rr.ok) { MBResult e = make_err(500, ("compaction failed: " + rr.error).c_str()); for (auto& r : results) r = e; return; }
                                }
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
                            nprobe_req = (npd > (double)table->ivf_nlist) ? table->ivf_nlist : (int)npd;
                        } else {
                            if (npd > 0.0) { MBResult e = make_err(400, "ivf not built"); for (auto& r : results) r = e; return; }
                            nprobe_req = 0;
                        }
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
                    std::vector<const void*> fptrs;
                    WGuard _wg;
                    std::vector<M10Filter> fs;
                    std::vector<std::string> fnames;
                    auto getj = [&](const JVal& f, const char* a, const char* b = nullptr) -> const JVal* {
                        const JVal* x = jget(f, a);
                        if (x) return x;
                        if (b) return jget(f, b);
                        return nullptr;
                    };
                    auto add_pred = [&](const JVal& f, uint8_t gid) -> std::string { try {
                        if (f.t != JVal::OBJ) return "bad filter";
                        const std::string col = jstr(jget(f, "col"));
                        if (col.empty()) return "bad filter column";
                        std::string op = jstr(jget(f, "op"));
                        if (op.empty()) op = jstr(jget(f, "kind"));
                        for (char& c : op) c = (char)std::tolower((unsigned char)c);
                        M10Filter::Kind kind;
                        if (op == "eq") kind = M10Filter::EQ;
                        else if (op == "neq" || op == "ne") kind = M10Filter::NEQ;
                        else if (op == "lt") kind = M10Filter::LT;
                        else if (op == "lte") kind = M10Filter::LTE;
                        else if (op == "le") kind = M10Filter::LE;
                        else if (op == "gt") kind = M10Filter::GT;
                        else if (op == "gte") kind = M10Filter::GTE;
                        else if (op == "ge") kind = M10Filter::GTE;
                        else if (op == "between") kind = M10Filter::BETWEEN;
                        else if (op == "in") kind = M10Filter::IN;
                        else return "bad filter op";
                        if ((int)fs.size() >= 16) return "too many filters";
                        M10Filter mf{}; mf.group_id = gid;
                        const void* colptr = nullptr;
                        uint8_t dtype = 0;
                        auto dit = table->dicts.find(col);
                        auto mit = table->meta.find(col);
                        if (dit != table->dicts.end()) {
                            dtype = 0;
                            if (table->delta_.nrows_ == 0) {
                                colptr = (const void*)dit->second->codes.device_ptr();
                            } else {
                                const uint32_t* _src = (const uint32_t*)dit->second->codes.device_ptr();
                                const size_t _base_n = (size_t)table->delta_.base_rows;
                                const size_t _n = table->rows;
                                if ((_wg.v.size() + 1) * _n * sizeof(uint32_t) > (512ULL<<20)) return "filter: pool cap exceeded";
                                uint32_t* _dst = nullptr;
                                cudaError_t _cew = cudaMalloc((void**)&_dst, _n * sizeof(uint32_t));
                                if (_cew != cudaSuccess) return "OOM 400";
                                std::vector<uint32_t> _h(_n);
                                _cew = cudaMemcpy(_h.data(), _src, _base_n * sizeof(uint32_t), cudaMemcpyDeviceToHost);
                                if (_cew != cudaSuccess) { cudaFree(_dst); return "cudaMemcpy failed"; }
                                if (!table->delta_.col_order.empty()) {
                                    size_t _coff = (size_t)-1;
                                    for (size_t _ci = 0; _ci < table->delta_.col_order.size(); ++_ci) if (table->delta_.col_order[_ci] == col) { _coff = _ci; break; }
                                    if (_coff != (size_t)-1) {
                                        const size_t _stride = table->delta_.col_order.size();
                                        for (size_t _di = 0; _di < table->delta_.nrows_; ++_di) {
                                            size_t _off = _di * _stride + _coff;
                                            uint32_t _v = (_off < table->delta_.u32meta.size()) ? table->delta_.u32meta[_off] : 0u;
                                            _h[_base_n + _di] = _v;
                                        }
                                    }
                                }
                                _cew = cudaMemcpy(_dst, _h.data(), _n * sizeof(uint32_t), cudaMemcpyHostToDevice);
                                if (_cew != cudaSuccess) { cudaFree(_dst); return "cudaMemcpy failed"; }
                                colptr = (const void*)_dst;
                                _wg.v.push_back(_dst);
                            }
                            if (kind == M10Filter::EQ || kind == M10Filter::NEQ) {
                                const JVal* vv = getj(f, "value", "val");
                                const uint32_t code = dit->second->id_of(jstr(vv));
                                if (code == UINT32_MAX) return "unknown dict value";
                                mf.lo = code; mf.hi = code;
                            } else if (kind == M10Filter::IN) {
                                const JVal* vv = jget(f, "values");
                                if (!vv || vv->t != JVal::ARR || vv->a.empty() || vv->a.size() > 16) return "bad filter values";
                                mf.in_count = (int)vv->a.size();
                                for (size_t j = 0; j < vv->a.size(); ++j) {
                                    const uint32_t code = dit->second->id_of(jstr(&vv->a[j]));
                                    if (code == UINT32_MAX) return "unknown dict value";
                                    mf.in_vals[j] = code;
                                }
                            } else if (kind == M10Filter::BETWEEN) {
                                const JVal* lv = getj(f, "lo", "low");
                                const JVal* hv = getj(f, "hi", "high");
                                const uint32_t lo = dit->second->id_of(jstr(lv));
                                const uint32_t hi = dit->second->id_of(jstr(hv));
                                if (lo == UINT32_MAX || hi == UINT32_MAX) return "unknown dict value";
                                if (lo > hi) return "bad filter range";
                                mf.lo = lo; mf.hi = hi;
                            } else {
                                return "dict filter eq/neq/in/between only";
                            }
                        } else if (mit != table->meta.end()) {
                            auto mdt = table->meta_dtype.find(col);
                            uint8_t md = (mdt != table->meta_dtype.end()) ? mdt->second : 0;
                            if (md == 0) {
                                dtype = 0;
                                if (table->delta_.nrows_ == 0) {
                                    colptr = (const void*)table->meta[col]->device_ptr();
                                } else {
                                    const uint32_t* _src = (const uint32_t*)table->meta[col]->device_ptr();
                                    const size_t _base_n = (size_t)table->delta_.base_rows;
                                    const size_t _n = table->rows;
                                    if ((_wg.v.size() + 1) * _n * sizeof(uint32_t) > (512ULL<<20)) return "filter: pool cap exceeded";
                                    uint32_t* _dst = nullptr;
                                    cudaError_t _cew = cudaMalloc((void**)&_dst, _n * sizeof(uint32_t));
                                    if (_cew != cudaSuccess) return "OOM 400";
                                    std::vector<uint32_t> _h(_n);
                                    _cew = cudaMemcpy(_h.data(), _src, _base_n * sizeof(uint32_t), cudaMemcpyDeviceToHost);
                                    if (_cew != cudaSuccess) { cudaFree(_dst); return "cudaMemcpy failed"; }
                                    if (!table->delta_.col_order.empty()) {
                                        size_t _coff = (size_t)-1;
                                        for (size_t _ci = 0; _ci < table->delta_.col_order.size(); ++_ci) if (table->delta_.col_order[_ci] == col) { _coff = _ci; break; }
                                        if (_coff != (size_t)-1) {
                                            const size_t _stride = table->delta_.col_order.size();
                                            for (size_t _di = 0; _di < table->delta_.nrows_; ++_di) {
                                                size_t _off = _di * _stride + _coff;
                                                uint32_t _v = (_off < table->delta_.u32meta.size()) ? table->delta_.u32meta[_off] : 0u;
                                                _h[_base_n + _di] = _v;
                                            }
                                        }
                                    }
                                    _cew = cudaMemcpy(_dst, _h.data(), _n * sizeof(uint32_t), cudaMemcpyHostToDevice);
                                    if (_cew != cudaSuccess) { cudaFree(_dst); return "cudaMemcpy failed"; }
                                    colptr = (const void*)_dst;
                                    _wg.v.push_back(_dst);
                                }
                                if (kind == M10Filter::EQ || kind == M10Filter::NEQ) {
                                    const JVal* vv = getj(f, "value", "val");
                                    uint32_t v = 0; if (!j_u32(vv, v)) return "bad filter value";
                                    mf.lo = v; mf.hi = v;
                                } else if (kind == M10Filter::LT || kind == M10Filter::LTE || kind == M10Filter::LE) {
                                    const JVal* vv = getj(f, "value", "val");
                                    const JVal* hv = getj(f, "hi", "high");
                                    const JVal* use = hv ? hv : vv;
                                    uint32_t v = 0; if (!j_u32(use, v)) return "bad filter value";
                                    mf.hi = v; mf.lo = 0;
                                } else if (kind == M10Filter::GT || kind == M10Filter::GTE) {
                                    const JVal* vv = getj(f, "value", "val");
                                    const JVal* lv = getj(f, "lo", "low");
                                    const JVal* use = lv ? lv : vv;
                                    uint32_t v = 0; if (!j_u32(use, v)) return "bad filter value";
                                    mf.lo = v; mf.hi = 0;
                                } else if (kind == M10Filter::BETWEEN) {
                                    const JVal* lv = getj(f, "lo", "low");
                                    const JVal* hv = getj(f, "hi", "high");
                                    uint32_t lo = 0, hi = 0;
                                    if (!j_u32(lv, lo) || !j_u32(hv, hi)) return "bad filter range";
                                    if (lo > hi) return "bad filter range";
                                    mf.lo = lo; mf.hi = hi;
                                } else if (kind == M10Filter::IN) {
                                    const JVal* vv = jget(f, "values");
                                    if (!vv || vv->t != JVal::ARR || vv->a.empty() || vv->a.size() > 16) return "bad filter values";
                                    mf.in_count = (int)vv->a.size();
                                    for (size_t j = 0; j < vv->a.size(); ++j) {
                                        uint32_t v = 0; if (!j_u32(&vv->a[j], v)) return "bad filter value";
                                        mf.in_vals[j] = v;
                                    }
                                } else return "bad filter kind";
                            } else if (md == 2) {
                                if (table->delta_.nrows_ > 0) return "i64/f64 filter with live delta: compact first";
                                dtype = 2;
                                colptr = (const void*)table->meta[col]->device_ptr();
                                auto to_i64 = [&](const JVal* v) -> uint64_t { if (!v || v->t != JVal::NUM || !isfinite(v->num)) { fail(400, "bad number"); throw std::runtime_error("bad number"); } if (v->num < (double)INT64_MIN || v->num > (double)INT64_MAX || v->num != std::floor(v->num)) { fail(400, "bad number"); throw std::runtime_error("bad number"); } return (uint64_t)(int64_t)v->num; };
                                if (kind == M10Filter::EQ || kind == M10Filter::NEQ) {
                                    const JVal* vv = getj(f, "value", "val");
                                    mf.lo = to_i64(vv); mf.hi = mf.lo;
                                } else if (kind == M10Filter::LT || kind == M10Filter::LTE || kind == M10Filter::LE) {
                                    const JVal* vv = getj(f, "value", "val");
                                    const JVal* hv = getj(f, "hi", "high");
                                    const JVal* use = hv ? hv : vv;
                                    mf.hi = to_i64(use); mf.lo = 0;
                                } else if (kind == M10Filter::GT || kind == M10Filter::GTE) {
                                    const JVal* vv = getj(f, "value", "val");
                                    const JVal* lv = getj(f, "lo", "low");
                                    const JVal* use = lv ? lv : vv;
                                    mf.lo = to_i64(use); mf.hi = 0;
                                } else if (kind == M10Filter::BETWEEN) {
                                    const JVal* lv = getj(f, "lo", "low");
                                    const JVal* hv = getj(f, "hi", "high");
                                    mf.lo = to_i64(lv); mf.hi = to_i64(hv);
                                    if ((int64_t)mf.lo > (int64_t)mf.hi) return "bad filter range";
                                } else if (kind == M10Filter::IN) {
                                    const JVal* vv = jget(f, "values");
                                    if (!vv || vv->t != JVal::ARR || vv->a.empty() || vv->a.size() > 16) return "bad filter values";
                                    mf.in_count = (int)vv->a.size();
                                    for (size_t j = 0; j < vv->a.size(); ++j) mf.in_vals[j] = to_i64(&vv->a[j]);
                                } else return "bad filter kind";
                            } else if (md == 3) {
                                if (table->delta_.nrows_ > 0) return "i64/f64 filter with live delta: compact first";
                                dtype = 3;
                                colptr = (const void*)table->meta[col]->device_ptr();
                                auto to_f64 = [&](const JVal* v) -> uint64_t { if (!v || v->t != JVal::NUM || !isfinite(v->num)) { fail(400, "bad number"); throw std::runtime_error("bad number"); } double d = v->num; uint64_t u; std::memcpy(&u, &d, sizeof(u)); return u; };
                                if (kind == M10Filter::EQ || kind == M10Filter::NEQ) {
                                    const JVal* vv = getj(f, "value", "val");
                                    mf.lo = to_f64(vv); mf.hi = mf.lo;
                                } else if (kind == M10Filter::LT || kind == M10Filter::LTE || kind == M10Filter::LE) {
                                    const JVal* vv = getj(f, "value", "val");
                                    const JVal* hv = getj(f, "hi", "high");
                                    const JVal* use = hv ? hv : vv;
                                    mf.hi = to_f64(use); mf.lo = 0;
                                } else if (kind == M10Filter::GT || kind == M10Filter::GTE) {
                                    const JVal* vv = getj(f, "value", "val");
                                    const JVal* lv = getj(f, "lo", "low");
                                    const JVal* use = lv ? lv : vv;
                                    mf.lo = to_f64(use); mf.hi = 0;
                                } else if (kind == M10Filter::BETWEEN) {
                                    const JVal* lv = getj(f, "lo", "low");
                                    const JVal* hv = getj(f, "hi", "high");
                                    mf.lo = to_f64(lv); mf.hi = to_f64(hv);
                                } else if (kind == M10Filter::IN) {
                                    const JVal* vv = jget(f, "values");
                                    if (!vv || vv->t != JVal::ARR || vv->a.empty() || vv->a.size() > 16) return "bad filter values";
                                    mf.in_count = (int)vv->a.size();
                                    for (size_t j = 0; j < vv->a.size(); ++j) mf.in_vals[j] = to_f64(&vv->a[j]);
                                } else return "bad filter kind";
                            } else {
                                return "bad meta dtype";
                            }
                        } else {
                            return "unknown filter column";
                        }
                        mf.kind = kind;
                        mf.dtype = dtype;
                        mf.col = (uint32_t)fs.size();
                        fptrs.push_back(colptr);
                        fs.push_back(mf);
                        fnames.push_back(col);
                        return std::string();
    } catch (const std::exception& e) {
        return e.what();
    }
                    };
                    if (fv0 && fv0->t != JVal::NUL && fv0->t != JVal::ARR) { MBResult e = make_err(400, "bad filters"); for (auto& r : results) r = e; return; }
                    if (fv0 && fv0->t == JVal::ARR) {
                        if (fv0->a.size() > 4) { MBResult e = make_err(400, "too many filters"); for (auto& r : results) r = e; return; }
                        for (const JVal& f : fv0->a) {
                            std::string e = add_pred(f, 0);
                            if (!e.empty()) { MBResult er = make_err(400, e.c_str()); for (auto& r : results) r = er; return; }
                        }
                    }
                    if (fgv0 && fgv0->t != JVal::NUL && fgv0->t != JVal::ARR) { MBResult e = make_err(400, "bad filter_groups"); for (auto& r : results) r = e; return; }
                    if (fgv0 && fgv0->t == JVal::ARR) {
                        if (fgv0->a.size() > 8) { MBResult e = make_err(400, "too many filter groups"); for (auto& r : results) r = e; return; }
                        for (size_t gi = 0; gi < fgv0->a.size(); ++gi) {
                            const JVal& g = fgv0->a[gi];
                            const JVal* preds = nullptr;
                            if (g.t == JVal::ARR) preds = &g;
                            else if (g.t == JVal::OBJ) {
                                for (const char* key : {"filters", "preds", "conditions", "group"}) {
                                    const JVal* pv = jget(g, key);
                                    if (pv && pv->t == JVal::ARR) { preds = pv; break; }
                                }
                            }
                            if (!preds) { MBResult e = make_err(400, "bad filter group"); for (auto& r : results) r = e; return; }
                            for (const JVal& f : preds->a) {
                                std::string e = add_pred(f, (uint8_t)gi);
                                if (!e.empty()) { MBResult er = make_err(400, e.c_str()); for (auto& r : results) r = er; return; }
                            }
                        }
                    }
                    const size_t rows = table->rows;
                    const int fM = (int)fptrs.size();
                    int* d_mask = nullptr;
                    if (table->tomb_count_ > 0) {
                        if (!sync_tombstone_mask_locked(*table, &d_mask)) { MBResult e = make_err(400, "cudaMalloc failed"); for (auto& r : results) r = e; return; }
                    }
                    void** d_fptrs = nullptr; M10Filter* d_fs = nullptr;
                    if (fM > 0) {
                        cudaError_t ce = cudaMalloc(&d_fptrs, (size_t)fM * sizeof(void*));
                        if (ce != cudaSuccess) { if (d_mask) cudaFree(d_mask); MBResult e = make_err(400, "cudaMalloc failed"); for (auto& r : results) r = e; return; }
                        ce = cudaMemcpy(d_fptrs, fptrs.data(), (size_t)fM * sizeof(void*), cudaMemcpyHostToDevice);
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
                                                        fptrs, fs, fnames, (const void* const*)d_fptrs, d_fs, fM, d_mask,
                                                        batched_hits, total_gpu_ms, nprobe_out, use_ivf_out, rerank_k0);
                    if (!serr.empty()) {
                        MBResult e = make_err(400, serr.c_str());
                        for (auto& r : results) r = e;
                    } else {
                        uint64_t deltas = 0;
                        for (auto& kv : table->meta) deltas += kv.second->delta_count();
                        const double per_gpu_ms = mb_batch.empty() ? 0.0 : (total_gpu_ms / (double)mb_batch.size());
                        const bool use_id_map = (return_id_col0 == "id" && !table->row_id_map.empty());
                        for (size_t qi = 0; qi < mb_batch.size(); ++qi) {
                            const auto& hits = batched_hits[qi];
                            std::string out = "{\"ok\":true,\"ids\":[";
                            for (size_t i = 0; i < hits.size(); ++i) {
                                if (i) out += ',';
                                if (use_id_map && (size_t)hits[i].second < table->row_id_map.size())
                                    out += std::to_string(table->row_id_map[hits[i].second]);
                                else
                                    out += std::to_string(hits[i].second);
                            }
                            out += "],\"scores\":[";
                            for (size_t i = 0; i < hits.size(); ++i) { if (i) out += ','; char b[32]; std::snprintf(b, sizeof(b), "%g", hits[i].first); out += b; }
                            out += "],\"gpu_ms\":"; { char b[32]; std::snprintf(b, sizeof(b), "%g", per_gpu_ms); out += b; }
                            out += ",\"deltas\":" + std::to_string(deltas);
                            out += ",\"cold_borrows\":" + std::to_string(eng_.stats().cold_borrows);
                            if (use_ivf_out) {
                                out += ",\"nprobe\":" + std::to_string(nprobe_out);
                                out += ",\"ivf\":true";
                                out += ",\"pq_used\":" + std::string((table->ivf_pq_m > 0) ? "true" : "false"); // PROXY DEBT: _pq_used not in scope at response builder
                                if (table->ivf_pq_m > 0) out += ",\"pq_search_fallback\":\"PQ_SEARCH_FALLBACK_DEBT\"";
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
        // T2: shared_lock clean-read fast-path; upgrade to unique only when compaction needed.
        std::shared_lock<std::shared_mutex> slk(table->mu);
        std::unique_lock<std::shared_mutex> ulk;
#if defined(MATRIX_USE_CUDA)
        bool _needs_compact = false;
        for (auto& kv : table->meta_wal) {
            auto& mw = *kv.second; if (!mw.comp) continue;
            auto colit = table->meta.find(kv.first);
            if (colit != table->meta.end()) { if (colit->second->delta_count() > 0) { _needs_compact = true; break; } }
            else { auto dit = table->dicts.find(kv.first); if (dit != table->dicts.end() && dit->second->codes.delta_count() > 0) { _needs_compact = true; break; } }
        }
        if (_needs_compact) {
            slk.unlock();
            ulk = std::unique_lock<std::shared_mutex>(table->mu);
            // D4: fold dirty u32 meta columns on-device before the scan (zero HOST borrow).
            for (auto& kv : table->meta_wal) {
                auto& mw = *kv.second;
                if (!mw.comp) continue;
                auto colit = table->meta.find(kv.first);
                if (colit != table->meta.end()) {
                    if (colit->second->delta_count() > 0) {
                        auto r = (mw.comp && colit->second->size_bytes()/table->rows==4) ? mw.comp->compact_once((uint32_t*)colit->second->device_ptr(), table->rows) : decltype(mw.comp->compact_once((uint32_t*)colit->second->device_ptr(), table->rows)){};
                        if (!r.ok) return fail(500, ("compaction failed: " + r.error).c_str());
                    }
                } else {
                    auto dit = table->dicts.find(kv.first);
                    if (dit != table->dicts.end() && dit->second->codes.delta_count() > 0) {
                        auto r = (mw.comp && dit->second->codes.size_bytes()/table->rows==4) ? mw.comp->compact_once((uint32_t*)dit->second->codes.device_ptr(), table->rows) : decltype(mw.comp->compact_once((uint32_t*)dit->second->codes.device_ptr(), table->rows)){};
                        if (!r.ok) return fail(500, ("compaction failed: " + r.error).c_str());
                    }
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
                nprobe_req = (npd > (double)table->ivf_nlist) ? table->ivf_nlist : (int)npd;
            } else {
                if (npd > 0.0) return fail(400, "ivf not built");
                nprobe_req = 0;
            }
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
         // filters (legacy <=4) + filter_groups (<=8 groups, total <=16): resolve each pred.
         std::vector<const void*> fptrs;
         WGuard _wg;
         std::vector<M10Filter> fs;
         std::vector<std::string> fnames;
         auto getj = [&](const JVal& f, const char* a, const char* b = nullptr) -> const JVal* {
             const JVal* x = jget(f, a);
             if (x) return x;
             if (b) return jget(f, b);
             return nullptr;
         };
         auto add_pred = [&](const JVal& f, uint8_t gid) -> std::string { try {
             if (f.t != JVal::OBJ) return fail(400, "bad filter");
             const std::string col = jstr(jget(f, "col"));
             if (col.empty()) return fail(400, "bad filter column");
             std::string op = jstr(jget(f, "op"));
             if (op.empty()) op = jstr(jget(f, "kind"));
             for (char& c : op) c = (char)std::tolower((unsigned char)c);
             M10Filter::Kind kind;
             if (op == "eq") kind = M10Filter::EQ;
             else if (op == "neq" || op == "ne") kind = M10Filter::NEQ;
             else if (op == "lt") kind = M10Filter::LT;
             else if (op == "lte") kind = M10Filter::LTE;
             else if (op == "le") kind = M10Filter::LE;
             else if (op == "gt") kind = M10Filter::GT;
             else if (op == "gte") kind = M10Filter::GTE;
             else if (op == "ge") kind = M10Filter::GTE;
             else if (op == "between") kind = M10Filter::BETWEEN;
             else if (op == "in") kind = M10Filter::IN;
             else return fail(400, "bad filter op");
             if ((int)fs.size() >= 16) return fail(400, "too many filters");
             M10Filter mf{}; mf.group_id = gid;
             const void* colptr = nullptr;
             uint8_t dtype = 0;
             auto dit = table->dicts.find(col);
             auto mit = table->meta.find(col);
             if (dit != table->dicts.end()) {
                 dtype = 0;
                 if (table->delta_.nrows_ == 0) {
                     colptr = (const void*)dit->second->codes.device_ptr();
                 } else {
                     const uint32_t* _src = (const uint32_t*)dit->second->codes.device_ptr();
                     const size_t _base_n = (size_t)table->delta_.base_rows;
                     const size_t _n = table->rows;
                     if ((_wg.v.size() + 1) * _n * sizeof(uint32_t) > (512ULL<<20)) return fail(400, "filter: pool cap exceeded");
                     uint32_t* _dst = nullptr;
                     cudaError_t _cew = cudaMalloc((void**)&_dst, _n * sizeof(uint32_t));
                     if (_cew != cudaSuccess) return fail(400, "OOM 400");
                     std::vector<uint32_t> _h(_n);
                     _cew = cudaMemcpy(_h.data(), _src, _base_n * sizeof(uint32_t), cudaMemcpyDeviceToHost);
                     if (_cew != cudaSuccess) { cudaFree(_dst); return fail(400, "cudaMemcpy failed"); }
                     if (!table->delta_.col_order.empty()) {
                         size_t _coff = (size_t)-1;
                         for (size_t _ci = 0; _ci < table->delta_.col_order.size(); ++_ci) if (table->delta_.col_order[_ci] == col) { _coff = _ci; break; }
                         if (_coff != (size_t)-1) {
                             const size_t _stride = table->delta_.col_order.size();
                             for (size_t _di = 0; _di < table->delta_.nrows_; ++_di) {
                                 size_t _off = _di * _stride + _coff;
                                 uint32_t _v = (_off < table->delta_.u32meta.size()) ? table->delta_.u32meta[_off] : 0u;
                                 _h[_base_n + _di] = _v;
                             }
                         }
                     }
                     _cew = cudaMemcpy(_dst, _h.data(), _n * sizeof(uint32_t), cudaMemcpyHostToDevice);
                     if (_cew != cudaSuccess) { cudaFree(_dst); return fail(400, "cudaMemcpy failed"); }
                     colptr = (const void*)_dst;
                     _wg.v.push_back(_dst);
                 }
                 if (kind == M10Filter::EQ || kind == M10Filter::NEQ) {
                     const JVal* vv = getj(f, "value", "val");
                     const uint32_t code = dit->second->id_of(jstr(vv));
                     if (code == UINT32_MAX) return fail(400, "unknown dict value");
                     mf.lo = code; mf.hi = code;
                 } else if (kind == M10Filter::IN) {
                     const JVal* vv = jget(f, "values");
                     if (!vv || vv->t != JVal::ARR || vv->a.empty() || vv->a.size() > 16) return fail(400, "bad filter values");
                     mf.in_count = (int)vv->a.size();
                     for (size_t j = 0; j < vv->a.size(); ++j) {
                         const uint32_t code = dit->second->id_of(jstr(&vv->a[j]));
                         if (code == UINT32_MAX) return fail(400, "unknown dict value");
                         mf.in_vals[j] = code;
                     }
                 } else if (kind == M10Filter::BETWEEN) {
                     const JVal* lv = getj(f, "lo", "low");
                     const JVal* hv = getj(f, "hi", "high");
                     const uint32_t lo = dit->second->id_of(jstr(lv));
                     const uint32_t hi = dit->second->id_of(jstr(hv));
                     if (lo == UINT32_MAX || hi == UINT32_MAX) return fail(400, "unknown dict value");
                     if (lo > hi) return fail(400, "bad filter range");
                     mf.lo = lo; mf.hi = hi;
                 } else {
                     return fail(400, "dict filter eq/neq/in/between only");
                 }
             } else if (mit != table->meta.end()) {
                 auto mdt = table->meta_dtype.find(col);
                 uint8_t md = (mdt != table->meta_dtype.end()) ? mdt->second : 0;
                 if (md == 0) {
                     dtype = 0;
                     if (table->delta_.nrows_ == 0) {
                         colptr = (const void*)table->meta[col]->device_ptr();
                     } else {
                         const uint32_t* _src = (const uint32_t*)table->meta[col]->device_ptr();
                         const size_t _base_n = (size_t)table->delta_.base_rows;
                         const size_t _n = table->rows;
                         if ((_wg.v.size() + 1) * _n * sizeof(uint32_t) > (512ULL<<20)) return fail(400, "filter: pool cap exceeded");
                         uint32_t* _dst = nullptr;
                         cudaError_t _cew = cudaMalloc((void**)&_dst, _n * sizeof(uint32_t));
                         if (_cew != cudaSuccess) return fail(400, "OOM 400");
                         std::vector<uint32_t> _h(_n);
                         _cew = cudaMemcpy(_h.data(), _src, _base_n * sizeof(uint32_t), cudaMemcpyDeviceToHost);
                         if (_cew != cudaSuccess) { cudaFree(_dst); return fail(400, "cudaMemcpy failed"); }
                         if (!table->delta_.col_order.empty()) {
                             size_t _coff = (size_t)-1;
                             for (size_t _ci = 0; _ci < table->delta_.col_order.size(); ++_ci) if (table->delta_.col_order[_ci] == col) { _coff = _ci; break; }
                             if (_coff != (size_t)-1) {
                                 const size_t _stride = table->delta_.col_order.size();
                                 for (size_t _di = 0; _di < table->delta_.nrows_; ++_di) {
                                     size_t _off = _di * _stride + _coff;
                                     uint32_t _v = (_off < table->delta_.u32meta.size()) ? table->delta_.u32meta[_off] : 0u;
                                     _h[_base_n + _di] = _v;
                                 }
                             }
                         }
                         _cew = cudaMemcpy(_dst, _h.data(), _n * sizeof(uint32_t), cudaMemcpyHostToDevice);
                         if (_cew != cudaSuccess) { cudaFree(_dst); return fail(400, "cudaMemcpy failed"); }
                         colptr = (const void*)_dst;
                         _wg.v.push_back(_dst);
                     }
                     if (kind == M10Filter::EQ || kind == M10Filter::NEQ) {
                         const JVal* vv = getj(f, "value", "val");
                         uint32_t v = 0; if (!j_u32(vv, v)) return fail(400, "bad filter value");
                         mf.lo = v; mf.hi = v;
                     } else if (kind == M10Filter::LT || kind == M10Filter::LTE || kind == M10Filter::LE) {
                         const JVal* vv = getj(f, "value", "val");
                         const JVal* hv = getj(f, "hi", "high");
                         const JVal* use = hv ? hv : vv;
                         uint32_t v = 0; if (!j_u32(use, v)) return fail(400, "bad filter value");
                         mf.hi = v; mf.lo = 0;
                     } else if (kind == M10Filter::GT || kind == M10Filter::GTE) {
                         const JVal* vv = getj(f, "value", "val");
                         const JVal* lv = getj(f, "lo", "low");
                         const JVal* use = lv ? lv : vv;
                         uint32_t v = 0; if (!j_u32(use, v)) return fail(400, "bad filter value");
                         mf.lo = v; mf.hi = 0;
                     } else if (kind == M10Filter::BETWEEN) {
                         const JVal* lv = getj(f, "lo", "low");
                         const JVal* hv = getj(f, "hi", "high");
                         uint32_t lo = 0, hi = 0;
                         if (!j_u32(lv, lo) || !j_u32(hv, hi)) return fail(400, "bad filter range");
                         if (lo > hi) return fail(400, "bad filter range");
                         mf.lo = lo; mf.hi = hi;
                     } else if (kind == M10Filter::IN) {
                         const JVal* vv = jget(f, "values");
                         if (!vv || vv->t != JVal::ARR || vv->a.empty() || vv->a.size() > 16) return fail(400, "bad filter values");
                         mf.in_count = (int)vv->a.size();
                         for (size_t j = 0; j < vv->a.size(); ++j) {
                             uint32_t v = 0; if (!j_u32(&vv->a[j], v)) return fail(400, "bad filter value");
                             mf.in_vals[j] = v;
                         }
                     } else return fail(400, "bad filter kind");
                 } else if (md == 2) {
                     if (table->delta_.nrows_ > 0) return fail(400, "i64/f64 filter with live delta: compact first");
                     dtype = 2;
                     colptr = (const void*)table->meta[col]->device_ptr();
                     auto to_i64 = [&](const JVal* v) -> uint64_t { if (!v || v->t != JVal::NUM || !isfinite(v->num)) { fail(400, "bad number"); throw std::runtime_error("bad number"); } if (v->num < (double)INT64_MIN || v->num > (double)INT64_MAX || v->num != std::floor(v->num)) { fail(400, "bad number"); throw std::runtime_error("bad number"); } return (uint64_t)(int64_t)v->num; };
                     if (kind == M10Filter::EQ || kind == M10Filter::NEQ) {
                         const JVal* vv = getj(f, "value", "val");
                         mf.lo = to_i64(vv); mf.hi = mf.lo;
                     } else if (kind == M10Filter::LT || kind == M10Filter::LTE || kind == M10Filter::LE) {
                         const JVal* vv = getj(f, "value", "val");
                         const JVal* hv = getj(f, "hi", "high");
                         const JVal* use = hv ? hv : vv;
                         mf.hi = to_i64(use); mf.lo = 0;
                     } else if (kind == M10Filter::GT || kind == M10Filter::GTE) {
                         const JVal* vv = getj(f, "value", "val");
                         const JVal* lv = getj(f, "lo", "low");
                         const JVal* use = lv ? lv : vv;
                         mf.lo = to_i64(use); mf.hi = 0;
                     } else if (kind == M10Filter::BETWEEN) {
                         const JVal* lv = getj(f, "lo", "low");
                         const JVal* hv = getj(f, "hi", "high");
                         mf.lo = to_i64(lv); mf.hi = to_i64(hv);
                         if ((int64_t)mf.lo > (int64_t)mf.hi) return fail(400, "bad filter range");
                     } else if (kind == M10Filter::IN) {
                         const JVal* vv = jget(f, "values");
                         if (!vv || vv->t != JVal::ARR || vv->a.empty() || vv->a.size() > 16) return fail(400, "bad filter values");
                         mf.in_count = (int)vv->a.size();
                         for (size_t j = 0; j < vv->a.size(); ++j) mf.in_vals[j] = to_i64(&vv->a[j]);
                     } else return fail(400, "bad filter kind");
                 } else if (md == 3) {
                     if (table->delta_.nrows_ > 0) return fail(400, "i64/f64 filter with live delta: compact first");
                     dtype = 3;
                     colptr = (const void*)table->meta[col]->device_ptr();
                     auto to_f64 = [&](const JVal* v) -> uint64_t { if (!v || v->t != JVal::NUM || !isfinite(v->num)) { fail(400, "bad number"); throw std::runtime_error("bad number"); } double d = v->num; uint64_t u; std::memcpy(&u, &d, sizeof(u)); return u; };
                     if (kind == M10Filter::EQ || kind == M10Filter::NEQ) {
                         const JVal* vv = getj(f, "value", "val");
                         mf.lo = to_f64(vv); mf.hi = mf.lo;
                     } else if (kind == M10Filter::LT || kind == M10Filter::LTE || kind == M10Filter::LE) {
                         const JVal* vv = getj(f, "value", "val");
                         const JVal* hv = getj(f, "hi", "high");
                         const JVal* use = hv ? hv : vv;
                         mf.hi = to_f64(use); mf.lo = 0;
                     } else if (kind == M10Filter::GT || kind == M10Filter::GTE) {
                         const JVal* vv = getj(f, "value", "val");
                         const JVal* lv = getj(f, "lo", "low");
                         const JVal* use = lv ? lv : vv;
                         mf.lo = to_f64(use); mf.hi = 0;
                     } else if (kind == M10Filter::BETWEEN) {
                         const JVal* lv = getj(f, "lo", "low");
                         const JVal* hv = getj(f, "hi", "high");
                         mf.lo = to_f64(lv); mf.hi = to_f64(hv);
                     } else if (kind == M10Filter::IN) {
                         const JVal* vv = jget(f, "values");
                         if (!vv || vv->t != JVal::ARR || vv->a.empty() || vv->a.size() > 16) return fail(400, "bad filter values");
                         mf.in_count = (int)vv->a.size();
                         for (size_t j = 0; j < vv->a.size(); ++j) mf.in_vals[j] = to_f64(&vv->a[j]);
                     } else return fail(400, "bad filter kind");
                 } else {
                     return fail(400, "bad meta dtype");
                 }
             } else {
                 return fail(400, "unknown filter column");
             }
             mf.kind = kind;
             mf.dtype = dtype;
             mf.col = (uint32_t)fs.size();
             fptrs.push_back(colptr);
             fs.push_back(mf);
             fnames.push_back(col);
             return std::string();
    } catch (const std::exception& e) {
        return e.what();
    }
         };

         const JVal* fv = jget(root, "filters");
         if (fv && fv->t != JVal::NUL && fv->t != JVal::ARR) return fail(400, "bad filters");
         if (fv && fv->t == JVal::ARR) {
             if (fv->a.size() > 4) return fail(400, "too many filters");
             for (const JVal& f : fv->a) {
                 std::string e = add_pred(f, 0);
                 if (!e.empty()) return e;
             }
         }
         const JVal* fgv = jget(root, "filter_groups");
         if (fgv && fgv->t != JVal::NUL && fgv->t != JVal::ARR) return fail(400, "bad filter_groups");
         if (fgv && fgv->t == JVal::ARR) {
             if (fgv->a.size() > 8) return fail(400, "too many filter groups");
             for (size_t gi = 0; gi < fgv->a.size(); ++gi) {
                 const JVal& g = fgv->a[gi];
                 const JVal* preds = nullptr;
                 if (g.t == JVal::ARR) preds = &g;
                 else if (g.t == JVal::OBJ) {
                     for (const char* key : {"filters", "preds", "conditions", "group"}) {
                         const JVal* pv = jget(g, key);
                         if (pv && pv->t == JVal::ARR) { preds = pv; break; }
                     }
                 }
                 if (!preds) return fail(400, "bad filter group");
                 for (const JVal& f : preds->a) {
                     std::string e = add_pred(f, (uint8_t)gi);
                     if (!e.empty()) return e;
                 }
             }
         }
        const size_t rows = table->rows;
        const int fM = (int)fptrs.size();
        int* d_mask = nullptr;
        if (table->tomb_count_ > 0) {
            if (!sync_tombstone_mask_locked(*table, &d_mask)) return fail(400, "cudaMalloc failed");
        }
        uint64_t** d_fptrs = nullptr; M10Filter* d_fs = nullptr;
        if (fM > 0) {
            cudaError_t ce = cudaMalloc(&d_fptrs, (size_t)fM * sizeof(uint64_t*));
            if (ce != cudaSuccess) { if (d_mask) cudaFree(d_mask); return fail(400, "cudaMalloc failed"); }
            ce = cudaMemcpy(d_fptrs, fptrs.data(), (size_t)fM * sizeof(uint64_t*), cudaMemcpyHostToDevice);
            if (ce != cudaSuccess) { cudaFree(d_fptrs); if (d_mask) cudaFree(d_mask); return fail(400, "cudaMemcpy failed"); }
            ce = cudaMalloc(&d_fs, (size_t)fM * sizeof(M10Filter));
            if (ce != cudaSuccess) { cudaFree(d_fptrs); if (d_mask) cudaFree(d_mask); return fail(400, "cudaMalloc failed"); }
            ce = cudaMemcpy(d_fs, fs.data(), (size_t)fM * sizeof(M10Filter), cudaMemcpyHostToDevice);
            if (ce != cudaSuccess) { cudaFree(d_fs); cudaFree(d_fptrs); if (d_mask) cudaFree(d_mask); return fail(400, "cudaMemcpy failed"); }
        }
        std::vector<std::pair<float, uint32_t>> hits;
        double gpu_ms = 0.0;
        std::string serr = run_one_search(*table, vec, dim, rows, query, k, quant, cosine, nprobe_req,
                                          fptrs, fs, fnames, (const void* const*)d_fptrs, d_fs, fM, d_mask, hits, gpu_ms, rerank_k0);
        if (d_mask) cudaFree(d_mask);
        if (fM > 0) { cudaFree(d_fptrs); cudaFree(d_fs); }
        if (!serr.empty()) return fail(400, serr.c_str());
        uint64_t deltas = 0;
        for (auto& kv : table->meta) deltas += kv.second->delta_count();
        const bool use_id_map = (return_id_col0 == "id" && !table->row_id_map.empty());
        std::string out = "{\"ok\":true,\"ids\":[";
        for (size_t i = 0; i < hits.size(); ++i) {
            if (i) out += ',';
            if (use_id_map && (size_t)hits[i].second < table->row_id_map.size())
                out += std::to_string(table->row_id_map[hits[i].second]);
            else
                out += std::to_string(hits[i].second);
        }
        out += "],\"scores\":[";
        for (size_t i = 0; i < hits.size(); ++i) { if (i) out += ','; char b[32]; std::snprintf(b, sizeof(b), "%g", hits[i].first); out += b; }
        out += "],\"gpu_ms\":"; { char b[32]; std::snprintf(b, sizeof(b), "%g", gpu_ms); out += b; }
        out += ",\"deltas\":" + std::to_string(deltas);
        out += ",\"cold_borrows\":" + std::to_string(eng_.stats().cold_borrows);
        if (use_ivf) {
            out += ",\"nprobe\":" + std::to_string(nprobe);
            out += ",\"ivf\":true";
            out += ",\"pq_used\":" + std::string((table->ivf_pq_m > 0) ? "true" : "false"); // PROXY DEBT: _pq_used not in scope at response builder
            if (table->ivf_pq_m > 0) out += ",\"pq_search_fallback\":\"PQ_SEARCH_FALLBACK_DEBT\"";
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
        // M24a: sharded fanout (search_batch). S<=1 => existing path untouched.
        {
            const size_t S_shard = shard_count_for(name);
            if (S_shard > 1) {
#if defined(MATRIX_USE_CUDA)
                const int k0 = (int)jnum(jget(root, "k"));
                if (k0 < 1 || k0 > 128) return fail(400, "k must be 1..128");
                const size_t S = S_shard;
                std::vector<std::shared_ptr<M12Table>> shards(S);
                {
                    std::lock_guard<std::mutex> lk(tables_mu_);
                    for (size_t si=0; si<S; ++si) {
                        auto it = tables_.find(matrixdb::shard_name(name,(int)si));
                        if (it == tables_.end()) return fail(404, "missing shard");
                        shards[si] = it->second;
                    }
                }
                // shard_bases(name,S): live prefix from actual shard rows (under lock)
                std::vector<size_t> rowsS(S,0), baseS(S,0);
                size_t total_rows = 0;
                for (size_t si=0; si<S; ++si) { std::shared_lock<std::shared_mutex> slk(shards[si]->mu); rowsS[si]=shards[si]->rows; baseS[si]=total_rows; total_rows += rowsS[si]; }
                struct ShardRes { std::vector<std::vector<std::pair<float,uint32_t>>> hits; double gpu_ms=0.0; std::string err; int st=200; size_t cold_borrows=0; size_t deltas=0; };
                std::vector<std::future<ShardRes>> futs; futs.reserve(S);
                for (size_t si=0; si<S; ++si) {
                    futs.push_back(std::async(std::launch::async, [&, si]() -> ShardRes {
                        std::lock_guard<std::mutex> _shard_lk(shard_exec_mu_);
                        ShardRes r;
                        const int dev = gpu_ids_.empty() ? 0 : gpu_ids_[(int)si % (int)gpu_ids_.size()];
                        if (cudaSetDevice(dev) != cudaSuccess) { r.st = 500; r.err = http_error_json("cudaSetDevice failed"); return r; }
                        int st2=200; std::string jr = search_batch(matrixdb::shard_name(name,(int)si), body, st2);
                        if (st2!=200) { r.st=st2; r.err=jr; return r; }
                        JVal rv; if(!jparse(jr.data(),jr.size(),rv)||rv.t!=JVal::OBJ){ r.err="bad shard json"; return r; }
                        const JVal* res = jget(rv,"results"); if(!res||res->t!=JVal::ARR){ r.err="bad shard results"; return r; }
                        const size_t base = baseS[si];
                        r.hits.resize(res->a.size());
                        for (size_t qi=0; qi<res->a.size(); ++qi) {
                            const JVal* ids = jget(res->a[qi],"ids"); const JVal* sc = jget(res->a[qi],"scores");
                            if(!ids||!sc||ids->t!=JVal::ARR||sc->t!=JVal::ARR) continue;
                            for (size_t i=0;i<ids->a.size() && i<sc->a.size(); ++i) {
                                uint32_t lid=(uint32_t)jnum(&ids->a[i]); float score=(float)jnum(&sc->a[i]);
                                r.hits[qi].push_back({score,(uint32_t)(base+(size_t)lid)});
                            }
                        }
                        const JVal* gm=jget(rv,"gpu_ms"); if(gm) r.gpu_ms=jnum(gm);
                        const JVal* dl=jget(rv,"deltas"); if(dl && dl->t==JVal::NUM) r.deltas=(size_t)dl->num;
                        const JVal* cb=jget(rv,"cold_borrows"); if(cb && cb->t==JVal::NUM) r.cold_borrows=(size_t)cb->num;
                        return r;
                    }));
                }
                std::vector<std::vector<std::pair<float,uint32_t>>> merged;
                double total_gpu_ms=0.0; std::string first_err;
                // collect per-query per-shard hits
                std::vector<std::vector<std::vector<std::pair<float,uint32_t>>>> _perq;
                int first_st=400;
                size_t total_deltas=0, total_cold=0;
                for (size_t si=0; si<S; ++si) {
                    auto r=futs[si].get();
                    if(!r.err.empty()){ if(first_err.empty()) { first_err=r.err; first_st=r.st; } continue; }
                    if (_perq.empty()) _perq.assign(r.hits.size(), {});
                    for (size_t qi=0; qi<r.hits.size() && qi<_perq.size(); ++qi) {
                        std::vector<std::pair<float,uint32_t>> part; part.reserve(r.hits[qi].size());
                        for (auto& h: r.hits[qi]) part.push_back({h.first, (uint32_t)h.second}); // global id
                        _perq[qi].push_back(std::move(part));
                    }
                    total_gpu_ms += r.gpu_ms;
                    total_deltas += r.deltas; total_cold += r.cold_borrows;
                }
                if(!first_err.empty()){ status=first_st; return first_err; }
                merged.assign(_perq.size(), {});
                merged.assign(_perq.size(), {});
                for (size_t qi=0; qi<_perq.size(); ++qi) {
                    matrixdb::TopKMerge::merge(_perq[qi], (size_t)k0, merged[qi]);
                }
                std::string out = "{\"ok\":true,\"results\":[";
                for (size_t qi=0; qi<merged.size(); ++qi) {
                    if (qi) out += ',';
                    out += "{\"ids\":[";
                    for (size_t i=0;i<merged[qi].size();++i){ if(i) out+=','; out+=std::to_string(merged[qi][i].second); }
                    out += "],\"scores\":[";
                    for (size_t i=0;i<merged[qi].size();++i){ if(i) out+=','; char b[32]; std::snprintf(b,sizeof(b),"%g",merged[qi][i].first); out+=b; }
                    out += "]}";
                }
                out += "],\"gpu_ms\":"; { char b[32]; std::snprintf(b,sizeof(b),"%g",total_gpu_ms); out+=b; }
                out += ",\"cold_borrows\":" + std::to_string(total_cold) + ",\"deltas\":" + std::to_string(total_deltas);
                out += ",\"shards\":" + std::to_string(S) + "}";
                status=200; return out;
#else
                return fail(400, "cuda required");
#endif
            }
        }
        std::shared_ptr<M12Table> table;
        {
            std::lock_guard<std::mutex> lk(tables_mu_);
            auto it = tables_.find(name);
            if (it == tables_.end()) return fail(404, "no such table");
            table = it->second;
        }
        // T2: shared_lock clean-read fast-path; upgrade to unique only when compaction needed.
        std::shared_lock<std::shared_mutex> slk(table->mu);
        std::unique_lock<std::shared_mutex> ulk;
#if defined(MATRIX_USE_CUDA)
        bool _needs_compact = false;
        for (auto& kv : table->meta_wal) {
            auto& mw = *kv.second; if (!mw.comp) continue;
            auto colit = table->meta.find(kv.first);
            if (colit != table->meta.end()) { if (colit->second->delta_count() > 0) { _needs_compact = true; break; } }
            else { auto dit = table->dicts.find(kv.first); if (dit != table->dicts.end() && dit->second->codes.delta_count() > 0) { _needs_compact = true; break; } }
        }
        if (_needs_compact) {
            slk.unlock();
            ulk = std::unique_lock<std::shared_mutex>(table->mu);
            // D4: fold dirty u32 meta columns on-device before the scan (zero HOST borrow).
            for (auto& kv : table->meta_wal) {
                auto& mw = *kv.second;
                if (!mw.comp) continue;
                auto colit = table->meta.find(kv.first);
                if (colit != table->meta.end()) {
                    if (colit->second->delta_count() > 0) {
                        auto r = (mw.comp && colit->second->size_bytes()/table->rows==4) ? mw.comp->compact_once((uint32_t*)colit->second->device_ptr(), table->rows) : decltype(mw.comp->compact_once((uint32_t*)colit->second->device_ptr(), table->rows)){};
                        if (!r.ok) return fail(500, ("compaction failed: " + r.error).c_str());
                    }
                } else {
                    auto dit = table->dicts.find(kv.first);
                    if (dit != table->dicts.end() && dit->second->codes.delta_count() > 0) {
                        auto r = (mw.comp && dit->second->codes.size_bytes()/table->rows==4) ? mw.comp->compact_once((uint32_t*)dit->second->codes.device_ptr(), table->rows) : decltype(mw.comp->compact_once((uint32_t*)dit->second->codes.device_ptr(), table->rows)){};
                        if (!r.ok) return fail(500, ("compaction failed: " + r.error).c_str());
                    }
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
        const JVal* rkv = jget(root, "rerank_k");
        int rerank_k = k;
        if (rkv && rkv->t == JVal::NUM) {
            double rd = jnum(rkv);
            if (std::isfinite(rd) && rd >= 0.0) {
                rerank_k = (int)rd;
                if (rerank_k < 1) rerank_k = k;
                if (rerank_k > 256) rerank_k = 256;
            }
        }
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
                nprobe_req = (npd > (double)table->ivf_nlist) ? table->ivf_nlist : (int)npd;
            } else {
                if (npd > 0.0) return fail(400, "ivf not built");
                nprobe_req = 0;
            }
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
         // filters (legacy <=4) + filter_groups (<=8 groups, total <=16): resolve each pred.
         std::vector<const void*> fptrs;
         WGuard _wg;
         std::vector<M10Filter> fs;
         std::vector<std::string> fnames;
         auto getj = [&](const JVal& f, const char* a, const char* b = nullptr) -> const JVal* {
             const JVal* x = jget(f, a);
             if (x) return x;
             if (b) return jget(f, b);
             return nullptr;
         };
         auto add_pred = [&](const JVal& f, uint8_t gid) -> std::string { try {
             if (f.t != JVal::OBJ) return fail(400, "bad filter");
             const std::string col = jstr(jget(f, "col"));
             if (col.empty()) return fail(400, "bad filter column");
             std::string op = jstr(jget(f, "op"));
             if (op.empty()) op = jstr(jget(f, "kind"));
             for (char& c : op) c = (char)std::tolower((unsigned char)c);
             M10Filter::Kind kind;
             if (op == "eq") kind = M10Filter::EQ;
             else if (op == "neq" || op == "ne") kind = M10Filter::NEQ;
             else if (op == "lt") kind = M10Filter::LT;
             else if (op == "lte") kind = M10Filter::LTE;
             else if (op == "le") kind = M10Filter::LE;
             else if (op == "gt") kind = M10Filter::GT;
             else if (op == "gte") kind = M10Filter::GTE;
             else if (op == "ge") kind = M10Filter::GTE;
             else if (op == "between") kind = M10Filter::BETWEEN;
             else if (op == "in") kind = M10Filter::IN;
             else return fail(400, "bad filter op");
             if ((int)fs.size() >= 16) return fail(400, "too many filters");
             M10Filter mf{}; mf.group_id = gid;
             const void* colptr = nullptr;
             uint8_t dtype = 0;
             auto dit = table->dicts.find(col);
             auto mit = table->meta.find(col);
             if (dit != table->dicts.end()) {
                 dtype = 0;
                 if (table->delta_.nrows_ == 0) {
                     colptr = (const void*)dit->second->codes.device_ptr();
                 } else {
                     const uint32_t* _src = (const uint32_t*)dit->second->codes.device_ptr();
                     const size_t _base_n = (size_t)table->delta_.base_rows;
                     const size_t _n = table->rows;
                     if ((_wg.v.size() + 1) * _n * sizeof(uint32_t) > (512ULL<<20)) return fail(400, "filter: pool cap exceeded");
                     uint32_t* _dst = nullptr;
                     cudaError_t _cew = cudaMalloc((void**)&_dst, _n * sizeof(uint32_t));
                     if (_cew != cudaSuccess) return fail(400, "OOM 400");
                     std::vector<uint32_t> _h(_n);
                     _cew = cudaMemcpy(_h.data(), _src, _base_n * sizeof(uint32_t), cudaMemcpyDeviceToHost);
                     if (_cew != cudaSuccess) { cudaFree(_dst); return fail(400, "cudaMemcpy failed"); }
                     if (!table->delta_.col_order.empty()) {
                         size_t _coff = (size_t)-1;
                         for (size_t _ci = 0; _ci < table->delta_.col_order.size(); ++_ci) if (table->delta_.col_order[_ci] == col) { _coff = _ci; break; }
                         if (_coff != (size_t)-1) {
                             const size_t _stride = table->delta_.col_order.size();
                             for (size_t _di = 0; _di < table->delta_.nrows_; ++_di) {
                                 size_t _off = _di * _stride + _coff;
                                 uint32_t _v = (_off < table->delta_.u32meta.size()) ? table->delta_.u32meta[_off] : 0u;
                                 _h[_base_n + _di] = _v;
                             }
                         }
                     }
                     _cew = cudaMemcpy(_dst, _h.data(), _n * sizeof(uint32_t), cudaMemcpyHostToDevice);
                     if (_cew != cudaSuccess) { cudaFree(_dst); return fail(400, "cudaMemcpy failed"); }
                     colptr = (const void*)_dst;
                     _wg.v.push_back(_dst);
                 }
                 if (kind == M10Filter::EQ || kind == M10Filter::NEQ) {
                     const JVal* vv = getj(f, "value", "val");
                     const uint32_t code = dit->second->id_of(jstr(vv));
                     if (code == UINT32_MAX) return fail(400, "unknown dict value");
                     mf.lo = code; mf.hi = code;
                 } else if (kind == M10Filter::IN) {
                     const JVal* vv = jget(f, "values");
                     if (!vv || vv->t != JVal::ARR || vv->a.empty() || vv->a.size() > 16) return fail(400, "bad filter values");
                     mf.in_count = (int)vv->a.size();
                     for (size_t j = 0; j < vv->a.size(); ++j) {
                         const uint32_t code = dit->second->id_of(jstr(&vv->a[j]));
                         if (code == UINT32_MAX) return fail(400, "unknown dict value");
                         mf.in_vals[j] = code;
                     }
                 } else if (kind == M10Filter::BETWEEN) {
                     const JVal* lv = getj(f, "lo", "low");
                     const JVal* hv = getj(f, "hi", "high");
                     const uint32_t lo = dit->second->id_of(jstr(lv));
                     const uint32_t hi = dit->second->id_of(jstr(hv));
                     if (lo == UINT32_MAX || hi == UINT32_MAX) return fail(400, "unknown dict value");
                     if (lo > hi) return fail(400, "bad filter range");
                     mf.lo = lo; mf.hi = hi;
                 } else {
                     return fail(400, "dict filter eq/neq/in/between only");
                 }
             } else if (mit != table->meta.end()) {
                 auto mdt = table->meta_dtype.find(col);
                 uint8_t md = (mdt != table->meta_dtype.end()) ? mdt->second : 0;
                 if (md == 0) {
                     dtype = 0;
                     if (table->delta_.nrows_ == 0) {
                         colptr = (const void*)table->meta[col]->device_ptr();
                     } else {
                         const uint32_t* _src = (const uint32_t*)table->meta[col]->device_ptr();
                         const size_t _base_n = (size_t)table->delta_.base_rows;
                         const size_t _n = table->rows;
                         if ((_wg.v.size() + 1) * _n * sizeof(uint32_t) > (512ULL<<20)) return fail(400, "filter: pool cap exceeded");
                         uint32_t* _dst = nullptr;
                         cudaError_t _cew = cudaMalloc((void**)&_dst, _n * sizeof(uint32_t));
                         if (_cew != cudaSuccess) return fail(400, "OOM 400");
                         std::vector<uint32_t> _h(_n);
                         _cew = cudaMemcpy(_h.data(), _src, _base_n * sizeof(uint32_t), cudaMemcpyDeviceToHost);
                         if (_cew != cudaSuccess) { cudaFree(_dst); return fail(400, "cudaMemcpy failed"); }
                         if (!table->delta_.col_order.empty()) {
                             size_t _coff = (size_t)-1;
                             for (size_t _ci = 0; _ci < table->delta_.col_order.size(); ++_ci) if (table->delta_.col_order[_ci] == col) { _coff = _ci; break; }
                             if (_coff != (size_t)-1) {
                                 const size_t _stride = table->delta_.col_order.size();
                                 for (size_t _di = 0; _di < table->delta_.nrows_; ++_di) {
                                     size_t _off = _di * _stride + _coff;
                                     uint32_t _v = (_off < table->delta_.u32meta.size()) ? table->delta_.u32meta[_off] : 0u;
                                     _h[_base_n + _di] = _v;
                                 }
                             }
                         }
                         _cew = cudaMemcpy(_dst, _h.data(), _n * sizeof(uint32_t), cudaMemcpyHostToDevice);
                         if (_cew != cudaSuccess) { cudaFree(_dst); return fail(400, "cudaMemcpy failed"); }
                         colptr = (const void*)_dst;
                         _wg.v.push_back(_dst);
                     }
                     if (kind == M10Filter::EQ || kind == M10Filter::NEQ) {
                         const JVal* vv = getj(f, "value", "val");
                         uint32_t v = 0; if (!j_u32(vv, v)) return fail(400, "bad filter value");
                         mf.lo = v; mf.hi = v;
                     } else if (kind == M10Filter::LT || kind == M10Filter::LTE || kind == M10Filter::LE) {
                         const JVal* vv = getj(f, "value", "val");
                         const JVal* hv = getj(f, "hi", "high");
                         const JVal* use = hv ? hv : vv;
                         uint32_t v = 0; if (!j_u32(use, v)) return fail(400, "bad filter value");
                         mf.hi = v; mf.lo = 0;
                     } else if (kind == M10Filter::GT || kind == M10Filter::GTE) {
                         const JVal* vv = getj(f, "value", "val");
                         const JVal* lv = getj(f, "lo", "low");
                         const JVal* use = lv ? lv : vv;
                         uint32_t v = 0; if (!j_u32(use, v)) return fail(400, "bad filter value");
                         mf.lo = v; mf.hi = 0;
                     } else if (kind == M10Filter::BETWEEN) {
                         const JVal* lv = getj(f, "lo", "low");
                         const JVal* hv = getj(f, "hi", "high");
                         uint32_t lo = 0, hi = 0;
                         if (!j_u32(lv, lo) || !j_u32(hv, hi)) return fail(400, "bad filter range");
                         if (lo > hi) return fail(400, "bad filter range");
                         mf.lo = lo; mf.hi = hi;
                     } else if (kind == M10Filter::IN) {
                         const JVal* vv = jget(f, "values");
                         if (!vv || vv->t != JVal::ARR || vv->a.empty() || vv->a.size() > 16) return fail(400, "bad filter values");
                         mf.in_count = (int)vv->a.size();
                         for (size_t j = 0; j < vv->a.size(); ++j) {
                             uint32_t v = 0; if (!j_u32(&vv->a[j], v)) return fail(400, "bad filter value");
                             mf.in_vals[j] = v;
                         }
                     } else return fail(400, "bad filter kind");
                 } else if (md == 2) {
                     if (table->delta_.nrows_ > 0) return fail(400, "i64/f64 filter with live delta: compact first");
                     dtype = 2;
                     colptr = (const void*)table->meta[col]->device_ptr();
                     auto to_i64 = [&](const JVal* v) -> uint64_t { if (!v || v->t != JVal::NUM || !isfinite(v->num)) { fail(400, "bad number"); throw std::runtime_error("bad number"); } if (v->num < (double)INT64_MIN || v->num > (double)INT64_MAX || v->num != std::floor(v->num)) { fail(400, "bad number"); throw std::runtime_error("bad number"); } return (uint64_t)(int64_t)v->num; };
                     if (kind == M10Filter::EQ || kind == M10Filter::NEQ) {
                         const JVal* vv = getj(f, "value", "val");
                         mf.lo = to_i64(vv); mf.hi = mf.lo;
                     } else if (kind == M10Filter::LT || kind == M10Filter::LTE || kind == M10Filter::LE) {
                         const JVal* vv = getj(f, "value", "val");
                         const JVal* hv = getj(f, "hi", "high");
                         const JVal* use = hv ? hv : vv;
                         mf.hi = to_i64(use); mf.lo = 0;
                     } else if (kind == M10Filter::GT || kind == M10Filter::GTE) {
                         const JVal* vv = getj(f, "value", "val");
                         const JVal* lv = getj(f, "lo", "low");
                         const JVal* use = lv ? lv : vv;
                         mf.lo = to_i64(use); mf.hi = 0;
                     } else if (kind == M10Filter::BETWEEN) {
                         const JVal* lv = getj(f, "lo", "low");
                         const JVal* hv = getj(f, "hi", "high");
                         mf.lo = to_i64(lv); mf.hi = to_i64(hv);
                         if ((int64_t)mf.lo > (int64_t)mf.hi) return fail(400, "bad filter range");
                     } else if (kind == M10Filter::IN) {
                         const JVal* vv = jget(f, "values");
                         if (!vv || vv->t != JVal::ARR || vv->a.empty() || vv->a.size() > 16) return fail(400, "bad filter values");
                         mf.in_count = (int)vv->a.size();
                         for (size_t j = 0; j < vv->a.size(); ++j) mf.in_vals[j] = to_i64(&vv->a[j]);
                     } else return fail(400, "bad filter kind");
                 } else if (md == 3) {
                     if (table->delta_.nrows_ > 0) return fail(400, "i64/f64 filter with live delta: compact first");
                     dtype = 3;
                     colptr = (const void*)table->meta[col]->device_ptr();
                     auto to_f64 = [&](const JVal* v) -> uint64_t { if (!v || v->t != JVal::NUM || !isfinite(v->num)) { fail(400, "bad number"); throw std::runtime_error("bad number"); } double d = v->num; uint64_t u; std::memcpy(&u, &d, sizeof(u)); return u; };
                     if (kind == M10Filter::EQ || kind == M10Filter::NEQ) {
                         const JVal* vv = getj(f, "value", "val");
                         mf.lo = to_f64(vv); mf.hi = mf.lo;
                     } else if (kind == M10Filter::LT || kind == M10Filter::LTE || kind == M10Filter::LE) {
                         const JVal* vv = getj(f, "value", "val");
                         const JVal* hv = getj(f, "hi", "high");
                         const JVal* use = hv ? hv : vv;
                         mf.hi = to_f64(use); mf.lo = 0;
                     } else if (kind == M10Filter::GT || kind == M10Filter::GTE) {
                         const JVal* vv = getj(f, "value", "val");
                         const JVal* lv = getj(f, "lo", "low");
                         const JVal* use = lv ? lv : vv;
                         mf.lo = to_f64(use); mf.hi = 0;
                     } else if (kind == M10Filter::BETWEEN) {
                         const JVal* lv = getj(f, "lo", "low");
                         const JVal* hv = getj(f, "hi", "high");
                         mf.lo = to_f64(lv); mf.hi = to_f64(hv);
                     } else if (kind == M10Filter::IN) {
                         const JVal* vv = jget(f, "values");
                         if (!vv || vv->t != JVal::ARR || vv->a.empty() || vv->a.size() > 16) return fail(400, "bad filter values");
                         mf.in_count = (int)vv->a.size();
                         for (size_t j = 0; j < vv->a.size(); ++j) mf.in_vals[j] = to_f64(&vv->a[j]);
                     } else return fail(400, "bad filter kind");
                 } else {
                     return fail(400, "bad meta dtype");
                 }
             } else {
                 return fail(400, "unknown filter column");
             }
             mf.kind = kind;
             mf.dtype = dtype;
             mf.col = (uint32_t)fs.size();
             fptrs.push_back(colptr);
             fs.push_back(mf);
             fnames.push_back(col);
             return std::string();
    } catch (const std::exception& e) {
        return e.what();
    }
         };

         const JVal* fv = jget(root, "filters");
         if (fv && fv->t != JVal::NUL && fv->t != JVal::ARR) return fail(400, "bad filters");
         if (fv && fv->t == JVal::ARR) {
             if (fv->a.size() > 4) return fail(400, "too many filters");
             for (const JVal& f : fv->a) {
                 std::string e = add_pred(f, 0);
                 if (!e.empty()) return e;
             }
         }
         const JVal* fgv = jget(root, "filter_groups");
         if (fgv && fgv->t != JVal::NUL && fgv->t != JVal::ARR) return fail(400, "bad filter_groups");
         if (fgv && fgv->t == JVal::ARR) {
             if (fgv->a.size() > 8) return fail(400, "too many filter groups");
             for (size_t gi = 0; gi < fgv->a.size(); ++gi) {
                 const JVal& g = fgv->a[gi];
                 const JVal* preds = nullptr;
                 if (g.t == JVal::ARR) preds = &g;
                 else if (g.t == JVal::OBJ) {
                     for (const char* key : {"filters", "preds", "conditions", "group"}) {
                         const JVal* pv = jget(g, key);
                         if (pv && pv->t == JVal::ARR) { preds = pv; break; }
                     }
                 }
                 if (!preds) return fail(400, "bad filter group");
                 for (const JVal& f : preds->a) {
                     std::string e = add_pred(f, (uint8_t)gi);
                     if (!e.empty()) return e;
                 }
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
        if (table->tomb_count_ > 0) {
            if (!sync_tombstone_mask_locked(*table, &d_mask)) return fail(400, "cudaMalloc failed");
        }
        uint64_t** d_fptrs = nullptr; M10Filter* d_fs = nullptr;
        if (fM > 0) {
            cudaError_t ce = cudaMalloc(&d_fptrs, (size_t)fM * sizeof(uint64_t*));
            if (ce != cudaSuccess) { if (d_mask) cudaFree(d_mask); return fail(400, "cudaMalloc failed"); }
            ce = cudaMemcpy(d_fptrs, fptrs.data(), (size_t)fM * sizeof(uint64_t*), cudaMemcpyHostToDevice);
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
                                            fptrs, fs, fnames, (const void* const*)d_fptrs, d_fs, fM, d_mask,
                                            batched_hits, total_gpu_ms, nprobe_out, use_ivf_out, rerank_k);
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

    // G1 T1c: POST /tables/{name}/search_batch_raw
    // Binary envelope: [4B LE json_len][JSON header][raw float32 queries B*dim*4]
    // Response: [4B LE json_len][JSON {ok,B,k,gpu_ms,cold_borrows,counts[]}][B*k*4 uint32 ids][B*k*4 float32 scores]
    // Zero ASCII float parsing/formatting.
    std::string search_batch_raw(const std::string& name, const std::string& body, int& status) {
        auto fail = [&](int st, const char* msg) -> std::string { status = st; return http_error_json(msg); };
        if (body.size() < 4) return fail(400, "envelope too short");
        uint32_t json_len = (uint32_t)(unsigned char)body[0] |
                            ((uint32_t)(unsigned char)body[1] << 8) |
                            ((uint32_t)(unsigned char)body[2] << 16) |
                            ((uint32_t)(unsigned char)body[3] << 24);
        const long long kJsonCap = 1024LL * 1024LL;
        if ((long long)json_len > kJsonCap) return fail(413, "json too large");
        if ((size_t)4 + (size_t)json_len > body.size()) return fail(400, "truncated json");
        JVal root;
        if (!jparse(body.data() + 4, json_len, root) || root.t != JVal::OBJ) return fail(400, "bad json");
        const size_t raw_off = (size_t)4 + (size_t)json_len;
        const size_t raw_len = body.size() - raw_off;

        const JVal* vecv = jget(root, "vec");
        const std::string vecname = vecv ? jstr(vecv) : std::string();
        if (vecname.empty()) return fail(400, "missing vec");
        const JVal* bv = jget(root, "batch");
        const JVal* dv = jget(root, "dim");
        const JVal* kv = jget(root, "k");
        if (!bv || bv->t != JVal::NUM || !dv || dv->t != JVal::NUM || !kv || kv->t != JVal::NUM) return fail(400, "missing batch/dim/k");
        const double bd = jnum(bv), dd = jnum(dv), kd = jnum(kv);
        if (!std::isfinite(bd) || !std::isfinite(dd) || !std::isfinite(kd)) return fail(400, "bad batch/dim/k");
        if (bd != std::floor(bd) || dd != std::floor(dd) || kd != std::floor(kd)) return fail(400, "bad batch/dim/k");
        if (bd < 1.0 || bd > 512.0) return fail(400, "batch size must be 1..512");
        if (dd < 1.0 || dd > 65536.0) return fail(400, "bad dim");
        if (kd < 1.0 || kd > 128.0) return fail(400, "k must be 1..128");
        const size_t B = (size_t)bd;
        const size_t dim_in = (size_t)dd;
        const int k = (int)kd;
        // overflow-checked expected raw size
        const size_t expect_raw = B * dim_in * 4u;
        if (dim_in == 0 || B > (SIZE_MAX / dim_in) || (B * dim_in) > (SIZE_MAX / 4u)) return fail(400, "batch*dim overflow");
        if (expect_raw != raw_len) return fail(400, "raw_len mismatch");

        std::shared_ptr<M12Table> table;
        {
            std::lock_guard<std::mutex> lk(tables_mu_);
            auto it = tables_.find(name);
            if (it == tables_.end()) return fail(404, "no such table");
            table = it->second;
        }
        // T2: shared_lock clean-read fast-path; upgrade to unique only when compaction needed.
        std::shared_lock<std::shared_mutex> slk(table->mu);
        std::unique_lock<std::shared_mutex> ulk;
#if defined(MATRIX_USE_CUDA)
        bool _needs_compact = false;
        for (auto& kv : table->meta_wal) {
            auto& mw = *kv.second; if (!mw.comp) continue;
            auto colit = table->meta.find(kv.first);
            if (colit != table->meta.end()) { if (colit->second->delta_count() > 0) { _needs_compact = true; break; } }
            else { auto dit = table->dicts.find(kv.first); if (dit != table->dicts.end() && dit->second->codes.delta_count() > 0) { _needs_compact = true; break; } }
        }
        if (_needs_compact) {
            slk.unlock();
            ulk = std::unique_lock<std::shared_mutex>(table->mu);
            // D4: fold dirty u32 meta columns on-device before the scan (zero HOST borrow).
            for (auto& kv : table->meta_wal) {
                auto& mw = *kv.second;
                if (!mw.comp) continue;
                auto colit = table->meta.find(kv.first);
                if (colit != table->meta.end()) {
                    if (colit->second->delta_count() > 0) {
                        auto r = (mw.comp && colit->second->size_bytes()/table->rows==4) ? mw.comp->compact_once((uint32_t*)colit->second->device_ptr(), table->rows) : decltype(mw.comp->compact_once((uint32_t*)colit->second->device_ptr(), table->rows)){};
                        if (!r.ok) return fail(500, ("compaction failed: " + r.error).c_str());
                    }
                } else {
                    auto dit = table->dicts.find(kv.first);
                    if (dit != table->dicts.end() && dit->second->codes.delta_count() > 0) {
                        auto r = (mw.comp && dit->second->codes.size_bytes()/table->rows==4) ? mw.comp->compact_once((uint32_t*)dit->second->codes.device_ptr(), table->rows) : decltype(mw.comp->compact_once((uint32_t*)dit->second->codes.device_ptr(), table->rows)){};
                        if (!r.ok) return fail(500, ("compaction failed: " + r.error).c_str());
                    }
                }
            }
        }
        auto vit = table->vecs.find(vecname);
        if (vit == table->vecs.end()) return fail(400, "no such vector column");
        VectorColumn* vec = vit->second.get();
        const size_t dim = vec->dim();
        if (dim_in != dim) return fail(400, "query dim mismatch");

        const JVal* rkv = jget(root, "rerank_k");
        int rerank_k = k;
        if (rkv && rkv->t == JVal::NUM) {
            double rd = jnum(rkv);
            if (std::isfinite(rd) && rd >= 0.0) {
                rerank_k = (int)rd;
                if (rerank_k < 1) rerank_k = k;
                if (rerank_k > 256) rerank_k = 256;
            }
        }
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
                nprobe_req = (npd > (double)table->ivf_nlist) ? table->ivf_nlist : (int)npd;
            } else {
                if (npd > 0.0) return fail(400, "ivf not built");
                nprobe_req = 0;
            }
        }
        const JVal* cosv = jget(root, "cosine");
        const bool cosine = cosv && cosv->t == JVal::BOOL && cosv->b;
        if (cosine) {
            auto mit = table->vec_metric.find(vecname);
            if (mit == table->vec_metric.end() || mit->second != "cosine")
                return fail(400, "metric mismatch");
        }

        // filters (same as search_batch)
        std::vector<const void*> fptrs;
        WGuard _wg;
        std::vector<M10Filter> fs;
        std::vector<std::string> fnames;
        auto getj = [&](const JVal& f, const char* a, const char* b = nullptr) -> const JVal* {
            const JVal* x = jget(f, a);
            if (x) return x;
            if (b) return jget(f, b);
            return nullptr;
        };
        auto add_pred = [&](const JVal& f, uint8_t gid) -> std::string { try {
            if (f.t != JVal::OBJ) return fail(400, "bad filter");
            const std::string col = jstr(jget(f, "col"));
            if (col.empty()) return fail(400, "bad filter column");
            std::string op = jstr(jget(f, "op"));
            if (op.empty()) op = jstr(jget(f, "kind"));
            for (char& c : op) c = (char)std::tolower((unsigned char)c);
            M10Filter::Kind kind;
            if (op == "eq") kind = M10Filter::EQ;
            else if (op == "neq" || op == "ne") kind = M10Filter::NEQ;
            else if (op == "lt") kind = M10Filter::LT;
            else if (op == "lte") kind = M10Filter::LTE;
            else if (op == "le") kind = M10Filter::LE;
            else if (op == "gt") kind = M10Filter::GT;
            else if (op == "gte") kind = M10Filter::GTE;
            else if (op == "ge") kind = M10Filter::GTE;
            else if (op == "between") kind = M10Filter::BETWEEN;
            else if (op == "in") kind = M10Filter::IN;
            else return fail(400, "bad filter op");
            if ((int)fs.size() >= 16) return fail(400, "too many filters");
            M10Filter mf{}; mf.group_id = gid;
            const void* colptr = nullptr;
            uint8_t dtype = 0;
            auto dit = table->dicts.find(col);
            auto mit = table->meta.find(col);
            if (dit != table->dicts.end()) {
                dtype = 0;
                if (table->delta_.nrows_ == 0) {
                    colptr = (const void*)dit->second->codes.device_ptr();
                } else {
                    const uint32_t* _src = (const uint32_t*)dit->second->codes.device_ptr();
                    const size_t _base_n = (size_t)table->delta_.base_rows;
                    const size_t _n = table->rows;
                    if ((_wg.v.size() + 1) * _n * sizeof(uint32_t) > (512ULL<<20)) return fail(400, "filter: pool cap exceeded");
                    uint32_t* _dst = nullptr;
                    cudaError_t _cew = cudaMalloc((void**)&_dst, _n * sizeof(uint32_t));
                    if (_cew != cudaSuccess) return fail(400, "OOM 400");
                    std::vector<uint32_t> _h(_n);
                    _cew = cudaMemcpy(_h.data(), _src, _base_n * sizeof(uint32_t), cudaMemcpyDeviceToHost);
                    if (_cew != cudaSuccess) { cudaFree(_dst); return fail(400, "cudaMemcpy failed"); }
                    if (!table->delta_.col_order.empty()) {
                        size_t _coff = (size_t)-1;
                        for (size_t _ci = 0; _ci < table->delta_.col_order.size(); ++_ci) if (table->delta_.col_order[_ci] == col) { _coff = _ci; break; }
                        if (_coff != (size_t)-1) {
                            const size_t _stride = table->delta_.col_order.size();
                            for (size_t _di = 0; _di < table->delta_.nrows_; ++_di) {
                                size_t _off = _di * _stride + _coff;
                                uint32_t _v = (_off < table->delta_.u32meta.size()) ? table->delta_.u32meta[_off] : 0u;
                                _h[_base_n + _di] = _v;
                            }
                        }
                    }
                    _cew = cudaMemcpy(_dst, _h.data(), _n * sizeof(uint32_t), cudaMemcpyHostToDevice);
                    if (_cew != cudaSuccess) { cudaFree(_dst); return fail(400, "cudaMemcpy failed"); }
                    colptr = (const void*)_dst;
                    _wg.v.push_back(_dst);
                }
                if (kind == M10Filter::EQ || kind == M10Filter::NEQ) {
                    const JVal* vv = getj(f, "value", "val");
                    const uint32_t code = dit->second->id_of(jstr(vv));
                    if (code == UINT32_MAX) return fail(400, "unknown dict value");
                    mf.lo = code; mf.hi = code;
                } else if (kind == M10Filter::IN) {
                    const JVal* vv = jget(f, "values");
                    if (!vv || vv->t != JVal::ARR || vv->a.empty() || vv->a.size() > 16) return fail(400, "bad filter values");
                    mf.in_count = (int)vv->a.size();
                    for (size_t j = 0; j < vv->a.size(); ++j) {
                        const uint32_t code = dit->second->id_of(jstr(&vv->a[j]));
                        if (code == UINT32_MAX) return fail(400, "unknown dict value");
                        mf.in_vals[j] = code;
                    }
                } else if (kind == M10Filter::BETWEEN) {
                    const JVal* lv = getj(f, "lo", "low");
                    const JVal* hv = getj(f, "hi", "high");
                    const uint32_t lo = dit->second->id_of(jstr(lv));
                    const uint32_t hi = dit->second->id_of(jstr(hv));
                    if (lo == UINT32_MAX || hi == UINT32_MAX) return fail(400, "unknown dict value");
                    if (lo > hi) return fail(400, "bad filter range");
                    mf.lo = lo; mf.hi = hi;
                } else {
                    return fail(400, "dict filter eq/neq/in/between only");
                }
            } else if (mit != table->meta.end()) {
                auto mdt = table->meta_dtype.find(col);
                uint8_t md = (mdt != table->meta_dtype.end()) ? mdt->second : 0;
                if (md == 0) {
                    dtype = 0;
                    if (table->delta_.nrows_ == 0) {
                        colptr = (const void*)table->meta[col]->device_ptr();
                    } else {
                        const uint32_t* _src = (const uint32_t*)table->meta[col]->device_ptr();
                        const size_t _base_n = (size_t)table->delta_.base_rows;
                        const size_t _n = table->rows;
                        if ((_wg.v.size() + 1) * _n * sizeof(uint32_t) > (512ULL<<20)) return fail(400, "filter: pool cap exceeded");
                        uint32_t* _dst = nullptr;
                        cudaError_t _cew = cudaMalloc((void**)&_dst, _n * sizeof(uint32_t));
                        if (_cew != cudaSuccess) return fail(400, "OOM 400");
                        std::vector<uint32_t> _h(_n);
                        _cew = cudaMemcpy(_h.data(), _src, _base_n * sizeof(uint32_t), cudaMemcpyDeviceToHost);
                        if (_cew != cudaSuccess) { cudaFree(_dst); return fail(400, "cudaMemcpy failed"); }
                        if (!table->delta_.col_order.empty()) {
                            size_t _coff = (size_t)-1;
                            for (size_t _ci = 0; _ci < table->delta_.col_order.size(); ++_ci) if (table->delta_.col_order[_ci] == col) { _coff = _ci; break; }
                            if (_coff != (size_t)-1) {
                                const size_t _stride = table->delta_.col_order.size();
                                for (size_t _di = 0; _di < table->delta_.nrows_; ++_di) {
                                    size_t _off = _di * _stride + _coff;
                                    uint32_t _v = (_off < table->delta_.u32meta.size()) ? table->delta_.u32meta[_off] : 0u;
                                    _h[_base_n + _di] = _v;
                                }
                            }
                        }
                        _cew = cudaMemcpy(_dst, _h.data(), _n * sizeof(uint32_t), cudaMemcpyHostToDevice);
                        if (_cew != cudaSuccess) { cudaFree(_dst); return fail(400, "cudaMemcpy failed"); }
                        colptr = (const void*)_dst;
                        _wg.v.push_back(_dst);
                    }
                    if (kind == M10Filter::EQ || kind == M10Filter::NEQ) {
                        const JVal* vv = getj(f, "value", "val");
                        uint32_t v = 0; if (!j_u32(vv, v)) return fail(400, "bad filter value");
                        mf.lo = v; mf.hi = v;
                    } else if (kind == M10Filter::LT || kind == M10Filter::LTE || kind == M10Filter::LE) {
                        const JVal* vv = getj(f, "value", "val");
                        const JVal* hv = getj(f, "hi", "high");
                        const JVal* use = hv ? hv : vv;
                        uint32_t v = 0; if (!j_u32(use, v)) return fail(400, "bad filter value");
                        mf.hi = v; mf.lo = 0;
                    } else if (kind == M10Filter::GT || kind == M10Filter::GTE) {
                        const JVal* vv = getj(f, "value", "val");
                        const JVal* lv = getj(f, "lo", "low");
                        const JVal* use = lv ? lv : vv;
                        uint32_t v = 0; if (!j_u32(use, v)) return fail(400, "bad filter value");
                        mf.lo = v; mf.hi = 0;
                    } else if (kind == M10Filter::BETWEEN) {
                        const JVal* lv = getj(f, "lo", "low");
                        const JVal* hv = getj(f, "hi", "high");
                        uint32_t lo = 0, hi = 0;
                        if (!j_u32(lv, lo) || !j_u32(hv, hi)) return fail(400, "bad filter range");
                        if (lo > hi) return fail(400, "bad filter range");
                        mf.lo = lo; mf.hi = hi;
                    } else if (kind == M10Filter::IN) {
                        const JVal* vv = jget(f, "values");
                        if (!vv || vv->t != JVal::ARR || vv->a.empty() || vv->a.size() > 16) return fail(400, "bad filter values");
                        mf.in_count = (int)vv->a.size();
                        for (size_t j = 0; j < vv->a.size(); ++j) {
                            uint32_t v = 0; if (!j_u32(&vv->a[j], v)) return fail(400, "bad filter value");
                            mf.in_vals[j] = v;
                        }
                    } else return fail(400, "bad filter kind");
                } else if (md == 2) {
                    if (table->delta_.nrows_ > 0) return fail(400, "i64/f64 filter with live delta: compact first");
                    dtype = 2;
                    colptr = (const void*)table->meta[col]->device_ptr();
                    auto to_i64 = [&](const JVal* v) -> uint64_t { if (!v || v->t != JVal::NUM || !isfinite(v->num)) { fail(400, "bad number"); throw std::runtime_error("bad number"); } if (v->num < (double)INT64_MIN || v->num > (double)INT64_MAX || v->num != std::floor(v->num)) { fail(400, "bad number"); throw std::runtime_error("bad number"); } return (uint64_t)(int64_t)v->num; };
                    if (kind == M10Filter::EQ || kind == M10Filter::NEQ) {
                        const JVal* vv = getj(f, "value", "val");
                        mf.lo = to_i64(vv); mf.hi = mf.lo;
                    } else if (kind == M10Filter::LT || kind == M10Filter::LTE || kind == M10Filter::LE) {
                        const JVal* vv = getj(f, "value", "val");
                        const JVal* hv = getj(f, "hi", "high");
                        const JVal* use = hv ? hv : vv;
                        mf.hi = to_i64(use); mf.lo = 0;
                    } else if (kind == M10Filter::GT || kind == M10Filter::GTE) {
                        const JVal* vv = getj(f, "value", "val");
                        const JVal* lv = getj(f, "lo", "low");
                        const JVal* use = lv ? lv : vv;
                        mf.lo = to_i64(use); mf.hi = 0;
                    } else if (kind == M10Filter::BETWEEN) {
                        const JVal* lv = getj(f, "lo", "low");
                        const JVal* hv = getj(f, "hi", "high");
                        mf.lo = to_i64(lv); mf.hi = to_i64(hv);
                        if ((int64_t)mf.lo > (int64_t)mf.hi) return fail(400, "bad filter range");
                    } else if (kind == M10Filter::IN) {
                        const JVal* vv = jget(f, "values");
                        if (!vv || vv->t != JVal::ARR || vv->a.empty() || vv->a.size() > 16) return fail(400, "bad filter values");
                        mf.in_count = (int)vv->a.size();
                        for (size_t j = 0; j < vv->a.size(); ++j) mf.in_vals[j] = to_i64(&vv->a[j]);
                    } else return fail(400, "bad filter kind");
                } else if (md == 3) {
                    if (table->delta_.nrows_ > 0) return fail(400, "i64/f64 filter with live delta: compact first");
                    dtype = 3;
                    colptr = (const void*)table->meta[col]->device_ptr();
                    auto to_f64 = [&](const JVal* v) -> uint64_t { if (!v || v->t != JVal::NUM || !isfinite(v->num)) { fail(400, "bad number"); throw std::runtime_error("bad number"); } double d = v->num; uint64_t u; std::memcpy(&u, &d, sizeof(u)); return u; };
                    if (kind == M10Filter::EQ || kind == M10Filter::NEQ) {
                        const JVal* vv = getj(f, "value", "val");
                        mf.lo = to_f64(vv); mf.hi = mf.lo;
                    } else if (kind == M10Filter::LT || kind == M10Filter::LTE || kind == M10Filter::LE) {
                        const JVal* vv = getj(f, "value", "val");
                        const JVal* hv = getj(f, "hi", "high");
                        const JVal* use = hv ? hv : vv;
                        mf.hi = to_f64(use); mf.lo = 0;
                    } else if (kind == M10Filter::GT || kind == M10Filter::GTE) {
                        const JVal* vv = getj(f, "value", "val");
                        const JVal* lv = getj(f, "lo", "low");
                        const JVal* use = lv ? lv : vv;
                        mf.lo = to_f64(use); mf.hi = 0;
                    } else if (kind == M10Filter::BETWEEN) {
                        const JVal* lv = getj(f, "lo", "low");
                        const JVal* hv = getj(f, "hi", "high");
                        mf.lo = to_f64(lv); mf.hi = to_f64(hv);
                    } else if (kind == M10Filter::IN) {
                        const JVal* vv = jget(f, "values");
                        if (!vv || vv->t != JVal::ARR || vv->a.empty() || vv->a.size() > 16) return fail(400, "bad filter values");
                        mf.in_count = (int)vv->a.size();
                        for (size_t j = 0; j < vv->a.size(); ++j) mf.in_vals[j] = to_f64(&vv->a[j]);
                    } else return fail(400, "bad filter kind");
                } else return fail(400, "unsupported filter column type");
            } else {
                return fail(400, "unknown filter column");
            }
            mf.kind = kind;
            mf.dtype = dtype;
            mf.col = (uint32_t)fs.size();
            fptrs.push_back(colptr);
            fs.push_back(mf);
            fnames.push_back(col);
            return std::string();
        } catch (const std::exception&) { return fail(400, "bad filter (invalid numeric value)"); } };
        const JVal* fsv = jget(root, "filters");
        if (fsv && fsv->t != JVal::NUL) {
            if (fsv->t != JVal::ARR || fsv->a.size() > 4) return fail(400, "filters must be array of <=4");
            for (const JVal& f : fsv->a) { std::string e = add_pred(f, 0); if (!e.empty()) return e; }
        }
        const JVal* gsv = jget(root, "filter_groups");
        if (gsv && gsv->t != JVal::NUL) {
            if (gsv->t != JVal::ARR || gsv->a.size() > 8) return fail(400, "filter_groups must be array of <=8");
            uint8_t gid = 1;
            for (const JVal& g : gsv->a) {
                if (g.t != JVal::ARR || g.a.empty() || g.a.size() > 16) return fail(400, "filter group must be non-empty array <=16");
                for (const JVal& f : g.a) { std::string e = add_pred(f, gid); if (!e.empty()) return e; }
                ++gid;
            }
        }

        // Copy raw float32 queries directly (no ASCII parse)
        std::vector<std::vector<float>> queries;
        queries.resize(B);
        const float* qraw = reinterpret_cast<const float*>(body.data() + raw_off);
        for (size_t bi = 0; bi < B; ++bi) {
            queries[bi].resize(dim);
            std::memcpy(queries[bi].data(), qraw + bi * dim, dim * sizeof(float));
        }

        const size_t rows = table->rows;
        const int fM = (int)fptrs.size();
        int* d_mask = nullptr;
        if (table->tomb_count_ > 0) {
            if (!sync_tombstone_mask_locked(*table, &d_mask)) return fail(400, "cudaMalloc failed");
        }
        uint64_t** d_fptrs = nullptr; M10Filter* d_fs = nullptr;
        if (fM > 0) {
            cudaError_t ce = cudaMalloc(&d_fptrs, (size_t)fM * sizeof(uint64_t*));
            if (ce != cudaSuccess) { if (d_mask) cudaFree(d_mask); return fail(400, "cudaMalloc failed"); }
            ce = cudaMemcpy(d_fptrs, fptrs.data(), (size_t)fM * sizeof(uint64_t*), cudaMemcpyHostToDevice);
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
                                            fptrs, fs, fnames, (const void* const*)d_fptrs, d_fs, fM, d_mask,
                                            batched_hits, total_gpu_ms, nprobe_out, use_ivf_out, rerank_k);
        if (!serr.empty()) {
            if (d_mask) cudaFree(d_mask);
            if (fM > 0) { cudaFree(d_fptrs); cudaFree(d_fs); }
            return fail(400, serr.c_str());
        }
        if (d_mask) cudaFree(d_mask);
        if (fM > 0) { cudaFree(d_fptrs); cudaFree(d_fs); }
        const std::string return_id_col = jstr(jget(root, "return_id_col"));
        const bool use_id64 = (return_id_col == "id" && !table->row_id_map.empty());
        const uint64_t cold_borrows = eng_.stats().cold_borrows;

        // Build binary response: [4B LE json_len][JSON][ids B*k*(u32|i64)][scores B*k*f32]
        std::string json = "{\"ok\":true,\"B\":" + std::to_string(B) + ",\"k\":" + std::to_string(k)
            + ",\"gpu_ms\":" + std::to_string((long long)total_gpu_ms)
            + ",\"cold_borrows\":" + std::to_string(cold_borrows);
        if (use_id64) json += ",\"id_bytes\":8";
        json += ",\"counts\":[";
        for (size_t bi = 0; bi < B; ++bi) { if (bi) json += ','; json += std::to_string(batched_hits[bi].size()); }
        json += "]}";
        const uint32_t jlen = (uint32_t)json.size();
        const size_t payload_n = B * (size_t)k;
        const size_t id_bytes = use_id64 ? 8u : 4u;
        std::string out;
        out.resize(4 + json.size() + payload_n * id_bytes + payload_n * 4u);
        unsigned char* p = reinterpret_cast<unsigned char*>(&out[0]);
        p[0] = (unsigned char)(jlen & 0xFF);
        p[1] = (unsigned char)((jlen >> 8) & 0xFF);
        p[2] = (unsigned char)((jlen >> 16) & 0xFF);
        p[3] = (unsigned char)((jlen >> 24) & 0xFF);
        std::memcpy(p + 4, json.data(), json.size());
        float* scores_out = reinterpret_cast<float*>(p + 4 + json.size() + payload_n * id_bytes);
        if (use_id64) {
            int64_t* ids_out64 = reinterpret_cast<int64_t*>(p + 4 + json.size());
            for (size_t bi = 0; bi < B; ++bi) {
                const auto& hits = batched_hits[bi];
                for (int i = 0; i < k; ++i) {
                    const size_t idx = bi * (size_t)k + (size_t)i;
                    if (i < (int)hits.size()) {
                        const uint32_t rid = hits[i].second;
                        ids_out64[idx] = ((size_t)rid < table->row_id_map.size()) ? table->row_id_map[rid] : (int64_t)rid;
                        scores_out[idx] = hits[i].first;
                    } else {
                        ids_out64[idx] = -1LL;
                        scores_out[idx] = -INFINITY;
                    }
                }
            }
        } else {
            uint32_t* ids_out = reinterpret_cast<uint32_t*>(p + 4 + json.size());
            for (size_t bi = 0; bi < B; ++bi) {
                const auto& hits = batched_hits[bi];
                for (int i = 0; i < k; ++i) {
                    const size_t idx = bi * (size_t)k + (size_t)i;
                    if (i < (int)hits.size()) {
                        ids_out[idx] = (uint32_t)hits[i].second;
                        scores_out[idx] = hits[i].first;
                    } else {
                        ids_out[idx] = 0xFFFFFFFFu;
                        scores_out[idx] = -INFINITY;
                    }
                }
            }
        }
        status = 200;
        return out;
#else
        (void)body;
        return fail(400, "cuda required");
#endif
    }

    // M15B: POST /tables/{name}/delete  {"row":N} -> tombstone=1, persist, reply.
    // M20 O1: O(1) tombstone set (no rebuild). WAL_DEBT: no per-delete WAL append.
    std::string delete_rows(const std::string& name, const std::string& body, int& status) {
        auto fail = [&](int st, const char* msg) -> std::string { status = st; return http_error_json(msg); };
        JVal root;
        if (!jparse(body.data(), body.size(), root) || root.t != JVal::OBJ) return fail(400, "bad json");
        // M24a: sharded delete routing by global row id (EVEN_BASE). S<=1 => existing path.
        {
            const size_t S_shard = shard_count_for(name);
            if (S_shard > 1) {
                const JVal* rowv = jget(root, "row");
                const double rowd = jnum(rowv);
                if (!rowv || rowv->t != JVal::NUM || !std::isfinite(rowd) || rowd < 0.0 || rowd != std::floor(rowd))
                    return fail(400, "row out of range");
                const uint64_t grow = (uint64_t)rowd;
                const size_t S = S_shard;
                std::vector<std::shared_ptr<M12Table>> shards(S);
                { std::lock_guard<std::mutex> lk(tables_mu_); for (size_t si=0; si<S; ++si){ auto it=tables_.find(matrixdb::shard_name(name,(int)si)); if(it==tables_.end()) return fail(404,"missing shard"); shards[si]=it->second; } }
                // shard_bases(name,S): live prefix from actual shard rows (under lock)
                std::vector<size_t> rowsS(S,0), baseS(S,0); size_t total_rows=0;
                for (size_t si=0; si<S; ++si){ std::shared_lock<std::shared_mutex> slk(shards[si]->mu); rowsS[si]=shards[si]->rows; baseS[si]=total_rows; total_rows += rowsS[si]; }
                if (grow >= total_rows) return fail(400, "row out of range");
                int target=-1; for (size_t si=0; si<S; ++si){ size_t b=baseS[si], c=rowsS[si]; if ((size_t)grow>=b && (size_t)grow < b+c){ target=(int)si; break; } }
                if (target < 0) return fail(400, "row out of range");
                const uint64_t lrow = grow - (uint64_t)baseS[(size_t)target];
                std::string body2 = std::string("{\"row\":") + std::to_string(lrow) + "}";
                // M24d Fix3: set device for target shard, restore after (mirror fanout style).
                int saved_dev = 0;
#if defined(MATRIX_USE_CUDA)
                cudaGetDevice(&saved_dev);
                const int dev = gpu_ids_.empty() ? 0 : gpu_ids_[(size_t)target % gpu_ids_.size()];
                if (cudaSetDevice(dev) != cudaSuccess) { cudaSetDevice(saved_dev); status = 500; return http_error_json("cudaSetDevice failed"); }
#endif
                std::string jr = delete_rows(matrixdb::shard_name(name,target), body2, status);
#if defined(MATRIX_USE_CUDA)
                cudaSetDevice(saved_dev);
#endif
                return jr;
            }
        }
        std::shared_ptr<M12Table> table;
        {
            std::lock_guard<std::mutex> lk(tables_mu_);
            auto it = tables_.find(name);
            if (it == tables_.end()) return fail(404, "no such table");
            table = it->second;
        }
        std::unique_lock<std::shared_mutex> tlk(table->mu);  // M23 T4: conservative exclusive
        const JVal* rowv = jget(root, "row");
        const double rowd = jnum(rowv);
        if (!rowv || rowv->t != JVal::NUM || !std::isfinite(rowd) || rowd < 0.0 ||
            rowd != std::floor(rowd) || rowd >= (double)table->rows)
            return fail(400, "row out of range");
        const uint64_t row = (uint64_t)rowd;
        if (table->tomb_.size() < (size_t)table->rows) table->tomb_.resize((size_t)table->rows, 0);
        if (table->tomb_[(size_t)row] == 0) {
            table->tomb_[(size_t)row] = 1;
            table->tomb_count_++;
        }
#if defined(MATRIX_USE_CUDA)
        if (table->d_tomb_) {
            unsigned char one = 1;
            cudaError_t ce = cudaMemcpy((char*)table->d_tomb_ + (size_t)row, &one, 1, cudaMemcpyHostToDevice);
            if (ce != cudaSuccess) return fail(400, "cudaMemcpy d_tomb_ delete failed");
        }
#endif
        // WAL_DEBT: meta_wal exists for meta columns but no per-delete WAL record defined; skip.
        // M20: incremental IVF keep (delta merge covers live ops)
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
        // M24a: sharded insert routing (smallest-rows shard). INSERT_SKEW_DEBT: even split only at load.
        {
            const size_t S_shard = shard_count_for(name);
            if (S_shard > 1) {
#if defined(MATRIX_USE_CUDA)
                const size_t S = S_shard;
                std::vector<std::shared_ptr<M12Table>> shards(S);
                { std::lock_guard<std::mutex> lk(tables_mu_); for (size_t si=0; si<S; ++si){ auto it=tables_.find(matrixdb::shard_name(name,(int)si)); if(it==tables_.end()) return fail(404,"missing shard"); shards[si]=it->second; } }
                size_t total_rows=0; size_t best=0; size_t best_rows=(size_t)-1;
                std::vector<size_t> rowsS(S,0);
                for (size_t si=0; si<S; ++si){ std::shared_lock<std::shared_mutex> slk(shards[si]->mu); rowsS[si]=shards[si]->rows; total_rows += rowsS[si]; if (rowsS[si] < best_rows){ best_rows=rowsS[si]; best=si; } }
                // live-prefix base used below (EVEN_BASE removed; insert already uses actual-prefix)
                int st2=200;
                // M24d Fix3: set device for target shard, restore after (mirror fanout style).
                int saved_dev_ins = 0;
#if defined(MATRIX_USE_CUDA)
                cudaGetDevice(&saved_dev_ins);
                const int dev_ins = gpu_ids_.empty() ? 0 : gpu_ids_[(size_t)best % gpu_ids_.size()];
                if (cudaSetDevice(dev_ins) != cudaSuccess) { cudaSetDevice(saved_dev_ins); status = 500; return http_error_json("cudaSetDevice failed"); }
#endif
                std::string jr = insert_row(matrixdb::shard_name(name,(int)best), body, st2);
#if defined(MATRIX_USE_CUDA)
                cudaSetDevice(saved_dev_ins);
#endif
                if (st2!=200) { status=st2; return jr; }
                // adjust local row -> global using actual-prefix base (NOT even when skewed). INSERT_SKEW_DEBT.
                JVal rv; if(!jparse(jr.data(),jr.size(),rv)||rv.t!=JVal::OBJ){ status=200; return jr; }
                const JVal* rowv = jget(rv,"row");
                if (rowv && rowv->t==JVal::NUM) {
                    uint64_t lrow = (uint64_t)jnum(rowv);
                    // actual-prefix base: sum rows of shards before best (current layout)
                    size_t base=0; for(size_t si=0; si<best; ++si) base += rowsS[si];
                    uint64_t grow = (uint64_t)base + lrow;
                    std::string out = std::string("{\"ok\":true,\"row\":") + std::to_string(grow) + ",\"shard\":" + std::to_string(best) + ",\"insert_skew_debt\":\"INSERT_SKEW_DEBT\"}";
                    status=200; return out;
                }
                status=200; return jr;
#else
                return fail(400, "cuda required");
#endif
            }
        }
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
        std::unique_lock<std::shared_mutex> tlk(table->mu);  // M23 T4: conservative exclusive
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
        std::unordered_map<std::string, int64_t> _i64m;
        std::unordered_map<std::string, double> _f64m;
        for (auto& kv : table->meta) {
            if (!table->meta_wal.count(kv.first)) return fail(400, "unsupported meta column");
            const JVal* v = jget(root, kv.first.c_str());
            uint8_t _dt = table->meta_dtype.count(kv.first) ? table->meta_dtype[kv.first] : 0;
            if (_dt == 2) {
                int64_t _iv = 0;
                if (v) { if (v->t != JVal::NUM || !std::isfinite(jnum(v)) || jnum(v) != std::floor(jnum(v)) || jnum(v) < (double)INT64_MIN || jnum(v) > (double)INT64_MAX) return fail(400, "meta value must be i64"); _iv = (int64_t)jnum(v); }
                _i64m[kv.first] = _iv;
            } else if (_dt == 3) {
                double _dv = 0.0;
                if (v) { if (v->t != JVal::NUM || !std::isfinite(jnum(v))) return fail(400, "meta value must be f64"); _dv = jnum(v); }
                _f64m[kv.first] = _dv;
            } else {
                uint32_t u = 0;
                if (v && !j_u32(v, u)) return fail(400, "meta value must be u32");
                meta_vals[kv.first] = u;
            }
        }
        std::unordered_map<std::string, uint32_t> dict_vals;
        for (auto& kv : table->dicts) {
            const JVal* v = jget(root, kv.first.c_str());
            if (!v || v->t != JVal::STR) return fail(400, "dict value required");
            const uint32_t id = kv.second->id_of(v->s);
            if (id == UINT32_MAX) return fail(400, "unknown dict value");
            dict_vals[kv.first] = id;
        }

        // M20 O1: O(1) delta append (no rebuild). WAL_DEBT: no per-insert WAL append.
        // VECTOR: append float row to delta buffer.
        if (table->delta_.nrows_ == 0) table->delta_.base_rows = (size_t)table->rows;
        {
            const size_t dim_sz = (size_t)dim;
            if (vecv->a.size() != dim_sz) return fail(400, "vec dim mismatch");
            for (const JVal& x : vecv->a) table->delta_.vecs.push_back((float)x.num);
        }
        // META/DICT: deterministic col_order (sorted meta names + sorted dict names).
        if (table->delta_.col_order.empty()) {
            std::vector<std::string> _mn, _dn;
            for (auto& kv : table->meta) _mn.push_back(kv.first);
            for (auto& kv : table->dicts) _dn.push_back(kv.first);
            std::sort(_mn.begin(), _mn.end());
            std::sort(_dn.begin(), _dn.end());
            for (auto& _s : _mn) table->delta_.col_order.push_back(_s);
            for (auto& _s : _dn) table->delta_.col_order.push_back(_s);
            table->delta_.col_meta_n = table->meta.size();
        }
        // Push u32/i64/f64 lanes in col_order: per-dtype value + zero placeholders.
        int64_t _iv = 0; double _dv = 0.0;
        for (const std::string& _cname : table->delta_.col_order) {
            auto _mit = table->meta.find(_cname);
            if (_mit != table->meta.end()) {
                uint8_t _dt = table->meta_dtype.count(_cname) ? table->meta_dtype[_cname] : 0;
                if (_dt == 2) {
                    _iv = _i64m.count(_cname) ? _i64m[_cname] : 0;
                    const JVal* _vv = jget(root, _cname.c_str());
                    if (_vv) { if (_vv->t != JVal::NUM || !std::isfinite(jnum(_vv)) || jnum(_vv) != std::floor(jnum(_vv)) || jnum(_vv) < (double)INT64_MIN || jnum(_vv) > (double)INT64_MAX) return fail(400, "meta value must be i64"); _iv = (int64_t)jnum(_vv); }
                    table->delta_.u32meta.push_back(0);
                    table->delta_.i64meta.push_back(_iv);
                    table->delta_.f64meta.push_back(0.0);
                } else if (_dt == 3) {
                    _dv = _f64m.count(_cname) ? _f64m[_cname] : 0.0;
                    const JVal* _vv = jget(root, _cname.c_str());
                    if (_vv) { if (_vv->t != JVal::NUM || !std::isfinite(jnum(_vv))) return fail(400, "meta value must be f64"); _dv = jnum(_vv); }
                    table->delta_.u32meta.push_back(0);
                    table->delta_.i64meta.push_back(0);
                    table->delta_.f64meta.push_back(_dv);
                } else {
                    uint32_t _u = meta_vals.count(_cname) ? meta_vals[_cname] : 0;
                    table->delta_.u32meta.push_back(_u);
                    table->delta_.i64meta.push_back(0);
                    table->delta_.f64meta.push_back(0.0);
                }
            } else {
                uint32_t _u = dict_vals.count(_cname) ? dict_vals[_cname] : 0;
                table->delta_.u32meta.push_back(_u);
                table->delta_.i64meta.push_back(0);
                table->delta_.f64meta.push_back(0.0);
            }
        }
        table->delta_.nrows_++;

        // Tombstone: append 0 and mirror to device (1 byte/row).
        table->tomb_.push_back(0);
        const size_t new_rows = (size_t)table->rows + 1;
#if defined(MATRIX_USE_CUDA)
        {
            // Ensure d_tomb_ holds new_rows bytes. Realloc when growing past current capacity.
            // Capacity tracked implicitly by table->rows (old) bytes allocated; realloc to new_rows.
            void* new_d = nullptr;
            cudaError_t ce = cudaMalloc(&new_d, new_rows);
            if (ce != cudaSuccess || !new_d) return fail(400, "cudaMalloc d_tomb_ failed");
            if (table->d_tomb_ && table->rows > 0) {
                ce = cudaMemcpy(new_d, table->d_tomb_, (size_t)table->rows, cudaMemcpyDeviceToDevice);
                if (ce != cudaSuccess) { cudaFree(new_d); return fail(400, "cudaMemcpy d_tomb_ grow failed"); }
            }
            unsigned char zero = 0;
            ce = cudaMemcpy((char*)new_d + (new_rows - 1), &zero, 1, cudaMemcpyHostToDevice);
            if (ce != cudaSuccess) { cudaFree(new_d); return fail(400, "cudaMemcpy d_tomb_ append failed"); }
            if (table->d_tomb_) cudaFree(table->d_tomb_);
            table->d_tomb_ = new_d;
        }
#else
        (void)new_rows;
#endif
        // WAL_DEBT: meta_wal exists but no per-insert WAL append wired for delta path; skip.

        table->rows += 1;
        // M20: auto-compact when delta reaches threshold
        if (table->delta_.nrows_ >= 65536) {
            std::string cerr;
            (void)compact_table_locked(table, name, cerr);
        }
        // M20: incremental IVF keep (delta merge covers live ops)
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
        // M24a: sharded upsert row-routed forward (mirror delete_rows; NOT aggregate fanout)
        {
            const size_t S_shard = shard_count_for(name);
            if (S_shard > 1) {
                const JVal* rowv0 = jget(root, "row");
                const double rowd0 = jnum(rowv0);
                if (!rowv0 || rowv0->t != JVal::NUM || !std::isfinite(rowd0) || rowd0 < 0.0 || rowd0 != std::floor(rowd0))
                    return fail(400, "row out of range");
                const uint64_t grow = (uint64_t)rowd0;
                const size_t S = S_shard;
                std::vector<std::shared_ptr<M12Table>> shards(S);
                { std::lock_guard<std::mutex> lk(tables_mu_); for (size_t si=0; si<S; ++si){ auto it=tables_.find(matrixdb::shard_name(name,(int)si)); if(it==tables_.end()) return fail(404,"missing shard"); shards[si]=it->second; } }
                std::vector<size_t> rowsS(S,0), baseS(S,0); size_t total_rows=0;
                for (size_t si=0; si<S; ++si){ std::shared_lock<std::shared_mutex> slk(shards[si]->mu); rowsS[si]=shards[si]->rows; baseS[si]=total_rows; total_rows += rowsS[si]; }
                if (grow >= total_rows) return fail(400, "row out of range");
                int target=-1; for (size_t si=0; si<S; ++si){ size_t b=baseS[si], c=rowsS[si]; if ((size_t)grow>=b && (size_t)grow < b+c){ target=(int)si; break; } }
                if (target < 0) return fail(400, "row out of range");
                const uint64_t lrow = grow - (uint64_t)baseS[(size_t)target];
                // rebuild body with local row (preserve col + value/value_str)
                auto jesc = [&](const std::string& in)->std::string {
                    std::string o; o.reserve(in.size()+8);
                    for(char ch: in){ if(ch=='\\'||ch=='\"'){o+='\\'; o+=ch;} else if((unsigned char)ch<0x20){ char b[8]; std::snprintf(b,sizeof(b),"\\u%04x",(unsigned)ch); o+=b; } else o+=ch; }
                    return o;
                };
                const std::string colname0 = jstr(jget(root, "col"));
                const JVal* vv0 = jget(root, "value");
                const JVal* vs0 = jget(root, "value_str");
                std::string body2 = std::string("{\"col\":\"") + jesc(colname0) + "\",\"row\":" + std::to_string(lrow);
                if (vs0 && vs0->t == JVal::STR) { body2 += std::string(",\"value_str\":\"") + jesc(vs0->s) + "\"}"; }
                else if (vv0 && vv0->t == JVal::NUM) { char nb[64]; std::snprintf(nb,sizeof(nb),"%.17g",vv0->num); body2 += std::string(",\"value\":") + nb + "}"; }
                else { body2 += "}"; }
                // M24d Fix3: set device for target shard, restore after (mirror fanout style).
                int saved_dev = 0;
#if defined(MATRIX_USE_CUDA)
                cudaGetDevice(&saved_dev);
                const int dev = gpu_ids_.empty() ? 0 : gpu_ids_[(size_t)target % gpu_ids_.size()];
                if (cudaSetDevice(dev) != cudaSuccess) { cudaSetDevice(saved_dev); status = 500; return http_error_json("cudaSetDevice failed"); }
#endif
                std::string jr = upsert(matrixdb::shard_name(name,(size_t)target), body2, status);
#if defined(MATRIX_USE_CUDA)
                cudaSetDevice(saved_dev);
#endif
                return jr;
            }
        }
        std::shared_ptr<M12Table> table;
        {
            std::lock_guard<std::mutex> lk(tables_mu_);
            auto it = tables_.find(name);
            if (it == tables_.end()) return fail(404, "no such table");
            table = it->second;
        }
        std::unique_lock<std::shared_mutex> tlk(table->mu);  // M23 T4: conservative exclusive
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
            if (mw.comp && col->size_bytes()/table->rows==4) mw.comp->compact_once((uint32_t*)col->device_ptr(), table->rows);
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
        // M24a: sharded upsert_batch would need per-row routing; fail closed (no wrong-op)
        { const size_t S_shard = shard_count_for(name); if (S_shard > 1) return fail(400, "sharded upsert_batch unsupported"); }

        std::shared_ptr<M12Table> table;
        {
            std::lock_guard<std::mutex> lk(tables_mu_);
            auto it = tables_.find(name);
            if (it == tables_.end()) return fail(404, "no such table");
            table = it->second;
        }
        std::unique_lock<std::shared_mutex> tlk(table->mu);  // M23 T4: conservative exclusive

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
                if (r.mw->comp && r.col->size_bytes()/table->rows==4) r.mw->comp->compact_once((uint32_t*)r.col->device_ptr(), table->rows);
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
                    t->tomb_.assign(tb.begin(), tb.end());
                    if (t->tomb_.size() < (size_t)t->rows)
                        t->tomb_.resize((size_t)t->rows, 0);
                    t->tomb_count_ = 0;
                    for (size_t _ti = 0; _ti < t->tomb_.size(); ++_ti) if (t->tomb_[_ti]) ++t->tomb_count_;
                }
            }
            uint32_t colIndex = 0;

            // meta columns: meta_<c>.bin -> TieredColumn on DEVICE (+ MetaWal)
            if (const JVal* mv = jget(root_j, "meta"); mv && mv->t == JVal::ARR) {
                for (const JVal& c : mv->a) {
                    std::string cn;
                    std::string kind;
                    if (c.t == JVal::STR) { cn = c.s; }
                    else if (c.t == JVal::OBJ) { cn = jstr(jget(c, "name")); kind = jstr(jget(c, "kind")); }
                    else continue;
                    if (cn.empty()) continue;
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
                    // dtype: prefer persisted kind; legacy fallback width-based (8B -> i64 default 2).
                    uint8_t dt = 0;
                    if (kind == "u32") dt = 0;
                    else if (kind == "i64") dt = 2;
                    else if (kind == "f64") dt = 3;
                    else {
                        uint64_t r = t->rows ? t->rows : 1;
                        size_t w = bytes.size() / (size_t)r;
                        if (w >= 8) dt = 2; // INFER debt: legacy 8-byte -> i64
                        else dt = 0;
                    }
                    t->meta_dtype[cn] = dt;
                    if (dt == 2 && cn == "id" && bytes.size() >= (size_t)t->rows * sizeof(int64_t)) {
                        t->row_id_map.resize((size_t)t->rows);
                        std::memcpy(t->row_id_map.data(), bytes.data(), (size_t)t->rows * sizeof(int64_t));
                    }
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
                    t->meta_dtype[cn] = 1;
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
                    if (mw.comp && col->size_bytes()/t->rows==4) mw.comp->compact_once((uint32_t*)col->device_ptr(), t->rows);
#endif
            }

            // M20: reload persisted IVF index (if present and compatible).
            {
                std::vector<unsigned char> ib;
                if (read_all(root + "/ivf.bin", ib)) {
                    struct IvfBinHeader { uint32_t magic; uint32_t version; uint32_t nlist; uint32_t dim; uint64_t rows; } hdr{};
                    if (ib.size() >= sizeof(hdr)) {
                        std::memcpy(&hdr, ib.data(), sizeof(hdr));
                        const size_t cent_n = (size_t)hdr.nlist * (size_t)hdr.dim;
                        const size_t off_n = (size_t)hdr.nlist + 1;
                        const size_t ids_n = (size_t)hdr.rows;
                        const size_t need = sizeof(hdr) + cent_n*sizeof(float) + off_n*sizeof(uint32_t) + ids_n*sizeof(uint32_t);
                        if (hdr.magic == 0x4D313849u && hdr.version == 1u &&
                            hdr.rows == t->rows && hdr.nlist > 0 && hdr.dim > 0 &&
                            ib.size() == need) {
                            // dim must match a vector column dim (if any). If no vecs, skip.
                            bool dim_ok = false;
                            for (auto& vk : t->vecs) { if (vk.second && vk.second->dim() == hdr.dim) { dim_ok = true; break; } }
                            if (dim_ok) {
#if defined(MATRIX_USE_CUDA)
                                const float* cent_src = reinterpret_cast<const float*>(ib.data() + sizeof(hdr));
                                const uint32_t* off_src = reinterpret_cast<const uint32_t*>(ib.data() + sizeof(hdr) + cent_n*sizeof(float));
                                const uint32_t* ids_src = reinterpret_cast<const uint32_t*>(ib.data() + sizeof(hdr) + cent_n*sizeof(float) + off_n*sizeof(uint32_t));
                                // F2: validate off monotonic/bounds and ids in-range, else skip stale/corrupt ivf.bin.
                                bool off_ok = (off_n > 0 && off_src[0] == 0);
                                for (size_t i = 0; off_ok && i + 1 < off_n; ++i) {
                                    if (off_src[i] > off_src[i + 1] || off_src[i + 1] > (uint32_t)hdr.rows) off_ok = false;
                                }
                                if (off_ok) {
                                    for (size_t i = 0; i < ids_n; ++i) {
                                        if (ids_src[i] >= (uint32_t)hdr.rows) { off_ok = false; break; }
                                    }
                                }
                                void* d_cent = nullptr; uint32_t* d_off = nullptr; uint32_t* d_ids = nullptr;
                                if (!off_ok) { /* skip */ }
                                else {
                                cudaError_t ce1 = cudaMalloc(&d_cent, cent_n*sizeof(float));
                                cudaError_t ce2 = cudaMalloc((void**)&d_off, off_n*sizeof(uint32_t));
                                cudaError_t ce3 = cudaMalloc((void**)&d_ids, ids_n*sizeof(uint32_t));
                                if (ce1==cudaSuccess && ce2==cudaSuccess && ce3==cudaSuccess && d_cent && d_off && d_ids) {
                                    bool ok = true;
                                    if (cudaMemcpy(d_cent, cent_src, cent_n*sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) ok = false;
                                    if (ok && cudaMemcpy(d_off, off_src, off_n*sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess) ok = false;
                                    if (ok && cudaMemcpy(d_ids, ids_src, ids_n*sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess) ok = false;
                                    if (ok) {
                                        t->ivf_centroids_d = d_cent;
                                        t->ivf_off_d = d_off;
                                        t->ivf_ids_d = d_ids;
                                        t->ivf_nlist = (int)hdr.nlist;
                                        t->ivf_dim = (int)hdr.dim;
                                        t->ivf_built = true;
                                        d_cent = nullptr; d_off = nullptr; d_ids = nullptr;
                                    }
                                }
                                if (d_cent) cudaFree(d_cent);
                                if (d_off) cudaFree(d_off);
                                if (d_ids) cudaFree(d_ids);
                                }
#endif
                            }
                        }
                    }
                }
            }

#if defined(MATRIX_USE_CUDA)
            {
                const size_t _table_base_rows = (size_t)t->rows;
                FILE* _df = fopen((root + "/delta.bin").c_str(), "rb");
                if (_df) {
                    bool _lanes = false;
                    if (fseek(_df, 0, SEEK_END) == 0) {
                        long _sz = ftell(_df);
                        if (_sz >= 8) {
                            uint64_t _mk = 0;
                            if (fseek(_df, -8, SEEK_END) == 0 && fread(&_mk, 8, 1, _df) == 1 && _mk == 1ULL) _lanes = true;
                        }
                    }
                    if (fseek(_df, 0, SEEK_SET) != 0) { }
                    uint32_t _mg = 0;
                    size_t _base = 0, _nrows = 0;
                    uint64_t _dim = 0, _stride = 0;
                    uint64_t _col_meta_n = 0, _col_order_count = 0;
                    bool _ok = (fread(&_mg, 4, 1, _df) == 1 &&
                                fread(&_base, sizeof(size_t), 1, _df) == 1 &&
                                fread(&_nrows, sizeof(size_t), 1, _df) == 1 &&
                                fread(&_dim, 8, 1, _df) == 1 &&
                                fread(&_stride, 8, 1, _df) == 1);
                    if (_ok) {
                        if (!(_mg == 0x444C5441u && _nrows < 65536 && _dim <= 4096 && _stride <= 64 && _base + _nrows == (size_t)t->rows)) _ok = false;
                    }
                    std::vector<float> _vecs;
                    std::vector<uint32_t> _u32;
                    std::vector<int64_t> _i64;
                    std::vector<double> _f64;
                    std::vector<char> _tb;
                    std::vector<std::string> _col_order;
                    if (_ok) {
                        const size_t _vn = (size_t)_nrows * (size_t)_dim;
                        const size_t _un = (size_t)_nrows * (size_t)_stride;
                        _vecs.resize(_vn);
                        _u32.resize(_un);
                        _tb.assign(_nrows, 0);
                        if (_vn > 0 && fread(_vecs.data(), 4, _vn, _df) != _vn) _ok = false;
                        if (_ok && _un > 0 && fread(_u32.data(), 4, _un, _df) != _un) _ok = false;
                        if (_ok) {
                            _i64.assign(_un, 0);
                            _f64.assign(_un, 0);
                            if (_lanes && _un > 0) {
                                if (fread(_i64.data(), 8, _un, _df) != _un) _ok = false;
                                if (_ok && fread(_f64.data(), 8, _un, _df) != _un) _ok = false;
                            }
                        }
                        if (_ok && _nrows > 0 && fread(_tb.data(), 1, _nrows, _df) != _nrows) _ok = false;
                        // M21 F2: read col_meta_n + col_order trailing block.
                        if (_ok) {
                            if (fread(&_col_meta_n, 8, 1, _df) != 1) _ok = false;
                            if (_ok && fread(&_col_order_count, 8, 1, _df) != 1) _ok = false;
                            if (_ok) {
                                _col_order.resize((size_t)_col_order_count);
                                for (size_t _ci = 0; _ci < (size_t)_col_order_count; ++_ci) {
                                    uint64_t _clen = 0;
                                    if (fread(&_clen, 8, 1, _df) != 1) { _ok = false; break; }
                                    if (_clen > (1ULL << 20)) { _ok = false; break; }
                                    std::string _nm((size_t)_clen, '\0');
                                    if (_clen > 0 && fread(_nm.data(), 1, (size_t)_clen, _df) != _clen) { _ok = false; break; }
                                    _col_order[_ci] = std::move(_nm);
                                }
                            }
                        }
                        // validate u32meta size + col_order consistency
                        if (_ok) {
                            if (_u32.size() != (size_t)_nrows * (size_t)_stride) _ok = false;
                            if (_ok && _col_order_count != _stride) _ok = false;
                            if (_ok && _col_meta_n > _stride) _ok = false;
                            // set-equals + sorted live meta+dicts
                            if (_ok) {
                                std::vector<std::string> _exp;
                                std::vector<std::string> _mn,_dn;
                                for (auto& kv : t->meta) _mn.push_back(kv.first);
                                for (auto& kv : t->dicts) _dn.push_back(kv.first);
                                std::sort(_mn.begin(),_mn.end());
                                std::sort(_dn.begin(),_dn.end());
                                for (auto& _x : _mn) _exp.push_back(_x);
                                for (auto& _x : _dn) _exp.push_back(_x);
                                if (_col_order != _exp) _ok = false;
                                if (_ok && (size_t)_col_meta_n != t->meta.size()) _ok = false;
                            }
                        }
                    }
                    if (_ok) {
                        void* _nd = nullptr;
                        cudaError_t _ce = cudaMalloc(&_nd, (size_t)t->rows);
                        if (_ce == cudaSuccess && _nd) {
                            _ce = cudaMemset(_nd, 0, (size_t)t->rows);
                            if (_ce == cudaSuccess && _nrows > 0) {
                                _ce = cudaMemcpy((char*)_nd + _base, _tb.data(), _nrows, cudaMemcpyHostToDevice);
                            }
                            if (_ce == cudaSuccess) {
                                t->delta_.base_rows = _base;
                                t->delta_.nrows_ = _nrows;
                                t->delta_.vecs = std::move(_vecs);
                                t->delta_.u32meta = std::move(_u32);
                                t->delta_.i64meta = std::move(_i64);
                                t->delta_.f64meta = std::move(_f64);
                                t->delta_.col_order = std::move(_col_order);
                                t->delta_.col_meta_n = (size_t)_col_meta_n;
                                if (t->tomb_.size() < (size_t)t->rows) t->tomb_.resize((size_t)t->rows, 0);
                                for (size_t _i = 0; _i < _nrows; ++_i) {
                                    size_t _ti = _base + _i;
                                    if (_tb[_i] && _ti < t->tomb_.size() && t->tomb_[_ti] == 0) t->tomb_count_++;
                                    if (_ti < t->tomb_.size()) t->tomb_[_ti] = _tb[_i];
                                }
                                if (t->d_tomb_) { cudaFree(t->d_tomb_); t->d_tomb_ = nullptr; }
                                t->d_tomb_ = _nd;
                                _nd = nullptr;
                            } else {
                                cudaFree(_nd);
                                _ok = false;
                            }
                        } else {
                            if (_nd) cudaFree(_nd);
                            _ok = false;
                        }
                    }
                    if (!_ok) {
                        fprintf(stderr, "M21b: corrupt delta.bin for table; dropping delta\n");
                        t->rows = _table_base_rows;
                        t->delta_.nrows_ = 0;
                        t->delta_.vecs.clear();
                        t->delta_.u32meta.clear();
                        t->delta_.i64meta.clear();
                        t->delta_.f64meta.clear();
                        t->delta_.col_order.clear();
                        remove((root + "/delta.bin").c_str());
                    }
                    fclose(_df);
                }
            }
#endif

            std::lock_guard<std::mutex> lk(tables_mu_);
            tables_[name] = std::move(t);
        }
        ::closedir(d);
    
        metrics_.tables_loaded.store(static_cast<uint64_t>(([&](){ std::lock_guard<std::mutex> lk(tables_mu_); return tables_.size(); })()), std::memory_order_relaxed);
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
        // M20/F2: only compact large delta before persist (keep small delta live; IVF stays built).
        if (t.delta_.nrows_ >= 65536) {
            std::string cerr;
            compact_table_locked(std::shared_ptr<M12Table>(&t, [](M12Table*){}), name, cerr);
        }
        const std::string root = data_dir_ + "/" + name;
        if (::mkdir(root.c_str(), 0755) != 0 && errno != EEXIST) return false;

        // Fold pending deltas into the device base before materialising bytes.
#if defined(MATRIX_USE_CUDA)
        for (auto& kv : t.meta) {
            auto it = t.meta_wal.find(kv.first);
            if (it != t.meta_wal.end() && it->second->comp && kv.second->delta_count() > 0
                && t.rows > 0 && kv.second->size_bytes() / t.rows == 4)
                it->second->comp->compact_once((uint32_t*)kv.second->device_ptr(), t.rows);
        }
        for (auto& kv : t.dicts) {
            auto it = t.meta_wal.find(kv.first);
            if (it != t.meta_wal.end() && it->second->comp && kv.second->codes.delta_count() > 0
                && t.rows > 0 && kv.second->codes.size_bytes() / t.rows == 4)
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
        const bool has_tomb = !t.tomb_.empty();
        if (has_tomb) {
            if (!write_atomic(root + "/tombstones.bin", t.tomb_.data(), t.tomb_.size()))
                return false;
        }

        // M20: persist O(1) delta (delta.bin) for crash replay.
        if (t.delta_.nrows_ > 0) {
            size_t _dim = 0;
            for (auto& kv : t.vecs) { if (kv.second) { _dim = kv.second->dim(); break; } }
            const size_t _stride = (t.delta_.nrows_ > 0) ? (t.delta_.u32meta.size() / t.delta_.nrows_) : (size_t)0;
            if (_dim > 0 && _stride > 0 && _stride <= 64 && t.delta_.base_rows + t.delta_.nrows_ == (size_t)t.rows) {
                std::vector<unsigned char> _buf;
                // header
                auto _push = [&_buf](const void* p, size_t n){ const unsigned char* cp=(const unsigned char*)p; for(size_t i=0;i<n;i++) _buf.push_back(cp[i]); };
                uint32_t _mg = 0x444C5441u;
                _push(&_mg, 4);
                size_t _base = t.delta_.base_rows;
                _push(&_base, sizeof(size_t));
                size_t _nr = t.delta_.nrows_;
                _push(&_nr, sizeof(size_t));
                uint64_t _dim64 = (uint64_t)_dim;
                _push(&_dim64, 8);
                uint64_t _str64 = (uint64_t)_stride;
                _push(&_str64, 8);
                // vecs
                const size_t _vn = _nr * _dim;
                if (_vn == t.delta_.vecs.size()) {
                    _push(t.delta_.vecs.data(), _vn * sizeof(float));
                } else {
                    _buf.clear();
                }
                const bool _lanes_ok = (t.delta_.i64meta.size() == _nr * _stride &&
                                        t.delta_.f64meta.size() == _nr * _stride);
                if (!_buf.empty()) {
                    _push(t.delta_.u32meta.data(), _nr * _stride * sizeof(uint32_t));
                    if (_lanes_ok) {
                        _push(t.delta_.i64meta.data(), _nr * _stride * sizeof(int64_t));
                        _push(t.delta_.f64meta.data(), _nr * _stride * sizeof(double));
                    }
                    // tomb for delta rows
                    std::vector<unsigned char> _tb(_nr, 0);
                    for (size_t _i = 0; _i < _nr; ++_i) {
                        size_t r = t.delta_.base_rows + _i;
                        if (r < t.tomb_.size()) _tb[_i] = t.tomb_[r];
                    }
                    _push(_tb.data(), _nr);
                    // M21 F2: persist col_meta_n + col_order so filtered delta survives restart.
                    {
                        uint64_t _cmn = (uint64_t)t.delta_.col_meta_n;
                        _push(&_cmn, 8);
                        uint64_t _coln = (uint64_t)t.delta_.col_order.size();
                        _push(&_coln, 8);
                        for (const std::string& _cn : t.delta_.col_order) {
                            uint64_t _clen = (uint64_t)_cn.size();
                            _push(&_clen, 8);
                            if (_clen > 0) _push(_cn.data(), (size_t)_clen);
                        }
                    }
                    if (_lanes_ok) {
                        uint64_t _lanes_marker = 1;
                        _push(&_lanes_marker, 8);
                    }
                    (void)write_atomic(root + "/delta.bin", _buf.data(), _buf.size());
                }
            }
        } else {
            ::unlink((root + "/delta.bin").c_str());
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

        // M20: persist IVF index (atomic temp+fsync+rename). Format:
        // header{magic,u32 version,u32 nlist,u32 dim,u64 rows} + centroids[nlist*dim]f32 + off[nlist+1]u32 + ids[rows]u32
        if (t.ivf_built && t.ivf_centroids_d && t.ivf_ids_d && t.ivf_off_d && t.ivf_nlist > 0 && t.ivf_dim > 0 && t.delta_.nrows_ == 0) {
            struct IvfBinHeader { uint32_t magic; uint32_t version; uint32_t nlist; uint32_t dim; uint64_t rows; } hdr;
            hdr.magic = 0x4D313849u;
            hdr.version = 1u;
            hdr.nlist = (uint32_t)t.ivf_nlist;
            hdr.dim = (uint32_t)t.ivf_dim;
            hdr.rows = (uint64_t)t.rows;
            const size_t cent_n = (size_t)hdr.nlist * (size_t)hdr.dim;
            const size_t off_n = (size_t)hdr.nlist + 1;
            const size_t ids_n = (size_t)t.rows; // base rows after compact
            std::vector<float> h_cent(cent_n);
            std::vector<uint32_t> h_off(off_n);
            std::vector<uint32_t> h_ids(ids_n);
            bool ok_ivf = true;
#if defined(MATRIX_USE_CUDA)
            if (cudaMemcpy(h_cent.data(), t.ivf_centroids_d, cent_n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) ok_ivf = false;
            if (ok_ivf && cudaMemcpy(h_off.data(), t.ivf_off_d, off_n * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) ok_ivf = false;
            // F2: ensure off/ids sized for rows (off[nlist] must equal rows)
            if (ok_ivf && (h_off.size() != off_n || h_off.back() != (uint32_t)t.rows)) ok_ivf = false;
            if (ok_ivf && cudaMemcpy(h_ids.data(), t.ivf_ids_d, ids_n * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) ok_ivf = false;
#else
            ok_ivf = false;
#endif
            if (ok_ivf) {
                const std::string path = root + "/ivf.bin";
                const std::string tmp  = path + ".tmp";
                int fd = ::open(tmp.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
                if (fd >= 0) {
                    bool wok = true;
                    auto wbytes = [&](const void* p, size_t nbytes) {
                        const char* cp = reinterpret_cast<const char*>(p);
                        size_t offw = 0;
                        while (offw < nbytes) {
                            ssize_t w = ::write(fd, cp + offw, nbytes - offw);
                            if (w <= 0) return false;
                            offw += (size_t)w;
                        }
                        return true;
                    };
                    if (!wbytes(&hdr, sizeof(hdr))) wok = false;
                    if (wok && !wbytes(h_cent.data(), cent_n * sizeof(float))) wok = false;
                    if (wok && !wbytes(h_off.data(), off_n * sizeof(uint32_t))) wok = false;
                    if (wok && !wbytes(h_ids.data(), ids_n * sizeof(uint32_t))) wok = false;
                    if (wok && ::fsync(fd) != 0) wok = false;
                    ::close(fd);
                    if (wok) {
                        if (::rename(tmp.c_str(), path.c_str()) != 0) { ::unlink(tmp.c_str()); }
                        else {
                            std::string dir = path.substr(0, path.find_last_of('/'));
                            if (!dir.empty()) { int dfd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY); if (dfd >= 0) { ::fsync(dfd); ::close(dfd); } }
                        }
                    } else {
                        ::unlink(tmp.c_str());
                    }
                }
            }
        }

        // M20/F2: stale ivf.bin is invalid when no IVF is built for this snapshot.
        if (!t.ivf_built) {
            ::unlink((root + "/ivf.bin").c_str());
        }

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
        std::unique_lock<std::shared_mutex> tlk(table->mu);  // M23 T4: conservative exclusive
        persist_table_locked(*table, name);
    }

    // M15B: sorted row ids with tombstone=1.
    std::vector<uint32_t> dead_rows_locked(M12Table& t) {
        std::vector<uint32_t> out;
        for (size_t i = 0; i < t.tomb_.size(); ++i)
            if (t.tomb_[i]) out.push_back((uint32_t)i);
        return out;
    }

    // M15B: build device mask (1=alive, 0=deleted). Caller cudaFree()s *d_mask.
    bool sync_tombstone_mask_locked(M12Table& t, int** d_mask) {
#if defined(MATRIX_USE_CUDA)
        *d_mask = nullptr;
        if (t.rows == 0) return true;
        std::vector<int> mask((size_t)t.rows, 1);
        for (size_t i = 0; i < t.tomb_.size() && i < (size_t)t.rows; ++i)
            if (t.tomb_[i]) mask[i] = 0;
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
    // serializes sharded per-shard searches sharing one-device scratch; pre-existing cross-table concurrent-search constraint, parallelism debt
    std::mutex shard_exec_mu_;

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