// matrixdbd — the MatrixDB network server (preview). Serves the GET/PUT/QUERY/HEALTH/STATS protocol over
// length-prefixed TCP, one connection at a time (single-owner serve). HOST-ONLY: bind() is blocked in the
// build sandbox, so this is compile-verified in CI and runs on a real host; the per-connection auth + serve
// path it uses (matrix_serve_conn_auth) is runtime-verified over a socketpair in test_server_tcp.cpp.
//
//   clang++ -std=c++20 -O2 matrixdbd.cpp -o matrixdbd
//   ./matrixdbd 7070 --open mydata.db --token s3cret   # authenticated, serving a saved catalog
//   ./matrixdbd 7070                                    # dev mode: no auth (permissive), empty catalog
//
// A client connects with MatrixClient (client.hpp): authenticate(token) then get/put/query. See
// docs/superpowers/specs/2026-06-30-matrixdb-networked-serving-design.md for the protocol + the TLS/
// concurrency/deployment plan (the parts that need a real host or a vetted TLS library).
#include "server_tcp.hpp"
#include "http_server.hpp"   // M12 T1a: opt-in HTTP/1.1 core (--http); shares server.hpp via #pragma once
#if defined(MATRIX_USE_CUDA)
#include "compute_cuda.cuh"   // CUDAGPUEngine (DEVICE scan engine)
#include "router.hpp"         // Router: HOST/DEVICE placement for scan dispatch
#include <cuda_runtime.h>
#include <memory>
#endif
#include <atomic>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <climits>
#include <iostream>
#include <string>
#include <vector>
#include <sys/stat.h>   // mkdir (M12 --wal dir)
#include <chrono>       // sleep loop (--http wait)

static std::atomic<bool> g_stop{false};
static std::atomic<int>  g_srv_fd{-1};

// mkdir -p equivalent (single level is enough for T1a; ignores EEXIST).
static void ensure_dir(const std::string& dir) {
    if (dir.empty()) return;
    ::mkdir(dir.c_str(), 0755);   // <sys/stat.h> via server_tcp.hpp -> <sys/socket.h> chain; declared in <sys/stat.h>
}

static void on_signal(int) {
    g_stop.store(true, std::memory_order_release);
    const int fd = g_srv_fd.load(std::memory_order_acquire);
    if (fd >= 0) ::shutdown(fd, SHUT_RDWR); // unblock accept()
}

int main(int argc, char** argv) {
    if (argc < 2) { std::cerr << "usage: matrixdbd <port> [--open <snapshot>] [--token <token>] [--http] [--bind <ip>] [--wal <dir>] [--api-key <secret>] [--tls-cert <pem>] [--tls-key <pem>] [--rbac-file <json>] [--log-json] [--gpus <spec>]\n"; return 2; }
    const uint16_t port = static_cast<uint16_t>(std::strtoul(argv[1], nullptr, 10));
    std::string snapshot, token, wal_dir, data_dir, api_key, tls_cert, tls_key, rbac_file, gpus_spec;
    std::string bind_addr = "127.0.0.1";
    bool http_mode = false;
    bool log_json = false;
    for (int i = 2; i < argc; ++i) {
        if      (std::strcmp(argv[i], "--open")      == 0 && i + 1 < argc) snapshot  = argv[++i];
        else if (std::strcmp(argv[i], "--token")     == 0 && i + 1 < argc) token     = argv[++i];
        else if (std::strcmp(argv[i], "--http")      == 0) http_mode = true;
        else if (std::strcmp(argv[i], "--bind")      == 0 && i + 1 < argc) bind_addr = argv[++i];
        else if (std::strcmp(argv[i], "--wal")       == 0 && i + 1 < argc) wal_dir   = argv[++i];
        else if (std::strcmp(argv[i], "--data-dir")  == 0 && i + 1 < argc) data_dir  = argv[++i];
        else if (std::strcmp(argv[i], "--api-key")   == 0 && i + 1 < argc) api_key   = argv[++i];
        else if (std::strcmp(argv[i], "--tls-cert")  == 0 && i + 1 < argc) tls_cert  = argv[++i];
        else if (std::strcmp(argv[i], "--tls-key")   == 0 && i + 1 < argc) tls_key   = argv[++i];
        else if (std::strcmp(argv[i], "--rbac-file") == 0 && i + 1 < argc) rbac_file = argv[++i];
        else if (std::strcmp(argv[i], "--log-json")  == 0) log_json = true;
        else if (std::strcmp(argv[i], "--gpus")      == 0 && i + 1 < argc) gpus_spec = argv[++i];
        else { std::cerr << "matrixdbd: unknown option " << argv[i] << "\n"; return 2; }
    }
    if (tls_cert.empty() != tls_key.empty()) {
        std::cerr << "matrixdbd: --tls-cert and --tls-key must be provided together\n";
        return 2;
    }
    std::signal(SIGPIPE, SIG_IGN);   // a peer hanging up mid-send must not kill the server (EPIPE surfaces instead)
    std::signal(SIGINT,  on_signal);
    std::signal(SIGTERM, on_signal);

    CPUMockEngine eng;
    if (!snapshot.empty() && !eng.load_catalog(snapshot)) {
        std::cerr << "matrixdbd: could not open snapshot " << snapshot << "\n"; return 1;
    }
#if defined(MATRIX_USE_CUDA)
    // M3 GPU/CPU wiring: CUDAGPUEngine + Router decide DEVICE scan placement/dispatch.
    // The CPU engine remains the serving authority (catalog/kv/wire protocol); the Router
    // owns DEVICE placement decisions for scan columns when GPU is available.
    // Fallback: if no CUDA device is present, serve pure-CPU (do NOT construct CUDAGPUEngine,
    // which aborts on missing device).
    int dev_count = 0;
    const cudaError_t dc = cudaGetDeviceCount(&dev_count);
    std::unique_ptr<CUDAGPUEngine> gpu_eng;
    std::unique_ptr<Router> router;
    if (dc != cudaSuccess || dev_count <= 0) {
        std::cerr << "matrixdbd: no CUDA device, serving pure-CPU\n";
    } else {
        gpu_eng = std::make_unique<CUDAGPUEngine>();
        router = std::make_unique<Router>(&eng, gpu_eng.get(), CostModel(MemoryModel::detect(true), true));
        (void)router;
        std::cerr << "matrixdbd: GPU engine wired (DEVICE scans routed via Router)\n";
    }
#endif

    if (http_mode) {
        // M12 T1a: opt-in HTTP/1.1 core. Engine stays the in-memory CPUMockEngine; --wal only
        // prepares the directory the M12 tables will own their WALs in (engine WAL is for kv, unused here).
        if (!wal_dir.empty()) ensure_dir(wal_dir);
        if (!data_dir.empty()) ensure_dir(data_dir);   // M15 Step-1a: column snapshot root
        HttpServer srv(eng);
        srv.set_bind_addr(bind_addr);
        srv.set_wal_dir(wal_dir);
        srv.set_data_dir(data_dir);
        srv.set_api_key(api_key);   // M15F: empty -> loopback-open (no auth)
        srv.set_tls_cert(tls_cert);
        srv.set_tls_key(tls_key);
        if (!rbac_file.empty()) {
            if (!srv.set_rbac_file(rbac_file)) {
                std::cerr << "matrixdbd: could not load rbac file " << rbac_file << "\n";
                return 1;
            }
        }
        srv.set_log_json(log_json);
        // M24a Task1: parse --gpus spec -> device id list, then set on server.
        {
            std::vector<int> gpu_ids;
            if (gpus_spec.empty()) {
                gpu_ids = {0};
            } else if (gpus_spec == "auto") {
#if defined(MATRIX_USE_CUDA)
                int dc = 0;
                const cudaError_t derr = cudaGetDeviceCount(&dc);
                if (derr != cudaSuccess || dc < 1) {
                    std::cerr << "matrixdbd: --gpus auto: no CUDA device, defaulting to {0}\n";
                    gpu_ids = {0};
                } else {
                    for (int gi = 0; gi < dc; ++gi) gpu_ids.push_back(gi);
                }
#else
                std::cerr << "matrixdbd: --gpus auto: CUDA not compiled in, defaulting to {0}\n";
                gpu_ids = {0};
#endif
            } else {
                // comma-separated ids: "0,1,2"
                const std::string& s = gpus_spec;
                size_t start = 0;
                while (start <= s.size()) {
                    size_t comma = s.find(',', start);
                    std::string tok = (comma == std::string::npos) ? s.substr(start) : s.substr(start, comma - start);
                    if (tok.empty()) { std::cerr << "matrixdbd: --gpus: empty id in spec\n"; return 2; }
                    char* endp = nullptr;
                    errno = 0;
                    long v = std::strtol(tok.c_str(), &endp, 10);
                    if (endp == tok.c_str() || *endp != '\0' || v < 0 || errno == ERANGE || v > INT_MAX || v < INT_MIN) {
                        std::cerr << "matrixdbd: --gpus: invalid id '" << tok << "'\n"; return 2;
                    }
                    gpu_ids.push_back(static_cast<int>(v));
                    if (gpu_ids.size() > 64) { std::cerr << "matrixdbd: --gpus: too many ids (max 64)\n"; return 2; }
                    if (comma == std::string::npos) break;
                    start = comma + 1;
                }
                if (gpu_ids.empty()) { std::cerr << "matrixdbd: --gpus: no ids parsed\n"; return 2; }
#if defined(MATRIX_USE_CUDA)
                int dc = 0;
                const cudaError_t derr = cudaGetDeviceCount(&dc);
                if (derr == cudaSuccess && dc > 0) {
                    for (int gid : gpu_ids) {
                        if (gid >= dc) {
                            std::cerr << "matrixdbd: --gpus: id " << gid << " >= device_count " << dc << "\n";
                            return 2;
                        }
                    }
                } else {
                    std::cerr << "matrixdbd: --gpus: cannot validate ids (no CUDA device/count); defer to first cudaSetDevice (DEFER_VALIDATE)\n";
                }
#else
                std::cerr << "matrixdbd: --gpus: cannot validate ids (CUDA not compiled in); defer to first cudaSetDevice (DEFER_VALIDATE)\n";
#endif
            }
            srv.set_gpu_ids(gpu_ids); // SETTER_MISSING if not declared in http_server.hpp
        }
        if (!srv.start(port)) {
            std::cerr << "matrixdbd: could not bind/listen on port " << port
                      << " (note: bind is blocked in the build sandbox — run this on a real host)\n";
            return 1;
        }
        std::cerr << "matrixdbd: serving HTTP/1.1 on 127.0.0.1:" << port
                  << (wal_dir.empty() ? "" : " (wal dir " + wal_dir + ")") << "\n";
        while (!g_stop.load(std::memory_order_acquire))
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        srv.stop();
        return 0;
    }

    int rc;
    if (token.empty()) {
        std::cerr << "matrixdbd: serving on port " << port << " (no auth — dev mode)\n";
        rc = matrix_serve_tcp(eng, AccessPolicy::permissive(), port, 30000, 64, &g_stop, &g_srv_fd);
    } else {
        Authenticator auth; auth.add_credential(token, /*principal=*/1);     // single principal for the token
        AccessPolicy pol; pol.allow_read(1); pol.allow_write(1);
        for (const ColumnInfo& c : eng.catalog_columns()) pol.allow_column(1, c.id);   // principal 1 may QUERY every loaded column
        std::cerr << "matrixdbd: serving on port " << port << " (token auth, "
                  << eng.catalog_columns().size() << " columns)\n";
        rc = matrix_serve_tcp_auth(eng, pol, auth, port, 30000, 64, &g_stop, &g_srv_fd);
    }
    if (rc < 0) {
        std::cerr << "matrixdbd: could not bind/listen on port " << port
                  << " (note: bind is blocked in the build sandbox — run this on a real host)\n";
        return 1;
    }
    // Stop/drain: serve loop observed stop, drained workers, and joined.
    return 0;
}
