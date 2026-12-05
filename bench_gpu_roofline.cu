// bench_gpu_roofline.cu — does the GPU engine actually earn its keep? Measures, on THIS card:
//   (1) achieved DRAM bandwidth of a resident scan vs the card's theoretical peak (% of roofline),
//   (2) the branch cost of a filtered scan (a low-selectivity predicate),
//   (3) the KERNEL-FUSION lever: sum+count as two kernels (2 column reads) vs one fused kernel (1 read).
// Standalone (no engine deps) to keep it robust. Colab (T4):
//   nvcc -std=c++17 -O3 bench_gpu_roofline.cu -o roof && ./roof
#include <cstdio>
#include <cstdint>
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_) { std::printf("CUDA error at %d: %s\n", __LINE__, cudaGetErrorString(e_)); return 1; } } while (0)

__global__ void k_fill(uint32_t* d, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        d[i] = (uint32_t)(i * 2654435761u);                 // hashed -> ~uniform, ~50% pass a mid threshold
}
__global__ void k_sum(const uint32_t* __restrict__ d, size_t n, unsigned long long* out) {
    unsigned long long s = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) s += d[i];
    atomicAdd(out, s);                                       // bandwidth-bound: atomic contention negligible vs DRAM traffic
}
__global__ void k_count(const uint32_t* __restrict__ d, size_t n, uint32_t thr, unsigned long long* out) {
    unsigned long long c = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        if (d[i] > thr) c++;                                 // data-dependent branch (predicate)
    atomicAdd(out, c);
}
__global__ void k_sum_count(const uint32_t* __restrict__ d, size_t n, uint32_t thr,
                            unsigned long long* s_out, unsigned long long* c_out) {
    unsigned long long s = 0, c = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        uint32_t v = d[i]; s += v; if (v > thr) c++;         // BOTH aggregates from ONE read (fusion)
    }
    atomicAdd(s_out, s); atomicAdd(c_out, c);
}

template <class F> static float time_ms(F run, int iters) {
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    run(); cudaDeviceSynchronize();                          // warm up
    cudaEventRecord(a); for (int i = 0; i < iters; ++i) run(); cudaEventRecord(b);
    cudaEventSynchronize(b); float ms = 0; cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a); cudaEventDestroy(b); return ms / iters;
}

static double host_mt_gbps(const uint32_t* data, size_t n) {
    // Host MT read bandwidth: deterministic contiguous chunks, fixed thread count from hardware_concurrency.
    unsigned hc = std::thread::hardware_concurrency();
    if (hc == 0) hc = 1;
    const unsigned T = hc;
    const size_t chunk = (n + static_cast<size_t>(T) - 1) / static_cast<size_t>(T);
    // warmup
    auto run_once = [&]() -> unsigned long long {
        std::vector<unsigned long long> partials(T, 0);
        std::vector<std::thread> threads;
        threads.reserve(T);
        for (unsigned t = 0; t < T; ++t) {
            const size_t begin = static_cast<size_t>(t) * chunk;
            if (begin >= n) break;
            const size_t end = std::min(n, begin + chunk);
            threads.emplace_back([&, begin, end, t]() {
                unsigned long long s = 0;
                const uint32_t* p = data + begin;
                const size_t c = end - begin;
                for (size_t i = 0; i < c; ++i) s += p[i]; // contiguous, SIMD-friendly
                partials[t] = s;
            });
        }
        for (auto& th : threads) th.join();
        unsigned long long total = 0;
        for (unsigned t = 0; t < partials.size(); ++t) total += partials[t]; // ordered merge
        return total;
    };
    volatile unsigned long long sink = run_once();
    (void)sink;
    const int iters = 10;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) { sink = run_once(); }
    auto t1 = std::chrono::steady_clock::now();
    const double sec = std::chrono::duration<double>(t1 - t0).count() / iters;
    const double bytes = static_cast<double>(n) * sizeof(uint32_t);
    std::printf("host MT threads: %u (deterministic chunks, ordered merge)\n", T);
    return bytes / 1e9 / sec;
}

// --- HTAP bench (M5 Step3): HOST scan+merge vs DEVICE GPU + zero-borrow merge ---
// Reuses the exclusion pattern from compute_cuda.cuh: sorted overridden-row indices,
// binary search per row to skip base rows replaced by deltas; delta values folded separately.

__device__ __forceinline__ bool htap_excluded_dev(uint32_t idx, const uint32_t* excl, size_t excl_n) {
    if (!excl || excl_n == 0) return false;
    size_t lo = 0, hi = excl_n;
    while (lo < hi) {
        size_t mid = lo + ((hi - lo) >> 1);
        const uint32_t v = excl[mid];
        if (v == idx) return true;
        if (v < idx) lo = mid + 1; else hi = mid;
    }
    return false;
}
__device__ __forceinline__ bool htap_tile_dirty_dev(const uint8_t* bm, size_t tile) {
    return bm && (((bm[tile >> 3] >> (tile & 7)) & 1u) != 0);
}

__global__ void k_sum_excl(const uint32_t* __restrict__ data, size_t n,
                           const uint32_t* __restrict__ excl, size_t excl_n,
                           const uint8_t* __restrict__ tile_bm,
                           unsigned long long* out) {
    unsigned long long s = 0;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    if (!tile_bm) {
        for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
            if (!htap_excluded_dev((uint32_t)i, excl, excl_n)) s += data[i];
        }
    } else {
        const size_t n4 = n / 4;
        for (size_t j = (size_t)blockIdx.x * blockDim.x + threadIdx.x; j < n4; j += stride) {
            const size_t i = j * 4;
            const size_t tile = i / 1024;
            if (!htap_tile_dirty_dev(tile_bm, tile)) {
                const uint4 v4 = *reinterpret_cast<const uint4*>(data + i);
                s += (unsigned long long)v4.x + v4.y + v4.z + v4.w; // clean tile: fast unbranched uint4
            } else {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const size_t idx = i + (size_t)k;
                    if (!htap_excluded_dev((uint32_t)idx, excl, excl_n)) s += data[idx];
                }
            }
        }
        for (size_t i = n4 * 4 + (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
            const size_t tile = i / 1024;
            if (!htap_tile_dirty_dev(tile_bm, tile)) s += data[i];
            else if (!htap_excluded_dev((uint32_t)i, excl, excl_n)) s += data[i];
        }
    }
    atomicAdd(out, s);
}

static bool host_excluded(uint32_t idx, const uint32_t* excl, size_t excl_n) {
    if (!excl || excl_n == 0) return false;
    size_t lo = 0, hi = excl_n;
    while (lo < hi) {
        size_t mid = lo + ((hi - lo) >> 1);
        const uint32_t v = excl[mid];
        if (v == idx) return true;
        if (v < idx) lo = mid + 1; else hi = mid;
    }
    return false;
}

static inline size_t htap_bm_bytes(size_t n) { return ((n + 1023) / 1024 + 7) / 8; }
static inline void htap_build_bitmap(const uint32_t* excl, size_t excl_n, size_t n, uint8_t* bm) {
    std::memset(bm, 0, htap_bm_bytes(n));
    for (size_t i = 0; i < excl_n; ++i) {
        const uint32_t idx = excl[i]; if ((size_t)idx >= n) continue;
        const size_t tile = (size_t)idx / 1024;
        bm[tile >> 3] |= (uint8_t)(1u << (tile & 7));
    }
}
static inline bool htap_tile_dirty_host(const uint8_t* bm, size_t tile) {
    return ((bm[tile >> 3] >> (tile & 7)) & 1u) != 0;
}

struct HtapDelta { uint32_t idx; uint32_t value; bool is_append; };

static int run_htap_bench() {
    cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
    const double peak = 2.0 * (double)p.memoryClockRate * 1e3 * (p.memoryBusWidth / 8) / 1e9;
    std::printf("GPU: %s | theoretical peak DRAM ~ %.0f GB/s\n", p.name, peak);

    const size_t N = (size_t)256 * 1024 * 1024 / 4; // 256 MB of u32 = 64M elements
    const double bytes = (double)N * 4;
    const int kDeltas = 1000;
    const int kOverwrites = 500;
    const int kAppends = kDeltas - kOverwrites;

    std::printf("HTAP bench: N=%zu u32 (%.1f MB), deltas=%d (%d overwrites + %d appends)\n",
                N, bytes / 1e6, kDeltas, kOverwrites, kAppends);

    // Base data
    std::vector<uint32_t> h(N);
    for (size_t i = 0; i < N; ++i) h[i] = (uint32_t)(i * 2654435761u);

    // 1000 deltas: 500 overwrites at deterministic scattered indices + 500 appends
    std::vector<HtapDelta> deltas;
    deltas.reserve(kDeltas);
    std::vector<uint32_t> excl;
    excl.reserve(kOverwrites);
    // deterministic overwrite indices: spread across range, unique
    for (int i = 0; i < kOverwrites; ++i) {
        uint32_t idx = (uint32_t)(((uint64_t)i * 131542391u) % (uint32_t)N);
        // ensure uniqueness by linear probe (deterministic)
        // simple: make odd-spaced unique sequence
        idx = (uint32_t)(( (uint64_t)i * (N / kOverwrites) + (i * 7u) ) % N);
        excl.push_back(idx);
    }
    std::sort(excl.begin(), excl.end());
    excl.erase(std::unique(excl.begin(), excl.end()), excl.end());
    // if uniqueness collision reduced count, top up deterministically
    for (uint32_t x = 1; excl.size() < (size_t)kOverwrites && x < N; x += 2) {
        if (!host_excluded(x, excl.data(), excl.size())) {
            // insert keeping sorted (small N here, fine)
            auto it = std::lower_bound(excl.begin(), excl.end(), x);
            if (it == excl.end() || *it != x) excl.insert(it, x);
        }
    }
    // build overwrite deltas
    for (size_t i = 0; i < excl.size(); ++i) {
        HtapDelta d; d.idx = excl[i]; d.value = (uint32_t)(0xA0000000u ^ (uint32_t)i * 2654435761u); d.is_append = false;
        deltas.push_back(d);
    }
    // 500 appends (indices beyond base; folded separately)
    for (int i = 0; i < kAppends; ++i) {
        HtapDelta d; d.idx = (uint32_t)(N + (size_t)i); d.value = (uint32_t)(0xB0000000u ^ (uint32_t)i * 1013904223u); d.is_append = true;
        deltas.push_back(d);
    }
    const size_t excl_n = excl.size();
    std::printf("exclusion list: %zu unique overwritten base indices, total deltas=%zu\n", excl_n, deltas.size());

    // Precompute delta fold sum (CPU side, same for both paths) — this is the "merge" of delta values.
    unsigned long long delta_fold_sum = 0;
    for (size_t i = 0; i < deltas.size(); ++i) delta_fold_sum += deltas[i].value;

    // ---- HOST: 12-thread (hardware_concurrency) scan+merge (end-to-end: sort+bitmap+scan+merge) ----
    unsigned hc = std::thread::hardware_concurrency();
    if (hc == 0) hc = 1;
    const unsigned T = hc;
    auto host_scan_merge_once = [&](const std::vector<uint32_t>& excl_in, const uint8_t* bm) -> unsigned long long {
        std::vector<unsigned long long> partials(T, 0);
        std::vector<std::thread> threads;
        threads.reserve(T);
        const uint32_t* ex = excl_in.empty() ? nullptr : excl_in.data();
        const size_t exn = excl_in.size();
        const size_t n_tiles = (N + 1023) / 1024;
        const size_t tile_chunk = (n_tiles + (size_t)T - 1) / (size_t)T;
        for (unsigned t = 0; t < T; ++t) {
            const size_t tile_begin = (size_t)t * tile_chunk;
            if (tile_begin >= n_tiles) break;
            const size_t tile_end = std::min(n_tiles, tile_begin + tile_chunk);
            threads.emplace_back([&, tile_begin, tile_end, t, ex, exn, bm]() {
                unsigned long long s = 0;
                const uint32_t* basep = h.data();
                for (size_t ti = tile_begin; ti < tile_end; ++ti) {
                    const size_t begin = ti * 1024;
                    const size_t end = std::min(N, begin + 1024);
                    const bool dirty = bm && htap_tile_dirty_host(bm, ti);
                    if (!dirty) {
                        // clean tile: fast contiguous sum, no exclusion check (SIMD-friendly)
                        for (size_t i = begin; i < end; ++i) s += basep[i];
                    } else {
                        // dirty tile: per-row exclusion check
                        for (size_t i = begin; i < end; ++i) {
                            if (!host_excluded((uint32_t)i, ex, exn)) s += basep[i];
                        }
                    }
                }
                partials[t] = s;
            });
        }
        for (auto& th : threads) th.join();
        unsigned long long base_sum = 0;
        for (unsigned t = 0; t < partials.size(); ++t) base_sum += partials[t]; // ordered merge
        // fold delta values (overwrites + appends) — merge contribution
        return base_sum + delta_fold_sum;
    };

    const int iters = 10;
    // End-to-end HOST: sort excl + build bitmap + scan+merge
    volatile unsigned long long host_sink = 0;
    // 1 untimed warm-up pass (keeps HOST timing stable; optional per M6 warm-up fix)
    {
        std::vector<uint32_t> ex = excl;
        std::sort(ex.begin(), ex.end());
        std::vector<uint8_t> bm(htap_bm_bytes(N), 0);
        htap_build_bitmap(ex.data(), ex.size(), N, bm.data());
        host_sink = host_scan_merge_once(ex, bm.data());
    }
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        std::vector<uint32_t> ex = excl; // includes sort cost baseline (already sorted, but represents pipeline)
        std::sort(ex.begin(), ex.end());
        std::vector<uint8_t> bm(htap_bm_bytes(N), 0);
        htap_build_bitmap(ex.data(), ex.size(), N, bm.data());
        host_sink = host_scan_merge_once(ex, bm.data());
    }
    auto t1 = std::chrono::steady_clock::now();
    const double host_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
    const unsigned long long host_result = (unsigned long long)host_sink;

    // ---- DEVICE: GPU scan with tile bitmap + exclusion + zero-borrow delta fold (end-to-end: sort+bitmap+upload+kernel+fold) ----
    uint32_t* d = nullptr; CK(cudaMalloc(&d, N * 4));
    uint32_t* d_excl = nullptr;
    if (excl_n > 0) { CK(cudaMalloc(&d_excl, excl_n * 4)); } // guard: empty excl_n==0 => nullptr
    uint8_t* d_bm = nullptr;
    const size_t bm_bytes = htap_bm_bytes(N);
    CK(cudaMalloc(&d_bm, bm_bytes));
    unsigned long long* d_out = nullptr; CK(cudaMalloc(&d_out, 8));
    CK(cudaMemcpy(d, h.data(), N * 4, cudaMemcpyHostToDevice));
    if (d_excl) CK(cudaMemcpy(d_excl, excl.data(), excl_n * 4, cudaMemcpyHostToDevice));
    {
        std::vector<uint8_t> bm0(bm_bytes, 0); htap_build_bitmap(excl.data(), excl.size(), N, bm0.data());
        CK(cudaMemcpy(d_bm, bm0.data(), bm_bytes, cudaMemcpyHostToDevice));
    }

    const int TPB = 256, BLK = 4096;
    // warmup: 2 untimed full e2e iterations (sort+bitmap+upload+kernel+fold) to ramp P8->P0
    for (int w = 0; w < 2; ++w) {
        std::vector<uint32_t> ex = excl;
        std::sort(ex.begin(), ex.end());
        std::vector<uint8_t> bm(bm_bytes, 0);
        htap_build_bitmap(ex.data(), ex.size(), N, bm.data());
        if (d_excl && !ex.empty()) CK(cudaMemcpy(d_excl, ex.data(), ex.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_bm, bm.data(), bm_bytes, cudaMemcpyHostToDevice));
        CK(cudaMemset(d_out, 0, 8));
        k_sum_excl<<<BLK, TPB>>>(d, N, (ex.empty() ? nullptr : d_excl), ex.size(), d_bm, d_out);
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
        unsigned long long gpu_base_sum = 0;
        CK(cudaMemcpy(&gpu_base_sum, d_out, 8, cudaMemcpyDeviceToHost));
        (void)(gpu_base_sum + delta_fold_sum);
    }

    auto t2 = std::chrono::steady_clock::now();
    volatile unsigned long long dev_sink = 0;
    for (int i = 0; i < iters; ++i) {
        std::vector<uint32_t> ex = excl;
        std::sort(ex.begin(), ex.end()); // end-to-end includes sort
        std::vector<uint8_t> bm(bm_bytes, 0);
        htap_build_bitmap(ex.data(), ex.size(), N, bm.data()); // build bitmap
        if (d_excl && !ex.empty()) CK(cudaMemcpy(d_excl, ex.data(), ex.size() * 4, cudaMemcpyHostToDevice)); // upload excl
        CK(cudaMemcpy(d_bm, bm.data(), bm_bytes, cudaMemcpyHostToDevice)); // upload bitmap (~8KB)
        CK(cudaMemset(d_out, 0, 8));
        k_sum_excl<<<BLK, TPB>>>(d, N, (ex.empty() ? nullptr : d_excl), ex.size(), d_bm, d_out); // guard empty
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
        unsigned long long gpu_base_sum = 0;
        CK(cudaMemcpy(&gpu_base_sum, d_out, 8, cudaMemcpyDeviceToHost));
        dev_sink = gpu_base_sum + delta_fold_sum; // fold
    }
    auto t3 = std::chrono::steady_clock::now();
    const double gpu_total_ms = std::chrono::duration<double, std::milli>(t3 - t2).count() / iters;
    const unsigned long long device_result = (unsigned long long)dev_sink;

    // ---- report ----
    const double host_gbps = bytes / 1e9 / (host_ms / 1e3);
    const double gpu_gbps = bytes / 1e9 / (gpu_total_ms / 1e3);
    const double speedup = host_ms / gpu_total_ms;
    std::printf("\n=== HTAP BENCH (M6 Step2 dirty-tile) ===\n");
    std::printf("threads(host): %u\n", T);
    std::printf("base: %zu u32 (%.1f MB), deltas: %d (overwrites=%d, appends=%d), excl=%zu\n",
                N, bytes / 1e6, kDeltas, kOverwrites, kAppends, excl_n);
    std::printf("tile bitmap: %zu bytes (%zu tiles, 1024 rows/tile)\n", bm_bytes, (N + 1023) / 1024);
    std::printf("timing: END-TO-END (host: sort+bitmap+scan+merge; device: sort+bitmap+upload+kernel+fold)\n");
    std::printf("NOTE: dense excl_n==N case not benchmarked (sparse 1000-delta case shown); excl_n==0 passes nullptr.\n");
    std::printf("%-32s %10s %10s %10s\n", "path", "ms", "GB/s", "result");
    std::printf("%-32s %10.3f %10.2f %10llu\n", "HOST MT scan+merge (e2e)", host_ms, host_gbps, (unsigned long long)host_result);
    std::printf("%-32s %10.3f %10.2f %10llu\n", "DEVICE GPU+zero-borrow (e2e)", gpu_total_ms, gpu_gbps, (unsigned long long)device_result);
    std::printf("speedup (HOST/DEVICE): %.2fx\n", speedup);
    std::printf("delta fold (CPU, zero-borrow): %llu (from %d deltas)\n", delta_fold_sum, kDeltas);
    std::printf("correctness: %s\n", (host_result == device_result) ? "MATCH" : "MISMATCH");
    std::printf("=== END HTAP BENCH ===\n");

    if (d) cudaFree(d); if (d_excl) cudaFree(d_excl); if (d_bm) cudaFree(d_bm); if (d_out) cudaFree(d_out);
    return (host_result == device_result) ? 0 : 2;
}

int main(int argc, char** argv) {
    bool calibrate = false;
    bool htap_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--calibrate") calibrate = true;
        if (std::string(argv[i]) == "--htap-bench") htap_bench = true;
    }
    if (htap_bench) {
        return run_htap_bench();
    }

    cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
    const double peak = 2.0 * (double)p.memoryClockRate * 1e3 * (p.memoryBusWidth / 8) / 1e9;   // GB/s (DDR = x2)
    std::printf("GPU: %s | theoretical peak DRAM ~ %.0f GB/s\n\n", p.name, peak);

    const size_t N = (size_t)256 * 1024 * 1024 / 4;         // 256 MB of u32 = 64M elements (well past cache)
    const double bytes = (double)N * 4;
    uint32_t* d; CK(cudaMalloc(&d, N * 4));
    unsigned long long *s, *c; CK(cudaMalloc(&s, 8)); CK(cudaMalloc(&c, 8));
    const int TPB = 256, BLK = 4096;
    k_fill<<<BLK, TPB>>>(d, N); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    const uint32_t thr = 0x80000000u;                        // ~50% selectivity (worst case for branch prediction)
    const int IT = 50;

    const float t_sum = time_ms([&]{ cudaMemsetAsync(s, 0, 8); k_sum<<<BLK, TPB>>>(d, N, s); }, IT);
    const double gbps = bytes / 1e9 / (t_sum / 1e3);
    std::printf("scan SUM (1 read)          : %.3f ms  ->  %6.0f GB/s   (%.0f%% of peak)\n", t_sum, gbps, 100 * gbps / peak);

    const float t_cnt = time_ms([&]{ cudaMemsetAsync(c, 0, 8); k_count<<<BLK, TPB>>>(d, N, thr, c); }, IT);
    std::printf("filtered COUNT (branchy)   : %.3f ms  ->  %6.0f GB/s   (predicate branch cost vs pure SUM)\n",
                t_cnt, bytes / 1e9 / (t_cnt / 1e3));

    const float t_two   = time_ms([&]{ cudaMemsetAsync(s,0,8); cudaMemsetAsync(c,0,8);
                                       k_sum<<<BLK,TPB>>>(d,N,s); k_count<<<BLK,TPB>>>(d,N,thr,c); }, IT);
    const float t_fused = time_ms([&]{ cudaMemsetAsync(s,0,8); cudaMemsetAsync(c,0,8);
                                       k_sum_count<<<BLK,TPB>>>(d,N,thr,s,c); }, IT);
    std::printf("\nFUSION LEVER (sum + count):\n");
    std::printf("  2 kernels, 2 column reads: %.3f ms\n", t_two);
    std::printf("  1 fused kernel, 1 read   : %.3f ms   ->  %.2fx faster (bandwidth halved)\n", t_fused, t_two / t_fused);
    std::printf("\nReading: SUM near 100%% of peak = the kernel is optimal; the fusion speedup is the perf left on the\n");
    std::printf("table by running separate filter/aggregate kernels (MatrixDB's current shape). End-to-end through the\n");
    std::printf("engine will be lower than this standalone ceiling — that gap is launch/copy/sync overhead.\n");

    if (calibrate) {
        std::printf("\n=== CALIBRATION MODE ===\n");
        // Host MT GB/s (read/scan over u32 buffer)
        std::vector<uint32_t> h(N);
        for (size_t i = 0; i < N; ++i) h[i] = (uint32_t)(i * 2654435761u);
        const double host_gbps = host_mt_gbps(h.data(), N);
        std::printf("host MT scan GB/s          : %6.2f GB/s  (N=%zu u32, %.1f MB)\n", host_gbps, N, bytes / 1e6);

        // GPU resident GB/s (existing SUM kernel, already measured as gbps)
        std::printf("GPU resident scan GB/s     : %6.2f GB/s  (SUM kernel, %.1f MB)\n", gbps, bytes / 1e6);

        // PCIe H2D GB/s (cudaMemcpy host->device)
        uint32_t* d2 = nullptr; CK(cudaMalloc(&d2, N * 4));
        // warmup
        CK(cudaMemcpy(d2, h.data(), N * 4, cudaMemcpyHostToDevice));
        cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
        const int h2d_iters = 20;
        cudaEventRecord(a);
        for (int i = 0; i < h2d_iters; ++i) CK(cudaMemcpy(d2, h.data(), N * 4, cudaMemcpyHostToDevice));
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        float h2d_ms = 0; cudaEventElapsedTime(&h2d_ms, a, b);
        h2d_ms /= h2d_iters;
        const double h2d_gbps = bytes / 1e9 / (h2d_ms / 1e3);
        std::printf("PCIe H2D GB/s              : %6.2f GB/s  (cudaMemcpy H2D, %.3f ms, %.1f MB)\n", h2d_gbps, h2d_ms, bytes / 1e6);
        cudaEventDestroy(a); cudaEventDestroy(b);
        cudaFree(d2);
        std::printf("=== END CALIBRATION ===\n");
    }

    cudaFree(d); cudaFree(s); cudaFree(c);
    return 0;
}
