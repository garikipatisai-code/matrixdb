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

int main(int argc, char** argv) {
    bool calibrate = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--calibrate") calibrate = true;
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
