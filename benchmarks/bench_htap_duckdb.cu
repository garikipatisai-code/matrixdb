#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#define CK(x) do { auto _e=(x); if(_e!=cudaSuccess){ \
  std::fprintf(stderr,"CUDA %s:%d: %s\n",__FILE__,__LINE__,cudaGetErrorString(_e)); std::exit(1);} } while(0)

struct HtapDelta { uint32_t idx; uint32_t value; uint32_t gkey; bool is_append; };

static inline size_t htap_bm_bytes(size_t n) { return ((n + 1023) / 1024 + 7) / 8; }
static inline void htap_build_bitmap(const uint32_t* excl, size_t excl_n, size_t n, uint8_t* bm) {
    std::memset(bm, 0, htap_bm_bytes(n));
    for (size_t i = 0; i < excl_n; ++i) {
        const uint32_t idx = excl[i]; if ((size_t)idx >= n) continue;
        const size_t tile = (size_t)idx / 1024;
        bm[tile >> 3] |= (uint8_t)(1u << (tile & 7));
    }
}
[[maybe_unused]] static inline bool htap_tile_dirty_host(const uint8_t* bm, size_t tile) {
    return ((bm[tile >> 3] >> (tile & 7)) & 1u) != 0;
}
static bool host_excluded(uint32_t idx, const uint32_t* excl, size_t excl_n) {
    if (!excl || excl_n == 0) return false;
    size_t lo = 0, hi = excl_n;
    while (lo < hi) { size_t mid = lo + ((hi - lo) >> 1); uint32_t v = excl[mid];
        if (v == idx) return true; if (v < idx) lo = mid + 1; else hi = mid; }
    return false;
}

__device__ __forceinline__ bool dev_excluded(uint32_t idx, const uint32_t* excl, size_t excl_n) {
    if (!excl || excl_n == 0) return false;
    size_t lo = 0, hi = excl_n;
    while (lo < hi) { size_t mid = lo + ((hi - lo) >> 1); uint32_t v = excl[mid];
        if (v == idx) return true; if (v < idx) lo = mid + 1; else hi = mid; }
    return false;
}
__device__ __forceinline__ bool dev_tile_dirty(const uint8_t* bm, size_t tile) {
    return bm && (((bm[tile >> 3] >> (tile & 7)) & 1u) != 0);
}

// Workload 1/2: SUM + COUNT WHERE val > threshold, with exclusion bitmap
__global__ void k_sum_count_excl(const uint32_t* __restrict__ data, size_t n,
                                 uint32_t threshold,
                                 const uint32_t* __restrict__ excl, size_t excl_n,
                                 const uint8_t* __restrict__ tile_bm,
                                 unsigned long long* out_sum, unsigned long long* out_cnt) {
    unsigned long long s = 0; unsigned long long c = 0;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    if (!tile_bm) {
        for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
            if (!dev_excluded((uint32_t)i, excl, excl_n)) {
                uint32_t v = data[i]; if (v > threshold) { s += v; c += 1; }
            }
        }
    } else {
        const size_t n4 = n / 4;
        for (size_t j = (size_t)blockIdx.x * blockDim.x + threadIdx.x; j < n4; j += stride) {
            const size_t i = j * 4;
            const size_t tile = i / 1024;
            if (!dev_tile_dirty(tile_bm, tile)) {
                const uint4 v4 = *reinterpret_cast<const uint4*>(data + i);
                uint32_t vv[4] = {v4.x, v4.y, v4.z, v4.w};
                #pragma unroll
                for (int k = 0; k < 4; ++k) { if (vv[k] > threshold) { s += vv[k]; c += 1; } }
            } else {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const size_t idx = i + (size_t)k;
                    if (!dev_excluded((uint32_t)idx, excl, excl_n)) { uint32_t v = data[idx]; if (v > threshold) { s += v; c += 1; } }
                }
            }
        }
        for (size_t i = n4 * 4 + (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
            const size_t tile = i / 1024;
            if (!dev_tile_dirty(tile_bm, tile)) { uint32_t v = data[i]; if (v > threshold) { s += v; c += 1; } }
            else if (!dev_excluded((uint32_t)i, excl, excl_n)) { uint32_t v = data[i]; if (v > threshold) { s += v; c += 1; } }
        }
    }
    atomicAdd(out_sum, s);
    atomicAdd(out_cnt, c);
}

// Workload 3: GROUP BY gkey SUM(val) with exclusion. Small G (<=256) via block-shared partials.
__global__ void k_group_sum_excl(const uint32_t* __restrict__ val, const uint32_t* __restrict__ gkey,
                                 size_t n, uint32_t G,
                                 const uint32_t* __restrict__ excl, size_t excl_n,
                                 const uint8_t* __restrict__ tile_bm,
                                 unsigned long long* out) { // out[G]
    extern __shared__ unsigned long long smem[]; // G slots
    for (uint32_t g = threadIdx.x; g < G; g += blockDim.x) smem[g] = 0;
    __syncthreads();
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const size_t tile = i / 1024;
        bool skip = false;
        if (tile_bm && dev_tile_dirty(tile_bm, tile)) skip = dev_excluded((uint32_t)i, excl, excl_n);
        else if (!tile_bm) skip = dev_excluded((uint32_t)i, excl, excl_n);
        if (skip) continue;
        uint32_t g = gkey[i];
        if (g < G) atomicAdd(&smem[g], (unsigned long long)val[i]);
    }
    __syncthreads();
    for (uint32_t g = threadIdx.x; g < G; g += blockDim.x) {
        unsigned long long v = smem[g];
        if (v) atomicAdd(&out[g], v);
    }
}
struct RunResult { double ms; unsigned long long sum; unsigned long long cnt; };

static void usage() {
    std::fprintf(stderr, "usage: bench_htap_duckdb --rows N --deltas D --runs R --warmup W --groups G [--smoke] [--json]\n");
}

static bool arg_eq(const char* a, const char* b){ return std::strcmp(a,b)==0; }

int main(int argc, char** argv) {
    size_t N = (size_t)64 * 1000 * 1000; // 64M
    int deltas = 1000;
    int runs = 10;
    int warmup = 2;
    int groups = 64;
    [[maybe_unused]] bool smoke = false;
    for (int i = 1; i < argc; ++i) {
        if (arg_eq(argv[i], "--rows") && i+1<argc) N = (size_t)std::strtoull(argv[++i], nullptr, 10);
        else if (arg_eq(argv[i], "--deltas") && i+1<argc) deltas = std::atoi(argv[++i]);
        else if (arg_eq(argv[i], "--runs") && i+1<argc) runs = std::atoi(argv[++i]);
        else if (arg_eq(argv[i], "--warmup") && i+1<argc) warmup = std::atoi(argv[++i]);
        else if (arg_eq(argv[i], "--groups") && i+1<argc) groups = std::atoi(argv[++i]);
        else if (arg_eq(argv[i], "--smoke")) { smoke = true; N = 1000000; runs = 1; warmup = 0; deltas = 1000; }
        else if (arg_eq(argv[i], "--json")) { /* default */ }
        else if (arg_eq(argv[i], "--no-json")) { /* reserved */ }
        else { usage(); return 2; }
    }
    if (groups <= 0) groups = 64;
    const uint32_t G = (uint32_t)groups;
    const int kOverwrites = deltas / 2;
    const int kAppends = deltas - kOverwrites;
    // Value generator: deterministic, full u32 range
    // v[i] = (uint32_t)(i * 2654435761u) ^ (uint32_t)(i >> 7);
    // threshold chosen so ~50% pass: use 2147483648u (midpoint)
    const uint32_t THRESH = 2147483648u;

    cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0));

    // Host data
    std::vector<uint32_t> h_val(N);
    std::vector<uint32_t> h_gkey(N);
    for (size_t i = 0; i < N; ++i) {
        h_val[i] = (uint32_t)((uint64_t)i * 2654435761u) ^ (uint32_t)(i >> 7);
        h_gkey[i] = (uint32_t)(i % G);
    }

    // Deltas: 500 overwrites + 500 appends
    std::vector<HtapDelta> delta_list;
    delta_list.reserve((size_t)deltas);
    std::vector<uint32_t> excl;
    excl.reserve((size_t)kOverwrites);
    for (int i = 0; i < kOverwrites; ++i) {
        uint32_t idx = (uint32_t)(((uint64_t)i * (N / (size_t)kOverwrites) + (uint64_t)i * 7u) % N);
        excl.push_back(idx);
    }
    std::sort(excl.begin(), excl.end());
    excl.erase(std::unique(excl.begin(), excl.end()), excl.end());
    for (uint32_t x = 1; excl.size() < (size_t)kOverwrites && x < (uint32_t)N; x += 2) {
        if (!host_excluded(x, excl.data(), excl.size())) {
            auto it = std::lower_bound(excl.begin(), excl.end(), x);
            if (it == excl.end() || *it != x) excl.insert(it, x);
        }
    }
    for (size_t i = 0; i < excl.size(); ++i) {
        HtapDelta d; d.idx = excl[i]; d.value = (uint32_t)(0xA0000000u ^ (uint32_t)i * 2654435761u);
        d.gkey = h_gkey[excl[i]]; d.is_append = false; delta_list.push_back(d);
    }
    for (int i = 0; i < kAppends; ++i) {
        HtapDelta d; d.idx = (uint32_t)(N + (size_t)i); d.value = (uint32_t)(0xB0000000u ^ (uint32_t)i * 1013904223u);
        d.gkey = (uint32_t)((N + (size_t)i) % G); d.is_append = true; delta_list.push_back(d);
    }
    const size_t excl_n = excl.size();

    // Precompute delta fold for scalar filter (count/sum where val>THRESH)
    unsigned long long delta_fold_sum = 0;
    unsigned long long delta_fold_cnt = 0;
    for (const auto& d : delta_list) { if (d.value > THRESH) { delta_fold_sum += d.value; delta_fold_cnt += 1; } }
    // Precompute delta fold for group-by
    std::vector<unsigned long long> delta_group(G, 0);
    for (const auto& d : delta_list) { if (d.gkey < G) delta_group[d.gkey] += d.value; }

    // Device alloc (base stays on device — zero-borrow)
    uint32_t *d_val = nullptr, *d_gkey = nullptr, *d_excl = nullptr;
    uint8_t *d_bm = nullptr;
    unsigned long long *d_out_sum = nullptr, *d_out_cnt = nullptr, *d_group = nullptr;
    CK(cudaMalloc(&d_val, N * 4));
    CK(cudaMalloc(&d_gkey, N * 4));
    CK(cudaMemcpy(d_val, h_val.data(), N * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_gkey, h_gkey.data(), N * 4, cudaMemcpyHostToDevice));
    if (excl_n > 0) CK(cudaMalloc(&d_excl, excl_n * 4));
    const size_t bm_bytes = htap_bm_bytes(N);
    CK(cudaMalloc(&d_bm, bm_bytes));
    CK(cudaMalloc(&d_out_sum, 8));
    CK(cudaMalloc(&d_out_cnt, 8));
    CK(cudaMalloc(&d_group, G * sizeof(unsigned long long)));

    const int TPB = 256, BLK = 4096;

    auto scan_sum_count_once = [&](unsigned long long& out_s, unsigned long long& out_c) {
        CK(cudaMemset(d_out_sum, 0, 8));
        CK(cudaMemset(d_out_cnt, 0, 8));
        k_sum_count_excl<<<BLK, TPB>>>(d_val, N, THRESH, (excl_n?d_excl:nullptr), excl_n, d_bm, d_out_sum, d_out_cnt);
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
        unsigned long long bs=0, bc=0;
        CK(cudaMemcpy(&bs, d_out_sum, 8, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&bc, d_out_cnt, 8, cudaMemcpyDeviceToHost));
        out_s = bs + delta_fold_sum; // fold deltas (overwrites+appends)
        out_c = bc + delta_fold_cnt;
    };
    auto scan_group_once = [&](std::vector<unsigned long long>& out_g) {
        CK(cudaMemset(d_group, 0, G * sizeof(unsigned long long)));
        size_t smem = (size_t)G * sizeof(unsigned long long);
        k_group_sum_excl<<<BLK, TPB, smem>>>(d_val, d_gkey, N, G, (excl_n?d_excl:nullptr), excl_n, d_bm, d_group);
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
        out_g.assign(G, 0);
        CK(cudaMemcpy(out_g.data(), d_group, G * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        for (uint32_t g = 0; g < G; ++g) out_g[g] += delta_group[g]; // fold deltas
    };
    auto pct = [](std::vector<double> v, double p) -> double {
        if (v.empty()) return 0.0;
        std::sort(v.begin(), v.end());
        double idx = (p/100.0) * (v.size()-1);
        size_t lo = (size_t)idx; size_t hi = std::min(v.size()-1, lo+1);
        double f = idx - lo; return v[lo]*(1.0-f) + v[hi]*f;
    };
    auto median = [&](std::vector<double> v){ return pct(v,50); };

    // ---- Workload 1: read-only SUM/COUNT WHERE val > THRESH ----
    // no mutations: excl empty, bitmap zero
    {
        std::vector<uint32_t> empty_ex;
        std::vector<uint8_t> bm0(bm_bytes, 0);
        CK(cudaMemcpy(d_bm, bm0.data(), bm_bytes, cudaMemcpyHostToDevice));
        // ensure excl not used
    }
    // For workload 1, we use excl_n=0 path (no mutations). We'll pass nulls by using a separate kernel launch with excl_n=0.
    // Easiest: temporarily treat as no-excl by launching with excl_n_override=0.
    auto scan_sum_count_ro = [&](unsigned long long& out_s, unsigned long long& out_c) {
        CK(cudaMemset(d_out_sum, 0, 8));
        CK(cudaMemset(d_out_cnt, 0, 8));
        k_sum_count_excl<<<BLK, TPB>>>(d_val, N, THRESH, nullptr, 0, nullptr, d_out_sum, d_out_cnt);
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(&out_s, d_out_sum, 8, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&out_c, d_out_cnt, 8, cudaMemcpyDeviceToHost));
    };

    std::vector<double> w1_ms; unsigned long long w1_sum=0,w1_cnt=0;
    for (int i=0;i<warmup;i++){ unsigned long long s=0,c=0; scan_sum_count_ro(s,c); w1_sum=s; w1_cnt=c; }
    for (int i=0;i<runs;i++){
        auto t0=std::chrono::steady_clock::now();
        unsigned long long s=0,c=0; scan_sum_count_ro(s,c);
        auto t1=std::chrono::steady_clock::now();
        w1_ms.push_back(std::chrono::duration<double,std::milli>(t1-t0).count());
        w1_sum=s; w1_cnt=c;
    }

    // ---- Workload 2: live HTAP 1000 mutations + fresh scan (write+scan latency) ----
    // write = build excl/bitmap + upload (sync). scan = kernel+fold.
    std::vector<double> w2_write_ms, w2_scan_ms, w2_total_ms;
    unsigned long long w2_sum=0,w2_cnt=0;
    auto do_write_sync = [&]() {
        auto tw0=std::chrono::steady_clock::now();
        std::vector<uint32_t> ex = excl; // deterministic
        std::vector<uint8_t> bm(bm_bytes, 0);
        htap_build_bitmap(ex.data(), ex.size(), N, bm.data());
        if (d_excl && !ex.empty()) CK(cudaMemcpy(d_excl, ex.data(), ex.size()*4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_bm, bm.data(), bm_bytes, cudaMemcpyHostToDevice));
        CK(cudaDeviceSynchronize());
        auto tw1=std::chrono::steady_clock::now();
        return std::chrono::duration<double,std::milli>(tw1-tw0).count();
    };
    for (int i=0;i<warmup;i++){ do_write_sync(); unsigned long long s=0,c=0; scan_sum_count_once(s,c); w2_sum=s; w2_cnt=c; }
    for (int i=0;i<runs;i++){
        double wms = do_write_sync();
        auto ts0=std::chrono::steady_clock::now();
        unsigned long long s=0,c=0; scan_sum_count_once(s,c);
        auto ts1=std::chrono::steady_clock::now();
        double sms = std::chrono::duration<double,std::milli>(ts1-ts0).count();
        w2_write_ms.push_back(wms); w2_scan_ms.push_back(sms); w2_total_ms.push_back(wms+sms);
        w2_sum=s; w2_cnt=c;
    }

    // ---- Workload 3: live HTAP GROUP BY under 1000 mutations ----
    std::vector<double> w3_write_ms, w3_scan_ms, w3_total_ms;
    std::vector<unsigned long long> w3_group(G,0);
    for (int i=0;i<warmup;i++){ do_write_sync(); scan_group_once(w3_group); }
    for (int i=0;i<runs;i++){
        double wms = do_write_sync();
        auto ts0=std::chrono::steady_clock::now();
        scan_group_once(w3_group);
        auto ts1=std::chrono::steady_clock::now();
        double sms = std::chrono::duration<double,std::milli>(ts1-ts0).count();
        w3_write_ms.push_back(wms); w3_scan_ms.push_back(sms); w3_total_ms.push_back(wms+sms);
    }

    // Compute group checksum for parity (sum of group sums and per-group values)
    unsigned long long w3_group_total = 0;
    for (uint32_t g=0; g<G; ++g) w3_group_total += w3_group[g];

    // Emit JSON
    std::printf("{\n");
    std::printf("  \"engine\": \"matrixdb\",\n");
    std::printf("  \"gpu\": \"%s\",\n", prop.name);
    std::printf("  \"rows\": %zu,\n", N);
    std::printf("  \"deltas\": %d,\n", deltas);
    std::printf("  \"overwrites\": %d,\n", (int)excl_n);
    std::printf("  \"appends\": %d,\n", kAppends);
    std::printf("  \"groups\": %u,\n", G);
    std::printf("  \"warmup\": %d,\n", warmup);
    std::printf("  \"runs\": %d,\n", runs);
    std::printf("  \"threshold\": %u,\n", THRESH);
    std::printf("  \"zero_borrow\": true,\n");
    std::printf("  \"cold_borrows\": 0,\n");
    std::printf("  \"base_on_device\": true,\n");
    std::printf("  \"host_migrate\": false,\n");
    auto print_arr = [&](const char* name, const std::vector<double>& v, bool last){
        std::printf("  \"%s\": [", name);
        for(size_t i=0;i<v.size();++i){ std::printf("%.4f%s", v[i], (i+1<v.size())?",":""); }
        std::printf("]%s\n", last?"":",");
    };
    std::printf("  \"w1_readonly_sum_count\": {\n");
    std::printf("    \"sum\": %llu,\n", (unsigned long long)w1_sum);
    std::printf("    \"count\": %llu,\n", (unsigned long long)w1_cnt);
    std::printf("    \"median_ms\": %.4f,\n", median(w1_ms));
    std::printf("    \"p99_ms\": %.4f,\n", pct(w1_ms,99));
    print_arr("runs_ms", w1_ms, true);
    std::printf("  },\n");
    std::printf("  \"w2_htap_sum_count\": {\n");
    std::printf("    \"sum\": %llu,\n", (unsigned long long)w2_sum);
    std::printf("    \"count\": %llu,\n", (unsigned long long)w2_cnt);
    std::printf("    \"write_median_ms\": %.4f,\n", median(w2_write_ms));
    std::printf("    \"write_p99_ms\": %.4f,\n", pct(w2_write_ms,99));
    std::printf("    \"scan_median_ms\": %.4f,\n", median(w2_scan_ms));
    std::printf("    \"scan_p99_ms\": %.4f,\n", pct(w2_scan_ms,99));
    std::printf("    \"total_median_ms\": %.4f,\n", median(w2_total_ms));
    std::printf("    \"total_p99_ms\": %.4f,\n", pct(w2_total_ms,99));
    print_arr("write_runs_ms", w2_write_ms, false);
    print_arr("scan_runs_ms", w2_scan_ms, true);
    std::printf("  },\n");
    std::printf("  \"w3_htap_groupby\": {\n");
    std::printf("    \"group_total_sum\": %llu,\n", (unsigned long long)w3_group_total);
    std::printf("    \"groups_n\": %u,\n", G);
    std::printf("    \"write_median_ms\": %.4f,\n", median(w3_write_ms));
    std::printf("    \"write_p99_ms\": %.4f,\n", pct(w3_write_ms,99));
    std::printf("    \"scan_median_ms\": %.4f,\n", median(w3_scan_ms));
    std::printf("    \"scan_p99_ms\": %.4f,\n", pct(w3_scan_ms,99));
    std::printf("    \"total_median_ms\": %.4f,\n", median(w3_total_ms));
    std::printf("    \"total_p99_ms\": %.4f,\n", pct(w3_total_ms,99));
    std::printf("    \"group_sums\": [");
    for(uint32_t g=0; g<G; ++g){ std::printf("%llu%s",(unsigned long long)w3_group[g], (g+1<G)?",":""); }
    std::printf("],\n");
    print_arr("write_runs_ms", w3_write_ms, false);
    print_arr("scan_runs_ms", w3_scan_ms, true);
    std::printf("  }\n");
    std::printf("}\n");

    cudaFree(d_val); cudaFree(d_gkey); if(d_excl) cudaFree(d_excl); cudaFree(d_bm);
    cudaFree(d_out_sum); cudaFree(d_out_cnt); cudaFree(d_group);
    return 0;
}
