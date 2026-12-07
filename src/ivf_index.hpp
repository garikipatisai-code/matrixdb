#pragma once
// T1b-2: IVF kernels + m18_build_ivf extracted from http_server.hpp (unchanged logic).

#if defined(MATRIX_USE_CUDA)
#include <cublas_v2.h>

struct GpuScratchPool {
    void* buf = nullptr;
    size_t cap = 0;
    cudaError_t ensure(size_t b) {
        if (b <= cap) return cudaSuccess;
        void* n = nullptr;
        cudaError_t e = cudaMalloc(&n, b);
        if (e != cudaSuccess) return e;
        if (buf) cudaFree(buf);
        buf = n;
        cap = b;
        return cudaSuccess;
    }
    void release() {
        if (buf) { cudaFree(buf); buf = nullptr; cap = 0; }
    }
};

struct M12Table;

#include <unordered_map>
#include <mutex>

struct ClusterCache {
    void* fp16 = nullptr;
    void* int8 = nullptr;
    void* scales = nullptr;
    void release() {
        if (fp16) { cudaFree(fp16); fp16 = nullptr; }
        if (int8) { cudaFree(int8); int8 = nullptr; }
        if (scales) { cudaFree(scales); scales = nullptr; }
    }
};

static std::unordered_map<M12Table*, ClusterCache> g_cluster_cache;
static std::mutex g_cluster_cache_mu;

inline void release_cluster_cache(M12Table* t) {
    if (!t) return;
    std::lock_guard<std::mutex> _lg(g_cluster_cache_mu);
    auto it = g_cluster_cache.find(t);
    if (it != g_cluster_cache.end()) {
        it->second.release();
        g_cluster_cache.erase(it);
    }
}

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

__global__ void ivf_gather_fp16(const __half* src, const uint32_t* ids, __half* dst, int rows, int D) {
    int pos = blockIdx.x * blockDim.x + threadIdx.x;
    if (pos >= rows) return;
    uint32_t row = ids[pos];
    const __half* s = src + (size_t)row * D;
    __half* d = dst + (size_t)pos * D;
    for (int i = 0; i < D; ++i) d[i] = s[i];
}

__global__ void ivf_gather_int8(const int8_t* src, const float* scales_src, const uint32_t* ids,
                                int8_t* dst, float* scales_dst, int rows, int D) {
    int pos = blockIdx.x * blockDim.x + threadIdx.x;
    if (pos >= rows) return;
    uint32_t row = ids[pos];
    const int8_t* s = src + (size_t)row * D;
    int8_t* d = dst + (size_t)pos * D;
    for (int i = 0; i < D; ++i) d[i] = s[i];
    scales_dst[pos] = scales_src ? scales_src[row] : 1.0f;
}

bool m18_build_ivf(M12Table& t, int nlist, std::string& err, cublasHandle_t handle, std::mutex* cublas_mu) {
    // free existing IVF bufs first
    if (t.ivf_centroids_d) { cudaFree(t.ivf_centroids_d); t.ivf_centroids_d = nullptr; }
    if (t.ivf_ids_d)       { cudaFree(t.ivf_ids_d);       t.ivf_ids_d = nullptr; }
    if (t.ivf_off_d)       { cudaFree(t.ivf_off_d);       t.ivf_off_d = nullptr; }
    t.ivf_built = false;
    release_cluster_cache(&t);
    t.ivf_nlist = 0;
    t.ivf_dim = 0;
    if (!handle) { err = "m18_build_ivf: cublas handle null"; return false; }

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

    const float alpha = 1.0f;
    const float beta0 = 0.0f;

    for (int iter = 0; iter < 15; ++iter) {
        // centroid norms on GPU
        {
            int tpb = 256;
            int blocksN = (N + tpb - 1) / tpb;
            m18_rownorm_kernel<<<blocksN, tpb>>>(cent_d, N, D, cnrm_d);
            M18_CKCUDA(cudaGetLastError());
        }

        // scores = sample (SxD) * cent^T (DxN) => SxN row-major
        {
            std::lock_guard<std::mutex> _lg(*cublas_mu);
            M18_CKBLAS(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                                   N, S, D,
                                   &alpha,
                                   cent_d, D,
                                   batch_d, D,
                                   &beta0,
                                   scores_d, N));
        }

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

        {
            std::lock_guard<std::mutex> _lg(*cublas_mu);
            M18_CKBLAS(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                                   N, B, D,
                                   &alpha,
                                   cent_d, D,
                                   batch_d, D,
                                   &beta0,
                                   scores_d, N));
        }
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

    // A1a: cluster-ordered vector cache (optional, VRAM permitting); fallback nullptr.
    {
        size_t vec_bytes = 0;
        if (dt == VectorColumn::DType::FP16) {
            vec_bytes = (size_t)rows * (size_t)D * 2;
        } else if (dt == VectorColumn::DType::INT8) {
            vec_bytes = (size_t)rows * (size_t)D * 1 + (size_t)rows * sizeof(float);
        }
        ClusterCache cc{};
        if (vec_bytes > 0) {
            size_t free_b = 0, total_b = 0;
            cudaMemGetInfo(&free_b, &total_b);
            const size_t threshold = vec_bytes + (512ULL * 1024 * 1024);
            if (free_b >= threshold) {
                cudaError_t e = cudaSuccess;
                if (dt == VectorColumn::DType::FP16) {
                    e = cudaMalloc(&cc.fp16, (size_t)rows * (size_t)D * sizeof(__half));
                    if (e == cudaSuccess) {
                        int tpb = 256;
                        int blocks = (rows + tpb - 1) / tpb;
                        ivf_gather_fp16<<<blocks, tpb>>>(src_fp16, ids_d, static_cast<__half*>(cc.fp16), rows, D);
                        e = cudaGetLastError();
                        if (e == cudaSuccess) e = cudaDeviceSynchronize();
                    }
                } else {
                    e = cudaMalloc(&cc.int8, (size_t)rows * (size_t)D * sizeof(int8_t));
                    if (e == cudaSuccess) e = cudaMalloc(&cc.scales, (size_t)rows * sizeof(float));
                    if (e == cudaSuccess) {
                        int tpb = 256;
                        int blocks = (rows + tpb - 1) / tpb;
                        ivf_gather_int8<<<blocks, tpb>>>(src_i8, src_sc, ids_d,
                                                          static_cast<int8_t*>(cc.int8), static_cast<float*>(cc.scales), rows, D);
                        e = cudaGetLastError();
                        if (e == cudaSuccess) e = cudaDeviceSynchronize();
                    }
                }
                if (e != cudaSuccess) {
                    cc.release();
                    cc = ClusterCache{};
                }
            }
        }
        std::lock_guard<std::mutex> _lg(g_cluster_cache_mu);
        g_cluster_cache[&t] = cc;
    }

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

#undef M18_CKCUDA
#undef M18_CKBLAS
    err.clear();
    return true;
}

#endif // MATRIX_USE_CUDA
