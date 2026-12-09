#pragma once
// Vector IVF-mask + clist kernels/wrappers + batched clist (split from compute_cuda.cuh).
// Included by compute_cuda.cuh facade; do not include standalone.

__global__ void matrix_vector_topk_kernel_fp16_fused_ivf(
    const __half* d_vecs, const float* d_query, const int* d_mask_or_null,
    const void* const* d_fcols_or_null, const M10Filter* d_fs_or_null, int fM,
    size_t nrows, size_t dim, int k, bool cosine,
    uint32_t* out_row_ids, float* out_scores, unsigned* out_n, unsigned cand_cap,
    const uint8_t* d_cluster_ok)
{
    const int KMAX = 128;
    if (fM > 16) return;
    if (k <= 0) return;
    if (k > KMAX) k = KMAX;

    float tk_s[KMAX];
    uint32_t tk_i[KMAX];
    int tk_n = 0;
    for (int t = 0; t < KMAX; ++t) { tk_s[t] = -INFINITY; tk_i[t] = 0xFFFFFFFFu; }

    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < nrows; i += stride) {
        if (d_cluster_ok && !d_cluster_ok[i]) continue;
        if (d_mask_or_null && !d_mask_or_null[i]) continue;
        if (d_fs_or_null && fM > 0) {
            uint64_t rv[16];
            int mm = fM > 16 ? 16 : fM;
            for (int m = 0; m < mm; ++m) {
                if (d_fs_or_null[m].dtype == 0 || d_fs_or_null[m].dtype == 1)
                    rv[m] = (uint64_t)((const uint32_t*)d_fcols_or_null[m])[i];
                else
                    rv[m] = ((const uint64_t*)d_fcols_or_null[m])[i];
            }
            if (!m10_eval_dnf(rv, d_fs_or_null, fM)) continue;
        }

        const __half* hrow = d_vecs + i * dim;
        float dot = 0.0f, nr = 0.0f, nq = 0.0f;
        for (size_t d = 0; d < dim; ++d) {
            const float hv = __half2float(hrow[d]);
            const float qv = d_query[d];
            dot += __half2float(hrow[d]) * qv;
            nr += hv * hv;
            nq += qv * qv;
        }
        float score;
        if (!cosine) {
            score = dot;
        } else if (nr <= 0.0f || nq <= 0.0f) {
            score = 0.0f;
        } else {
            score = dot / (sqrtf(nr) * sqrtf(nq));
        }

        int pos = -1;
        if (tk_n < k) {
            pos = tk_n++;
        } else {
            int minp = 0;
            for (int t = 1; t < k; ++t) {
                if (matrix_vec_hit_better_dev(tk_s[minp], tk_i[minp], tk_s[t], tk_i[t])) minp = t;
            }
            if (matrix_vec_hit_better_dev(score, (uint32_t)i, tk_s[minp], tk_i[minp])) pos = minp;
        }
        if (pos >= 0) { tk_s[pos] = score; tk_i[pos] = (uint32_t)i; }
    }

    __shared__ float bk_s[128];
    __shared__ uint32_t bk_i[128];
    __shared__ int bk_n;
    __shared__ float tmp_s[128];
    __shared__ uint32_t tmp_i[128];
    __shared__ int tmp_n;
    if (threadIdx.x == 0) {
        bk_n = 0;
        for (int t = 0; t < KMAX; ++t) { bk_s[t] = -INFINITY; bk_i[t] = 0xFFFFFFFFu; }
    }
    __syncthreads();

    for (int src = 0; src < blockDim.x; ++src) {
        if (threadIdx.x == src) {
            tmp_n = tk_n;
            for (int j = 0; j < tk_n; ++j) { tmp_s[j] = tk_s[j]; tmp_i[j] = tk_i[j]; }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            for (int j = 0; j < tmp_n; ++j) {
                const float score = tmp_s[j];
                const uint32_t rid = tmp_i[j];
                int pos = -1;
                if (bk_n < k) {
                    pos = bk_n++;
                } else {
                    int minp = 0;
                    for (int t = 1; t < k; ++t) {
                        if (matrix_vec_hit_better_dev(bk_s[minp], bk_i[minp], bk_s[t], bk_i[t])) minp = t;
                    }
                    if (matrix_vec_hit_better_dev(score, rid, bk_s[minp], bk_i[minp])) pos = minp;
                }
                if (pos >= 0) { bk_s[pos] = score; bk_i[pos] = rid; }
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        for (int j = 0; j < bk_n; ++j) {
            const unsigned int dst = atomicAdd(out_n, 1u);
            if (dst < cand_cap) {
                out_row_ids[dst] = bk_i[j];
                out_scores[dst] = bk_s[j];
            }
        }
    }
}


__global__ void matrix_vector_topk_kernel_int8_fused_ivf(
    const signed char* d_vecs, const float* d_scales, float global_scale, const float* d_query, const int* d_mask_or_null,
    const void* const* d_fcols_or_null, const M10Filter* d_fs_or_null, int fM,
    size_t nrows, size_t dim, int k, bool cosine,
    uint32_t* out_row_ids, float* out_scores, unsigned* out_n, unsigned cand_cap,
    const uint8_t* d_cluster_ok)
{
    const int KMAX = 128;
    if (fM > 16) return;
    if (k <= 0) return;
    if (k > KMAX) k = KMAX;

    float tk_s[KMAX];
    uint32_t tk_i[KMAX];
    int tk_n = 0;
    for (int t = 0; t < KMAX; ++t) { tk_s[t] = -INFINITY; tk_i[t] = 0xFFFFFFFFu; }

    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < nrows; i += stride) {
        if (d_cluster_ok && !d_cluster_ok[i]) continue;
        if (d_mask_or_null && !d_mask_or_null[i]) continue;
        if (d_fs_or_null && fM > 0) {
            uint64_t rv[16];
            int mm = fM > 16 ? 16 : fM;
            for (int m = 0; m < mm; ++m) {
                if (d_fs_or_null[m].dtype == 0 || d_fs_or_null[m].dtype == 1)
                    rv[m] = (uint64_t)((const uint32_t*)d_fcols_or_null[m])[i];
                else
                    rv[m] = ((const uint64_t*)d_fcols_or_null[m])[i];
            }
            if (!m10_eval_dnf(rv, d_fs_or_null, fM)) continue;
        }

        float scale_row = global_scale;
        if (d_scales) { float s = d_scales[i]; if (s != 0.0f) scale_row = s; }

        const signed char* irow = d_vecs + i * dim;
        float dot = 0.0f, nr = 0.0f, nq = 0.0f;
        for (size_t d = 0; d < dim; ++d) {
            const float iv = (float)irow[d] * scale_row;
            const float qv = d_query[d];
            dot += iv * qv;
            nr += iv * iv;
            nq += qv * qv;
        }
        float score;
        if (!cosine) {
            score = dot;
        } else if (nr <= 0.0f || nq <= 0.0f) {
            score = 0.0f;
        } else {
            score = dot / (sqrtf(nr) * sqrtf(nq));
        }

        int pos = -1;
        if (tk_n < k) {
            pos = tk_n++;
        } else {
            int minp = 0;
            for (int t = 1; t < k; ++t) {
                if (matrix_vec_hit_better_dev(tk_s[minp], tk_i[minp], tk_s[t], tk_i[t])) minp = t;
            }
            if (matrix_vec_hit_better_dev(score, (uint32_t)i, tk_s[minp], tk_i[minp])) pos = minp;
        }
        if (pos >= 0) { tk_s[pos] = score; tk_i[pos] = (uint32_t)i; }
    }

    __shared__ float bk_s[128];
    __shared__ uint32_t bk_i[128];
    __shared__ int bk_n;
    __shared__ float tmp_s[128];
    __shared__ uint32_t tmp_i[128];
    __shared__ int tmp_n;
    if (threadIdx.x == 0) {
        bk_n = 0;
        for (int t = 0; t < KMAX; ++t) { bk_s[t] = -INFINITY; bk_i[t] = 0xFFFFFFFFu; }
    }
    __syncthreads();

    for (int src = 0; src < blockDim.x; ++src) {
        if (threadIdx.x == src) {
            tmp_n = tk_n;
            for (int j = 0; j < tk_n; ++j) { tmp_s[j] = tk_s[j]; tmp_i[j] = tk_i[j]; }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            for (int j = 0; j < tmp_n; ++j) {
                const float score = tmp_s[j];
                const uint32_t rid = tmp_i[j];
                int pos = -1;
                if (bk_n < k) {
                    pos = bk_n++;
                } else {
                    int minp = 0;
                    for (int t = 1; t < k; ++t) {
                        if (matrix_vec_hit_better_dev(bk_s[minp], bk_i[minp], bk_s[t], bk_i[t])) minp = t;
                    }
                    if (matrix_vec_hit_better_dev(score, rid, bk_s[minp], bk_i[minp])) pos = minp;
                }
                if (pos >= 0) { bk_s[pos] = score; bk_i[pos] = rid; }
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        for (int j = 0; j < bk_n; ++j) {
            const unsigned int dst = atomicAdd(out_n, 1u);
            if (dst < cand_cap) {
                out_row_ids[dst] = bk_i[j];
                out_scores[dst] = bk_s[j];
            }
        }
    }
}



__host__ inline void matrix_gpu_vector_topk_dev_fp16_ivf(const __half* d_vecs, const float* d_query, const int* d_mask_or_null, const void* const* d_fcols, const M10Filter* d_fs, int fM, size_t N, size_t D, int K, VectorTopKHit* out, int* out_n, uint32_t* d_out_ids_pre=nullptr, float* d_out_scores_pre=nullptr, unsigned* d_out_n_pre=nullptr, bool download=true, size_t cap_out=0, const uint8_t* d_cluster_ok=nullptr) {
    if (out_n) *out_n = 0;
    if (N <= 0 || D <= 0 || K <= 0) return;
    if (K > 128) K = 128;
    if (fM > 16) fM = 16;
    if (fM < 0) fM = 0;

    const int grid0 = (int)(((size_t)N + 255) / 256); int g = grid0 < 1024 ? grid0 : 1024; if (g < 1) g = 1;
    const size_t cand = (size_t)g * (size_t)K;
    const bool use_pre = (d_out_ids_pre && d_out_scores_pre && d_out_n_pre);
    uint32_t* d_ids = nullptr; float* d_scores = nullptr; unsigned int* d_n = nullptr;
    if (use_pre) {
        d_ids = d_out_ids_pre; d_scores = d_out_scores_pre; d_n = d_out_n_pre;
    } else {
        cudaMalloc((void**)&d_ids, cand * sizeof(uint32_t));
        cudaMalloc((void**)&d_scores, cand * sizeof(float));
        cudaMalloc((void**)&d_n, sizeof(unsigned int));
    }
    unsigned int zero = 0; cudaMemcpy(d_n, &zero, sizeof(zero), cudaMemcpyHostToDevice);

    matrix_vector_topk_kernel_fp16_fused_ivf<<<g, 256>>>(d_vecs, d_query, d_mask_or_null,
        d_fcols, d_fs, fM, (size_t)N, (size_t)D, K, false,
        d_ids, d_scores, d_n, (unsigned)cand, d_cluster_ok);
    cudaDeviceSynchronize();

    if (download) {
        unsigned int hn = 0; cudaMemcpy(&hn, d_n, sizeof(hn), cudaMemcpyDeviceToHost);
        if (hn > cand) hn = (unsigned int)cand;
        if (cap_out > 0 && hn > cap_out) hn = (unsigned int)cap_out;
    if (cap_out > 0 && hn > cap_out) hn = (unsigned int)cap_out;
        std::vector<uint32_t> h_ids(hn); std::vector<float> h_scores(hn);
        if (hn > 0) {
            cudaMemcpy(h_ids.data(), d_ids, hn * sizeof(uint32_t), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_scores.data(), d_scores, hn * sizeof(float), cudaMemcpyDeviceToHost);
        }
        if (out) for (unsigned int i = 0; i < hn; ++i) { out[i].row_id = h_ids[i]; out[i].score = h_scores[i]; }
        if (out_n) *out_n = (int)hn;
    }

    if (!use_pre) { cudaFree(d_n); cudaFree(d_scores); cudaFree(d_ids); }
}

__host__ inline void matrix_gpu_vector_topk_dev_int8_ivf(const int8_t* d_vecs, const float* d_scales, float global_scale, const float* d_query, const int* d_mask_or_null, const void* const* d_fcols, const M10Filter* d_fs, int fM, size_t N, size_t D, int K, VectorTopKHit* out, int* out_n, uint32_t* d_out_ids_pre=nullptr, float* d_out_scores_pre=nullptr, unsigned* d_out_n_pre=nullptr, bool download=true, size_t cap_out=0, const uint8_t* d_cluster_ok=nullptr) {
    if (out_n) *out_n = 0;
    if (N <= 0 || D <= 0 || K <= 0) return;
    if (K > 128) K = 128;
    if (fM > 16) fM = 16;
    if (fM < 0) fM = 0;

    const int grid0 = (int)(((size_t)N + 255) / 256); int g = grid0 < 1024 ? grid0 : 1024; if (g < 1) g = 1;
    const size_t cand = (size_t)g * (size_t)K;
    const bool use_pre = (d_out_ids_pre && d_out_scores_pre && d_out_n_pre);
    uint32_t* d_ids = nullptr; float* d_scores = nullptr; unsigned int* d_n = nullptr;
    if (use_pre) {
        d_ids = d_out_ids_pre; d_scores = d_out_scores_pre; d_n = d_out_n_pre;
    } else {
        cudaMalloc((void**)&d_ids, cand * sizeof(uint32_t));
        cudaMalloc((void**)&d_scores, cand * sizeof(float));
        cudaMalloc((void**)&d_n, sizeof(unsigned int));
    }
    unsigned int zero = 0; cudaMemcpy(d_n, &zero, sizeof(zero), cudaMemcpyHostToDevice);

    matrix_vector_topk_kernel_int8_fused_ivf<<<g, 256>>>(d_vecs, d_scales, global_scale, d_query, d_mask_or_null,
        d_fcols, d_fs, fM, (size_t)N, (size_t)D, K, false,
        d_ids, d_scores, d_n, (unsigned)cand, d_cluster_ok);
    cudaDeviceSynchronize();

    if (download) {
        unsigned int hn = 0; cudaMemcpy(&hn, d_n, sizeof(hn), cudaMemcpyDeviceToHost);
        if (hn > cand) hn = (unsigned int)cand;
        if (cap_out > 0 && hn > cap_out) hn = (unsigned int)cap_out;
    if (cap_out > 0 && hn > cap_out) hn = (unsigned int)cap_out;
        std::vector<uint32_t> h_ids(hn); std::vector<float> h_scores(hn);
        if (hn > 0) {
            cudaMemcpy(h_ids.data(), d_ids, hn * sizeof(uint32_t), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_scores.data(), d_scores, hn * sizeof(float), cudaMemcpyDeviceToHost);
        }
        if (out) for (unsigned int i = 0; i < hn; ++i) { out[i].row_id = h_ids[i]; out[i].score = h_scores[i]; }
        if (out_n) *out_n = (int)hn;
    }

    if (!use_pre) { cudaFree(d_n); cudaFree(d_scores); cudaFree(d_ids); }
}


__global__ void matrix_vector_topk_kernel_fp16_fused_clist(
    const __half* d_vecs, const float* d_query, const int* d_mask_or_null,
    const void* const* d_fcols_or_null, const M10Filter* d_fs_or_null, int fM,
    size_t nrows, size_t dim, int k, bool cosine,
    uint32_t* out_row_ids, float* out_scores, unsigned* out_n, unsigned cand_cap,
    const uint32_t* d_probe_clusters, int nprobe, const uint32_t* d_ivf_off, const uint32_t* d_ivf_ids, const __half* d_ivf_vecs)
{
    const int KMAX = 128;
    if (fM > 16) return;
    if (k <= 0) return;
    if (k > KMAX) k = KMAX;
    if (!d_probe_clusters || !d_ivf_off || !d_ivf_ids || nprobe <= 0) return;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    if (warps_per_block <= 0) return;
    const size_t global_warp = (size_t)blockIdx.x * (size_t)warps_per_block + (size_t)warp;
    const size_t total_warps = (size_t)gridDim.x * (size_t)warps_per_block;
    if (total_warps == 0) return;

    __shared__ float s_tk_s[4 * 128];
    __shared__ uint32_t s_tk_i[4 * 128];
    __shared__ int s_tk_n[4];
    __shared__ float s_tk_min[4];
    __shared__ int s_tk_minp[4];
    __shared__ float s_query[2048];
    __shared__ uint32_t s_cstart[256];
    __shared__ uint32_t s_cprefix[256];

    for (int i = threadIdx.x; i < 4 * 128; i += blockDim.x) {
        s_tk_s[i] = -INFINITY;
        s_tk_i[i] = 0xFFFFFFFFu;
    }
    if (threadIdx.x < 4) {
        s_tk_n[threadIdx.x] = 0;
        s_tk_min[threadIdx.x] = -INFINITY;
        s_tk_minp[threadIdx.x] = 0;
    }

    const float* qptr = d_query;
    if (dim <= 2048) {
        for (size_t d = (size_t)threadIdx.x; d < dim; d += (size_t)blockDim.x) s_query[d] = d_query[d];
        qptr = s_query;
    }

    const bool use_shared_c = (nprobe <= 256);
    if (use_shared_c) {
        if (threadIdx.x == 0) {
            for (int pi = 0; pi < nprobe; ++pi) {
                const uint32_t cluster = d_probe_clusters[pi];
                const uint32_t start = d_ivf_off[cluster];
                const uint32_t end = d_ivf_off[cluster + 1];
                s_cstart[pi] = start;
                s_cprefix[pi] = end - start; /* count */
            }
        }
    }
    __syncthreads();

    const bool use_cache = (d_ivf_vecs != nullptr);
    const bool use_u4 = ((dim & 7u) == 0) && (use_cache ? ((((uintptr_t)d_ivf_vecs) & 15u) == 0) : ((((uintptr_t)d_vecs) & 15u) == 0));
    const int slice = warp * 128;

    for (size_t cid = global_warp; ; cid += total_warps) {
        uint32_t row = 0xFFFFFFFFu;
        size_t pos = 0;
        if (use_shared_c) {
            size_t acc = 0;
            int pi_found = -1;
            for (int pi = 0; pi < nprobe; ++pi) {
                const uint32_t cntp = s_cprefix[pi];
                if (cid < acc + (size_t)cntp) {
                    const uint32_t local = (uint32_t)(cid - acc);
                    pos = (size_t)s_cstart[pi] + (size_t)local;
                    row = d_ivf_ids[pos];
                    pi_found = pi;
                    break;
                }
                acc += (size_t)cntp;
            }
            if (pi_found < 0) break;
        } else {
            size_t acc = 0;
            int pi_found = -1;
            uint32_t cluster = 0;
            uint32_t local = 0;
            for (int pi = 0; pi < nprobe; ++pi) {
                cluster = d_probe_clusters[pi];
                const uint32_t start = d_ivf_off[cluster];
                const uint32_t end = d_ivf_off[cluster + 1];
                const size_t cnt = (size_t)(end - start);
                if (cid < acc + cnt) { pi_found = pi; local = (uint32_t)(cid - acc); break; }
                acc += cnt;
            }
            if (pi_found < 0) break;
            const uint32_t start = d_ivf_off[cluster];
            pos = (size_t)start + (size_t)local;
            row = d_ivf_ids[pos];
        }
        if (row >= (uint32_t)nrows) continue;

        bool pass = true;
        if (d_mask_or_null && !d_mask_or_null[row]) pass = false;
        if (pass && d_fs_or_null && fM > 0) {
            uint64_t rv[16];
            const int mm = fM > 16 ? 16 : fM;
            for (int m = 0; m < mm; ++m) {
                if (d_fs_or_null[m].dtype == 0 || d_fs_or_null[m].dtype == 1)
                    rv[m] = (uint64_t)((const uint32_t*)d_fcols_or_null[m])[row];
                else
                    rv[m] = ((const uint64_t*)d_fcols_or_null[m])[row];
            }
            if (!m10_eval_dnf(rv, d_fs_or_null, fM)) pass = false;
        }
        if (!pass) continue;

        const __half* hrow = use_cache ? (d_ivf_vecs + (size_t)pos * dim) : (d_vecs + (size_t)row * dim);
        float dot = 0.0f, nr = 0.0f, nq = 0.0f;
        if (use_u4) {
            const size_t step = 32u * 8u;
            for (size_t d = (size_t)lane * 8u; d < dim; d += step) {
                const uint4 v4 = *reinterpret_cast<const uint4*>(hrow + d);
                const __half2* h2 = reinterpret_cast<const __half2*>(&v4);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 fv = __half22float2(h2[j]);
                    const size_t qd = d + (size_t)j * 2u;
                    const float q0 = qptr[qd];
                    const float q1 = qptr[qd + 1];
                    dot += fv.x * q0 + fv.y * q1;
                    if (cosine) { nr += fv.x * fv.x + fv.y * fv.y; nq += q0 * q0 + q1 * q1; }
                }
            }
        } else {
            for (size_t d = (size_t)lane; d < dim; d += 32) {
                const float hv = __half2float(hrow[d]);
                const float qv = qptr[d];
                dot += hv * qv;
                if (cosine) { nr += hv * hv; nq += qv * qv; }
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_down_sync(0xffffffffu, dot, off);
            if (cosine) {
                nr += __shfl_down_sync(0xffffffffu, nr, off);
                nq += __shfl_down_sync(0xffffffffu, nq, off);
            }
        }

        if (lane == 0) {
            float score;
            if (!cosine) {
                score = dot;
            } else if (nr <= 0.0f || nq <= 0.0f) {
                score = 0.0f;
            } else {
                score = dot / (sqrtf(nr) * sqrtf(nq));
            }
            if (!(s_tk_n[warp] == k && score <= s_tk_min[warp])) {
                int pos;
                if (s_tk_n[warp] < k) {
                    pos = s_tk_n[warp]++;
                } else {
                    pos = s_tk_minp[warp];
                }
                s_tk_s[slice + pos] = score;
                s_tk_i[slice + pos] = row;
                const int nn = s_tk_n[warp];
                int mp = 0;
                for (int t = 1; t < nn; ++t) {
                    if (matrix_vec_hit_better_dev(s_tk_s[slice + mp], s_tk_i[slice + mp], s_tk_s[slice + t], s_tk_i[slice + t])) mp = t;
                }
                s_tk_minp[warp] = mp;
                s_tk_min[warp] = s_tk_s[slice + mp];
            }
        }
    }

    __shared__ float bk_s[128];
    __shared__ uint32_t bk_i[128];
    __shared__ int bk_n;
    if (threadIdx.x == 0) {
        bk_n = 0;
        for (int t = 0; t < KMAX; ++t) { bk_s[t] = -INFINITY; bk_i[t] = 0xFFFFFFFFu; }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        const int nwarps = warps_per_block;
        for (int src = 0; src < nwarps; ++src) {
            const int sn = s_tk_n[src];
            const int base = src * 128;
            for (int j = 0; j < sn; ++j) {
                const float score2 = s_tk_s[base + j];
                const uint32_t rid = s_tk_i[base + j];
                int pos = -1;
                if (bk_n < k) {
                    pos = bk_n++;
                } else {
                    int minp = 0;
                    for (int t = 1; t < k; ++t) {
                        if (matrix_vec_hit_better_dev(bk_s[minp], bk_i[minp], bk_s[t], bk_i[t])) minp = t;
                    }
                    if (matrix_vec_hit_better_dev(score2, rid, bk_s[minp], bk_i[minp])) pos = minp;
                }
                if (pos >= 0) { bk_s[pos] = score2; bk_i[pos] = rid; }
            }
        }
        for (int j = 0; j < bk_n; ++j) {
            const unsigned int dst = atomicAdd(out_n, 1u);
            if (dst < cand_cap) {
                out_row_ids[dst] = bk_i[j];
                out_scores[dst] = bk_s[j];
            }
        }
    }
}

__global__ void matrix_vector_topk_kernel_int8_fused_clist(
    const signed char* d_vecs, const float* d_scales, float global_scale, const float* d_query, const int* d_mask_or_null,
    const void* const* d_fcols_or_null, const M10Filter* d_fs_or_null, int fM,
    size_t nrows, size_t dim, int k, bool cosine,
    uint32_t* out_row_ids, float* out_scores, unsigned* out_n, unsigned cand_cap,
    const uint32_t* d_probe_clusters, int nprobe, const uint32_t* d_ivf_off, const uint32_t* d_ivf_ids, const signed char* d_ivf_vecs, const float* d_ivf_scales)
{
    const int KMAX = 128;
    if (fM > 16) return;
    if (k <= 0) return;
    if (k > KMAX) k = KMAX;
    if (!d_probe_clusters || !d_ivf_off || !d_ivf_ids || nprobe <= 0) return;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    if (warps_per_block <= 0) return;
    const size_t global_warp = (size_t)blockIdx.x * (size_t)warps_per_block + (size_t)warp;
    const size_t total_warps = (size_t)gridDim.x * (size_t)warps_per_block;
    if (total_warps == 0) return;

    __shared__ float s_tk_s[4 * 128];
    __shared__ uint32_t s_tk_i[4 * 128];
    __shared__ int s_tk_n[4];
    __shared__ float s_tk_min[4];
    __shared__ int s_tk_minp[4];
    __shared__ float s_query[2048];
    __shared__ uint32_t s_cstart[256];
    __shared__ uint32_t s_cprefix[256];

    for (int i = threadIdx.x; i < 4 * 128; i += blockDim.x) {
        s_tk_s[i] = -INFINITY;
        s_tk_i[i] = 0xFFFFFFFFu;
    }
    if (threadIdx.x < 4) {
        s_tk_n[threadIdx.x] = 0;
        s_tk_min[threadIdx.x] = -INFINITY;
        s_tk_minp[threadIdx.x] = 0;
    }

    const float* qptr = d_query;
    if (dim <= 2048) {
        for (size_t d = (size_t)threadIdx.x; d < dim; d += (size_t)blockDim.x) s_query[d] = d_query[d];
        qptr = s_query;
    }

    const bool use_shared_c = (nprobe <= 256);
    if (use_shared_c) {
        if (threadIdx.x == 0) {
            for (int pi = 0; pi < nprobe; ++pi) {
                const uint32_t cluster = d_probe_clusters[pi];
                const uint32_t start = d_ivf_off[cluster];
                const uint32_t end = d_ivf_off[cluster + 1];
                s_cstart[pi] = start;
                s_cprefix[pi] = end - start; /* count */
            }
        }
    }
    __syncthreads();

    const bool use_cache = (d_ivf_vecs != nullptr);
    const bool use_u4 = ((dim & 15u) == 0) && (use_cache ? ((((uintptr_t)d_ivf_vecs) & 15u) == 0) : ((((uintptr_t)d_vecs) & 15u) == 0));
    const int slice = warp * 128;

    for (size_t cid = global_warp; ; cid += total_warps) {
        uint32_t row = 0xFFFFFFFFu;
        size_t pos = 0;
        if (use_shared_c) {
            size_t acc = 0;
            int pi_found = -1;
            for (int pi = 0; pi < nprobe; ++pi) {
                const uint32_t cntp = s_cprefix[pi];
                if (cid < acc + (size_t)cntp) {
                    const uint32_t local = (uint32_t)(cid - acc);
                    pos = (size_t)s_cstart[pi] + (size_t)local;
                    row = d_ivf_ids[pos];
                    pi_found = pi;
                    break;
                }
                acc += (size_t)cntp;
            }
            if (pi_found < 0) break;
        } else {
            size_t acc = 0;
            int pi_found = -1;
            uint32_t cluster = 0;
            uint32_t local = 0;
            for (int pi = 0; pi < nprobe; ++pi) {
                cluster = d_probe_clusters[pi];
                const uint32_t start = d_ivf_off[cluster];
                const uint32_t end = d_ivf_off[cluster + 1];
                const size_t cnt = (size_t)(end - start);
                if (cid < acc + cnt) { pi_found = pi; local = (uint32_t)(cid - acc); break; }
                acc += cnt;
            }
            if (pi_found < 0) break;
            const uint32_t start = d_ivf_off[cluster];
            pos = (size_t)start + (size_t)local;
            row = d_ivf_ids[pos];
        }
        if (row >= (uint32_t)nrows) continue;

        bool pass = true;
        if (d_mask_or_null && !d_mask_or_null[row]) pass = false;
        if (pass && d_fs_or_null && fM > 0) {
            uint64_t rv[16];
            const int mm = fM > 16 ? 16 : fM;
            for (int m = 0; m < mm; ++m) {
                if (d_fs_or_null[m].dtype == 0 || d_fs_or_null[m].dtype == 1)
                    rv[m] = (uint64_t)((const uint32_t*)d_fcols_or_null[m])[row];
                else
                    rv[m] = ((const uint64_t*)d_fcols_or_null[m])[row];
            }
            if (!m10_eval_dnf(rv, d_fs_or_null, fM)) pass = false;
        }
        if (!pass) continue;

        float scale_row = global_scale;
        if (use_cache) {
            if (d_ivf_scales) { float s = d_ivf_scales[pos]; if (s != 0.0f) scale_row = s; }
        } else {
            if (d_scales) { float s = d_scales[row]; if (s != 0.0f) scale_row = s; }
        }

        const signed char* irow = use_cache ? (d_ivf_vecs + (size_t)pos * dim) : (d_vecs + (size_t)row * dim);
        float dot = 0.0f, nr = 0.0f, nq = 0.0f;
        if (use_u4) {
            const size_t step = 32u * 16u;
            for (size_t d = (size_t)lane * 16u; d < dim; d += step) {
                const uint4 v4 = *reinterpret_cast<const uint4*>(irow + d);
                const signed char* b = reinterpret_cast<const signed char*>(&v4);
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const float iv = (float)b[j] * scale_row;
                    const float qv = qptr[d + (size_t)j];
                    dot += iv * qv;
                    if (cosine) { nr += iv * iv; nq += qv * qv; }
                }
            }
        } else {
            for (size_t d = (size_t)lane; d < dim; d += 32) {
                const float iv = (float)irow[d] * scale_row;
                const float qv = qptr[d];
                dot += iv * qv;
                if (cosine) { nr += iv * iv; nq += qv * qv; }
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_down_sync(0xffffffffu, dot, off);
            if (cosine) {
                nr += __shfl_down_sync(0xffffffffu, nr, off);
                nq += __shfl_down_sync(0xffffffffu, nq, off);
            }
        }

        if (lane == 0) {
            float score;
            if (!cosine) {
                score = dot;
            } else if (nr <= 0.0f || nq <= 0.0f) {
                score = 0.0f;
            } else {
                score = dot / (sqrtf(nr) * sqrtf(nq));
            }
            if (!(s_tk_n[warp] == k && score <= s_tk_min[warp])) {
                int pos;
                if (s_tk_n[warp] < k) {
                    pos = s_tk_n[warp]++;
                } else {
                    pos = s_tk_minp[warp];
                }
                s_tk_s[slice + pos] = score;
                s_tk_i[slice + pos] = row;
                const int nn = s_tk_n[warp];
                int mp = 0;
                for (int t = 1; t < nn; ++t) {
                    if (matrix_vec_hit_better_dev(s_tk_s[slice + mp], s_tk_i[slice + mp], s_tk_s[slice + t], s_tk_i[slice + t])) mp = t;
                }
                s_tk_minp[warp] = mp;
                s_tk_min[warp] = s_tk_s[slice + mp];
            }
        }
    }

    __shared__ float bk_s[128];
    __shared__ uint32_t bk_i[128];
    __shared__ int bk_n;
    if (threadIdx.x == 0) {
        bk_n = 0;
        for (int t = 0; t < KMAX; ++t) { bk_s[t] = -INFINITY; bk_i[t] = 0xFFFFFFFFu; }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        const int nwarps = warps_per_block;
        for (int src = 0; src < nwarps; ++src) {
            const int sn = s_tk_n[src];
            const int base = src * 128;
            for (int j = 0; j < sn; ++j) {
                const float score2 = s_tk_s[base + j];
                const uint32_t rid = s_tk_i[base + j];
                int pos = -1;
                if (bk_n < k) {
                    pos = bk_n++;
                } else {
                    int minp = 0;
                    for (int t = 1; t < k; ++t) {
                        if (matrix_vec_hit_better_dev(bk_s[minp], bk_i[minp], bk_s[t], bk_i[t])) minp = t;
                    }
                    if (matrix_vec_hit_better_dev(score2, rid, bk_s[minp], bk_i[minp])) pos = minp;
                }
                if (pos >= 0) { bk_s[pos] = score2; bk_i[pos] = rid; }
            }
        }
        for (int j = 0; j < bk_n; ++j) {
            const unsigned int dst = atomicAdd(out_n, 1u);
            if (dst < cand_cap) {
                out_row_ids[dst] = bk_i[j];
                out_scores[dst] = bk_s[j];
            }
        }
    }
}


__host__ inline int m18_clist_grid(size_t N,int B){if(B<1)B=1;int g_max=(N+127)/128; if(g_max<1)g_max=1;int g=(1024+B-1)/B;if(g<8)g=8;if(g>64)g=64;if(g>g_max)g=g_max;return g;}


__host__ inline bool matrix_gpu_vector_topk_dev_fp16_clist(const __half* d_vecs, const float* d_query, const int* d_mask_or_null, const void* const* d_fcols, const M10Filter* d_fs, int fM, size_t N, size_t D, int K, VectorTopKHit* out, int* out_n, uint32_t* d_out_ids_pre=nullptr, float* d_out_scores_pre=nullptr, unsigned* d_out_n_pre=nullptr, bool download=true, size_t cap_out=0, const uint32_t* d_probe_clusters=nullptr, int nprobe=0, const uint32_t* d_ivf_off=nullptr, const uint32_t* d_ivf_ids=nullptr, const __half* d_ivf_vecs_fp16=nullptr) {
    if (N <= 0 || D <= 0 || K <= 0) { if (out_n) *out_n = 0; return true; }
    if (K > 128) K = 128;
    if (fM > 16) fM = 16;
    if (fM < 0) fM = 0;
    if (!d_probe_clusters || !d_ivf_off || !d_ivf_ids || nprobe <= 0) { if (out_n) *out_n = 0; return true; }

    const int g = m18_clist_grid(N, 1);
    const size_t cand = (size_t)g * (size_t)K;
    const bool use_pre = (d_out_ids_pre && d_out_scores_pre && d_out_n_pre);
    uint32_t* d_ids = nullptr; float* d_scores = nullptr; unsigned int* d_n = nullptr;
    if (use_pre) {
        d_ids = d_out_ids_pre; d_scores = d_out_scores_pre; d_n = d_out_n_pre;
    } else {
        if (cudaMalloc((void**)&d_ids, cand * sizeof(uint32_t)) != cudaSuccess) return false;
        if (cudaMalloc((void**)&d_scores, cand * sizeof(float)) != cudaSuccess) { cudaFree(d_ids); return false; }
        if (cudaMalloc((void**)&d_n, sizeof(unsigned int)) != cudaSuccess) { cudaFree(d_scores); cudaFree(d_ids); return false; }
    }
    unsigned int zero = 0;
    if (cudaMemcpy(d_n, &zero, sizeof(zero), cudaMemcpyHostToDevice) != cudaSuccess) {
        if (!use_pre) { cudaFree(d_n); cudaFree(d_scores); cudaFree(d_ids); }
        return false;
    }

    matrix_vector_topk_kernel_fp16_fused_clist<<<g, 128>>>(d_vecs, d_query, d_mask_or_null,
        d_fcols, d_fs, fM, (size_t)N, (size_t)D, K, false,
        d_ids, d_scores, d_n, (unsigned)cand,
        d_probe_clusters, nprobe, d_ivf_off, d_ivf_ids, d_ivf_vecs_fp16);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        if (!use_pre) { cudaFree(d_n); cudaFree(d_scores); cudaFree(d_ids); }
        return false;
    }

    if (download) {
        unsigned int hn = 0;
        if (cudaMemcpy(&hn, d_n, sizeof(hn), cudaMemcpyDeviceToHost) != cudaSuccess) {
            if (!use_pre) { cudaFree(d_n); cudaFree(d_scores); cudaFree(d_ids); }
            return false;
        }
        if (hn > cand) hn = (unsigned int)cand;
        if (cap_out > 0 && hn > cap_out) hn = (unsigned int)cap_out;
        std::vector<uint32_t> h_ids(hn); std::vector<float> h_scores(hn);
        if (hn > 0) {
            if (cudaMemcpy(h_ids.data(), d_ids, hn * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
                if (!use_pre) { cudaFree(d_n); cudaFree(d_scores); cudaFree(d_ids); }
                return false;
            }
            if (cudaMemcpy(h_scores.data(), d_scores, hn * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
                if (!use_pre) { cudaFree(d_n); cudaFree(d_scores); cudaFree(d_ids); }
                return false;
            }
        }
        if (out) for (unsigned int i = 0; i < hn; ++i) { out[i].row_id = h_ids[i]; out[i].score = h_scores[i]; }
        if (out_n) *out_n = (int)hn;
    } else {
        if (out_n) *out_n = 0;
    }

    if (!use_pre) { cudaFree(d_n); cudaFree(d_scores); cudaFree(d_ids); }
    return true;
}

__host__ inline bool matrix_gpu_vector_topk_dev_int8_clist(const int8_t* d_vecs, const float* d_scales, float global_scale, const float* d_query, const int* d_mask_or_null, const void* const* d_fcols, const M10Filter* d_fs, int fM, size_t N, size_t D, int K, VectorTopKHit* out, int* out_n, uint32_t* d_out_ids_pre=nullptr, float* d_out_scores_pre=nullptr, unsigned* d_out_n_pre=nullptr, bool download=true, size_t cap_out=0, const uint32_t* d_probe_clusters=nullptr, int nprobe=0, const uint32_t* d_ivf_off=nullptr, const uint32_t* d_ivf_ids=nullptr, const int8_t* d_ivf_vecs_int8=nullptr, const float* d_ivf_scales=nullptr) {
    if (N <= 0 || D <= 0 || K <= 0) { if (out_n) *out_n = 0; return true; }
    if (K > 128) K = 128;
    if (fM > 16) fM = 16;
    if (fM < 0) fM = 0;
    if (!d_probe_clusters || !d_ivf_off || !d_ivf_ids || nprobe <= 0) { if (out_n) *out_n = 0; return true; }

    const int g = m18_clist_grid(N, 1);
    const size_t cand = (size_t)g * (size_t)K;
    const bool use_pre = (d_out_ids_pre && d_out_scores_pre && d_out_n_pre);
    uint32_t* d_ids = nullptr; float* d_scores = nullptr; unsigned int* d_n = nullptr;
    if (use_pre) {
        d_ids = d_out_ids_pre; d_scores = d_out_scores_pre; d_n = d_out_n_pre;
    } else {
        if (cudaMalloc((void**)&d_ids, cand * sizeof(uint32_t)) != cudaSuccess) return false;
        if (cudaMalloc((void**)&d_scores, cand * sizeof(float)) != cudaSuccess) { cudaFree(d_ids); return false; }
        if (cudaMalloc((void**)&d_n, sizeof(unsigned int)) != cudaSuccess) { cudaFree(d_scores); cudaFree(d_ids); return false; }
    }
    unsigned int zero = 0;
    if (cudaMemcpy(d_n, &zero, sizeof(zero), cudaMemcpyHostToDevice) != cudaSuccess) {
        if (!use_pre) { cudaFree(d_n); cudaFree(d_scores); cudaFree(d_ids); }
        return false;
    }

    matrix_vector_topk_kernel_int8_fused_clist<<<g, 128>>>(d_vecs, d_scales, global_scale, d_query, d_mask_or_null,
        d_fcols, d_fs, fM, (size_t)N, (size_t)D, K, false,
        d_ids, d_scores, d_n, (unsigned)cand,
        d_probe_clusters, nprobe, d_ivf_off, d_ivf_ids, d_ivf_vecs_int8, d_ivf_scales);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        if (!use_pre) { cudaFree(d_n); cudaFree(d_scores); cudaFree(d_ids); }
        return false;
    }

    if (download) {
        unsigned int hn = 0;
        if (cudaMemcpy(&hn, d_n, sizeof(hn), cudaMemcpyDeviceToHost) != cudaSuccess) {
            if (!use_pre) { cudaFree(d_n); cudaFree(d_scores); cudaFree(d_ids); }
            return false;
        }
        if (hn > cand) hn = (unsigned int)cand;
        if (cap_out > 0 && hn > cap_out) hn = (unsigned int)cap_out;
        std::vector<uint32_t> h_ids(hn); std::vector<float> h_scores(hn);
        if (hn > 0) {
            if (cudaMemcpy(h_ids.data(), d_ids, hn * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
                if (!use_pre) { cudaFree(d_n); cudaFree(d_scores); cudaFree(d_ids); }
                return false;
            }
            if (cudaMemcpy(h_scores.data(), d_scores, hn * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
                if (!use_pre) { cudaFree(d_n); cudaFree(d_scores); cudaFree(d_ids); }
                return false;
            }
        }
        if (out) for (unsigned int i = 0; i < hn; ++i) { out[i].row_id = h_ids[i]; out[i].score = h_scores[i]; }
        if (out_n) *out_n = (int)hn;
    } else {
        if (out_n) *out_n = 0;
    }

    if (!use_pre) { cudaFree(d_n); cudaFree(d_scores); cudaFree(d_ids); }
    return true;
}

/**
 * @brief Real CUDA GPU engine, page-ownership model. Device-resident store persists
 * across batches (it is the database). Same ComputeInterface + correctness contract
 * as CPUMockEngine.
 */

__global__ void matrix_vector_topk_kernel_fp16_fused_clist_batched(
    const __half* d_vecs, const float* d_queries, int B, int nprobe_pad,
    const int* d_mask_or_null,
    const void* const* d_fcols_or_null, const M10Filter* d_fs_or_null, int fM,
    size_t nrows, size_t dim, int k, bool cosine,
    uint32_t* out_row_ids, float* out_scores, unsigned* out_n, unsigned cand_cap,
    const uint32_t* d_probe_all, int nprobe, const uint32_t* d_ivf_off, const uint32_t* d_ivf_ids, const __half* d_ivf_vecs)
{
    const int KMAX = 128;
    const int q = (int)blockIdx.y;
    if (q >= B) return;
    if (fM > 16) return;
    if (k <= 0) return;
    if (k > KMAX) k = KMAX;
    if (!d_probe_all || !d_ivf_off || !d_ivf_ids || nprobe <= 0 || nprobe_pad <= 0) return;

    const float* d_query = d_queries + (size_t)q * (size_t)dim;
    uint32_t* out_row_ids_q = out_row_ids + (size_t)q * (size_t)cand_cap;
    float* out_scores_q = out_scores + (size_t)q * (size_t)cand_cap;
    unsigned* out_n_q = out_n + q;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    if (warps_per_block <= 0) return;
    const size_t global_warp = (size_t)blockIdx.x * (size_t)warps_per_block + (size_t)warp;
    const size_t total_warps = (size_t)gridDim.x * (size_t)warps_per_block;
    if (total_warps == 0) return;

    __shared__ float s_tk_s[4 * 128];
    __shared__ uint32_t s_tk_i[4 * 128];
    __shared__ int s_tk_n[4];
    __shared__ float s_tk_min[4];
    __shared__ int s_tk_minp[4];
    __shared__ float s_query[2048];
    __shared__ uint32_t s_cstart[256];
    __shared__ uint32_t s_cprefix[256];

    for (int i = threadIdx.x; i < 4 * 128; i += blockDim.x) {
        s_tk_s[i] = -INFINITY;
        s_tk_i[i] = 0xFFFFFFFFu;
    }
    if (threadIdx.x < 4) {
        s_tk_n[threadIdx.x] = 0;
        s_tk_min[threadIdx.x] = -INFINITY;
        s_tk_minp[threadIdx.x] = 0;
    }

    const float* qptr = d_query;
    if (dim <= 2048) {
        for (size_t d = (size_t)threadIdx.x; d < dim; d += (size_t)blockDim.x) s_query[d] = d_query[d];
        qptr = s_query;
    }

    const bool use_shared_c = (nprobe <= 256);
    if (use_shared_c) {
        if (threadIdx.x == 0) {
            for (int pi = 0; pi < nprobe; ++pi) {
                const uint32_t cluster = d_probe_all[(size_t)q * (size_t)nprobe_pad + (size_t)pi];
                const uint32_t start = d_ivf_off[cluster];
                const uint32_t end = d_ivf_off[cluster + 1];
                s_cstart[pi] = start;
                s_cprefix[pi] = end - start; /* count */
            }
        }
    }
    __syncthreads();

    const bool use_cache = (d_ivf_vecs != nullptr);
    const bool use_u4 = ((dim & 7u) == 0) && (use_cache ? ((((uintptr_t)d_ivf_vecs) & 15u) == 0) : ((((uintptr_t)d_vecs) & 15u) == 0));
    const int slice = warp * 128;

    for (size_t cid = global_warp; ; cid += total_warps) {
        uint32_t row = 0xFFFFFFFFu;
        size_t pos = 0;
        if (use_shared_c) {
            size_t acc = 0;
            int pi_found = -1;
            for (int pi = 0; pi < nprobe; ++pi) {
                const uint32_t cntp = s_cprefix[pi];
                if (cid < acc + (size_t)cntp) {
                    const uint32_t local = (uint32_t)(cid - acc);
                    pos = (size_t)s_cstart[pi] + (size_t)local;
                    row = d_ivf_ids[pos];
                    pi_found = pi;
                    break;
                }
                acc += (size_t)cntp;
            }
            if (pi_found < 0) break;
        } else {
            size_t acc = 0;
            int pi_found = -1;
            uint32_t cluster = 0;
            uint32_t local = 0;
            for (int pi = 0; pi < nprobe; ++pi) {
                cluster = d_probe_all[(size_t)q * (size_t)nprobe_pad + (size_t)pi];
                const uint32_t start = d_ivf_off[cluster];
                const uint32_t end = d_ivf_off[cluster + 1];
                const size_t cnt = (size_t)(end - start);
                if (cid < acc + cnt) { pi_found = pi; local = (uint32_t)(cid - acc); break; }
                acc += cnt;
            }
            if (pi_found < 0) break;
            const uint32_t start = d_ivf_off[cluster];
            pos = (size_t)start + (size_t)local;
            row = d_ivf_ids[pos];
        }
        if (row >= (uint32_t)nrows) continue;

        bool pass = true;
        if (d_mask_or_null && !d_mask_or_null[row]) pass = false;
        if (pass && d_fs_or_null && fM > 0) {
            uint64_t rv[16];
            const int mm = fM > 16 ? 16 : fM;
            for (int m = 0; m < mm; ++m) {
                if (d_fs_or_null[m].dtype == 0 || d_fs_or_null[m].dtype == 1)
                    rv[m] = (uint64_t)((const uint32_t*)d_fcols_or_null[m])[row];
                else
                    rv[m] = ((const uint64_t*)d_fcols_or_null[m])[row];
            }
            if (!m10_eval_dnf(rv, d_fs_or_null, fM)) pass = false;
        }
        if (!pass) continue;

        const __half* hrow = use_cache ? (d_ivf_vecs + (size_t)pos * dim) : (d_vecs + (size_t)row * dim);
        float dot = 0.0f, nr = 0.0f, nq = 0.0f;
        if (use_u4) {
            const size_t step = 32u * 8u;
            for (size_t d = (size_t)lane * 8u; d < dim; d += step) {
                const uint4 v4 = *reinterpret_cast<const uint4*>(hrow + d);
                const __half2* h2 = reinterpret_cast<const __half2*>(&v4);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 fv = __half22float2(h2[j]);
                    const size_t qd = d + (size_t)j * 2u;
                    const float q0 = qptr[qd];
                    const float q1 = qptr[qd + 1];
                    dot += fv.x * q0 + fv.y * q1;
                    if (cosine) { nr += fv.x * fv.x + fv.y * fv.y; nq += q0 * q0 + q1 * q1; }
                }
            }
        } else {
            for (size_t d = (size_t)lane; d < dim; d += 32) {
                const float hv = __half2float(hrow[d]);
                const float qv = qptr[d];
                dot += hv * qv;
                if (cosine) { nr += hv * hv; nq += qv * qv; }
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_down_sync(0xffffffffu, dot, off);
            if (cosine) {
                nr += __shfl_down_sync(0xffffffffu, nr, off);
                nq += __shfl_down_sync(0xffffffffu, nq, off);
            }
        }

        if (lane == 0) {
            float score;
            if (!cosine) {
                score = dot;
            } else if (nr <= 0.0f || nq <= 0.0f) {
                score = 0.0f;
            } else {
                score = dot / (sqrtf(nr) * sqrtf(nq));
            }
            if (!(s_tk_n[warp] == k && score <= s_tk_min[warp])) {
                int pos;
                if (s_tk_n[warp] < k) {
                    pos = s_tk_n[warp]++;
                } else {
                    pos = s_tk_minp[warp];
                }
                s_tk_s[slice + pos] = score;
                s_tk_i[slice + pos] = row;
                const int nn = s_tk_n[warp];
                int mp = 0;
                for (int t = 1; t < nn; ++t) {
                    if (matrix_vec_hit_better_dev(s_tk_s[slice + mp], s_tk_i[slice + mp], s_tk_s[slice + t], s_tk_i[slice + t])) mp = t;
                }
                s_tk_minp[warp] = mp;
                s_tk_min[warp] = s_tk_s[slice + mp];
            }
        }
    }

    __shared__ float bk_s[128];
    __shared__ uint32_t bk_i[128];
    __shared__ int bk_n;
    if (threadIdx.x == 0) {
        bk_n = 0;
        for (int t = 0; t < KMAX; ++t) { bk_s[t] = -INFINITY; bk_i[t] = 0xFFFFFFFFu; }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        const int nwarps = warps_per_block;
        for (int src = 0; src < nwarps; ++src) {
            const int sn = s_tk_n[src];
            const int base = src * 128;
            for (int j = 0; j < sn; ++j) {
                const float score2 = s_tk_s[base + j];
                const uint32_t rid = s_tk_i[base + j];
                int pos = -1;
                if (bk_n < k) {
                    pos = bk_n++;
                } else {
                    int minp = 0;
                    for (int t = 1; t < k; ++t) {
                        if (matrix_vec_hit_better_dev(bk_s[minp], bk_i[minp], bk_s[t], bk_i[t])) minp = t;
                    }
                    if (matrix_vec_hit_better_dev(score2, rid, bk_s[minp], bk_i[minp])) pos = minp;
                }
                if (pos >= 0) { bk_s[pos] = score2; bk_i[pos] = rid; }
            }
        }
        for (int j = 0; j < bk_n; ++j) {
            const unsigned int dst = atomicAdd(out_n_q, 1u);
            if (dst < cand_cap) {
                out_row_ids_q[dst] = bk_i[j];
                out_scores_q[dst] = bk_s[j];
            }
        }
    }
}

__global__ void matrix_vector_topk_kernel_int8_fused_clist_batched(
    const signed char* d_vecs, const float* d_scales, float global_scale,
    const float* d_queries, int B, int nprobe_pad,
    const int* d_mask_or_null,
    const void* const* d_fcols_or_null, const M10Filter* d_fs_or_null, int fM,
    size_t nrows, size_t dim, int k, bool cosine,
    uint32_t* out_row_ids, float* out_scores, unsigned* out_n, unsigned cand_cap,
    const uint32_t* d_probe_all, int nprobe, const uint32_t* d_ivf_off, const uint32_t* d_ivf_ids, const signed char* d_ivf_vecs, const float* d_ivf_scales)
{
    const int KMAX = 128;
    const int q = (int)blockIdx.y;
    if (q >= B) return;
    if (fM > 16) return;
    if (k <= 0) return;
    if (k > KMAX) k = KMAX;
    if (!d_probe_all || !d_ivf_off || !d_ivf_ids || nprobe <= 0 || nprobe_pad <= 0) return;

    const float* d_query = d_queries + (size_t)q * (size_t)dim;
    uint32_t* out_row_ids_q = out_row_ids + (size_t)q * (size_t)cand_cap;
    float* out_scores_q = out_scores + (size_t)q * (size_t)cand_cap;
    unsigned* out_n_q = out_n + q;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    if (warps_per_block <= 0) return;
    const size_t global_warp = (size_t)blockIdx.x * (size_t)warps_per_block + (size_t)warp;
    const size_t total_warps = (size_t)gridDim.x * (size_t)warps_per_block;
    if (total_warps == 0) return;

    __shared__ float s_tk_s[4 * 128];
    __shared__ uint32_t s_tk_i[4 * 128];
    __shared__ int s_tk_n[4];
    __shared__ float s_tk_min[4];
    __shared__ int s_tk_minp[4];
    __shared__ float s_query[2048];
    __shared__ uint32_t s_cstart[256];
    __shared__ uint32_t s_cprefix[256];

    for (int i = threadIdx.x; i < 4 * 128; i += blockDim.x) {
        s_tk_s[i] = -INFINITY;
        s_tk_i[i] = 0xFFFFFFFFu;
    }
    if (threadIdx.x < 4) {
        s_tk_n[threadIdx.x] = 0;
        s_tk_min[threadIdx.x] = -INFINITY;
        s_tk_minp[threadIdx.x] = 0;
    }

    const float* qptr = d_query;
    if (dim <= 2048) {
        for (size_t d = (size_t)threadIdx.x; d < dim; d += (size_t)blockDim.x) s_query[d] = d_query[d];
        qptr = s_query;
    }

    const bool use_shared_c = (nprobe <= 256);
    if (use_shared_c) {
        if (threadIdx.x == 0) {
            for (int pi = 0; pi < nprobe; ++pi) {
                const uint32_t cluster = d_probe_all[(size_t)q * (size_t)nprobe_pad + (size_t)pi];
                const uint32_t start = d_ivf_off[cluster];
                const uint32_t end = d_ivf_off[cluster + 1];
                s_cstart[pi] = start;
                s_cprefix[pi] = end - start; /* count */
            }
        }
    }
    __syncthreads();

    const bool use_cache = (d_ivf_vecs != nullptr);
    const bool use_u4 = ((dim & 15u) == 0) && (use_cache ? ((((uintptr_t)d_ivf_vecs) & 15u) == 0) : ((((uintptr_t)d_vecs) & 15u) == 0));
    const int slice = warp * 128;

    for (size_t cid = global_warp; ; cid += total_warps) {
        uint32_t row = 0xFFFFFFFFu;
        size_t pos = 0;
        if (use_shared_c) {
            size_t acc = 0;
            int pi_found = -1;
            for (int pi = 0; pi < nprobe; ++pi) {
                const uint32_t cntp = s_cprefix[pi];
                if (cid < acc + (size_t)cntp) {
                    const uint32_t local = (uint32_t)(cid - acc);
                    pos = (size_t)s_cstart[pi] + (size_t)local;
                    row = d_ivf_ids[pos];
                    pi_found = pi;
                    break;
                }
                acc += (size_t)cntp;
            }
            if (pi_found < 0) break;
        } else {
            size_t acc = 0;
            int pi_found = -1;
            uint32_t cluster = 0;
            uint32_t local = 0;
            for (int pi = 0; pi < nprobe; ++pi) {
                cluster = d_probe_all[(size_t)q * (size_t)nprobe_pad + (size_t)pi];
                const uint32_t start = d_ivf_off[cluster];
                const uint32_t end = d_ivf_off[cluster + 1];
                const size_t cnt = (size_t)(end - start);
                if (cid < acc + cnt) { pi_found = pi; local = (uint32_t)(cid - acc); break; }
                acc += cnt;
            }
            if (pi_found < 0) break;
            const uint32_t start = d_ivf_off[cluster];
            pos = (size_t)start + (size_t)local;
            row = d_ivf_ids[pos];
        }
        if (row >= (uint32_t)nrows) continue;

        // tombstone/mask + filters FIRST (same as fused)
        bool pass = true;
        if (d_mask_or_null && !d_mask_or_null[row]) pass = false;
        if (pass && d_fs_or_null && fM > 0) {
            uint64_t rv[16];
            const int mm = fM > 16 ? 16 : fM;
            for (int m = 0; m < mm; ++m) {
                if (d_fs_or_null[m].dtype == 0 || d_fs_or_null[m].dtype == 1)
                    rv[m] = (uint64_t)((const uint32_t*)d_fcols_or_null[m])[row];
                else
                    rv[m] = ((const uint64_t*)d_fcols_or_null[m])[row];
            }
            if (!m10_eval_dnf(rv, d_fs_or_null, fM)) pass = false;
        }
        if (!pass) continue;

        float scale_row = global_scale;
        if (use_cache) {
            if (d_ivf_scales) { float s = d_ivf_scales[pos]; if (s != 0.0f) scale_row = s; }
        } else {
            if (d_scales) { float s = d_scales[row]; if (s != 0.0f) scale_row = s; }
        }

        const signed char* irow = use_cache ? (d_ivf_vecs + (size_t)pos * dim) : (d_vecs + (size_t)row * dim);
        float dot = 0.0f, nr = 0.0f, nq = 0.0f;
        if (use_u4) {
            const size_t step = 32u * 16u;
            for (size_t d = (size_t)lane * 16u; d < dim; d += step) {
                const uint4 v4 = *reinterpret_cast<const uint4*>(irow + d);
                const signed char* b = reinterpret_cast<const signed char*>(&v4);
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const float iv = (float)b[j] * scale_row;
                    const float qv = qptr[d + (size_t)j];
                    dot += iv * qv;
                    if (cosine) { nr += iv * iv; nq += qv * qv; }
                }
            }
        } else {
            for (size_t d = (size_t)lane; d < dim; d += 32) {
                const float iv = (float)irow[d] * scale_row;
                const float qv = qptr[d];
                dot += iv * qv;
                if (cosine) { nr += iv * iv; nq += qv * qv; }
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_down_sync(0xffffffffu, dot, off);
            if (cosine) {
                nr += __shfl_down_sync(0xffffffffu, nr, off);
                nq += __shfl_down_sync(0xffffffffu, nq, off);
            }
        }

        if (lane == 0) {
            float score;
            if (!cosine) {
                score = dot;
            } else if (nr <= 0.0f || nq <= 0.0f) {
                score = 0.0f;
            } else {
                score = dot / (sqrtf(nr) * sqrtf(nq));
            }
            if (!(s_tk_n[warp] == k && score <= s_tk_min[warp])) {
                int pos;
                if (s_tk_n[warp] < k) {
                    pos = s_tk_n[warp]++;
                } else {
                    pos = s_tk_minp[warp];
                }
                s_tk_s[slice + pos] = score;
                s_tk_i[slice + pos] = row;
                const int nn = s_tk_n[warp];
                int mp = 0;
                for (int t = 1; t < nn; ++t) {
                    if (matrix_vec_hit_better_dev(s_tk_s[slice + mp], s_tk_i[slice + mp], s_tk_s[slice + t], s_tk_i[slice + t])) mp = t;
                }
                s_tk_minp[warp] = mp;
                s_tk_min[warp] = s_tk_s[slice + mp];
            }
        }
    }

    __shared__ float bk_s[128];
    __shared__ uint32_t bk_i[128];
    __shared__ int bk_n;
    if (threadIdx.x == 0) {
        bk_n = 0;
        for (int t = 0; t < KMAX; ++t) { bk_s[t] = -INFINITY; bk_i[t] = 0xFFFFFFFFu; }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        const int nwarps = warps_per_block;
        for (int src = 0; src < nwarps; ++src) {
            const int sn = s_tk_n[src];
            const int base = src * 128;
            for (int j = 0; j < sn; ++j) {
                const float score2 = s_tk_s[base + j];
                const uint32_t rid = s_tk_i[base + j];
                int pos = -1;
                if (bk_n < k) {
                    pos = bk_n++;
                } else {
                    int minp = 0;
                    for (int t = 1; t < k; ++t) {
                        if (matrix_vec_hit_better_dev(bk_s[minp], bk_i[minp], bk_s[t], bk_i[t])) minp = t;
                    }
                    if (matrix_vec_hit_better_dev(score2, rid, bk_s[minp], bk_i[minp])) pos = minp;
                }
                if (pos >= 0) { bk_s[pos] = score2; bk_i[pos] = rid; }
            }
        }
        for (int j = 0; j < bk_n; ++j) {
            const unsigned int dst = atomicAdd(out_n_q, 1u);
            if (dst < cand_cap) {
                out_row_ids_q[dst] = bk_i[j];
                out_scores_q[dst] = bk_s[j];
            }
        }
    }
}

__host__ inline bool matrix_gpu_vector_topk_dev_fp16_clist_batched(
    const __half* d_vecs, const float* d_queries, int B, int nprobe_pad,
    const int* d_mask_or_null, const void* const* d_fcols, const M10Filter* d_fs, int fM,
    size_t N, size_t D, int K, VectorTopKHit* out, int* out_n,
    uint32_t* d_out_ids_pre=nullptr, float* d_out_scores_pre=nullptr, unsigned* d_out_n_pre=nullptr,
    bool download=true, size_t cap_out=0,
    const uint32_t* d_probe_all=nullptr, int nprobe=0,
    const uint32_t* d_ivf_off=nullptr, const uint32_t* d_ivf_ids=nullptr, const __half* d_ivf_vecs_fp16=nullptr)
{
    if (out_n) for (int q = 0; q < B; ++q) out_n[q] = 0;
    if (B <= 0 || N <= 0 || D <= 0 || K <= 0) return true;
    if (K > 128) K = 128;
    if (fM > 16) fM = 16;
    if (fM < 0) fM = 0;
    if (!d_probe_all || !d_ivf_off || !d_ivf_ids || nprobe <= 0 || nprobe_pad <= 0) return true;

    const int g = m18_clist_grid(N, B);
    const size_t cand = (size_t)g * (size_t)K;
    const bool use_pre = (d_out_ids_pre && d_out_scores_pre && d_out_n_pre);
    uint32_t* d_ids = nullptr; float* d_scores = nullptr; unsigned int* d_n = nullptr;
    if (use_pre) {
        d_ids = d_out_ids_pre; d_scores = d_out_scores_pre; d_n = d_out_n_pre;
    } else {
        if (cudaMalloc((void**)&d_ids, (size_t)B * cand * sizeof(uint32_t)) != cudaSuccess) return false;
        if (cudaMalloc((void**)&d_scores, (size_t)B * cand * sizeof(float)) != cudaSuccess) { cudaFree(d_ids); return false; }
        if (cudaMalloc((void**)&d_n, (size_t)B * sizeof(unsigned int)) != cudaSuccess) { cudaFree(d_scores); cudaFree(d_ids); return false; }
    }
    if (cudaMemset(d_n, 0, (size_t)B * sizeof(unsigned int)) != cudaSuccess) {
        if (!use_pre) { cudaFree(d_n); cudaFree(d_scores); cudaFree(d_ids); }
        return false;
    }

    dim3 grid(g, (unsigned)B, 1);
    matrix_vector_topk_kernel_fp16_fused_clist_batched<<<grid, 128>>>(
        d_vecs, d_queries, B, nprobe_pad, d_mask_or_null,
        d_fcols, d_fs, fM, (size_t)N, (size_t)D, K, false,
        d_ids, d_scores, d_n, (unsigned)cand,
        d_probe_all, nprobe, d_ivf_off, d_ivf_ids, d_ivf_vecs_fp16);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        if (!use_pre) { cudaFree(d_n); cudaFree(d_scores); cudaFree(d_ids); }
        return false;
    }

    if (download) {
        std::vector<unsigned int> hn((size_t)B, 0);
        if (cudaMemcpy(hn.data(), d_n, (size_t)B * sizeof(unsigned int), cudaMemcpyDeviceToHost) != cudaSuccess) {
            if (!use_pre) { cudaFree(d_n); cudaFree(d_scores); cudaFree(d_ids); }
            return false;
        }
        std::vector<uint32_t> h_ids((size_t)B * cand);
        std::vector<float> h_scores((size_t)B * cand);
        if (cudaMemcpy(h_ids.data(), d_ids, (size_t)B * cand * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
            if (!use_pre) { cudaFree(d_n); cudaFree(d_scores); cudaFree(d_ids); }
            return false;
        }
        if (cudaMemcpy(h_scores.data(), d_scores, (size_t)B * cand * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            if (!use_pre) { cudaFree(d_n); cudaFree(d_scores); cudaFree(d_ids); }
            return false;
        }
        for (int q = 0; q < B; ++q) {
            unsigned int c = hn[(size_t)q];
            if (c > (unsigned)cand) c = (unsigned)cand;
            const size_t out_stride = (cap_out > 0) ? (size_t)cap_out : cand;
            if (c > (unsigned int)out_stride) c = (unsigned int)out_stride;
            if (out) {
                const uint32_t* src_ids = h_ids.data() + (size_t)q * cand;
                const float* src_scores = h_scores.data() + (size_t)q * cand;
                for (unsigned int i = 0; i < c; ++i) {
                    out[(size_t)q * out_stride + (size_t)i].row_id = src_ids[i];
                    out[(size_t)q * out_stride + (size_t)i].score = src_scores[i];
                }
                for (size_t i = c; i < out_stride; ++i) {
                    out[(size_t)q * out_stride + i].row_id = 0xFFFFFFFFu;
                    out[(size_t)q * out_stride + i].score = -INFINITY;
                }
            }
            if (out_n) out_n[q] = (int)c;
        }
    }

    if (!use_pre) { cudaFree(d_n); cudaFree(d_scores); cudaFree(d_ids); }
    return true;
}

__host__ inline bool matrix_gpu_vector_topk_dev_int8_clist_batched(
    const int8_t* d_vecs, const float* d_scales, float global_scale,
    const float* d_queries, int B, int nprobe_pad,
    const int* d_mask_or_null, const void* const* d_fcols, const M10Filter* d_fs, int fM,
    size_t N, size_t D, int K, VectorTopKHit* out, int* out_n,
    uint32_t* d_out_ids_pre=nullptr, float* d_out_scores_pre=nullptr, unsigned* d_out_n_pre=nullptr,
    bool download=true, size_t cap_out=0,
    const uint32_t* d_probe_all=nullptr, int nprobe=0,
    const uint32_t* d_ivf_off=nullptr, const uint32_t* d_ivf_ids=nullptr, const int8_t* d_ivf_vecs_int8=nullptr, const float* d_ivf_scales=nullptr)
{
    if (out_n) for (int q = 0; q < B; ++q) out_n[q] = 0;
    if (B <= 0 || N <= 0 || D <= 0 || K <= 0) return true;
    if (K > 128) K = 128;
    if (fM > 16) fM = 16;
    if (fM < 0) fM = 0;
    if (!d_probe_all || !d_ivf_off || !d_ivf_ids || nprobe <= 0 || nprobe_pad <= 0) return true;

    const int g = m18_clist_grid(N, B);
    const size_t cand = (size_t)g * (size_t)K;
    const bool use_pre = (d_out_ids_pre && d_out_scores_pre && d_out_n_pre);
    uint32_t* d_ids = nullptr; float* d_scores = nullptr; unsigned int* d_n = nullptr;
    if (use_pre) {
        d_ids = d_out_ids_pre; d_scores = d_out_scores_pre; d_n = d_out_n_pre;
    } else {
        if (cudaMalloc((void**)&d_ids, (size_t)B * cand * sizeof(uint32_t)) != cudaSuccess) return false;
        if (cudaMalloc((void**)&d_scores, (size_t)B * cand * sizeof(float)) != cudaSuccess) { cudaFree(d_ids); return false; }
        if (cudaMalloc((void**)&d_n, (size_t)B * sizeof(unsigned int)) != cudaSuccess) { cudaFree(d_scores); cudaFree(d_ids); return false; }
    }
    if (cudaMemset(d_n, 0, (size_t)B * sizeof(unsigned int)) != cudaSuccess) {
        if (!use_pre) { cudaFree(d_n); cudaFree(d_scores); cudaFree(d_ids); }
        return false;
    }

    dim3 grid(g, (unsigned)B, 1);
    matrix_vector_topk_kernel_int8_fused_clist_batched<<<grid, 128>>>(
        d_vecs, d_scales, global_scale, d_queries, B, nprobe_pad, d_mask_or_null,
        d_fcols, d_fs, fM, (size_t)N, (size_t)D, K, false,
        d_ids, d_scores, d_n, (unsigned)cand,
        d_probe_all, nprobe, d_ivf_off, d_ivf_ids, d_ivf_vecs_int8, d_ivf_scales);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        if (!use_pre) { cudaFree(d_n); cudaFree(d_scores); cudaFree(d_ids); }
        return false;
    }

    if (download) {
        std::vector<unsigned int> hn((size_t)B, 0);
        if (cudaMemcpy(hn.data(), d_n, (size_t)B * sizeof(unsigned int), cudaMemcpyDeviceToHost) != cudaSuccess) {
            if (!use_pre) { cudaFree(d_n); cudaFree(d_scores); cudaFree(d_ids); }
            return false;
        }
        std::vector<uint32_t> h_ids((size_t)B * cand);
        std::vector<float> h_scores((size_t)B * cand);
        if (cudaMemcpy(h_ids.data(), d_ids, (size_t)B * cand * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
            if (!use_pre) { cudaFree(d_n); cudaFree(d_scores); cudaFree(d_ids); }
            return false;
        }
        if (cudaMemcpy(h_scores.data(), d_scores, (size_t)B * cand * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            if (!use_pre) { cudaFree(d_n); cudaFree(d_scores); cudaFree(d_ids); }
            return false;
        }
        for (int q = 0; q < B; ++q) {
            unsigned int c = hn[(size_t)q];
            if (c > (unsigned)cand) c = (unsigned)cand;
            const size_t out_stride = (cap_out > 0) ? (size_t)cap_out : cand;
            if (c > (unsigned int)out_stride) c = (unsigned int)out_stride;
            if (out) {
                const uint32_t* src_ids = h_ids.data() + (size_t)q * cand;
                const float* src_scores = h_scores.data() + (size_t)q * cand;
                for (unsigned int i = 0; i < c; ++i) {
                    out[(size_t)q * out_stride + (size_t)i].row_id = src_ids[i];
                    out[(size_t)q * out_stride + (size_t)i].score = src_scores[i];
                }
                for (size_t i = c; i < out_stride; ++i) {
                    out[(size_t)q * out_stride + i].row_id = 0xFFFFFFFFu;
                    out[(size_t)q * out_stride + i].score = -INFINITY;
                }
            }
            if (out_n) out_n[q] = (int)c;
        }
    }

    if (!use_pre) { cudaFree(d_n); cudaFree(d_scores); cudaFree(d_ids); }
    return true;
}


__global__ void m21_ivf_pq_adc_kernel(
    const uint8_t* codes, const float* adc, const uint32_t* ids,
    int n_c, int m, int K,
    float* out_s, uint32_t* out_i, int* out_n)
{
    const int KMAX = 128;
    if (K <= 0) return;
    if (K > KMAX) K = KMAX;
    if (n_c <= 0 || m <= 0 || blockDim.x > 256) return;
    if (!codes || !adc || !out_s || !out_i || !out_n) return;

    __shared__ float s_s[128];
    __shared__ uint32_t s_i[128];
    __shared__ int s_n;
    __shared__ float s_worst_s;
    __shared__ int s_worst_p;
    __shared__ float s_cand_s[256];
    __shared__ uint32_t s_cand_i[256];
    __shared__ uint8_t s_hit[256];

    if (threadIdx.x == 0) {
        s_n = 0;
        s_worst_s = INFINITY;
        s_worst_p = 0;
        for (int t = 0; t < KMAX; ++t) { s_s[t] = INFINITY; s_i[t] = 0xFFFFFFFFu; }
    }
    __syncthreads();

    const int stride = (int)((size_t)gridDim.x * (size_t)blockDim.x);
    for (int base = (int)((size_t)blockIdx.x * (size_t)blockDim.x);
         base < n_c; base += stride) {
        const int i = base + (int)threadIdx.x;
        bool hit = false;
        float dist = INFINITY;
        uint32_t row = 0xFFFFFFFFu;
        if (i < n_c) {
            const uint8_t* code = codes + (size_t)i * (size_t)m;
            dist = 0.0f;
            for (int mi = 0; mi < m; ++mi) {
                const uint8_t c = code[mi];
                dist += adc[(size_t)mi * 256u + (size_t)c];
            }
            row = ids ? ids[i] : (uint32_t)i;
            hit = (s_n < K) || (dist < s_worst_s);
        }

        if (__syncthreads_or(hit)) {
            s_hit[threadIdx.x] = hit ? 1u : 0u;
            if (hit) {
                s_cand_s[threadIdx.x] = dist;
                s_cand_i[threadIdx.x] = row;
            }
            __syncthreads();

            if (threadIdx.x == 0) {
                const int bdim = (int)blockDim.x;
                for (int t = 0; t < bdim; ++t) {
                    if (!s_hit[t]) continue;
                    const float cd = s_cand_s[t];
                    const uint32_t cr = s_cand_i[t];
                    int pos = -1;
                    if (s_n < K) {
                        pos = s_n++;
                    } else if (cd < s_worst_s) {
                        pos = s_worst_p;
                    }
                    if (pos >= 0) {
                        s_s[pos] = cd;
                        s_i[pos] = cr;
                        if (s_n == K) {
                            int worst = 0;
                            for (int u = 1; u < K; ++u) {
                                if (s_s[worst] < s_s[u]) worst = u;
                            }
                            s_worst_p = worst;
                            s_worst_s = s_s[worst];
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    if (threadIdx.x == 0) {
        for (int j = 0; j < s_n; ++j) {
            const int dst = atomicAdd(out_n, 1);
            out_s[dst] = s_s[j];
            out_i[dst] = s_i[j];
        }
    }
}

__global__ void m21_dequant_int8_to_fp16_kernel(
    const int8_t* src, const float* scales, int n_c, int dim, __half* dst)
{
    const size_t total = (size_t)n_c * (size_t)dim;
    const size_t stride = (size_t)gridDim.x * (size_t)blockDim.x;
    for (size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
         idx < total; idx += stride) {
        const size_t r = idx / (size_t)dim;
        const float sc = scales ? scales[r] : 1.0f;
        dst[idx] = __float2half(sc * (float)src[idx]);
    }
}

__global__ void m21_f32_to_fp16_kernel(const float* src, __half* dst, size_t n)
{
    const size_t stride = (size_t)gridDim.x * (size_t)blockDim.x;
    for (size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
         idx < n; idx += stride) {
        dst[idx] = __float2half(src[idx]);
    }
}

__global__ void m21_gather_q_fp16_kernel(const __half* d_q_all, const int* d_qids,
    int m_c, int dim, __half* d_qc)
{
    const size_t total = (size_t)m_c * (size_t)dim;
    const size_t stride = (size_t)gridDim.x * (size_t)blockDim.x;
    for (size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
         idx < total; idx += stride) {
        const int row = (int)(idx / (size_t)dim);
        const int col = (int)(idx % (size_t)dim);
        const int q = d_qids[row];
        d_qc[idx] = d_q_all[(size_t)q * (size_t)dim + (size_t)col];
    }
}

__global__ void m21_tensor_topk_merge_kernel(
    const float* d_scores, const uint32_t* d_ids_c, const int* d_qids,
    int n_c, int m_c, int K, float* d_tk_s, uint32_t* d_tk_i)
{
    const int KMAX = 128;
    if (K <= 0 || blockDim.x > 256) return;
    if (K > KMAX) K = KMAX;
    const int j = (int)blockIdx.x;
    if (j >= m_c) return;
    const int q = d_qids[j];

    __shared__ float s_s[128];
    __shared__ uint32_t s_i[128];
    __shared__ float s_cand_s[256];
    __shared__ uint32_t s_cand_i[256];
    __shared__ uint8_t s_hit[256];
    __shared__ float s_min_s;
    __shared__ uint32_t s_min_i;
    __shared__ int s_minp;

    for (int t = threadIdx.x; t < K; t += blockDim.x) {
        s_s[t] = d_tk_s[(size_t)q * (size_t)K + (size_t)t];
        s_i[t] = d_tk_i[(size_t)q * (size_t)K + (size_t)t];
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int minp = 0;
        for (int t = 1; t < K; ++t) {
            if (matrix_vec_hit_better_dev(s_s[minp], s_i[minp], s_s[t], s_i[t])) minp = t;
        }
        s_minp = minp;
        s_min_s = s_s[minp];
        s_min_i = s_i[minp];
    }
    __syncthreads();

    for (int base = 0; base < n_c; base += (int)blockDim.x) {
        const int i = base + (int)threadIdx.x;
        bool hit = false;
        float sc = -INFINITY;
        uint32_t id = 0xFFFFFFFFu;
        if (i < n_c) {
            sc = d_scores[(size_t)i + (size_t)j * (size_t)n_c];
            id = d_ids_c[i];
            hit = matrix_vec_hit_better_dev(sc, id, s_min_s, s_min_i);
        }

        if (__syncthreads_or(hit)) {
            s_hit[threadIdx.x] = hit ? 1u : 0u;
            if (hit) {
                s_cand_s[threadIdx.x] = sc;
                s_cand_i[threadIdx.x] = id;
            }
            __syncthreads();

            if (threadIdx.x == 0) {
                const int bdim = (int)blockDim.x;
                for (int t = 0; t < bdim; ++t) {
                    if (!s_hit[t]) continue;
                    const float cs = s_cand_s[t];
                    const uint32_t ci = s_cand_i[t];
                    if (matrix_vec_hit_better_dev(cs, ci, s_min_s, s_min_i)) {
                        s_s[s_minp] = cs;
                        s_i[s_minp] = ci;
                        int minp = 0;
                        for (int u = 1; u < K; ++u) {
                            if (matrix_vec_hit_better_dev(s_s[minp], s_i[minp], s_s[u], s_i[u])) minp = u;
                        }
                        s_minp = minp;
                        s_min_s = s_s[minp];
                        s_min_i = s_i[minp];
                    }
                }
            }
            __syncthreads();
        }
    }

    for (int t = threadIdx.x; t < K; t += blockDim.x) {
        d_tk_s[(size_t)q * (size_t)K + (size_t)t] = s_s[t];
        d_tk_i[(size_t)q * (size_t)K + (size_t)t] = s_i[t];
    }
}
