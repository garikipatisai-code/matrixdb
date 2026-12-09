#pragma once
// Vector flat kernels + wrappers + batched exact (split from compute_cuda.cuh).
// Included by compute_cuda.cuh facade; do not include standalone.

__device__ __forceinline__ bool matrix_vec_hit_better_dev(float sa, uint32_t ia, float sb, uint32_t ib) {
    if (sa != sb) return sa > sb;
    return ia < ib;
}

// === GPU vector top-k (fused scan + predicate + dot + topk). ADDITIVE. ===
// Per-thread keeps local top-K (K<=32). Block merges into shared top-K, then pushes to global candidates via atomics.
// Deadlock-free merge: staged publish to shared tmp + single-thread (threadIdx.x==0) merge, no spinlock.
// Bounded global writes: atomicAdd(out_n) gated by cand_cap.
__device__ inline bool m10_eval_dnf(const uint64_t* row_vals, const M10Filter* fs, int M) {
    if (M > 16) return false;
    bool gpass[8]; bool gseen[8];
    for (int g = 0; g < 8; ++g) { gpass[g] = true; gseen[g] = false; }
    if (M <= 0) return true;
    for (int i = 0; i < M; ++i) {
        if (fs[i].col >= 64u) return false;
        int g = (int)fs[i].group_id;
        if (g < 0 || g >= 8) return false;
        uint64_t v = (uint64_t)row_vals[fs[i].col];
        uint64_t lo = fs[i].lo;
        uint64_t hi = fs[i].hi;
        uint8_t dtype = fs[i].dtype;
        bool ok = false;
        if (dtype == 2) {
            switch (fs[i].kind) {
                case M10Filter::EQ: ok = ((int64_t)v == (int64_t)lo); break;
                case M10Filter::NEQ: ok = ((int64_t)v != (int64_t)lo); break;
                case M10Filter::LT: ok = ((int64_t)v < (int64_t)hi); break;
                case M10Filter::LTE: ok = ((int64_t)v <= (int64_t)hi); break;
                case M10Filter::GT: ok = ((int64_t)v > (int64_t)lo); break;
                case M10Filter::GTE: ok = ((int64_t)v >= (int64_t)lo); break;
                case M10Filter::LE: ok = ((int64_t)v <= (int64_t)hi); break;
                case M10Filter::BETWEEN: ok = ((int64_t)v >= (int64_t)lo && (int64_t)v <= (int64_t)hi); break;
                case M10Filter::IN: {
                    for (int j = 0; j < fs[i].in_count && j < 16; ++j) if ((int64_t)v == (int64_t)fs[i].in_vals[j]) { ok = true; break; }
                    break;
                }
                default: ok = false; break;
            }
        } else if (dtype == 3) {
            double vv = __longlong_as_double(v);
            switch (fs[i].kind) {
                case M10Filter::EQ: ok = (vv == __longlong_as_double(lo)); break;
                case M10Filter::NEQ: ok = (vv != __longlong_as_double(lo)); break;
                case M10Filter::LT: ok = (vv < __longlong_as_double(hi)); break;
                case M10Filter::LTE: ok = (vv <= __longlong_as_double(hi)); break;
                case M10Filter::GT: ok = (vv > __longlong_as_double(lo)); break;
                case M10Filter::GTE: ok = (vv >= __longlong_as_double(lo)); break;
                case M10Filter::LE: ok = (vv <= __longlong_as_double(hi)); break;
                case M10Filter::BETWEEN: ok = (vv >= __longlong_as_double(lo) && vv <= __longlong_as_double(hi)); break;
                case M10Filter::IN: {
                    for (int j = 0; j < fs[i].in_count && j < 16; ++j) if (vv == __longlong_as_double(fs[i].in_vals[j])) { ok = true; break; }
                    break;
                }
                default: ok = false; break;
            }
        } else {
            switch (fs[i].kind) {
                case M10Filter::EQ: ok = (v == lo); break;
                case M10Filter::NEQ: ok = (v != lo); break;
                case M10Filter::LT: ok = (v < hi); break;
                case M10Filter::LTE: ok = (v <= hi); break;
                case M10Filter::GT: ok = (v > lo); break;
                case M10Filter::GTE: ok = (v >= lo); break;
                case M10Filter::LE: ok = (v <= hi); break;
                case M10Filter::BETWEEN: ok = (v >= lo && v <= hi); break;
                case M10Filter::IN: {
                    for (int j = 0; j < fs[i].in_count && j < 16; ++j) if (v == fs[i].in_vals[j]) { ok = true; break; }
                    break;
                }
                default: ok = false; break;
            }
        }
        gseen[g] = true;
        if (!ok) gpass[g] = false;
    }
    for (int g = 0; g < 8; ++g) if (gseen[g] && gpass[g]) return true;
    return false;
}
__device__ inline bool m10_eval_and(const uint64_t* row_vals, const M10Filter* fs, int M){ return m10_eval_dnf(row_vals, fs, M); }

__global__ void matrix_vector_topk_kernel(
    const float* __restrict__ d_vec, size_t nrows, size_t dim,
    const uint32_t* __restrict__ d_meta,
    const uint32_t* __restrict__ d_excl, size_t excl_n,
    const uint8_t* __restrict__ d_tile_bm,
    const float* __restrict__ d_query,
    int k, bool cosine, bool has_filter, MatrixCmp cmp, uint32_t a, uint32_t b,
    uint32_t* out_row_ids, float* out_scores, unsigned int* out_n,
    unsigned int cand_cap)
{
    const int KMAX = 128;
    if (k <= 0) return;
    if (k > KMAX) k = KMAX;

    float tk_s[KMAX];
    uint32_t tk_i[KMAX];
    int tk_n = 0;
    for (int t = 0; t < KMAX; ++t) { tk_s[t] = -INFINITY; tk_i[t] = 0xFFFFFFFFu; }

    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < nrows; i += stride) {
        // exclusion / tile dirty handling (follow existing pattern: check exclusion only on dirty tiles or when no bitmap)
        if (d_tile_bm) {
            const size_t tile = i / 1024;
            if (matrix_tile_dirty_dev(d_tile_bm, tile)) {
                if (matrix_excluded_dev((uint32_t)i, d_excl, excl_n)) continue;
            }
            // clean tile: no exclusion check
        } else {
            if (matrix_excluded_dev((uint32_t)i, d_excl, excl_n)) continue;
        }
        if (has_filter) {
            if (!d_meta) continue;
            if (!matrix_pred_match_dev(d_meta[i], cmp, a, b)) continue;
        }

        // Score: dot or cosine (match CPU matrix_vector_score exactly).
        const float* row = d_vec + i * dim;
        float dot = 0.0f, nr = 0.0f, nq = 0.0f;
        for (size_t d = 0; d < dim; ++d) {
            const float rv = row[d];
            const float qv = d_query[d];
            dot += rv * qv;
            nr += rv * rv;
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

        // per-thread top-K insertion (keep best: score desc, row_id asc).
        int pos = -1;
        if (tk_n < k) {
            pos = tk_n++;
        } else {
            int minp = 0;
            for (int t = 1; t < k; ++t) {
                if (matrix_vec_hit_better_dev(tk_s[minp], tk_i[minp], tk_s[t], tk_i[t])) minp = t; // minp better => t worse
            }
            if (matrix_vec_hit_better_dev(score, (uint32_t)i, tk_s[minp], tk_i[minp])) pos = minp;
        }
        if (pos >= 0) { tk_s[pos] = score; tk_i[pos] = (uint32_t)i; }
    }

    // block merge: single-thread (threadIdx.x==0) merges per-thread topKs from shared mem.
    // No spinlock. All threads participate in staged publish+merge (one __syncthreads before merge after write).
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
        __syncthreads(); // all threads wrote shared tmp before merge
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
        __syncthreads(); // merge complete before next publish overwrites tmp
    }

    // block pushes merged candidates to global via atomics (bounded by cand_cap)
    if (threadIdx.x == 0) {
        for (int j = 0; j < bk_n; ++j) {
            const unsigned int dst = atomicAdd(out_n, 1u);
            if (dst < cand_cap) {
                out_row_ids[dst] = bk_i[j];
                out_scores[dst] = bk_s[j];
            }
            // else discard (OOB bound)
        }
    }
}

__global__ void matrix_vector_topk_kernel_mand(
    const float* __restrict__ d_vec, const float* __restrict__ d_query,
    const int* d_mask_or_null,
    const void* const* d_fcols_or_null, const M10Filter* d_fs_or_null, int fM,
    size_t nrows, size_t dim, int k, bool cosine,
    uint32_t* out_row_ids, float* out_scores, unsigned* out_n, unsigned cand_cap)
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
            if (!m10_eval_and(rv, d_fs_or_null, fM)) continue;
        }

        // Score: dot or cosine (match CPU matrix_vector_score exactly).
        const float* row = d_vec + i * dim;
        float dot = 0.0f, nr = 0.0f, nq = 0.0f;
        for (size_t d = 0; d < dim; ++d) {
            const float rv = row[d];
            const float qv = d_query[d];
            dot += rv * qv;
            nr += rv * rv;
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

        // per-thread top-K insertion (keep best: score desc, row_id asc).
        int pos = -1;
        if (tk_n < k) {
            pos = tk_n++;
        } else {
            int minp = 0;
            for (int t = 1; t < k; ++t) {
                if (matrix_vec_hit_better_dev(tk_s[minp], tk_i[minp], tk_s[t], tk_i[t])) minp = t; // minp better => t worse
            }
            if (matrix_vec_hit_better_dev(score, (uint32_t)i, tk_s[minp], tk_i[minp])) pos = minp;
        }
        if (pos >= 0) { tk_s[pos] = score; tk_i[pos] = (uint32_t)i; }
    }

    // block merge: single-thread (threadIdx.x==0) merges per-thread topKs from shared mem.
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
        __syncthreads(); // all threads wrote shared tmp before merge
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
        __syncthreads(); // merge complete before next publish overwrites tmp
    }

    // block pushes merged candidates to global via atomics (bounded by cand_cap)
    if (threadIdx.x == 0) {
        for (int j = 0; j < bk_n; ++j) {
            const unsigned int dst = atomicAdd(out_n, 1u);
            if (dst < cand_cap) {
                out_row_ids[dst] = bk_i[j];
                out_scores[dst] = bk_s[j];
            }
            // else discard (OOB bound)
        }
    }
}

__global__ void matrix_vector_topk_kernel_fp16_fused(
    const __half* d_vecs, const float* d_query, const int* d_mask_or_null,
    const void* const* d_fcols_or_null, const M10Filter* d_fs_or_null, int fM,
    size_t nrows, size_t dim, int k, bool cosine,
    uint32_t* out_row_ids, float* out_scores, unsigned* out_n, unsigned cand_cap)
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
            if (!m10_eval_and(rv, d_fs_or_null, fM)) continue;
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


__global__ void matrix_vector_topk_kernel_int8_fused(
    const signed char* d_vecs, const float* d_scales, float global_scale, const float* d_query, const int* d_mask_or_null,
    const void* const* d_fcols_or_null, const M10Filter* d_fs_or_null, int fM,
    size_t nrows, size_t dim, int k, bool cosine,
    uint32_t* out_row_ids, float* out_scores, unsigned* out_n, unsigned cand_cap)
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
            if (!m10_eval_and(rv, d_fs_or_null, fM)) continue;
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



inline void matrix_gpu_vector_topk_dev(const float* d_vec, size_t nrows, size_t dim,
                                       const uint32_t* d_meta,
                                       const uint32_t* d_excl, size_t excl_n,
                                       const uint8_t* d_tile_bm,
                                       const float* d_query,
                                       int k, bool cosine,
                                       bool has_filter, MatrixCmp cmp, uint32_t a, uint32_t b,
                                       uint32_t* out_row_ids, float* out_scores, unsigned int* out_n) {
    if (k <= 0 || nrows == 0 || dim == 0) {
        if (out_n) { unsigned int z = 0; CUDA_CHECK(cudaMemcpy(out_n, &z, sizeof(z), cudaMemcpyHostToDevice)); }
        return;
    }
    if (k > 128) k = 128;
    CUDA_CHECK(cudaMemset(out_n, 0, sizeof(unsigned int)));
    constexpr int TPB = 256;
    const int blocks = (int)((nrows + TPB - 1) / TPB);
    const int grid = blocks < 1024 ? blocks : 1024;
    const unsigned int cand_cap = (unsigned int)((size_t)grid * (size_t)k);
    matrix_vector_topk_kernel<<<grid, TPB>>>(d_vec, nrows, dim, d_meta, d_excl, excl_n, d_tile_bm, d_query,
                                             k, cosine, has_filter, cmp, a, b,
                                             out_row_ids, out_scores, out_n, cand_cap);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
}

// M10 fused float M-AND wrapper (device outs, additive overload). fM<=4.
inline void matrix_gpu_vector_topk_dev_mand(const float* d_vec, size_t nrows, size_t dim,
                                       const void* const* h_fcols_or_null,
                                       const M10Filter* h_fs_or_null, int fM,
                                       const float* d_query,
                                       int k, bool cosine,
                                       uint32_t* d_out_ids, float* d_out_scores, unsigned* d_out_n) {
    assert(fM <= 16);
    if (k <= 0 || nrows == 0 || dim == 0) {
        if (d_out_n) { unsigned z = 0; CUDA_CHECK(cudaMemcpy(d_out_n, &z, sizeof(z), cudaMemcpyHostToDevice)); }
        return;
    }
    if (k > 128) k = 128;
    if (fM > 16) fM = 16;
    if (fM < 0) fM = 0;
    CUDA_CHECK(cudaMemset(d_out_n, 0, sizeof(unsigned)));

    M10Filter* d_fs = nullptr;
    if (h_fs_or_null && fM > 0) {
        cudaMalloc((void**)&d_fs, (size_t)fM * sizeof(M10Filter));
        cudaMemcpy(d_fs, h_fs_or_null, (size_t)fM * sizeof(M10Filter), cudaMemcpyHostToDevice);
    }
    void** d_farr = nullptr;
    std::vector<uint64_t*> d_cols;
    if (h_fcols_or_null && fM > 0) {
        cudaMalloc((void**)&d_farr, (size_t)fM * sizeof(void*));
        for (int m = 0; m < fM; ++m) {
            uint64_t* dc = nullptr;
            cudaMalloc((void**)&dc, (size_t)nrows * sizeof(uint64_t));
            cudaMemcpy(dc, h_fcols_or_null[m], (size_t)nrows * sizeof(uint64_t), cudaMemcpyHostToDevice);
            d_cols.push_back(dc);
            cudaMemcpy(&d_farr[m], &dc, sizeof(void*), cudaMemcpyHostToDevice);
        }
    }

    constexpr int TPB = 256;
    const int blocks = (int)((nrows + TPB - 1) / TPB);
    const int grid = blocks < 1024 ? blocks : 1024;
    const unsigned int cand_cap = (unsigned int)((size_t)grid * (size_t)k);
    matrix_vector_topk_kernel_mand<<<grid, TPB>>>(d_vec, d_query, nullptr,
                                             (const void* const*)d_farr, d_fs, fM,
                                             nrows, dim, k, cosine,
                                             d_out_ids, d_out_scores, d_out_n, cand_cap);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    for (size_t i = 0; i < d_cols.size(); ++i) cudaFree(d_cols[i]);
    if (d_farr) cudaFree(d_farr);
    if (d_fs) cudaFree(d_fs);
}

// Upload-free variant: caller owns device-resident fcols/fs (no per-call H2D).
inline bool matrix_gpu_vector_topk_dev_mand_devfilt(const float* d_vec, size_t nrows, size_t dim,
                                       const void* const* d_fcols,
                                       const M10Filter* d_fs, int fM,
                                       const float* d_query,
                                       int k, bool cosine,
                                       uint32_t* d_out_ids, float* d_out_scores, unsigned* d_out_n,
                                       const int* d_mask_or_null = nullptr) {
    assert(fM <= 16);
    if (k <= 0 || nrows == 0 || dim == 0) {
        if (d_out_n) { unsigned z = 0; if (cudaMemcpy(d_out_n, &z, sizeof(z), cudaMemcpyHostToDevice) != cudaSuccess) return false; }
        return true;
    }
    if (k > 128) k = 128;
    if (fM > 16) fM = 16;
    if (fM < 0) fM = 0;
    if (cudaMemset(d_out_n, 0, sizeof(unsigned)) != cudaSuccess) return false;

    constexpr int TPB = 256;
    const int blocks = (int)((nrows + TPB - 1) / TPB);
    const int grid = blocks < 1024 ? blocks : 1024;
    const unsigned int cand_cap = (unsigned int)((size_t)grid * (size_t)k);
    matrix_vector_topk_kernel_mand<<<grid, TPB>>>(d_vec, d_query, d_mask_or_null,
                                             d_fcols, d_fs, fM,
                                             nrows, dim, k, cosine,
                                             d_out_ids, d_out_scores, d_out_n, cand_cap);
    if (cudaGetLastError() != cudaSuccess) return false;
    if (cudaDeviceSynchronize() != cudaSuccess) return false;
    return true;
}

// === M10 FP16/INT8 dequant stub wrappers (reusing float top-K path). ADDITIVE. ===
__host__ __device__ inline float m10_dequant_f16(const __half h) { return __half2float(h); }


__host__ inline void matrix_gpu_vector_topk_dev_fp16(const __half* d_vecs, const float* d_query, const int* d_mask_or_null, int N, int D, int K, VectorTopKHit* out, int* out_n, const void* const* h_fcols_or_null=nullptr, const M10Filter* h_fs_or_null=nullptr, int fM=0, size_t cap_out=0) {
    if (out_n) *out_n = 0;
    if (N <= 0 || D <= 0 || K <= 0) return;
    if (K > 128) K = 128;
    if (fM > 16) fM = 16;
    if (fM < 0) fM = 0;

    M10Filter* d_fs = nullptr;
    if (h_fs_or_null && fM > 0) {
        cudaMalloc((void**)&d_fs, (size_t)fM * sizeof(M10Filter));
        cudaMemcpy(d_fs, h_fs_or_null, (size_t)fM * sizeof(M10Filter), cudaMemcpyHostToDevice);
    }
    void** d_farr = nullptr;
    std::vector<void*> d_cols;
    if (h_fcols_or_null && fM > 0) {
        cudaMalloc((void**)&d_farr, (size_t)fM * sizeof(void*));
        for (int m = 0; m < fM; ++m) {
            uint64_t* dc = nullptr;
            cudaMalloc((void**)&dc, (size_t)N * sizeof(uint64_t));
            cudaMemcpy(dc, h_fcols_or_null[m], (size_t)N * sizeof(uint64_t), cudaMemcpyHostToDevice);
            d_cols.push_back(dc);
            cudaMemcpy(&d_farr[m], &dc, sizeof(void*), cudaMemcpyHostToDevice);
        }
    }

    const int grid0 = (int)(((size_t)N + 255) / 256); int g = grid0 < 1024 ? grid0 : 1024; if (g < 1) g = 1;
    const size_t cand = (size_t)g * (size_t)K;
    uint32_t* d_ids = nullptr; float* d_scores = nullptr; unsigned int* d_n = nullptr;
    cudaMalloc((void**)&d_ids, cand * sizeof(uint32_t));
    cudaMalloc((void**)&d_scores, cand * sizeof(float));
    cudaMalloc((void**)&d_n, sizeof(unsigned int));
    unsigned int zero = 0; cudaMemcpy(d_n, &zero, sizeof(zero), cudaMemcpyHostToDevice);

    matrix_vector_topk_kernel_fp16_fused<<<g, 256>>>(d_vecs, d_query, d_mask_or_null,
        (const void* const*)d_farr, d_fs, fM, (size_t)N, (size_t)D, K, false,
        d_ids, d_scores, d_n, (unsigned)cand);
    cudaDeviceSynchronize();

    unsigned int hn = 0; cudaMemcpy(&hn, d_n, sizeof(hn), cudaMemcpyDeviceToHost);
    if (hn > cand) hn = (unsigned int)cand;
    if (cap_out > 0 && hn > cap_out) hn = (unsigned int)cap_out;
    std::vector<uint32_t> h_ids(hn); std::vector<float> h_scores(hn);
    if (hn > 0) {
        cudaMemcpy(h_ids.data(), d_ids, hn * sizeof(uint32_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_scores.data(), d_scores, hn * sizeof(float), cudaMemcpyDeviceToHost);
    }
    if (out) for (unsigned int i = 0; i < hn; ++i) { out[i].row_id = h_ids[i]; out[i].score = h_scores[i]; }
    if (out_n) *out_n = (int)hn;

    cudaFree(d_n); cudaFree(d_scores); cudaFree(d_ids);
    for (size_t i = 0; i < d_cols.size(); ++i) cudaFree(d_cols[i]);
    if (d_farr) cudaFree(d_farr);
    if (d_fs) cudaFree(d_fs);
}

// Upload-free variant: caller owns device-resident fcols/fs (no per-call H2D).
__host__ inline bool matrix_gpu_vector_topk_dev_fp16_devfilt(const __half* d_vecs, const float* d_query, const int* d_mask_or_null, const void* const* d_fcols, const M10Filter* d_fs, int fM, size_t N, size_t D, int K, VectorTopKHit* out, int* out_n, uint32_t* d_out_ids_pre=nullptr, float* d_out_scores_pre=nullptr, unsigned* d_out_n_pre=nullptr, bool download=true, size_t cap_out=0) {
    if (N <= 0 || D <= 0 || K <= 0) { if (out_n) *out_n = 0; return true; }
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
        if (cudaMalloc((void**)&d_ids, cand * sizeof(uint32_t)) != cudaSuccess) return false;
        if (cudaMalloc((void**)&d_scores, cand * sizeof(float)) != cudaSuccess) { cudaFree(d_ids); return false; }
        if (cudaMalloc((void**)&d_n, sizeof(unsigned int)) != cudaSuccess) { cudaFree(d_scores); cudaFree(d_ids); return false; }
    }
    unsigned int zero = 0;
    if (cudaMemcpy(d_n, &zero, sizeof(zero), cudaMemcpyHostToDevice) != cudaSuccess) { if (!use_pre) { cudaFree(d_n); cudaFree(d_scores); cudaFree(d_ids); } return false; }

    matrix_vector_topk_kernel_fp16_fused<<<g, 256>>>(d_vecs, d_query, d_mask_or_null,
        d_fcols, d_fs, fM, (size_t)N, (size_t)D, K, false,
        d_ids, d_scores, d_n, (unsigned)cand);
    if (cudaGetLastError() != cudaSuccess) { if (!use_pre) { cudaFree(d_n); cudaFree(d_scores); cudaFree(d_ids); } return false; }
    if (cudaDeviceSynchronize() != cudaSuccess) { if (!use_pre) { cudaFree(d_n); cudaFree(d_scores); cudaFree(d_ids); } return false; }

    if (download) {
        unsigned int hn = 0;
        if (cudaMemcpy(&hn, d_n, sizeof(hn), cudaMemcpyDeviceToHost) != cudaSuccess) { if (!use_pre) { cudaFree(d_n); cudaFree(d_scores); cudaFree(d_ids); } return false; }
        if (hn > cand) hn = (unsigned int)cand;
        if (cap_out > 0 && hn > cap_out) hn = (unsigned int)cap_out;
    if (cap_out > 0 && hn > cap_out) hn = (unsigned int)cap_out;
        std::vector<uint32_t> h_ids(hn); std::vector<float> h_scores(hn);
        if (hn > 0) {
            if (cudaMemcpy(h_ids.data(), d_ids, hn * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) { if (!use_pre) { cudaFree(d_n); cudaFree(d_scores); cudaFree(d_ids); } return false; }
            if (cudaMemcpy(h_scores.data(), d_scores, hn * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) { if (!use_pre) { cudaFree(d_n); cudaFree(d_scores); cudaFree(d_ids); } return false; }
        }
        if (out) for (unsigned int i = 0; i < hn; ++i) { out[i].row_id = h_ids[i]; out[i].score = h_scores[i]; }
        if (out_n) *out_n = (int)hn;
    }

    if (!use_pre) { cudaFree(d_n); cudaFree(d_scores); cudaFree(d_ids); }
    return true;
}

__host__ inline void matrix_gpu_vector_topk_dev_int8(const int8_t* d_vecs, const float* d_scales, float global_scale, const float* d_query, const int* d_mask_or_null, int N, int D, int K, VectorTopKHit* out, int* out_n, const void* const* h_fcols_or_null=nullptr, const M10Filter* h_fs_or_null=nullptr, int fM=0, size_t cap_out=0) {
    if (out_n) *out_n = 0;
    if (N <= 0 || D <= 0 || K <= 0) return;
    if (K > 128) K = 128;
    if (fM > 16) fM = 16;
    if (fM < 0) fM = 0;

    M10Filter* d_fs = nullptr;
    if (h_fs_or_null && fM > 0) {
        cudaMalloc((void**)&d_fs, (size_t)fM * sizeof(M10Filter));
        cudaMemcpy(d_fs, h_fs_or_null, (size_t)fM * sizeof(M10Filter), cudaMemcpyHostToDevice);
    }
    void** d_farr = nullptr;
    std::vector<void*> d_cols;
    if (h_fcols_or_null && fM > 0) {
        cudaMalloc((void**)&d_farr, (size_t)fM * sizeof(void*));
        for (int m = 0; m < fM; ++m) {
            uint64_t* dc = nullptr;
            cudaMalloc((void**)&dc, (size_t)N * sizeof(uint64_t));
            cudaMemcpy(dc, h_fcols_or_null[m], (size_t)N * sizeof(uint64_t), cudaMemcpyHostToDevice);
            d_cols.push_back(dc);
            cudaMemcpy(&d_farr[m], &dc, sizeof(void*), cudaMemcpyHostToDevice);
        }
    }

    const int grid0 = (int)(((size_t)N + 255) / 256); int g = grid0 < 1024 ? grid0 : 1024; if (g < 1) g = 1;
    const size_t cand = (size_t)g * (size_t)K;
    uint32_t* d_ids = nullptr; float* d_scores = nullptr; unsigned int* d_n = nullptr;
    cudaMalloc((void**)&d_ids, cand * sizeof(uint32_t));
    cudaMalloc((void**)&d_scores, cand * sizeof(float));
    cudaMalloc((void**)&d_n, sizeof(unsigned int));
    unsigned int zero = 0; cudaMemcpy(d_n, &zero, sizeof(zero), cudaMemcpyHostToDevice);

    matrix_vector_topk_kernel_int8_fused<<<g, 256>>>(d_vecs, d_scales, global_scale, d_query, d_mask_or_null,
        (const void* const*)d_farr, d_fs, fM, (size_t)N, (size_t)D, K, false,
        d_ids, d_scores, d_n, (unsigned)cand);
    cudaDeviceSynchronize();

    unsigned int hn = 0; cudaMemcpy(&hn, d_n, sizeof(hn), cudaMemcpyDeviceToHost);
    if (hn > cand) hn = (unsigned int)cand;
    if (cap_out > 0 && hn > cap_out) hn = (unsigned int)cap_out;
    std::vector<uint32_t> h_ids(hn); std::vector<float> h_scores(hn);
    if (hn > 0) {
        cudaMemcpy(h_ids.data(), d_ids, hn * sizeof(uint32_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_scores.data(), d_scores, hn * sizeof(float), cudaMemcpyDeviceToHost);
    }
    if (out) for (unsigned int i = 0; i < hn; ++i) { out[i].row_id = h_ids[i]; out[i].score = h_scores[i]; }
    if (out_n) *out_n = (int)hn;

    cudaFree(d_n); cudaFree(d_scores); cudaFree(d_ids);
    for (size_t i = 0; i < d_cols.size(); ++i) cudaFree(d_cols[i]);
    if (d_farr) cudaFree(d_farr);
    if (d_fs) cudaFree(d_fs);
}

// Upload-free variant: caller owns device-resident fcols/fs (no per-call H2D).
__host__ inline bool matrix_gpu_vector_topk_dev_int8_devfilt(const int8_t* d_vecs, const float* d_scales, float global_scale, const float* d_query, const int* d_mask_or_null, const void* const* d_fcols, const M10Filter* d_fs, int fM, size_t N, size_t D, int K, VectorTopKHit* out, int* out_n, uint32_t* d_out_ids_pre=nullptr, float* d_out_scores_pre=nullptr, unsigned* d_out_n_pre=nullptr, bool download=true, size_t cap_out=0) {
    if (N <= 0 || D <= 0 || K <= 0) { if (out_n) *out_n = 0; return true; }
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
        if (cudaMalloc((void**)&d_ids, cand * sizeof(uint32_t)) != cudaSuccess) return false;
        if (cudaMalloc((void**)&d_scores, cand * sizeof(float)) != cudaSuccess) { cudaFree(d_ids); return false; }
        if (cudaMalloc((void**)&d_n, sizeof(unsigned int)) != cudaSuccess) { cudaFree(d_scores); cudaFree(d_ids); return false; }
    }
    unsigned int zero = 0;
    if (cudaMemcpy(d_n, &zero, sizeof(zero), cudaMemcpyHostToDevice) != cudaSuccess) { if (!use_pre) { cudaFree(d_n); cudaFree(d_scores); cudaFree(d_ids); } return false; }

    matrix_vector_topk_kernel_int8_fused<<<g, 256>>>(d_vecs, d_scales, global_scale, d_query, d_mask_or_null,
        d_fcols, d_fs, fM, (size_t)N, (size_t)D, K, false,
        d_ids, d_scores, d_n, (unsigned)cand);
    if (cudaGetLastError() != cudaSuccess) { if (!use_pre) { cudaFree(d_n); cudaFree(d_scores); cudaFree(d_ids); } return false; }
    if (cudaDeviceSynchronize() != cudaSuccess) { if (!use_pre) { cudaFree(d_n); cudaFree(d_scores); cudaFree(d_ids); } return false; }

    if (download) {
        unsigned int hn = 0;
        if (cudaMemcpy(&hn, d_n, sizeof(hn), cudaMemcpyDeviceToHost) != cudaSuccess) { if (!use_pre) { cudaFree(d_n); cudaFree(d_scores); cudaFree(d_ids); } return false; }
        if (hn > cand) hn = (unsigned int)cand;
        if (cap_out > 0 && hn > cap_out) hn = (unsigned int)cap_out;
    if (cap_out > 0 && hn > cap_out) hn = (unsigned int)cap_out;
        std::vector<uint32_t> h_ids(hn); std::vector<float> h_scores(hn);
        if (hn > 0) {
            if (cudaMemcpy(h_ids.data(), d_ids, hn * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) { if (!use_pre) { cudaFree(d_n); cudaFree(d_scores); cudaFree(d_ids); } return false; }
            if (cudaMemcpy(h_scores.data(), d_scores, hn * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) { if (!use_pre) { cudaFree(d_n); cudaFree(d_scores); cudaFree(d_ids); } return false; }
        }
        if (out) for (unsigned int i = 0; i < hn; ++i) { out[i].row_id = h_ids[i]; out[i].score = h_scores[i]; }
        if (out_n) *out_n = (int)hn;
    }

    if (!use_pre) { cudaFree(d_n); cudaFree(d_scores); cudaFree(d_ids); }
    return true;
}


__global__ void batched_row_topk_kernel(const float* scores, int N, int B, int K, VectorTopKHit* out, int* out_n) {
    const int q = (int)blockIdx.x;
    if (q >= B) return;
    const int KMAX = 128;
    int k = K;
    if (k <= 0) { if (threadIdx.x == 0 && out_n) out_n[q] = 0; return; }
    if (k > KMAX) k = KMAX;

    float tk_s[128];
    uint32_t tk_i[128];
    int tk_n = 0;
    for (int t = 0; t < KMAX; ++t) { tk_s[t] = -INFINITY; tk_i[t] = 0xFFFFFFFFu; }

    const float* row = scores + (size_t)q * (size_t)N;
    const int stride = blockDim.x;
    for (int i = (int)threadIdx.x; i < N; i += stride) {
        const float score = row[i];
        const uint32_t rid = (uint32_t)i;
        int pos = -1;
        if (tk_n < k) {
            pos = tk_n++;
        } else {
            // find worst (min by better-comparator => worst is the one that is NOT better than others? 
            // existing pattern: minp is index where tk[minp] is "better" than tk[t]? Wait - see below.)
            int minp = 0;
            for (int t = 1; t < k; ++t) {
                if (matrix_vec_hit_better_dev(tk_s[minp], tk_i[minp], tk_s[t], tk_i[t])) minp = t; // minp better => t worse
            }
            if (matrix_vec_hit_better_dev(score, rid, tk_s[minp], tk_i[minp])) pos = minp;
        }
        if (pos >= 0) { tk_s[pos] = score; tk_i[pos] = rid; }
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

    for (int src = 0; src < (int)blockDim.x; ++src) {
        if ((int)threadIdx.x == src) {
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
        // sort merged top-k desc score, asc row_id for deterministic output order
        // simple selection sort (k <= 128)
        for (int i = 0; i < bk_n; ++i) {
            int best = i;
            for (int j = i + 1; j < bk_n; ++j) {
                if (matrix_vec_hit_better_dev(bk_s[j], bk_i[j], bk_s[best], bk_i[best])) best = j;
            }
            if (best != i) {
                float ts = bk_s[i]; bk_s[i] = bk_s[best]; bk_s[best] = ts;
                uint32_t ti = bk_i[i]; bk_i[i] = bk_i[best]; bk_i[best] = ti;
            }
        }
        const int out_count = bk_n;
        for (int i = 0; i < k; ++i) {
            VectorTopKHit h;
            if (i < out_count) { h.row_id = bk_i[i]; h.score = bk_s[i]; }
            else { h.row_id = 0xFFFFFFFFu; h.score = -INFINITY; }
            out[(size_t)q * (size_t)K + (size_t)i] = h;
        }
        if (out_n) out_n[q] = out_count;
    }
}

// Host wrapper: ONE cublasSgemm (B×D)·(D×rows) → scores B×rows, then per-query top-K kernel, then D2H.
// d_table: rows x D row-major. d_queries: B x D row-major. FP32 only.
// h_out: B*K hits. h_n: B counts.
inline void batched_exact_topk(cublasHandle_t h, const float* d_table, int rows, int D,
                               const float* d_queries /*B*D*/, int B, int K,
                               VectorTopKHit* h_out /*B*K*/, int* h_n /*B*/) {
    if (B <= 0 || rows <= 0 || D <= 0 || K <= 0) {
        if (h_n) for (int q = 0; q < B; ++q) h_n[q] = 0;
        return;
    }
    const size_t scores_count = (size_t)B * (size_t)rows;
    float* d_scores = nullptr;
    CUDA_CHECK(cudaMalloc(&d_scores, scores_count * sizeof(float)));
    const float alpha = 1.0f, beta = 0.0f;
    // scores_col(rows x B) = T_cm^T(Nrows x D) * Q_cm(D x B) => scores_rowmajor(B x rows)
    // d_table is rows x D row-major == D x rows col-major (lda=D), op(T)=T gives rows x D.
    // d_queries is B x D row-major == D x B col-major (ldb=D).
    cublasStatus_t st = cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N,
                                    /*m=*/rows, /*n=*/B, /*k=*/D,
                                    &alpha,
                                    d_table, /*lda=*/D,
                                    d_queries, /*ldb=*/D,
                                    &beta,
                                    d_scores, /*ldc=*/rows);
    if (st != CUBLAS_STATUS_SUCCESS) {
        CUDA_CHECK(cudaFree(d_scores));
        std::fprintf(stderr, "batched_exact_topk: cublasSgemm failed: %d\n", (int)st);
        std::abort();
    }
    CUDA_CHECK(cudaGetLastError());

    VectorTopKHit* d_out = nullptr;
    int* d_out_n = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)B * (size_t)K * sizeof(VectorTopKHit)));
    CUDA_CHECK(cudaMalloc(&d_out_n, (size_t)B * sizeof(int)));
    CUDA_CHECK(cudaMemset(d_out_n, 0, (size_t)B * sizeof(int)));

    const int TPB = 256;
    batched_row_topk_kernel<<<B, TPB>>>(d_scores, rows, B, K, d_out, d_out_n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_out, d_out, (size_t)B * (size_t)K * sizeof(VectorTopKHit), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_n, d_out_n, (size_t)B * sizeof(int), cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(d_out_n));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_scores));
}

// M11 Step1: sparse scatter (last-write-wins) into a device u32 base column.
// Caller MUST pass PRE-FOLDED unique keys (duplicates already resolved host-side);
// with unique keys each d_base[d_keys[i]] is written once => deterministic LWW.
// d_vals holds the u32 values (caller casts/stores as uint64 for the ABI here).
