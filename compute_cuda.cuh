#pragma once

// CUDA backend — page-ownership model (Component 4: Parallel Engine).
// Compile on a GPU host (Google Colab) with:
//     nvcc -std=c++17 -O3 -x cu -D_GNU_SOURCE -Xcompiler -pthread -DMATRIX_USE_CUDA main.cpp -o matrixdb_proto
//
// One CUDA BLOCK owns one page. The batch is binned by page on the host (CSR offsets),
// so block p processes only page p's contiguous queries against page p's store slice.
// Different blocks touch disjoint store slots ⇒ no cross-block conflict, no store
// atomics, no delta log. Each page has a single owner; pages are independent
// (shared-nothing). Threads within a block stride over the page's queries.

#include "compute.hpp"
#include <cuda_runtime.h>
#if defined(__CUDACC__)
#include <cuda_fp16.h>
#endif
#include <cublas_v2.h>
#include <vector>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <cstdint>
#include <cassert>
#include <algorithm>
#include <string>

#define CUDA_CHECK(call)                                                            \
    do {                                                                           \
        cudaError_t _err = (call);                                                 \
        if (_err != cudaSuccess) {                                                 \
            std::fprintf(stderr, "CUDA error %s at %s:%d -> %s\n",                 \
                         #call, __FILE__, __LINE__, cudaGetErrorString(_err));     \
            std::abort();                                                          \
        }                                                                          \
    } while (0)

// One block per page. blockIdx.x == page id; the block's threads cooperatively process
// that page's queries [offsets[page], offsets[page+1]). Writes to a slot within a page
// are owned by this block alone, so no atomics on the store are needed. Same-slot writes
// within the page race between threads -> last-writer-wins, matching the CPU mock's
// deterministic in-order result only when keys are unique.
//
// Point-op GPU kernel intentionally removed (T-M1a): point ops are CPU-only by design
// (page-ownership KV store lives in CPU RAM). GPU path was dead/unreachable and had a
// flat-store collision hazard; scans/aggs/grouped/typed kernels below remain.
// Filter-count scan: count values > threshold. Grid-stride over resident VRAM data,
// block-local reduction, one atomicAdd per block. This is the GPU's home turf —
// streaming bandwidth over data too large for CPU cache.
__global__ void matrix_scan_kernel(const uint64_t* data, size_t n,
                                   uint64_t threshold, unsigned long long* count) {
    __shared__ unsigned long long block_count;
    if (threadIdx.x == 0) block_count = 0;
    __syncthreads();

    unsigned long long local = 0;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        if (data[i] > threshold) ++local;
    }
    atomicAdd(&block_count, local);
    __syncthreads();
    if (threadIdx.x == 0) atomicAdd(count, block_count);
}

// uint32 column variant — half the bytes/value. Same grid-stride filter-count.
__global__ void matrix_scan_kernel_u32(const uint32_t* data, size_t n,
                                       uint32_t threshold, unsigned long long* count) {
    __shared__ unsigned long long block_count;
    if (threadIdx.x == 0) block_count = 0;
    __syncthreads();

    unsigned long long local = 0;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        if (data[i] > threshold) ++local;
    }
    atomicAdd(&block_count, local);
    __syncthreads();
    if (threadIdx.x == 0) atomicAdd(count, block_count);
}

// AGG-2 (GPU-1): SUM / MIN / MAX of values matching `value > threshold`, same grid-stride +
// block-local + one-atomic-per-block shape as the COUNT kernel, differing only in accumulator + atomic.
// Each is correct iff its result equals matrix_cpu_reduce(host, n, threshold, op) over the same bytes
// (the cross-backend invariant — test_gpu_agg.cu is the merge gate). Empty-match sentinels match the CPU:
// SUM 0, MIN UINT64_MAX, MAX 0. `out` must be pre-initialized to the sentinel before launch.
__global__ void matrix_sum_kernel_u32(const uint32_t* data, size_t n,
                                      uint32_t threshold, unsigned long long* out) {
    __shared__ unsigned long long blk;
    if (threadIdx.x == 0) blk = 0;
    __syncthreads();
    unsigned long long local = 0;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        if (data[i] > threshold) local += data[i];
    atomicAdd(&blk, local);
    __syncthreads();
    if (threadIdx.x == 0) atomicAdd(out, blk);
}
__global__ void matrix_min_kernel_u32(const uint32_t* data, size_t n,
                                      uint32_t threshold, unsigned long long* out) {
    __shared__ unsigned long long blk;
    if (threadIdx.x == 0) blk = 0xFFFFFFFFFFFFFFFFull;   // UINT64_MAX (CPU empty-MIN sentinel)
    __syncthreads();
    unsigned long long local = 0xFFFFFFFFFFFFFFFFull;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        if (data[i] > threshold && data[i] < local) local = data[i];
    atomicMin(&blk, local);
    __syncthreads();
    if (threadIdx.x == 0) atomicMin(out, blk);
}
__global__ void matrix_max_kernel_u32(const uint32_t* data, size_t n,
                                      uint32_t threshold, unsigned long long* out) {
    __shared__ unsigned long long blk;
    if (threadIdx.x == 0) blk = 0;                       // 0 (CPU empty-MAX sentinel)
    __syncthreads();
    unsigned long long local = 0;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        if (data[i] > threshold && data[i] > local) local = data[i];
    atomicMax(&blk, local);
    __syncthreads();
    if (threadIdx.x == 0) atomicMax(out, blk);
}

// === GPU-4 (predicates) + GPU-2 (grouped) — ADDITIVE; the GPU-1 threshold kernels above are untouched. ===
// Device predicate mirroring matrix_pred_match (compute.hpp) so a GPU WHERE matches the CPU's exactly.
__device__ __forceinline__ bool matrix_pred_match_dev(uint32_t v, MatrixCmp c, uint32_t a, uint32_t b) {
    switch (c) {
        case MatrixCmp::GE:      return v >= a;
        case MatrixCmp::LT:      return v <  a;
        case MatrixCmp::LE:      return v <= a;
        case MatrixCmp::EQ:      return v == a;
        case MatrixCmp::NE:      return v != a;
        case MatrixCmp::BETWEEN: return v >= a && v <= b;
        case MatrixCmp::GT:
        default:                 return v >  a;
    }
}
// Exclusion helper for HTAP delta merge on DEVICE: skip base rows whose indices were overwritten by a delta.
// Sorted ascending excl[0..excl_n). Binary search per row; excl_n is small (1000+ deltas typical).
__device__ __forceinline__ bool matrix_excluded_dev(uint32_t idx, const uint32_t* excl, size_t excl_n) {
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
__device__ __forceinline__ bool matrix_tile_dirty_dev(const uint8_t* tile_bm, size_t tile) {
    return tile_bm && (((tile_bm[tile >> 3] >> (tile & 7)) & 1u) != 0);
}
// GPU-4: predicate-filtered scalar reductions — the general sibling of the GPU-1 threshold kernels.
// Each == matrix_cpu_reduce_pred(host, n, {cmp,a,b}, op). Sentinels: COUNT/SUM 0, MIN UINT64_MAX, MAX 0
// (caller pre-inits `out` to the same: cudaMemset 0x00 for COUNT/SUM/MAX, 0xFF for MIN).
// value_nulls (DM-3j/M1b): when non-null, rows where value_nulls[i]!=0 are skipped (SQL NULL semantics).
// excl/excl_n (M5 Step2): sorted overridden-row indices to skip in base scan (HTAP delta merge on DEVICE).
// tile_bm (M6 Step2): 1-bit-per-1024-row tile bitmap. Clean tile => uint4 fast path (no exclusion check);
// dirty tile => per-row exclusion check. When tile_bm is null, falls back to per-row exclusion check.
__global__ void matrix_count_kernel_pred_u32(const uint32_t* data, size_t n, MatrixCmp c, uint32_t a, uint32_t b, unsigned long long* out, const uint8_t* value_nulls = nullptr, const uint32_t* excl = nullptr, size_t excl_n = 0, const uint8_t* tile_bm = nullptr) {
    __shared__ unsigned long long blk; if (threadIdx.x == 0) blk = 0; __syncthreads();
    unsigned long long local = 0;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    if (!tile_bm) {
        for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
            if (!matrix_excluded_dev((uint32_t)i, excl, excl_n) && (!value_nulls || !value_nulls[i]) && matrix_pred_match_dev(data[i], c, a, b)) ++local;
    } else {
        const size_t n4 = n / 4;
        for (size_t j = (size_t)blockIdx.x * blockDim.x + threadIdx.x; j < n4; j += stride) {
            const size_t i = j * 4;
            const size_t tile = i / 1024;
            if (!matrix_tile_dirty_dev(tile_bm, tile)) {
                const uint4 v4 = *reinterpret_cast<const uint4*>(data + i);
                const uint32_t vv[4] = {v4.x, v4.y, v4.z, v4.w};
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const size_t idx = i + (size_t)k;
                    if ((!value_nulls || !value_nulls[idx]) && matrix_pred_match_dev(vv[k], c, a, b)) ++local;
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const size_t idx = i + (size_t)k;
                    if (!matrix_excluded_dev((uint32_t)idx, excl, excl_n) && (!value_nulls || !value_nulls[idx]) && matrix_pred_match_dev(data[idx], c, a, b)) ++local;
                }
            }
        }
        for (size_t i = n4 * 4 + (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
            const size_t tile = i / 1024;
            if (!matrix_tile_dirty_dev(tile_bm, tile)) {
                if ((!value_nulls || !value_nulls[i]) && matrix_pred_match_dev(data[i], c, a, b)) ++local;
            } else {
                if (!matrix_excluded_dev((uint32_t)i, excl, excl_n) && (!value_nulls || !value_nulls[i]) && matrix_pred_match_dev(data[i], c, a, b)) ++local;
            }
        }
    }
    atomicAdd(&blk, local); __syncthreads();
    if (threadIdx.x == 0) atomicAdd(out, blk);
}
__global__ void matrix_sum_kernel_pred_u32(const uint32_t* data, size_t n, MatrixCmp c, uint32_t a, uint32_t b, unsigned long long* out, const uint8_t* value_nulls = nullptr, const uint32_t* excl = nullptr, size_t excl_n = 0, const uint8_t* tile_bm = nullptr) {
    __shared__ unsigned long long blk; if (threadIdx.x == 0) blk = 0; __syncthreads();
    unsigned long long local = 0;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    if (!tile_bm) {
        for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
            if (!matrix_excluded_dev((uint32_t)i, excl, excl_n) && (!value_nulls || !value_nulls[i]) && matrix_pred_match_dev(data[i], c, a, b)) local += data[i];
    } else {
        const size_t n4 = n / 4;
        for (size_t j = (size_t)blockIdx.x * blockDim.x + threadIdx.x; j < n4; j += stride) {
            const size_t i = j * 4;
            const size_t tile = i / 1024;
            if (!matrix_tile_dirty_dev(tile_bm, tile)) {
                const uint4 v4 = *reinterpret_cast<const uint4*>(data + i);
                const uint32_t vv[4] = {v4.x, v4.y, v4.z, v4.w};
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const size_t idx = i + (size_t)k;
                    if ((!value_nulls || !value_nulls[idx]) && matrix_pred_match_dev(vv[k], c, a, b)) local += vv[k];
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const size_t idx = i + (size_t)k;
                    if (!matrix_excluded_dev((uint32_t)idx, excl, excl_n) && (!value_nulls || !value_nulls[idx]) && matrix_pred_match_dev(data[idx], c, a, b)) local += data[idx];
                }
            }
        }
        for (size_t i = n4 * 4 + (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
            const size_t tile = i / 1024;
            if (!matrix_tile_dirty_dev(tile_bm, tile)) {
                if ((!value_nulls || !value_nulls[i]) && matrix_pred_match_dev(data[i], c, a, b)) local += data[i];
            } else {
                if (!matrix_excluded_dev((uint32_t)i, excl, excl_n) && (!value_nulls || !value_nulls[i]) && matrix_pred_match_dev(data[i], c, a, b)) local += data[i];
            }
        }
    }
    atomicAdd(&blk, local); __syncthreads();
    if (threadIdx.x == 0) atomicAdd(out, blk);
}
__global__ void matrix_min_kernel_pred_u32(const uint32_t* data, size_t n, MatrixCmp c, uint32_t a, uint32_t b, unsigned long long* out, const uint8_t* value_nulls = nullptr, const uint32_t* excl = nullptr, size_t excl_n = 0, const uint8_t* tile_bm = nullptr) {
    __shared__ unsigned long long blk; if (threadIdx.x == 0) blk = 0xFFFFFFFFFFFFFFFFull; __syncthreads();
    unsigned long long local = 0xFFFFFFFFFFFFFFFFull;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    if (!tile_bm) {
        for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
            if (!matrix_excluded_dev((uint32_t)i, excl, excl_n) && (!value_nulls || !value_nulls[i]) && matrix_pred_match_dev(data[i], c, a, b) && data[i] < local) local = data[i];
    } else {
        const size_t n4 = n / 4;
        for (size_t j = (size_t)blockIdx.x * blockDim.x + threadIdx.x; j < n4; j += stride) {
            const size_t i = j * 4;
            const size_t tile = i / 1024;
            if (!matrix_tile_dirty_dev(tile_bm, tile)) {
                const uint4 v4 = *reinterpret_cast<const uint4*>(data + i);
                const uint32_t vv[4] = {v4.x, v4.y, v4.z, v4.w};
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const size_t idx = i + (size_t)k;
                    if ((!value_nulls || !value_nulls[idx]) && matrix_pred_match_dev(vv[k], c, a, b) && vv[k] < local) local = vv[k];
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const size_t idx = i + (size_t)k;
                    if (!matrix_excluded_dev((uint32_t)idx, excl, excl_n) && (!value_nulls || !value_nulls[idx]) && matrix_pred_match_dev(data[idx], c, a, b) && data[idx] < local) local = data[idx];
                }
            }
        }
        for (size_t i = n4 * 4 + (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
            const size_t tile = i / 1024;
            if (!matrix_tile_dirty_dev(tile_bm, tile)) {
                if ((!value_nulls || !value_nulls[i]) && matrix_pred_match_dev(data[i], c, a, b) && data[i] < local) local = data[i];
            } else {
                if (!matrix_excluded_dev((uint32_t)i, excl, excl_n) && (!value_nulls || !value_nulls[i]) && matrix_pred_match_dev(data[i], c, a, b) && data[i] < local) local = data[i];
            }
        }
    }
    atomicMin(&blk, local); __syncthreads();
    if (threadIdx.x == 0) atomicMin(out, blk);
}
__global__ void matrix_max_kernel_pred_u32(const uint32_t* data, size_t n, MatrixCmp c, uint32_t a, uint32_t b, unsigned long long* out, const uint8_t* value_nulls = nullptr, const uint32_t* excl = nullptr, size_t excl_n = 0, const uint8_t* tile_bm = nullptr) {
    __shared__ unsigned long long blk; if (threadIdx.x == 0) blk = 0; __syncthreads();
    unsigned long long local = 0;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    if (!tile_bm) {
        for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
            if (!matrix_excluded_dev((uint32_t)i, excl, excl_n) && (!value_nulls || !value_nulls[i]) && matrix_pred_match_dev(data[i], c, a, b) && data[i] > local) local = data[i];
    } else {
        const size_t n4 = n / 4;
        for (size_t j = (size_t)blockIdx.x * blockDim.x + threadIdx.x; j < n4; j += stride) {
            const size_t i = j * 4;
            const size_t tile = i / 1024;
            if (!matrix_tile_dirty_dev(tile_bm, tile)) {
                const uint4 v4 = *reinterpret_cast<const uint4*>(data + i);
                const uint32_t vv[4] = {v4.x, v4.y, v4.z, v4.w};
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const size_t idx = i + (size_t)k;
                    if ((!value_nulls || !value_nulls[idx]) && matrix_pred_match_dev(vv[k], c, a, b) && vv[k] > local) local = vv[k];
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const size_t idx = i + (size_t)k;
                    if (!matrix_excluded_dev((uint32_t)idx, excl, excl_n) && (!value_nulls || !value_nulls[idx]) && matrix_pred_match_dev(data[idx], c, a, b) && data[idx] > local) local = data[idx];
                }
            }
        }
        for (size_t i = n4 * 4 + (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
            const size_t tile = i / 1024;
            if (!matrix_tile_dirty_dev(tile_bm, tile)) {
                if ((!value_nulls || !value_nulls[i]) && matrix_pred_match_dev(data[i], c, a, b) && data[i] > local) local = data[i];
            } else {
                if (!matrix_excluded_dev((uint32_t)i, excl, excl_n) && (!value_nulls || !value_nulls[i]) && matrix_pred_match_dev(data[i], c, a, b) && data[i] > local) local = data[i];
            }
        }
    }
    atomicMax(&blk, local); __syncthreads();
    if (threadIdx.x == 0) atomicMax(out, blk);
}
// GPU-2: grouped reduction — one atomic per row into its dense group slot out[k] (k = keys[i], k < num_groups;
// out-of-range keys ignored, matching the CPU). Each == matrix_cpu_group_reduce(keys, vals, n, num_groups, op).
// Caller pre-inits out[num_groups] per op via cudaMemset: COUNT/SUM/MAX -> 0x00, MIN -> 0xFF (UINT64_MAX).
// value_nulls (DM-3j/M1b): when non-null, rows where value_nulls[i]!=0 are skipped (SQL NULL semantics).
// ponytail: simple global-atomic per row (correct first); a per-block shared-memory privatized histogram is
// the contention-reduction follow-up for high group counts.
__global__ void matrix_group_count_kernel(const uint32_t* keys, size_t n, uint32_t num_groups, unsigned long long* out, const uint8_t* value_nulls = nullptr, const uint32_t* excl = nullptr, size_t excl_n = 0, const uint8_t* tile_bm = nullptr) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const uint32_t k = keys[i];
        if (k >= num_groups || (value_nulls && value_nulls[i])) continue;
        if (tile_bm) { if (matrix_tile_dirty_dev(tile_bm, i / 1024) && matrix_excluded_dev((uint32_t)i, excl, excl_n)) continue; }
        else if (matrix_excluded_dev((uint32_t)i, excl, excl_n)) continue;
        atomicAdd(&out[k], 1ull);
    }
}
__global__ void matrix_group_sum_kernel(const uint32_t* keys, const uint32_t* vals, size_t n, uint32_t num_groups, unsigned long long* out, const uint8_t* value_nulls = nullptr, const uint32_t* excl = nullptr, size_t excl_n = 0, const uint8_t* tile_bm = nullptr) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const uint32_t k = keys[i];
        if (k >= num_groups || (value_nulls && value_nulls[i])) continue;
        if (tile_bm) { if (matrix_tile_dirty_dev(tile_bm, i / 1024) && matrix_excluded_dev((uint32_t)i, excl, excl_n)) continue; }
        else if (matrix_excluded_dev((uint32_t)i, excl, excl_n)) continue;
        atomicAdd(&out[k], (unsigned long long)vals[i]);
    }
}
__global__ void matrix_group_min_kernel(const uint32_t* keys, const uint32_t* vals, size_t n, uint32_t num_groups, unsigned long long* out, const uint8_t* value_nulls = nullptr, const uint32_t* excl = nullptr, size_t excl_n = 0, const uint8_t* tile_bm = nullptr) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const uint32_t k = keys[i];
        if (k >= num_groups || (value_nulls && value_nulls[i])) continue;
        if (tile_bm) { if (matrix_tile_dirty_dev(tile_bm, i / 1024) && matrix_excluded_dev((uint32_t)i, excl, excl_n)) continue; }
        else if (matrix_excluded_dev((uint32_t)i, excl, excl_n)) continue;
        atomicMin(&out[k], (unsigned long long)vals[i]);
    }
}
__global__ void matrix_group_max_kernel(const uint32_t* keys, const uint32_t* vals, size_t n, uint32_t num_groups, unsigned long long* out, const uint8_t* value_nulls = nullptr, const uint32_t* excl = nullptr, size_t excl_n = 0, const uint8_t* tile_bm = nullptr) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const uint32_t k = keys[i];
        if (k >= num_groups || (value_nulls && value_nulls[i])) continue;
        if (tile_bm) { if (matrix_tile_dirty_dev(tile_bm, i / 1024) && matrix_excluded_dev((uint32_t)i, excl, excl_n)) continue; }
        else if (matrix_excluded_dev((uint32_t)i, excl, excl_n)) continue;
        atomicMax(&out[k], (unsigned long long)vals[i]);
    }
}

// Filtered grouped kernels (GROUP BY ... WHERE pred(value)) — same one-atomic-per-row shape as the
// unfiltered ones above, gated by the verified matrix_pred_match_dev on the VALUE (matches the CPU's
// matrix_cpu_group_reduce_pred). COUNT reads vals too (it must apply the predicate). Sentinels identical
// to the unfiltered path (COUNT/SUM/MAX 0, MIN ULLONG_MAX).
__global__ void matrix_group_count_kernel_pred(const uint32_t* keys, const uint32_t* vals, size_t n, uint32_t num_groups, MatrixCmp c, uint32_t a, uint32_t b, unsigned long long* out, const uint8_t* value_nulls = nullptr, const uint32_t* excl = nullptr, size_t excl_n = 0, const uint8_t* tile_bm = nullptr) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const uint32_t k = keys[i];
        if (k >= num_groups || (value_nulls && value_nulls[i])) continue;
        if (tile_bm) { if (matrix_tile_dirty_dev(tile_bm, i / 1024) && matrix_excluded_dev((uint32_t)i, excl, excl_n)) continue; }
        else if (matrix_excluded_dev((uint32_t)i, excl, excl_n)) continue;
        if (matrix_pred_match_dev(vals[i], c, a, b)) atomicAdd(&out[k], 1ull);
    }
}
__global__ void matrix_group_sum_kernel_pred(const uint32_t* keys, const uint32_t* vals, size_t n, uint32_t num_groups, MatrixCmp c, uint32_t a, uint32_t b, unsigned long long* out, const uint8_t* value_nulls = nullptr, const uint32_t* excl = nullptr, size_t excl_n = 0, const uint8_t* tile_bm = nullptr) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const uint32_t k = keys[i];
        if (k >= num_groups || (value_nulls && value_nulls[i])) continue;
        if (tile_bm) { if (matrix_tile_dirty_dev(tile_bm, i / 1024) && matrix_excluded_dev((uint32_t)i, excl, excl_n)) continue; }
        else if (matrix_excluded_dev((uint32_t)i, excl, excl_n)) continue;
        if (matrix_pred_match_dev(vals[i], c, a, b)) atomicAdd(&out[k], (unsigned long long)vals[i]);
    }
}
__global__ void matrix_group_min_kernel_pred(const uint32_t* keys, const uint32_t* vals, size_t n, uint32_t num_groups, MatrixCmp c, uint32_t a, uint32_t b, unsigned long long* out, const uint8_t* value_nulls = nullptr, const uint32_t* excl = nullptr, size_t excl_n = 0, const uint8_t* tile_bm = nullptr) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const uint32_t k = keys[i];
        if (k >= num_groups || (value_nulls && value_nulls[i])) continue;
        if (tile_bm) { if (matrix_tile_dirty_dev(tile_bm, i / 1024) && matrix_excluded_dev((uint32_t)i, excl, excl_n)) continue; }
        else if (matrix_excluded_dev((uint32_t)i, excl, excl_n)) continue;
        if (matrix_pred_match_dev(vals[i], c, a, b)) atomicMin(&out[k], (unsigned long long)vals[i]);
    }
}
__global__ void matrix_group_max_kernel_pred(const uint32_t* keys, const uint32_t* vals, size_t n, uint32_t num_groups, MatrixCmp c, uint32_t a, uint32_t b, unsigned long long* out, const uint8_t* value_nulls = nullptr, const uint32_t* excl = nullptr, size_t excl_n = 0, const uint8_t* tile_bm = nullptr) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const uint32_t k = keys[i];
        if (k >= num_groups || (value_nulls && value_nulls[i])) continue;
        if (tile_bm) { if (matrix_tile_dirty_dev(tile_bm, i / 1024) && matrix_excluded_dev((uint32_t)i, excl, excl_n)) continue; }
        else if (matrix_excluded_dev((uint32_t)i, excl, excl_n)) continue;
        if (matrix_pred_match_dev(vals[i], c, a, b)) atomicMax(&out[k], (unsigned long long)vals[i]);
    }
}

// === GPU-5 (typed int64 + double) — ADDITIVE; the u32 kernels above are untouched. ===
// Device predicates mirroring matrix_pred_match_i64 / matrix_pred_match_f64 (compute.hpp).
__device__ __forceinline__ bool matrix_pred_match_i64_dev(long long v, MatrixCmp c, long long a, long long b) {
    switch (c) {
        case MatrixCmp::GE:      return v >= a;
        case MatrixCmp::LT:      return v <  a;
        case MatrixCmp::LE:      return v <= a;
        case MatrixCmp::EQ:      return v == a;
        case MatrixCmp::NE:      return v != a;
        case MatrixCmp::BETWEEN: return v >= a && v <= b;
        case MatrixCmp::GT:
        default:                 return v >  a;
    }
}
__device__ __forceinline__ bool matrix_pred_match_f64_dev(double v, MatrixCmp c, double a, double b) {
    switch (c) {
        case MatrixCmp::GE:      return v >= a;
        case MatrixCmp::LT:      return v <  a;
        case MatrixCmp::LE:      return v <= a;
        case MatrixCmp::EQ:      return v == a;
        case MatrixCmp::NE:      return v != a;
        case MatrixCmp::BETWEEN: return v >= a && v <= b;
        case MatrixCmp::GT:
        default:                 return v >  a;
    }
}
// double has no native atomicMin/Max — CAS loop on the bit pattern (the standard idiom). Works on
// shared or global. NaN: matches the CPU's IEEE behavior (a NaN val never updates, since cur<=NaN is false).
__device__ __forceinline__ double atomicMinDouble(double* addr, double val) {
    unsigned long long* p = (unsigned long long*)addr;
    unsigned long long old = *p, assumed;
    do { assumed = old;
         if (__longlong_as_double(assumed) <= val) break;
         old = atomicCAS(p, assumed, __double_as_longlong(val));
    } while (assumed != old);
    return __longlong_as_double(old);
}
__device__ __forceinline__ double atomicMaxDouble(double* addr, double val) {
    unsigned long long* p = (unsigned long long*)addr;
    unsigned long long old = *p, assumed;
    do { assumed = old;
         if (__longlong_as_double(assumed) >= val) break;
         old = atomicCAS(p, assumed, __double_as_longlong(val));
    } while (assumed != old);
    return __longlong_as_double(old);
}
// Native atomicAdd(double*) exists on arch >= 6.0 and in the host pass; nvcc without an explicit -arch
// can default the device pass below 6.0, where the overload is absent. Provide the CAS fallback ONLY in
// that device pass (defined(__CUDA_ARCH__) && < 600) — NOT the host pass, where the native one is already
// declared (defining it there is the redefinition Colab caught).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 600
__device__ __forceinline__ double atomicAdd(double* address, double val) {
    unsigned long long* p = (unsigned long long*)address;
    unsigned long long old = *p, assumed;
    do { assumed = old;
         old = atomicCAS(p, assumed, __double_as_longlong(val + __longlong_as_double(assumed)));
    } while (assumed != old);
    return __longlong_as_double(old);
}
#endif
#define MATRIX_DEV_POSINF __longlong_as_double((long long)0x7FF0000000000000ULL)
#define MATRIX_DEV_NEGINF __longlong_as_double((long long)0xFFF0000000000000ULL)

// int64 predicate-filtered reductions. out is `long long*`; sentinels match matrix_cpu_reduce_pred_i64
// (COUNT/SUM 0, MIN INT64_MAX, MAX INT64_MIN — caller cudaMemcpy's the init). SUM accumulates as unsigned
// (two's-complement add is bit-identical to signed; same overflow-wrap as the CPU).
// value_nulls (DM-3j/M1b): skip rows where value_nulls[i]!=0.
// excl/excl_n (M6 Step3): sorted overridden-row indices to skip in base scan (HTAP delta merge on DEVICE).
// tile_bm (M6 Step3): 1-bit-per-1024-row tile bitmap. Clean tile => skip exclusion check; dirty tile => per-row exclusion check.
__global__ void matrix_count_kernel_pred_i64(const long long* d, size_t n, MatrixCmp c, long long a, long long b, long long* out, const uint8_t* value_nulls = nullptr, const uint32_t* excl = nullptr, size_t excl_n = 0, const uint8_t* tile_bm = nullptr) {
    __shared__ unsigned long long blk; if (threadIdx.x == 0) blk = 0; __syncthreads();
    unsigned long long local = 0;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    if (!tile_bm) {
        for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
            if (!matrix_excluded_dev((uint32_t)i, excl, excl_n) && (!value_nulls || !value_nulls[i]) && matrix_pred_match_i64_dev(d[i], c, a, b)) ++local;
    } else {
        for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
            const size_t tile = i / 1024;
            if (!matrix_tile_dirty_dev(tile_bm, tile)) {
                if ((!value_nulls || !value_nulls[i]) && matrix_pred_match_i64_dev(d[i], c, a, b)) ++local;
            } else {
                if (!matrix_excluded_dev((uint32_t)i, excl, excl_n) && (!value_nulls || !value_nulls[i]) && matrix_pred_match_i64_dev(d[i], c, a, b)) ++local;
            }
        }
    }
    atomicAdd(&blk, local); __syncthreads();
    if (threadIdx.x == 0) atomicAdd((unsigned long long*)out, blk);
}
__global__ void matrix_sum_kernel_pred_i64(const long long* d, size_t n, MatrixCmp c, long long a, long long b, long long* out, const uint8_t* value_nulls = nullptr, const uint32_t* excl = nullptr, size_t excl_n = 0, const uint8_t* tile_bm = nullptr) {
    __shared__ unsigned long long blk; if (threadIdx.x == 0) blk = 0; __syncthreads();
    long long local = 0;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    if (!tile_bm) {
        for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
            if (!matrix_excluded_dev((uint32_t)i, excl, excl_n) && (!value_nulls || !value_nulls[i]) && matrix_pred_match_i64_dev(d[i], c, a, b)) local += d[i];
    } else {
        for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
            const size_t tile = i / 1024;
            if (!matrix_tile_dirty_dev(tile_bm, tile)) {
                if ((!value_nulls || !value_nulls[i]) && matrix_pred_match_i64_dev(d[i], c, a, b)) local += d[i];
            } else {
                if (!matrix_excluded_dev((uint32_t)i, excl, excl_n) && (!value_nulls || !value_nulls[i]) && matrix_pred_match_i64_dev(d[i], c, a, b)) local += d[i];
            }
        }
    }
    atomicAdd(&blk, (unsigned long long)local); __syncthreads();
    if (threadIdx.x == 0) atomicAdd((unsigned long long*)out, blk);
}
__global__ void matrix_min_kernel_pred_i64(const long long* d, size_t n, MatrixCmp c, long long a, long long b, long long* out, const uint8_t* value_nulls = nullptr, const uint32_t* excl = nullptr, size_t excl_n = 0, const uint8_t* tile_bm = nullptr) {
    __shared__ long long blk; if (threadIdx.x == 0) blk = INT64_MAX; __syncthreads();
    long long local = INT64_MAX;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    if (!tile_bm) {
        for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
            if (!matrix_excluded_dev((uint32_t)i, excl, excl_n) && (!value_nulls || !value_nulls[i]) && matrix_pred_match_i64_dev(d[i], c, a, b) && d[i] < local) local = d[i];
    } else {
        for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
            const size_t tile = i / 1024;
            if (!matrix_tile_dirty_dev(tile_bm, tile)) {
                if ((!value_nulls || !value_nulls[i]) && matrix_pred_match_i64_dev(d[i], c, a, b) && d[i] < local) local = d[i];
            } else {
                if (!matrix_excluded_dev((uint32_t)i, excl, excl_n) && (!value_nulls || !value_nulls[i]) && matrix_pred_match_i64_dev(d[i], c, a, b) && d[i] < local) local = d[i];
            }
        }
    }
    atomicMin(&blk, local); __syncthreads();
    if (threadIdx.x == 0) atomicMin(out, blk);
}
__global__ void matrix_max_kernel_pred_i64(const long long* d, size_t n, MatrixCmp c, long long a, long long b, long long* out, const uint8_t* value_nulls = nullptr, const uint32_t* excl = nullptr, size_t excl_n = 0, const uint8_t* tile_bm = nullptr) {
    __shared__ long long blk; if (threadIdx.x == 0) blk = INT64_MIN; __syncthreads();
    long long local = INT64_MIN;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    if (!tile_bm) {
        for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
            if (!matrix_excluded_dev((uint32_t)i, excl, excl_n) && (!value_nulls || !value_nulls[i]) && matrix_pred_match_i64_dev(d[i], c, a, b) && d[i] > local) local = d[i];
    } else {
        for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
            const size_t tile = i / 1024;
            if (!matrix_tile_dirty_dev(tile_bm, tile)) {
                if ((!value_nulls || !value_nulls[i]) && matrix_pred_match_i64_dev(d[i], c, a, b) && d[i] > local) local = d[i];
            } else {
                if (!matrix_excluded_dev((uint32_t)i, excl, excl_n) && (!value_nulls || !value_nulls[i]) && matrix_pred_match_i64_dev(d[i], c, a, b) && d[i] > local) local = d[i];
            }
        }
    }
    atomicMax(&blk, local); __syncthreads();
    if (threadIdx.x == 0) atomicMax(out, blk);
}
// double predicate-filtered reductions. out is `double*`; sentinels match matrix_cpu_reduce_pred_f64
// (COUNT/SUM 0.0, MIN +inf, MAX -inf — caller cudaMemcpy's the init). atomicAdd(double*) needs arch>=6.0
// (T4 is 7.5); MIN/MAX use the CAS-loop helpers above.
// value_nulls (DM-3j/M1b): skip rows where value_nulls[i]!=0.
// excl/excl_n (HTAP delta merge on DEVICE): sorted overridden-row indices to skip in base scan.
// tile_bm: 1-bit-per-1024-row tile bitmap. Clean tile => skip exclusion check; dirty tile => per-row exclusion check.
// NaN semantics mirror CPU (matrix_pred_match_f64 / IEEE): NaN fails all comparisons except NE.
__global__ void matrix_count_kernel_pred_f64(const double* d, size_t n, MatrixCmp c, double a, double b, double* out, const uint8_t* value_nulls = nullptr, const uint32_t* excl = nullptr, size_t excl_n = 0, const uint8_t* tile_bm = nullptr) {
    __shared__ double blk; if (threadIdx.x == 0) blk = 0.0; __syncthreads();
    double local = 0.0;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    if (!tile_bm) {
        for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
            if (!matrix_excluded_dev((uint32_t)i, excl, excl_n) && (!value_nulls || !value_nulls[i]) && matrix_pred_match_f64_dev(d[i], c, a, b)) local += 1.0;
    } else {
        for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
            const size_t tile = i / 1024;
            if (!matrix_tile_dirty_dev(tile_bm, tile)) {
                if ((!value_nulls || !value_nulls[i]) && matrix_pred_match_f64_dev(d[i], c, a, b)) local += 1.0;
            } else {
                if (!matrix_excluded_dev((uint32_t)i, excl, excl_n) && (!value_nulls || !value_nulls[i]) && matrix_pred_match_f64_dev(d[i], c, a, b)) local += 1.0;
            }
        }
    }
    atomicAdd(&blk, local); __syncthreads();
    if (threadIdx.x == 0) atomicAdd(out, blk);
}
__global__ void matrix_sum_kernel_pred_f64(const double* d, size_t n, MatrixCmp c, double a, double b, double* out, const uint8_t* value_nulls = nullptr, const uint32_t* excl = nullptr, size_t excl_n = 0, const uint8_t* tile_bm = nullptr) {
    __shared__ double blk; if (threadIdx.x == 0) blk = 0.0; __syncthreads();
    double local = 0.0;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    if (!tile_bm) {
        for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
            if (!matrix_excluded_dev((uint32_t)i, excl, excl_n) && (!value_nulls || !value_nulls[i]) && matrix_pred_match_f64_dev(d[i], c, a, b)) local += d[i];
    } else {
        for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
            const size_t tile = i / 1024;
            if (!matrix_tile_dirty_dev(tile_bm, tile)) {
                if ((!value_nulls || !value_nulls[i]) && matrix_pred_match_f64_dev(d[i], c, a, b)) local += d[i];
            } else {
                if (!matrix_excluded_dev((uint32_t)i, excl, excl_n) && (!value_nulls || !value_nulls[i]) && matrix_pred_match_f64_dev(d[i], c, a, b)) local += d[i];
            }
        }
    }
    atomicAdd(&blk, local); __syncthreads();
    if (threadIdx.x == 0) atomicAdd(out, blk);
}
__global__ void matrix_min_kernel_pred_f64(const double* d, size_t n, MatrixCmp c, double a, double b, double* out, const uint8_t* value_nulls = nullptr, const uint32_t* excl = nullptr, size_t excl_n = 0, const uint8_t* tile_bm = nullptr) {
    __shared__ double blk; if (threadIdx.x == 0) blk = MATRIX_DEV_POSINF; __syncthreads();
    double local = MATRIX_DEV_POSINF;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    if (!tile_bm) {
        for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
            if (!matrix_excluded_dev((uint32_t)i, excl, excl_n) && (!value_nulls || !value_nulls[i]) && matrix_pred_match_f64_dev(d[i], c, a, b) && d[i] < local) local = d[i];
    } else {
        for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
            const size_t tile = i / 1024;
            if (!matrix_tile_dirty_dev(tile_bm, tile)) {
                if ((!value_nulls || !value_nulls[i]) && matrix_pred_match_f64_dev(d[i], c, a, b) && d[i] < local) local = d[i];
            } else {
                if (!matrix_excluded_dev((uint32_t)i, excl, excl_n) && (!value_nulls || !value_nulls[i]) && matrix_pred_match_f64_dev(d[i], c, a, b) && d[i] < local) local = d[i];
            }
        }
    }
    atomicMinDouble(&blk, local); __syncthreads();
    if (threadIdx.x == 0) atomicMinDouble(out, blk);
}
__global__ void matrix_max_kernel_pred_f64(const double* d, size_t n, MatrixCmp c, double a, double b, double* out, const uint8_t* value_nulls = nullptr, const uint32_t* excl = nullptr, size_t excl_n = 0, const uint8_t* tile_bm = nullptr) {
    __shared__ double blk; if (threadIdx.x == 0) blk = MATRIX_DEV_NEGINF; __syncthreads();
    double local = MATRIX_DEV_NEGINF;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    if (!tile_bm) {
        for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
            if (!matrix_excluded_dev((uint32_t)i, excl, excl_n) && (!value_nulls || !value_nulls[i]) && matrix_pred_match_f64_dev(d[i], c, a, b) && d[i] > local) local = d[i];
    } else {
        for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
            const size_t tile = i / 1024;
            if (!matrix_tile_dirty_dev(tile_bm, tile)) {
                if ((!value_nulls || !value_nulls[i]) && matrix_pred_match_f64_dev(d[i], c, a, b) && d[i] > local) local = d[i];
            } else {
                if (!matrix_excluded_dev((uint32_t)i, excl, excl_n) && (!value_nulls || !value_nulls[i]) && matrix_pred_match_f64_dev(d[i], c, a, b) && d[i] > local) local = d[i];
            }
        }
    }
    atomicMaxDouble(&blk, local); __syncthreads();
    if (threadIdx.x == 0) atomicMaxDouble(out, blk);
}
// Vectorized uint32 scan: each thread loads 4 values per instruction via uint4
// (LDG.128 = 16 bytes/load). This is the standard memory-bound fix across DL/DB/HPC
// kernels — more bytes in flight per thread => deeper memory-level parallelism =>
// closer to peak DRAM bandwidth than the scalar 4-byte load. Requires n % 4 == 0 and
// 16-byte-aligned data (cudaMalloc guarantees alignment; n is a power of two here).
__global__ void matrix_scan_kernel_u32x4(const uint4* data4, size_t n4,
                                         uint32_t threshold, unsigned long long* count) {
    __shared__ unsigned long long block_count;
    if (threadIdx.x == 0) block_count = 0;
    __syncthreads();

    unsigned long long local = 0;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
        const uint4 v = data4[i]; // one 16-byte load -> 4 comparisons
        local += (v.x > threshold) + (v.y > threshold)
               + (v.z > threshold) + (v.w > threshold);
    }
    atomicAdd(&block_count, local);
    __syncthreads();
    if (threadIdx.x == 0) atomicAdd(count, block_count);
}

// Items-per-thread uint32 scan (register blocking) — the lever CUB's BlockReduce uses
// (128 threads x 4 items each). Each thread issues ITEMS independent loads into a
// register array BEFORE comparing any, so multiple loads are in flight per thread =>
// DRAM latency is hidden => bandwidth saturates. Unlike uint4 this needs no special
// type/alignment and doesn't inflate per-load register width. Strided access keeps the
// warp's ITEMS loads coalesced (lane L reads base+L, base+L+blockDim, ...).
template <int ITEMS>
__global__ void matrix_scan_kernel_ipt(const uint32_t* data, size_t n,
                                       uint32_t threshold, unsigned long long* count) {
    __shared__ unsigned long long block_count;
    if (threadIdx.x == 0) block_count = 0;
    __syncthreads();

    unsigned long long local = 0;
    const size_t base_stride = (size_t)gridDim.x * blockDim.x;
    const size_t chunk = base_stride * ITEMS;
    // Striped layout: thread's global id is the base; item k is base + k*base_stride.
    // (base init must NOT include *ITEMS — that mixes the blocked convention with the
    // striped strides below and leaves most indices unvisited. Verified by
    // test_scan_coverage.cpp.)
    for (size_t base = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         base < n; base += chunk) {
        uint32_t reg[ITEMS];
        #pragma unroll
        for (int k = 0; k < ITEMS; ++k) {
            const size_t idx = base + (size_t)k * base_stride;
            reg[k] = (idx < n) ? data[idx] : 0u; // load all ITEMS first (in flight)
        }
        #pragma unroll
        for (int k = 0; k < ITEMS; ++k) {
            const size_t idx = base + (size_t)k * base_stride;
            if (idx < n) local += (reg[k] > threshold); // then compare
        }
    }
    atomicAdd(&block_count, local);
    __syncthreads();
    if (threadIdx.x == 0) atomicAdd(count, block_count);
}

/**
 * @brief GPU-3 device-resident scalar reduce. Run the (already cross-checked) predicate kernels over a
 * catalog column's VRAM bytes and return the SAME bit-encoding as matrix_cpu_reduce_pred / _all, so
 * CPUMockEngine::execute_query's DEVICE path == its CPU path. Forward-declared in compute_mock.cpp (which
 * is included before this header in the nvcc TU) and called from scan_tiered_column* when tier()==DEVICE.
 * Unfiltered (!has_filter) synthesizes an always-true predicate (GE min) to mirror matrix_cpu_reduce_all.
 * value_nulls (DM-3j/M1b, device ptr, nullable): skip rows where value_nulls[i]!=0 to match CPU nullable sentinels.
 * ponytail: an always-true pred drops NaN rows that reduce_all would count — fine for real numeric data
 * (no NaN in the cross-check); add dedicated unfiltered kernels only if NaN COUNT ever matters.
 * Precondition: d_data/value_nulls are device pointers; d_data readable for n uint32 elements (value_nulls n bytes when non-null).
 */
inline uint64_t matrix_gpu_reduce_dev_u32(const void* d_data, size_t n,
                                          MatrixPredicate pred, MatrixAggOp op, bool has_filter,
                                          const uint8_t* value_nulls,
                                          const uint32_t* excl, size_t excl_n,
                                          const uint8_t* d_tile_bm) {
    const MatrixCmp c = has_filter ? pred.cmp : MatrixCmp::GE;
    const uint32_t  a = has_filter ? pred.a   : 0u;            // GE 0 == every u32
    const uint32_t  b = has_filter ? pred.b   : 0u;
    const uint32_t* d = reinterpret_cast<const uint32_t*>(d_data);
    unsigned long long* d_out = nullptr; CUDA_CHECK(cudaMalloc(&d_out, sizeof(unsigned long long)));
    constexpr int TPB = 256, BLOCKS = 1024;
    if (op == AGG_SUM)      { CUDA_CHECK(cudaMemset(d_out, 0x00, sizeof(*d_out))); matrix_sum_kernel_pred_u32<<<BLOCKS, TPB>>>(d, n, c, a, b, d_out, value_nulls, excl, excl_n, d_tile_bm); }
    else if (op == AGG_MIN) { CUDA_CHECK(cudaMemset(d_out, 0xFF, sizeof(*d_out))); matrix_min_kernel_pred_u32<<<BLOCKS, TPB>>>(d, n, c, a, b, d_out, value_nulls, excl, excl_n, d_tile_bm); }
    else if (op == AGG_MAX) { CUDA_CHECK(cudaMemset(d_out, 0x00, sizeof(*d_out))); matrix_max_kernel_pred_u32<<<BLOCKS, TPB>>>(d, n, c, a, b, d_out, value_nulls, excl, excl_n, d_tile_bm); }
    else                    { CUDA_CHECK(cudaMemset(d_out, 0x00, sizeof(*d_out))); matrix_count_kernel_pred_u32<<<BLOCKS, TPB>>>(d, n, c, a, b, d_out, value_nulls, excl, excl_n, d_tile_bm); }
    CUDA_CHECK(cudaGetLastError());
    unsigned long long h = 0; CUDA_CHECK(cudaMemcpy(&h, d_out, sizeof(h), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_out));
    return h;
}
inline uint64_t matrix_gpu_reduce_dev_u32(const void* d_data, size_t n,
                                          MatrixPredicate pred, MatrixAggOp op, bool has_filter) {
    return matrix_gpu_reduce_dev_u32(d_data, n, pred, op, has_filter, nullptr, nullptr, 0, nullptr);
}
// Precondition: d_data/value_nulls are device pointers; d_data readable for n int64 elements (value_nulls n bytes when non-null).
inline int64_t matrix_gpu_reduce_dev_i64(const void* d_data, size_t n,
                                         MatrixPredicateI64 pred, MatrixAggOp op, bool has_filter,
                                         const uint8_t* value_nulls,
                                         const uint32_t* excl, size_t excl_n,
                                         const uint8_t* d_tile_bm) {
    const MatrixCmp  c = has_filter ? pred.cmp : MatrixCmp::GE;
    const long long  a = has_filter ? pred.a   : INT64_MIN;    // GE INT64_MIN == every i64
    const long long  b = has_filter ? pred.b   : 0;
    const long long* d = reinterpret_cast<const long long*>(d_data);
    long long* d_out = nullptr; CUDA_CHECK(cudaMalloc(&d_out, sizeof(long long)));
    long long init = (op == AGG_MIN) ? INT64_MAX : (op == AGG_MAX ? INT64_MIN : 0);   // sentinels aren't memset-able
    CUDA_CHECK(cudaMemcpy(d_out, &init, sizeof(init), cudaMemcpyHostToDevice));
    constexpr int TPB = 256, BLOCKS = 1024;
    if (op == AGG_SUM)      matrix_sum_kernel_pred_i64<<<BLOCKS, TPB>>>(d, n, c, a, b, d_out, value_nulls, excl, excl_n, d_tile_bm);
    else if (op == AGG_MIN) matrix_min_kernel_pred_i64<<<BLOCKS, TPB>>>(d, n, c, a, b, d_out, value_nulls, excl, excl_n, d_tile_bm);
    else if (op == AGG_MAX) matrix_max_kernel_pred_i64<<<BLOCKS, TPB>>>(d, n, c, a, b, d_out, value_nulls, excl, excl_n, d_tile_bm);
    else                    matrix_count_kernel_pred_i64<<<BLOCKS, TPB>>>(d, n, c, a, b, d_out, value_nulls, excl, excl_n, d_tile_bm);
    CUDA_CHECK(cudaGetLastError());
    long long h = 0; CUDA_CHECK(cudaMemcpy(&h, d_out, sizeof(h), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_out));
    return static_cast<int64_t>(h);
}
inline int64_t matrix_gpu_reduce_dev_i64(const void* d_data, size_t n,
                                         MatrixPredicateI64 pred, MatrixAggOp op, bool has_filter,
                                         const uint8_t* value_nulls) {
    return matrix_gpu_reduce_dev_i64(d_data, n, pred, op, has_filter, value_nulls, nullptr, 0, nullptr);
}
inline int64_t matrix_gpu_reduce_dev_i64(const void* d_data, size_t n,
                                         MatrixPredicateI64 pred, MatrixAggOp op, bool has_filter) {
    return matrix_gpu_reduce_dev_i64(d_data, n, pred, op, has_filter, nullptr, nullptr, 0, nullptr);
}
// Precondition: d_data/value_nulls are device pointers; d_data readable for n double elements (value_nulls n bytes when non-null).
inline double matrix_gpu_reduce_dev_f64(const void* d_data, size_t n,
                                        MatrixPredicateF64 pred, MatrixAggOp op, bool has_filter,
                                        const uint8_t* value_nulls,
                                        const uint32_t* excl, size_t excl_n,
                                        const uint8_t* d_tile_bm) {
    const double inf = std::numeric_limits<double>::infinity();
    const MatrixCmp c = has_filter ? pred.cmp : MatrixCmp::GE;
    const double    a = has_filter ? pred.a   : -inf;          // GE -inf == every non-NaN f64
    const double    b = has_filter ? pred.b   : 0.0;
    const double*   d = reinterpret_cast<const double*>(d_data);
    double* d_out = nullptr; CUDA_CHECK(cudaMalloc(&d_out, sizeof(double)));
    double init = (op == AGG_MIN) ? inf : (op == AGG_MAX ? -inf : 0.0);
    CUDA_CHECK(cudaMemcpy(d_out, &init, sizeof(init), cudaMemcpyHostToDevice));
    constexpr int TPB = 256, BLOCKS = 1024;
    if (op == AGG_SUM)      matrix_sum_kernel_pred_f64<<<BLOCKS, TPB>>>(d, n, c, a, b, d_out, value_nulls, excl, excl_n, d_tile_bm);
    else if (op == AGG_MIN) matrix_min_kernel_pred_f64<<<BLOCKS, TPB>>>(d, n, c, a, b, d_out, value_nulls, excl, excl_n, d_tile_bm);
    else if (op == AGG_MAX) matrix_max_kernel_pred_f64<<<BLOCKS, TPB>>>(d, n, c, a, b, d_out, value_nulls, excl, excl_n, d_tile_bm);
    else                    matrix_count_kernel_pred_f64<<<BLOCKS, TPB>>>(d, n, c, a, b, d_out, value_nulls, excl, excl_n, d_tile_bm);
    CUDA_CHECK(cudaGetLastError());
    double h = 0; CUDA_CHECK(cudaMemcpy(&h, d_out, sizeof(h), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_out));
    return h;
}
inline double matrix_gpu_reduce_dev_f64(const void* d_data, size_t n,
                                        MatrixPredicateF64 pred, MatrixAggOp op, bool has_filter,
                                        const uint8_t* value_nulls) {
    return matrix_gpu_reduce_dev_f64(d_data, n, pred, op, has_filter, value_nulls, nullptr, 0, nullptr);
}
inline double matrix_gpu_reduce_dev_f64(const void* d_data, size_t n,
                                        MatrixPredicateF64 pred, MatrixAggOp op, bool has_filter) {
    return matrix_gpu_reduce_dev_f64(d_data, n, pred, op, has_filter, nullptr, nullptr, 0, nullptr);
}

/**
 * @brief GPU-3 (grouped) device-resident GROUP BY. Run the grouped kernels over key+value VRAM bytes and
 * write num_groups results into out_host with the SAME per-group encoding/sentinels as
 * matrix_cpu_group_reduce(_pred), so CPUMockEngine's grouped DEVICE path is bit-identical to its CPU path.
 * Forward-declared in compute_mock.cpp; u32 key+value. value_nulls (device ptr, nullable) skips NULL rows.
 * excl/excl_n/tile_bm (HTAP delta merge on DEVICE): exclusion list + dirty-tile bitmap for base scan.
 * Precondition: keys_dev/vals_dev/value_nulls are device pointers; keys/vals readable for n elements (value_nulls n bytes when non-null); out_host has num_groups entries.
 */
inline void matrix_gpu_group_reduce_dev(const void* keys_dev, const void* vals_dev, size_t n,
                                        uint32_t num_groups, MatrixAggOp op, MatrixPredicate pred,
                                        bool has_filter, uint64_t* out_host, const uint8_t* value_nulls /*=nullptr*/,
                                        const uint32_t* excl /*=nullptr*/, size_t excl_n /*=0*/, const uint8_t* tile_bm /*=nullptr*/) {
    const uint32_t* dk = reinterpret_cast<const uint32_t*>(keys_dev);
    const uint32_t* dv = reinterpret_cast<const uint32_t*>(vals_dev);
    unsigned long long* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)num_groups * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemset(d_out, (op == AGG_MIN) ? 0xFF : 0x00, (size_t)num_groups * sizeof(unsigned long long))); // MIN -> ULLONG_MAX
    constexpr int TPB = 256, BLOCKS = 1024;
    if (has_filter) {
        const MatrixCmp c = pred.cmp; const uint32_t a = pred.a, b = pred.b;
        if (op == AGG_SUM)      matrix_group_sum_kernel_pred<<<BLOCKS, TPB>>>(dk, dv, n, num_groups, c, a, b, d_out, value_nulls, excl, excl_n, tile_bm);
        else if (op == AGG_MIN) matrix_group_min_kernel_pred<<<BLOCKS, TPB>>>(dk, dv, n, num_groups, c, a, b, d_out, value_nulls, excl, excl_n, tile_bm);
        else if (op == AGG_MAX) matrix_group_max_kernel_pred<<<BLOCKS, TPB>>>(dk, dv, n, num_groups, c, a, b, d_out, value_nulls, excl, excl_n, tile_bm);
        else                    matrix_group_count_kernel_pred<<<BLOCKS, TPB>>>(dk, dv, n, num_groups, c, a, b, d_out, value_nulls, excl, excl_n, tile_bm);
    } else {
        if (op == AGG_SUM)      matrix_group_sum_kernel<<<BLOCKS, TPB>>>(dk, dv, n, num_groups, d_out, value_nulls, excl, excl_n, tile_bm);
        else if (op == AGG_MIN) matrix_group_min_kernel<<<BLOCKS, TPB>>>(dk, dv, n, num_groups, d_out, value_nulls, excl, excl_n, tile_bm);
        else if (op == AGG_MAX) matrix_group_max_kernel<<<BLOCKS, TPB>>>(dk, dv, n, num_groups, d_out, value_nulls, excl, excl_n, tile_bm);
        else                    matrix_group_count_kernel<<<BLOCKS, TPB>>>(dk, n, num_groups, d_out, value_nulls, excl, excl_n, tile_bm);   // unfiltered COUNT: keys only
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(out_host, d_out, (size_t)num_groups * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_out));
}
// (2-arg/3-arg-tail overloads removed: the 11-param form above has defaults for excl/excl_n/tile_bm
// and value_nulls is already defaulted via the 9+default pattern; keep a single overload to avoid ambiguity.)

// === Typed (int64/double) grouped kernels — GROUP BY a u32 key over an i64/f64 value, predicate-gated on
// the VALUE (unfiltered = an all-match predicate synthesized by the wrapper). Per-group atomics reuse the
// verified GPU-5 typed atomics; out[] carries the same int64/double bit-pattern per group as the CPU
// matrix_cpu_group_reduce_{i64,f64}. value_nulls (DM-3j/M1b): skip rows where value_nulls[i]!=0. ===
__global__ void matrix_group_count_kernel_i64(const uint32_t* keys, const long long* vals, size_t n, uint32_t num_groups, MatrixCmp c, long long a, long long b, long long* out, const uint8_t* value_nulls = nullptr) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x*blockDim.x+threadIdx.x; i < n; i += stride) {
        const uint32_t k = keys[i]; if (k < num_groups && (!value_nulls || !value_nulls[i]) && matrix_pred_match_i64_dev(vals[i], c, a, b)) atomicAdd((unsigned long long*)&out[k], 1ull);
    }
}
__global__ void matrix_group_sum_kernel_i64(const uint32_t* keys, const long long* vals, size_t n, uint32_t num_groups, MatrixCmp c, long long a, long long b, long long* out, const uint8_t* value_nulls = nullptr) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x*blockDim.x+threadIdx.x; i < n; i += stride) {
        const uint32_t k = keys[i]; if (k < num_groups && (!value_nulls || !value_nulls[i]) && matrix_pred_match_i64_dev(vals[i], c, a, b)) atomicAdd((unsigned long long*)&out[k], (unsigned long long)vals[i]);
    }
}
__global__ void matrix_group_min_kernel_i64(const uint32_t* keys, const long long* vals, size_t n, uint32_t num_groups, MatrixCmp c, long long a, long long b, long long* out, const uint8_t* value_nulls = nullptr) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x*blockDim.x+threadIdx.x; i < n; i += stride) {
        const uint32_t k = keys[i]; if (k < num_groups && (!value_nulls || !value_nulls[i]) && matrix_pred_match_i64_dev(vals[i], c, a, b)) atomicMin(&out[k], vals[i]);
    }
}
__global__ void matrix_group_max_kernel_i64(const uint32_t* keys, const long long* vals, size_t n, uint32_t num_groups, MatrixCmp c, long long a, long long b, long long* out, const uint8_t* value_nulls = nullptr) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x*blockDim.x+threadIdx.x; i < n; i += stride) {
        const uint32_t k = keys[i]; if (k < num_groups && (!value_nulls || !value_nulls[i]) && matrix_pred_match_i64_dev(vals[i], c, a, b)) atomicMax(&out[k], vals[i]);
    }
}
__global__ void matrix_group_count_kernel_f64(const uint32_t* keys, const double* vals, size_t n, uint32_t num_groups, MatrixCmp c, double a, double b, double* out, const uint8_t* value_nulls = nullptr) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x*blockDim.x+threadIdx.x; i < n; i += stride) {
        const uint32_t k = keys[i]; if (k < num_groups && (!value_nulls || !value_nulls[i]) && matrix_pred_match_f64_dev(vals[i], c, a, b)) atomicAdd(&out[k], 1.0);
    }
}
__global__ void matrix_group_sum_kernel_f64(const uint32_t* keys, const double* vals, size_t n, uint32_t num_groups, MatrixCmp c, double a, double b, double* out, const uint8_t* value_nulls = nullptr) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x*blockDim.x+threadIdx.x; i < n; i += stride) {
        const uint32_t k = keys[i]; if (k < num_groups && (!value_nulls || !value_nulls[i]) && matrix_pred_match_f64_dev(vals[i], c, a, b)) atomicAdd(&out[k], vals[i]);
    }
}
__global__ void matrix_group_min_kernel_f64(const uint32_t* keys, const double* vals, size_t n, uint32_t num_groups, MatrixCmp c, double a, double b, double* out, const uint8_t* value_nulls = nullptr) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x*blockDim.x+threadIdx.x; i < n; i += stride) {
        const uint32_t k = keys[i]; if (k < num_groups && (!value_nulls || !value_nulls[i]) && matrix_pred_match_f64_dev(vals[i], c, a, b)) atomicMinDouble(&out[k], vals[i]);
    }
}
__global__ void matrix_group_max_kernel_f64(const uint32_t* keys, const double* vals, size_t n, uint32_t num_groups, MatrixCmp c, double a, double b, double* out, const uint8_t* value_nulls = nullptr) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x*blockDim.x+threadIdx.x; i < n; i += stride) {
        const uint32_t k = keys[i]; if (k < num_groups && (!value_nulls || !value_nulls[i]) && matrix_pred_match_f64_dev(vals[i], c, a, b)) atomicMaxDouble(&out[k], vals[i]);
    }
}

// Typed grouped wrappers: same per-group encoding as matrix_cpu_group_reduce_{i64,f64} (int64/double bits).
// Sentinels (MIN INT64_MAX/+inf, MAX INT64_MIN/-inf, SUM/COUNT 0) aren't byte-fillable, so init via memcpy.
// Unfiltered synthesizes an all-match predicate (GE min) to mirror the unfiltered CPU reducer.
// Precondition: keys_dev/vals_dev/value_nulls are device pointers; keys/vals readable for n elements (value_nulls n bytes when non-null); out_host has num_groups entries.
inline void matrix_gpu_group_reduce_dev_i64(const void* keys_dev, const void* vals_dev, size_t n,
                                            uint32_t num_groups, MatrixAggOp op, MatrixPredicateI64 pred,
                                            bool has_filter, uint64_t* out_host, const uint8_t* value_nulls) {
    const uint32_t*  dk = reinterpret_cast<const uint32_t*>(keys_dev);
    const long long* dv = reinterpret_cast<const long long*>(vals_dev);
    long long* d_out = nullptr; CUDA_CHECK(cudaMalloc(&d_out, (size_t)num_groups * sizeof(long long)));
    std::vector<long long> init(num_groups, (op == AGG_MIN) ? INT64_MAX : (op == AGG_MAX ? INT64_MIN : 0));
    CUDA_CHECK(cudaMemcpy(d_out, init.data(), (size_t)num_groups * sizeof(long long), cudaMemcpyHostToDevice));
    const MatrixCmp  c = has_filter ? pred.cmp : MatrixCmp::GE;
    const long long  a = has_filter ? pred.a   : INT64_MIN;
    const long long  b = has_filter ? pred.b   : 0;
    constexpr int TPB = 256, BLOCKS = 1024;
    if (op == AGG_SUM)      matrix_group_sum_kernel_i64<<<BLOCKS, TPB>>>(dk, dv, n, num_groups, c, a, b, d_out, value_nulls);
    else if (op == AGG_MIN) matrix_group_min_kernel_i64<<<BLOCKS, TPB>>>(dk, dv, n, num_groups, c, a, b, d_out, value_nulls);
    else if (op == AGG_MAX) matrix_group_max_kernel_i64<<<BLOCKS, TPB>>>(dk, dv, n, num_groups, c, a, b, d_out, value_nulls);
    else                    matrix_group_count_kernel_i64<<<BLOCKS, TPB>>>(dk, dv, n, num_groups, c, a, b, d_out, value_nulls);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(out_host, d_out, (size_t)num_groups * sizeof(long long), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_out));
}
inline void matrix_gpu_group_reduce_dev_i64(const void* keys_dev, const void* vals_dev, size_t n,
                                            uint32_t num_groups, MatrixAggOp op, MatrixPredicateI64 pred,
                                            bool has_filter, uint64_t* out_host) {
    matrix_gpu_group_reduce_dev_i64(keys_dev, vals_dev, n, num_groups, op, pred, has_filter, out_host, nullptr);
}
// Precondition: keys_dev/vals_dev are device buffers of n elements; out_host has num_groups entries; value_nulls is device n-byte mask or nullptr.
inline void matrix_gpu_group_reduce_dev_f64(const void* keys_dev, const void* vals_dev, size_t n,
                                            uint32_t num_groups, MatrixAggOp op, MatrixPredicateF64 pred,
                                            bool has_filter, uint64_t* out_host, const uint8_t* value_nulls) {
    const uint32_t* dk = reinterpret_cast<const uint32_t*>(keys_dev);
    const double*   dv = reinterpret_cast<const double*>(vals_dev);
    const double inf = std::numeric_limits<double>::infinity();
    double* d_out = nullptr; CUDA_CHECK(cudaMalloc(&d_out, (size_t)num_groups * sizeof(double)));
    std::vector<double> init(num_groups, (op == AGG_MIN) ? inf : (op == AGG_MAX ? -inf : 0.0));
    CUDA_CHECK(cudaMemcpy(d_out, init.data(), (size_t)num_groups * sizeof(double), cudaMemcpyHostToDevice));
    const MatrixCmp c = has_filter ? pred.cmp : MatrixCmp::GE;
    const double    a = has_filter ? pred.a   : -inf;
    const double    b = has_filter ? pred.b   : 0.0;
    constexpr int TPB = 256, BLOCKS = 1024;
    if (op == AGG_SUM)      matrix_group_sum_kernel_f64<<<BLOCKS, TPB>>>(dk, dv, n, num_groups, c, a, b, d_out, value_nulls);
    else if (op == AGG_MIN) matrix_group_min_kernel_f64<<<BLOCKS, TPB>>>(dk, dv, n, num_groups, c, a, b, d_out, value_nulls);
    else if (op == AGG_MAX) matrix_group_max_kernel_f64<<<BLOCKS, TPB>>>(dk, dv, n, num_groups, c, a, b, d_out, value_nulls);
    else                    matrix_group_count_kernel_f64<<<BLOCKS, TPB>>>(dk, dv, n, num_groups, c, a, b, d_out, value_nulls);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(out_host, d_out, (size_t)num_groups * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_out));
}
inline void matrix_gpu_group_reduce_dev_f64(const void* keys_dev, const void* vals_dev, size_t n,
                                            uint32_t num_groups, MatrixAggOp op, MatrixPredicateF64 pred,
                                            bool has_filter, uint64_t* out_host) {
    matrix_gpu_group_reduce_dev_f64(keys_dev, vals_dev, n, num_groups, op, pred, has_filter, out_host, nullptr);
}

__device__ __forceinline__ bool matrix_vec_hit_better_dev(float sa, uint32_t ia, float sb, uint32_t ib) {
    if (sa != sb) return sa > sb;
    return ia < ib;
}

// === GPU vector top-k (fused scan + predicate + dot + topk). ADDITIVE. ===
// Per-thread keeps local top-K (K<=32). Block merges into shared top-K, then pushes to global candidates via atomics.
// Deadlock-free merge: staged publish to shared tmp + single-thread (threadIdx.x==0) merge, no spinlock.
// Bounded global writes: atomicAdd(out_n) gated by cand_cap.
__device__ inline bool m10_eval_and(const uint32_t* row_vals, const M10Filter* fs, int M){ if (M > 4) return false; for(int i=0;i<M;++i){ if (fs[i].col >= 4u) return false; uint32_t v=row_vals[fs[i].col]; if(fs[i].kind==M10Filter::EQ){ if(v!=fs[i].lo) return false; } else if(fs[i].kind==M10Filter::LE){ if(v>fs[i].hi) return false; } else { if(v<fs[i].lo||v>fs[i].hi) return false; } } return true; }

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
    const uint32_t* const* d_fcols_or_null, const M10Filter* d_fs_or_null, int fM,
    size_t nrows, size_t dim, int k, bool cosine,
    uint32_t* out_row_ids, float* out_scores, unsigned* out_n, unsigned cand_cap)
{
    const int KMAX = 128;
    if (fM > 4) return;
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
            uint32_t rv[4];
            int mm = fM > 4 ? 4 : fM;
            for (int m = 0; m < mm; ++m) rv[m] = d_fcols_or_null[m][i];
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
    const uint32_t* const* d_fcols_or_null, const M10Filter* d_fs_or_null, int fM,
    size_t nrows, size_t dim, int k, bool cosine,
    uint32_t* out_row_ids, float* out_scores, unsigned* out_n, unsigned cand_cap)
{
    const int KMAX = 128;
    if (fM > 4) return;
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
            uint32_t rv[4];
            int mm = fM > 4 ? 4 : fM;
            for (int m = 0; m < mm; ++m) rv[m] = d_fcols_or_null[m][i];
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
    const uint32_t* const* d_fcols_or_null, const M10Filter* d_fs_or_null, int fM,
    size_t nrows, size_t dim, int k, bool cosine,
    uint32_t* out_row_ids, float* out_scores, unsigned* out_n, unsigned cand_cap)
{
    const int KMAX = 128;
    if (fM > 4) return;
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
            uint32_t rv[4];
            int mm = fM > 4 ? 4 : fM;
            for (int m = 0; m < mm; ++m) rv[m] = d_fcols_or_null[m][i];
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


__global__ void matrix_vector_topk_kernel_fp16_fused_ivf(
    const __half* d_vecs, const float* d_query, const int* d_mask_or_null,
    const uint32_t* const* d_fcols_or_null, const M10Filter* d_fs_or_null, int fM,
    size_t nrows, size_t dim, int k, bool cosine,
    uint32_t* out_row_ids, float* out_scores, unsigned* out_n, unsigned cand_cap,
    const uint8_t* d_cluster_ok)
{
    const int KMAX = 128;
    if (fM > 4) return;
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
            uint32_t rv[4];
            int mm = fM > 4 ? 4 : fM;
            for (int m = 0; m < mm; ++m) rv[m] = d_fcols_or_null[m][i];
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


__global__ void matrix_vector_topk_kernel_int8_fused_ivf(
    const signed char* d_vecs, const float* d_scales, float global_scale, const float* d_query, const int* d_mask_or_null,
    const uint32_t* const* d_fcols_or_null, const M10Filter* d_fs_or_null, int fM,
    size_t nrows, size_t dim, int k, bool cosine,
    uint32_t* out_row_ids, float* out_scores, unsigned* out_n, unsigned cand_cap,
    const uint8_t* d_cluster_ok)
{
    const int KMAX = 128;
    if (fM > 4) return;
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
            uint32_t rv[4];
            int mm = fM > 4 ? 4 : fM;
            for (int m = 0; m < mm; ++m) rv[m] = d_fcols_or_null[m][i];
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
                                       const uint32_t* const* h_fcols_or_null,
                                       const M10Filter* h_fs_or_null, int fM,
                                       const float* d_query,
                                       int k, bool cosine,
                                       uint32_t* d_out_ids, float* d_out_scores, unsigned* d_out_n) {
    assert(fM <= 4);
    if (k <= 0 || nrows == 0 || dim == 0) {
        if (d_out_n) { unsigned z = 0; CUDA_CHECK(cudaMemcpy(d_out_n, &z, sizeof(z), cudaMemcpyHostToDevice)); }
        return;
    }
    if (k > 128) k = 128;
    if (fM > 4) fM = 4;
    if (fM < 0) fM = 0;
    CUDA_CHECK(cudaMemset(d_out_n, 0, sizeof(unsigned)));

    M10Filter* d_fs = nullptr;
    if (h_fs_or_null && fM > 0) {
        cudaMalloc((void**)&d_fs, (size_t)fM * sizeof(M10Filter));
        cudaMemcpy(d_fs, h_fs_or_null, (size_t)fM * sizeof(M10Filter), cudaMemcpyHostToDevice);
    }
    uint32_t** d_farr = nullptr;
    std::vector<uint32_t*> d_cols;
    if (h_fcols_or_null && fM > 0) {
        cudaMalloc((void**)&d_farr, (size_t)fM * sizeof(uint32_t*));
        for (int m = 0; m < fM; ++m) {
            uint32_t* dc = nullptr;
            cudaMalloc((void**)&dc, (size_t)nrows * sizeof(uint32_t));
            cudaMemcpy(dc, h_fcols_or_null[m], (size_t)nrows * sizeof(uint32_t), cudaMemcpyHostToDevice);
            d_cols.push_back(dc);
            cudaMemcpy(&d_farr[m], &dc, sizeof(uint32_t*), cudaMemcpyHostToDevice);
        }
    }

    constexpr int TPB = 256;
    const int blocks = (int)((nrows + TPB - 1) / TPB);
    const int grid = blocks < 1024 ? blocks : 1024;
    const unsigned int cand_cap = (unsigned int)((size_t)grid * (size_t)k);
    matrix_vector_topk_kernel_mand<<<grid, TPB>>>(d_vec, d_query, nullptr,
                                             (const uint32_t* const*)d_farr, d_fs, fM,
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
                                       const uint32_t* const* d_fcols,
                                       const M10Filter* d_fs, int fM,
                                       const float* d_query,
                                       int k, bool cosine,
                                       uint32_t* d_out_ids, float* d_out_scores, unsigned* d_out_n,
                                       const int* d_mask_or_null = nullptr) {
    assert(fM <= 4);
    if (k <= 0 || nrows == 0 || dim == 0) {
        if (d_out_n) { unsigned z = 0; if (cudaMemcpy(d_out_n, &z, sizeof(z), cudaMemcpyHostToDevice) != cudaSuccess) return false; }
        return true;
    }
    if (k > 128) k = 128;
    if (fM > 4) fM = 4;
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


__host__ inline void matrix_gpu_vector_topk_dev_fp16(const __half* d_vecs, const float* d_query, const int* d_mask_or_null, int N, int D, int K, VectorTopKHit* out, int* out_n, const uint32_t* const* h_fcols_or_null=nullptr, const M10Filter* h_fs_or_null=nullptr, int fM=0, size_t cap_out=0) {
    if (out_n) *out_n = 0;
    if (N <= 0 || D <= 0 || K <= 0) return;
    if (K > 128) K = 128;
    if (fM > 4) fM = 4;
    if (fM < 0) fM = 0;

    M10Filter* d_fs = nullptr;
    if (h_fs_or_null && fM > 0) {
        cudaMalloc((void**)&d_fs, (size_t)fM * sizeof(M10Filter));
        cudaMemcpy(d_fs, h_fs_or_null, (size_t)fM * sizeof(M10Filter), cudaMemcpyHostToDevice);
    }
    uint32_t** d_farr = nullptr;
    std::vector<uint32_t*> d_cols;
    if (h_fcols_or_null && fM > 0) {
        cudaMalloc((void**)&d_farr, (size_t)fM * sizeof(uint32_t*));
        for (int m = 0; m < fM; ++m) {
            uint32_t* dc = nullptr;
            cudaMalloc((void**)&dc, (size_t)N * sizeof(uint32_t));
            cudaMemcpy(dc, h_fcols_or_null[m], (size_t)N * sizeof(uint32_t), cudaMemcpyHostToDevice);
            d_cols.push_back(dc);
            cudaMemcpy(&d_farr[m], &dc, sizeof(uint32_t*), cudaMemcpyHostToDevice);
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
        (const uint32_t* const*)d_farr, d_fs, fM, (size_t)N, (size_t)D, K, false,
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
__host__ inline bool matrix_gpu_vector_topk_dev_fp16_devfilt(const __half* d_vecs, const float* d_query, const int* d_mask_or_null, const uint32_t* const* d_fcols, const M10Filter* d_fs, int fM, size_t N, size_t D, int K, VectorTopKHit* out, int* out_n, uint32_t* d_out_ids_pre=nullptr, float* d_out_scores_pre=nullptr, unsigned* d_out_n_pre=nullptr, bool download=true, size_t cap_out=0) {
    if (N <= 0 || D <= 0 || K <= 0) { if (out_n) *out_n = 0; return true; }
    if (K > 128) K = 128;
    if (fM > 4) fM = 4;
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

__host__ inline void matrix_gpu_vector_topk_dev_int8(const int8_t* d_vecs, const float* d_scales, float global_scale, const float* d_query, const int* d_mask_or_null, int N, int D, int K, VectorTopKHit* out, int* out_n, const uint32_t* const* h_fcols_or_null=nullptr, const M10Filter* h_fs_or_null=nullptr, int fM=0, size_t cap_out=0) {
    if (out_n) *out_n = 0;
    if (N <= 0 || D <= 0 || K <= 0) return;
    if (K > 128) K = 128;
    if (fM > 4) fM = 4;
    if (fM < 0) fM = 0;

    M10Filter* d_fs = nullptr;
    if (h_fs_or_null && fM > 0) {
        cudaMalloc((void**)&d_fs, (size_t)fM * sizeof(M10Filter));
        cudaMemcpy(d_fs, h_fs_or_null, (size_t)fM * sizeof(M10Filter), cudaMemcpyHostToDevice);
    }
    uint32_t** d_farr = nullptr;
    std::vector<uint32_t*> d_cols;
    if (h_fcols_or_null && fM > 0) {
        cudaMalloc((void**)&d_farr, (size_t)fM * sizeof(uint32_t*));
        for (int m = 0; m < fM; ++m) {
            uint32_t* dc = nullptr;
            cudaMalloc((void**)&dc, (size_t)N * sizeof(uint32_t));
            cudaMemcpy(dc, h_fcols_or_null[m], (size_t)N * sizeof(uint32_t), cudaMemcpyHostToDevice);
            d_cols.push_back(dc);
            cudaMemcpy(&d_farr[m], &dc, sizeof(uint32_t*), cudaMemcpyHostToDevice);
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
        (const uint32_t* const*)d_farr, d_fs, fM, (size_t)N, (size_t)D, K, false,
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
__host__ inline bool matrix_gpu_vector_topk_dev_int8_devfilt(const int8_t* d_vecs, const float* d_scales, float global_scale, const float* d_query, const int* d_mask_or_null, const uint32_t* const* d_fcols, const M10Filter* d_fs, int fM, size_t N, size_t D, int K, VectorTopKHit* out, int* out_n, uint32_t* d_out_ids_pre=nullptr, float* d_out_scores_pre=nullptr, unsigned* d_out_n_pre=nullptr, bool download=true, size_t cap_out=0) {
    if (N <= 0 || D <= 0 || K <= 0) { if (out_n) *out_n = 0; return true; }
    if (K > 128) K = 128;
    if (fM > 4) fM = 4;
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

__host__ inline void matrix_gpu_vector_topk_dev_fp16_ivf(const __half* d_vecs, const float* d_query, const int* d_mask_or_null, const uint32_t* const* d_fcols, const M10Filter* d_fs, int fM, size_t N, size_t D, int K, VectorTopKHit* out, int* out_n, uint32_t* d_out_ids_pre=nullptr, float* d_out_scores_pre=nullptr, unsigned* d_out_n_pre=nullptr, bool download=true, size_t cap_out=0, const uint8_t* d_cluster_ok=nullptr) {
    if (out_n) *out_n = 0;
    if (N <= 0 || D <= 0 || K <= 0) return;
    if (K > 128) K = 128;
    if (fM > 4) fM = 4;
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

__host__ inline void matrix_gpu_vector_topk_dev_int8_ivf(const int8_t* d_vecs, const float* d_scales, float global_scale, const float* d_query, const int* d_mask_or_null, const uint32_t* const* d_fcols, const M10Filter* d_fs, int fM, size_t N, size_t D, int K, VectorTopKHit* out, int* out_n, uint32_t* d_out_ids_pre=nullptr, float* d_out_scores_pre=nullptr, unsigned* d_out_n_pre=nullptr, bool download=true, size_t cap_out=0, const uint8_t* d_cluster_ok=nullptr) {
    if (out_n) *out_n = 0;
    if (N <= 0 || D <= 0 || K <= 0) return;
    if (K > 128) K = 128;
    if (fM > 4) fM = 4;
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
    const uint32_t* const* d_fcols_or_null, const M10Filter* d_fs_or_null, int fM,
    size_t nrows, size_t dim, int k, bool cosine,
    uint32_t* out_row_ids, float* out_scores, unsigned* out_n, unsigned cand_cap,
    const uint32_t* d_probe_clusters, int nprobe, const uint32_t* d_ivf_off, const uint32_t* d_ivf_ids)
{
    const int KMAX = 128;
    if (fM > 4) return;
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

    const bool use_u4 = ((dim & 7u) == 0) && ((((uintptr_t)d_vecs) & 15u) == 0);
    const int slice = warp * 128;

    for (size_t cid = global_warp; ; cid += total_warps) {
        uint32_t row = 0xFFFFFFFFu;
        if (use_shared_c) {
            size_t acc = 0;
            int pi_found = -1;
            for (int pi = 0; pi < nprobe; ++pi) {
                const uint32_t cntp = s_cprefix[pi];
                if (cid < acc + (size_t)cntp) {
                    const uint32_t local = (uint32_t)(cid - acc);
                    row = d_ivf_ids[s_cstart[pi] + local];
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
            row = d_ivf_ids[start + local];
        }
        if (row >= (uint32_t)nrows) continue;

        bool pass = true;
        if (d_mask_or_null && !d_mask_or_null[row]) pass = false;
        if (pass && d_fs_or_null && fM > 0) {
            uint32_t rv[4];
            const int mm = fM > 4 ? 4 : fM;
            for (int m = 0; m < mm; ++m) rv[m] = d_fcols_or_null[m][row];
            if (!m10_eval_and(rv, d_fs_or_null, fM)) pass = false;
        }
        if (!pass) continue;

        const __half* hrow = d_vecs + (size_t)row * dim;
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
    const uint32_t* const* d_fcols_or_null, const M10Filter* d_fs_or_null, int fM,
    size_t nrows, size_t dim, int k, bool cosine,
    uint32_t* out_row_ids, float* out_scores, unsigned* out_n, unsigned cand_cap,
    const uint32_t* d_probe_clusters, int nprobe, const uint32_t* d_ivf_off, const uint32_t* d_ivf_ids)
{
    const int KMAX = 128;
    if (fM > 4) return;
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

    const bool use_u4 = ((dim & 15u) == 0) && ((((uintptr_t)d_vecs) & 15u) == 0);
    const int slice = warp * 128;

    for (size_t cid = global_warp; ; cid += total_warps) {
        uint32_t row = 0xFFFFFFFFu;
        if (use_shared_c) {
            size_t acc = 0;
            int pi_found = -1;
            for (int pi = 0; pi < nprobe; ++pi) {
                const uint32_t cntp = s_cprefix[pi];
                if (cid < acc + (size_t)cntp) {
                    const uint32_t local = (uint32_t)(cid - acc);
                    row = d_ivf_ids[s_cstart[pi] + local];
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
            row = d_ivf_ids[start + local];
        }
        if (row >= (uint32_t)nrows) continue;

        bool pass = true;
        if (d_mask_or_null && !d_mask_or_null[row]) pass = false;
        if (pass && d_fs_or_null && fM > 0) {
            uint32_t rv[4];
            const int mm = fM > 4 ? 4 : fM;
            for (int m = 0; m < mm; ++m) rv[m] = d_fcols_or_null[m][row];
            if (!m10_eval_and(rv, d_fs_or_null, fM)) pass = false;
        }
        if (!pass) continue;

        float scale_row = global_scale;
        if (d_scales) { float s = d_scales[row]; if (s != 0.0f) scale_row = s; }

        const signed char* irow = d_vecs + (size_t)row * dim;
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

__host__ inline bool matrix_gpu_vector_topk_dev_fp16_clist(const __half* d_vecs, const float* d_query, const int* d_mask_or_null, const uint32_t* const* d_fcols, const M10Filter* d_fs, int fM, size_t N, size_t D, int K, VectorTopKHit* out, int* out_n, uint32_t* d_out_ids_pre=nullptr, float* d_out_scores_pre=nullptr, unsigned* d_out_n_pre=nullptr, bool download=true, size_t cap_out=0, const uint32_t* d_probe_clusters=nullptr, int nprobe=0, const uint32_t* d_ivf_off=nullptr, const uint32_t* d_ivf_ids=nullptr) {
    if (N <= 0 || D <= 0 || K <= 0) { if (out_n) *out_n = 0; return true; }
    if (K > 128) K = 128;
    if (fM > 4) fM = 4;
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
        d_probe_clusters, nprobe, d_ivf_off, d_ivf_ids);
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

__host__ inline bool matrix_gpu_vector_topk_dev_int8_clist(const int8_t* d_vecs, const float* d_scales, float global_scale, const float* d_query, const int* d_mask_or_null, const uint32_t* const* d_fcols, const M10Filter* d_fs, int fM, size_t N, size_t D, int K, VectorTopKHit* out, int* out_n, uint32_t* d_out_ids_pre=nullptr, float* d_out_scores_pre=nullptr, unsigned* d_out_n_pre=nullptr, bool download=true, size_t cap_out=0, const uint32_t* d_probe_clusters=nullptr, int nprobe=0, const uint32_t* d_ivf_off=nullptr, const uint32_t* d_ivf_ids=nullptr) {
    if (N <= 0 || D <= 0 || K <= 0) { if (out_n) *out_n = 0; return true; }
    if (K > 128) K = 128;
    if (fM > 4) fM = 4;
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
        d_probe_clusters, nprobe, d_ivf_off, d_ivf_ids);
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
class CUDAGPUEngine : public ComputeInterface {
public:
    explicit CUDAGPUEngine(size_t /*worker_count*/ = 0)
        : h_binned_(MATRIX_BATCH_MAX) {
        int device_count = 0;
        CUDA_CHECK(cudaGetDeviceCount(&device_count));
        if (device_count == 0) {
            std::fprintf(stderr, "CUDAGPUEngine: no CUDA device found.\n");
            std::abort();
        }
        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

        CUDA_CHECK(cudaMalloc(&d_store_, MATRIX_STORE_SLOTS * sizeof(uint64_t)));
        CUDA_CHECK(cudaMemset(d_store_, 0, MATRIX_STORE_SLOTS * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_binned_, MATRIX_BATCH_MAX * sizeof(DatabaseQuery)));
        CUDA_CHECK(cudaMalloc(&d_offsets_, (MATRIX_PAGE_COUNT + 1) * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_reads_, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMalloc(&d_writes_, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMemset(d_reads_, 0, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMemset(d_writes_, 0, sizeof(unsigned long long)));

        // Resident analytical column (value[i]=i), filled once, scanned in place by
        // OP_SCAN. This is the GPU-DB's actual data — never shipped per query.
        CUDA_CHECK(cudaMalloc(&d_scan_col_, MATRIX_SCAN_COLUMN_SIZE * sizeof(uint32_t)));
        {
            std::vector<uint32_t> h(MATRIX_SCAN_COLUMN_SIZE);
            for (size_t i = 0; i < MATRIX_SCAN_COLUMN_SIZE; ++i) h[i] = static_cast<uint32_t>(i);
            CUDA_CHECK(cudaMemcpy(d_scan_col_, h.data(),
                                  MATRIX_SCAN_COLUMN_SIZE * sizeof(uint32_t),
                                  cudaMemcpyHostToDevice));
        }
        CUDA_CHECK(cudaMalloc(&d_scan_count_, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMemset(d_scan_count_, 0, sizeof(unsigned long long)));

        offsets_.resize(MATRIX_PAGE_COUNT + 1);

        // ponytail: single stream. Hyper-Q multi-stream is the throughput upgrade.
        CUDA_CHECK(cudaStreamCreate(&stream_));
        // Dedicated stream for scans so they overlap point-op work and don't serialize
        // behind it (the HTAP separation, GPU side).
        CUDA_CHECK(cudaStreamCreate(&scan_stream_));
        // Reused events to time just the scan kernel (per-scan create/destroy would
        // itself add overhead and pollute the measurement).
        CUDA_CHECK(cudaEventCreate(&scan_k0_));
        CUDA_CHECK(cudaEventCreate(&scan_k1_));
        std::printf("CUDAGPUEngine initialized on '%s' (%d SMs, page-ownership, %zu pages).\n",
                    prop.name, prop.multiProcessorCount, MATRIX_PAGE_COUNT);
    }

    ~CUDAGPUEngine() override {
        cudaFree(d_store_);
        cudaFree(d_binned_);
        cudaFree(d_offsets_);
        cudaFree(d_reads_);
        cudaFree(d_writes_);
        cudaFree(d_scan_col_);
        cudaFree(d_scan_count_);
        cudaEventDestroy(scan_k0_);
        cudaEventDestroy(scan_k1_);
        cudaStreamDestroy(stream_);
        cudaStreamDestroy(scan_stream_);
        std::printf("CUDAGPUEngine released device resources.\n");
    }

    void execute_batch(DatabaseQuery*, size_t) override {
        // CPU-only by design (T-M1a): GPU point-op path removed.
    }
    void execute_scan(DatabaseQuery& q) override {
        // u32x4 filter-count over the resident column, on the dedicated scan stream so
        // it overlaps point-op submission on stream_ and never head-of-line-blocks them.
        // AGG-2 (GPU-1): dispatch on matrix_get_scan_agg_op(q). COUNT keeps the byte-identical u32x4
        // path (the 83886070 oracle); SUM/MIN/MAX init `out` to the matching CPU sentinel then launch the
        // scalar reduction kernel. Each is verified GPU==matrix_cpu_reduce by test_gpu_agg.cu.
        const auto st0 = std::chrono::steady_clock::now();
        const uint32_t threshold = matrix_get_scan_threshold(q);
        const MatrixAggOp op = matrix_get_scan_agg_op(q);
        constexpr int SCAN_TPB = 256;
        const int blocks = 1024;
        CUDA_CHECK(cudaEventRecord(scan_k0_, scan_stream_));
        if (op == AGG_SUM) {
            CUDA_CHECK(cudaMemsetAsync(d_scan_count_, 0, sizeof(unsigned long long), scan_stream_));  // SUM sentinel 0
            matrix_sum_kernel_u32<<<blocks, SCAN_TPB, 0, scan_stream_>>>(d_scan_col_, MATRIX_SCAN_COLUMN_SIZE, threshold, d_scan_count_);
        } else if (op == AGG_MIN) {
            CUDA_CHECK(cudaMemsetAsync(d_scan_count_, 0xFF, sizeof(unsigned long long), scan_stream_)); // MIN sentinel UINT64_MAX
            matrix_min_kernel_u32<<<blocks, SCAN_TPB, 0, scan_stream_>>>(d_scan_col_, MATRIX_SCAN_COLUMN_SIZE, threshold, d_scan_count_);
        } else if (op == AGG_MAX) {
            CUDA_CHECK(cudaMemsetAsync(d_scan_count_, 0, sizeof(unsigned long long), scan_stream_));    // MAX sentinel 0
            matrix_max_kernel_u32<<<blocks, SCAN_TPB, 0, scan_stream_>>>(d_scan_col_, MATRIX_SCAN_COLUMN_SIZE, threshold, d_scan_count_);
        } else {                                                                                       // AGG_COUNT (default) — unchanged
            CUDA_CHECK(cudaMemsetAsync(d_scan_count_, 0, sizeof(unsigned long long), scan_stream_));
            const uint4* col4 = reinterpret_cast<const uint4*>(d_scan_col_);
            matrix_scan_kernel_u32x4<<<blocks, SCAN_TPB, 0, scan_stream_>>>(
                col4, MATRIX_SCAN_COLUMN_SIZE / 4, threshold, d_scan_count_);
        }
        CUDA_CHECK(cudaEventRecord(scan_k1_, scan_stream_));
        CUDA_CHECK(cudaGetLastError());
        unsigned long long c = 0;
        CUDA_CHECK(cudaMemcpyAsync(&c, d_scan_count_, sizeof(c),
                                   cudaMemcpyDeviceToHost, scan_stream_));
        CUDA_CHECK(cudaStreamSynchronize(scan_stream_));
        scan_time_s_ += std::chrono::duration<double>(
            std::chrono::steady_clock::now() - st0).count();
        float k_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&k_ms, scan_k0_, scan_k1_));
        scan_kernel_time_s_ += k_ms / 1e3;
        q.transaction_id = c;
        ++scans_;
        scan_result_sum_ += c;
    }

    uint64_t reads() const override { return read_counter(d_reads_); }
    uint64_t writes() const override { return read_counter(d_writes_); }
    uint64_t commits() const override { return read_counter(d_writes_); } // every write commits (owned slot)
    uint64_t scans() const override { return scans_; }
    uint64_t scan_result_sum() const override { return scan_result_sum_; }
    double scan_time_s() const override { return scan_time_s_; }
    double scan_kernel_time_s() const override { return scan_kernel_time_s_; }

    uint64_t store_checksum() const override {
        // ponytail: copy the whole store back (32KB) and sum on host. Once, off the
        // hot path — a device reduction would be premature for a correctness check.
        std::vector<uint64_t> h(MATRIX_STORE_SLOTS);
        CUDA_CHECK(cudaMemcpy(h.data(), d_store_, MATRIX_STORE_SLOTS * sizeof(uint64_t),
                              cudaMemcpyDeviceToHost));
        uint64_t sum = 0;
        for (uint64_t v : h) sum += v;
        return sum;
    }

    double benchmark_scan(size_t n, uint64_t threshold, uint64_t& out_count) override {
        return timed_scan<uint64_t>(n, threshold, out_count,
            [](const uint64_t* d, size_t nn, uint64_t thr, unsigned long long* c,
               int blocks, int tpb, cudaStream_t s) {
                matrix_scan_kernel<<<blocks, tpb, 0, s>>>(d, nn, thr, c);
            });
    }

    double benchmark_scan_u32(size_t n, uint32_t threshold, uint64_t& out_count) override {
        return timed_scan<uint32_t>(n, threshold, out_count,
            [](const uint32_t* d, size_t nn, uint32_t thr, unsigned long long* c,
               int blocks, int tpb, cudaStream_t s) {
                matrix_scan_kernel_u32<<<blocks, tpb, 0, s>>>(d, nn, thr, c);
            });
    }

    double benchmark_scan_u32x4(size_t n, uint32_t threshold, uint64_t& out_count) override {
        // Same resident-column setup, but the kernel reads 4 u32 per uint4 load.
        // n is a power of two (>= 65536) so n % 4 == 0; cudaMalloc is 256-byte aligned.
        return timed_scan<uint32_t>(n, threshold, out_count,
            [](const uint32_t* d, size_t nn, uint32_t thr, unsigned long long* c,
               int blocks, int tpb, cudaStream_t s) {
                const uint4* d4 = reinterpret_cast<const uint4*>(d);
                matrix_scan_kernel_u32x4<<<blocks, tpb, 0, s>>>(d4, nn / 4, thr, c);
            });
    }

    double benchmark_scan_ipt(size_t n, uint32_t threshold, uint64_t& out_count) override {
        return timed_scan<uint32_t>(n, threshold, out_count,
            [](const uint32_t* d, size_t nn, uint32_t thr, unsigned long long* c,
               int blocks, int tpb, cudaStream_t s) {
                matrix_scan_kernel_ipt<8><<<blocks, tpb, 0, s>>>(d, nn, thr, c);
            });
    }

private:
    // Shared scan harness: alloc resident column, fill (untimed), time kernel via CUDA
    // events, return seconds. Templated on column type so u32/u64 share one code path.
    template <typename T, typename Launch>
    double timed_scan(size_t n, T threshold, uint64_t& out_count, Launch launch) {
        T* d_data = nullptr;
        unsigned long long* d_count = nullptr;
        CUDA_CHECK(cudaMalloc(&d_data, n * sizeof(T)));
        CUDA_CHECK(cudaMalloc(&d_count, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMemset(d_count, 0, sizeof(unsigned long long)));
        {
            std::vector<T> h(n);
            for (size_t i = 0; i < n; ++i) h[i] = static_cast<T>(i);
            CUDA_CHECK(cudaMemcpy(d_data, h.data(), n * sizeof(T), cudaMemcpyHostToDevice));
        }

        constexpr int TPB = 256;
        const int blocks = 1024; // saturate the 40 SMs; grid-stride handles any n
        cudaEvent_t start, stop;
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));
        CUDA_CHECK(cudaEventRecord(start, stream_));
        launch(d_data, n, threshold, d_count, blocks, TPB, stream_);
        CUDA_CHECK(cudaEventRecord(stop, stream_));
        CUDA_CHECK(cudaEventSynchronize(stop));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));

        unsigned long long h_count = 0;
        CUDA_CHECK(cudaMemcpy(&h_count, d_count, sizeof(h_count), cudaMemcpyDeviceToHost));
        out_count = h_count;

        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        cudaFree(d_data);
        cudaFree(d_count);
        return ms / 1e3; // seconds
    }

    static uint64_t read_counter(const unsigned long long* d_ptr) {
        unsigned long long h = 0;
        CUDA_CHECK(cudaMemcpy(&h, d_ptr, sizeof(h), cudaMemcpyDeviceToHost));
        return static_cast<uint64_t>(h);
    }

    uint64_t* d_store_ = nullptr;
    DatabaseQuery* d_binned_ = nullptr;
    uint32_t* d_offsets_ = nullptr;
    unsigned long long* d_reads_ = nullptr;
    unsigned long long* d_writes_ = nullptr;
    uint32_t* d_scan_col_ = nullptr;            // resident analytical column
    unsigned long long* d_scan_count_ = nullptr; // scratch for one scan's count
    uint64_t scans_ = 0;                          // host-side scan accounting
    uint64_t scan_result_sum_ = 0;
    double scan_time_s_ = 0.0;
    double scan_kernel_time_s_ = 0.0;            // cudaEvent-measured pure kernel time
    cudaEvent_t scan_k0_{}, scan_k1_{};          // reused scan-kernel timing events
    std::vector<DatabaseQuery> h_binned_;
    std::vector<uint32_t> offsets_;
    cudaStream_t stream_{};
    cudaStream_t scan_stream_{};                  // dedicated scan path (HTAP)
};

// === M18.5 Task 3a: batched exact search (one cublasSgemm + per-query top-K). ADDITIVE. ===
// 1 block per query (blockIdx.x == q). Each thread strides over scores[q*N .. (q+1)*N),
// keeps a local top-K (K<=128, score desc, row_id asc), merges into shared, then thread 0
// writes out[q*K .. q*K+K) and out_n[q]. Requires gridDim.x >= B and K <= 128.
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
__global__ void matrix_scatter_lww_u32(uint32_t* d_base, const uint64_t* d_keys, const uint64_t* d_vals, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d_base[(size_t)d_keys[i]] = (uint32_t)d_vals[i];
}

// M11 Step1: HOST tile-bitmap helpers (1-bit-per-1024 rows). No CUDA needed.
// Bitmap is a byte vector; tile t lives in byte t>>3, bit t&7.
inline void m11_tile_set(std::vector<uint8_t>& bm, size_t row) {
    size_t t = row >> 10;
    if ((t >> 3) >= bm.size()) bm.resize((t >> 3) + 1, 0);
    bm[t >> 3] |= (uint8_t)(1u << (t & 7));
}
inline bool m11_tile_test(const std::vector<uint8_t>& bm, size_t row) {
    size_t t = row >> 10;
    return (t >> 3) < bm.size() && ((bm[t >> 3] >> (t & 7)) & 1u) != 0;
}
inline void m11_tile_clear(std::vector<uint8_t>& bm, size_t row) {
    size_t t = row >> 10;
    if ((t >> 3) < bm.size()) bm[t >> 3] &= (uint8_t)~(1u << (t & 7));
}

// === M18.5 Task 3b1: batched IVF clist kernels (fp16 + int8). ADDITIVE. ===
// 2D grid: blockIdx.y = q in [0,B). Same warp-per-candidate clist traversal as
// single-query version but probe list = d_probe_all[q*nprobe_pad + pi], per-query
// d_query = d_queries + q*D, per-query bag out[q*cand_cap + ...] with per-query
// out_n[q] (atomicAdd on per-query counter). K<=128. No cooperative groups, no
// dynamic parallelism; plain 2D grid + __syncthreads only.

__global__ void matrix_vector_topk_kernel_fp16_fused_clist_batched(
    const __half* d_vecs, const float* d_queries, int B, int nprobe_pad,
    const int* d_mask_or_null,
    const uint32_t* const* d_fcols_or_null, const M10Filter* d_fs_or_null, int fM,
    size_t nrows, size_t dim, int k, bool cosine,
    uint32_t* out_row_ids, float* out_scores, unsigned* out_n, unsigned cand_cap,
    const uint32_t* d_probe_all, int nprobe, const uint32_t* d_ivf_off, const uint32_t* d_ivf_ids)
{
    const int KMAX = 128;
    const int q = (int)blockIdx.y;
    if (q >= B) return;
    if (fM > 4) return;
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

    const bool use_u4 = ((dim & 7u) == 0) && ((((uintptr_t)d_vecs) & 15u) == 0);
    const int slice = warp * 128;

    for (size_t cid = global_warp; ; cid += total_warps) {
        uint32_t row = 0xFFFFFFFFu;
        if (use_shared_c) {
            size_t acc = 0;
            int pi_found = -1;
            for (int pi = 0; pi < nprobe; ++pi) {
                const uint32_t cntp = s_cprefix[pi];
                if (cid < acc + (size_t)cntp) {
                    const uint32_t local = (uint32_t)(cid - acc);
                    row = d_ivf_ids[s_cstart[pi] + local];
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
            row = d_ivf_ids[start + local];
        }
        if (row >= (uint32_t)nrows) continue;

        bool pass = true;
        if (d_mask_or_null && !d_mask_or_null[row]) pass = false;
        if (pass && d_fs_or_null && fM > 0) {
            uint32_t rv[4];
            const int mm = fM > 4 ? 4 : fM;
            for (int m = 0; m < mm; ++m) rv[m] = d_fcols_or_null[m][row];
            if (!m10_eval_and(rv, d_fs_or_null, fM)) pass = false;
        }
        if (!pass) continue;

        const __half* hrow = d_vecs + (size_t)row * dim;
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
    const uint32_t* const* d_fcols_or_null, const M10Filter* d_fs_or_null, int fM,
    size_t nrows, size_t dim, int k, bool cosine,
    uint32_t* out_row_ids, float* out_scores, unsigned* out_n, unsigned cand_cap,
    const uint32_t* d_probe_all, int nprobe, const uint32_t* d_ivf_off, const uint32_t* d_ivf_ids)
{
    const int KMAX = 128;
    const int q = (int)blockIdx.y;
    if (q >= B) return;
    if (fM > 4) return;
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

    const bool use_u4 = ((dim & 15u) == 0) && ((((uintptr_t)d_vecs) & 15u) == 0);
    const int slice = warp * 128;

    for (size_t cid = global_warp; ; cid += total_warps) {
        uint32_t row = 0xFFFFFFFFu;
        if (use_shared_c) {
            size_t acc = 0;
            int pi_found = -1;
            for (int pi = 0; pi < nprobe; ++pi) {
                const uint32_t cntp = s_cprefix[pi];
                if (cid < acc + (size_t)cntp) {
                    const uint32_t local = (uint32_t)(cid - acc);
                    row = d_ivf_ids[s_cstart[pi] + local];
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
            row = d_ivf_ids[start + local];
        }
        if (row >= (uint32_t)nrows) continue;

        // tombstone/mask + filters FIRST (same as fused)
        bool pass = true;
        if (d_mask_or_null && !d_mask_or_null[row]) pass = false;
        if (pass && d_fs_or_null && fM > 0) {
            uint32_t rv[4];
            const int mm = fM > 4 ? 4 : fM;
            for (int m = 0; m < mm; ++m) rv[m] = d_fcols_or_null[m][row];
            if (!m10_eval_and(rv, d_fs_or_null, fM)) pass = false;
        }
        if (!pass) continue;

        float scale_row = global_scale;
        if (d_scales) { float s = d_scales[row]; if (s != 0.0f) scale_row = s; }

        const signed char* irow = d_vecs + (size_t)row * dim;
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
    const int* d_mask_or_null, const uint32_t* const* d_fcols, const M10Filter* d_fs, int fM,
    size_t N, size_t D, int K, VectorTopKHit* out, int* out_n,
    uint32_t* d_out_ids_pre=nullptr, float* d_out_scores_pre=nullptr, unsigned* d_out_n_pre=nullptr,
    bool download=true, size_t cap_out=0,
    const uint32_t* d_probe_all=nullptr, int nprobe=0,
    const uint32_t* d_ivf_off=nullptr, const uint32_t* d_ivf_ids=nullptr)
{
    if (out_n) for (int q = 0; q < B; ++q) out_n[q] = 0;
    if (B <= 0 || N <= 0 || D <= 0 || K <= 0) return true;
    if (K > 128) K = 128;
    if (fM > 4) fM = 4;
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
        d_probe_all, nprobe, d_ivf_off, d_ivf_ids);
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
    const int* d_mask_or_null, const uint32_t* const* d_fcols, const M10Filter* d_fs, int fM,
    size_t N, size_t D, int K, VectorTopKHit* out, int* out_n,
    uint32_t* d_out_ids_pre=nullptr, float* d_out_scores_pre=nullptr, unsigned* d_out_n_pre=nullptr,
    bool download=true, size_t cap_out=0,
    const uint32_t* d_probe_all=nullptr, int nprobe=0,
    const uint32_t* d_ivf_off=nullptr, const uint32_t* d_ivf_ids=nullptr)
{
    if (out_n) for (int q = 0; q < B; ++q) out_n[q] = 0;
    if (B <= 0 || N <= 0 || D <= 0 || K <= 0) return true;
    if (K > 128) K = 128;
    if (fM > 4) fM = 4;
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
        d_probe_all, nprobe, d_ivf_off, d_ivf_ids);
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
