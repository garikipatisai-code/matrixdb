#pragma once

#include "types.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <thread>
#include <vector>

// memcpy-based bit_cast (the well-defined type-pun): identical to std::bit_cast but works under C++17
// too. The engine packs typed results (double/int64) into a uint64 out vector via this; std::bit_cast
// would force C++20 on every build, but the GPU/CPU pipeline (main.cpp) compiles under nvcc -std=c++17.
template <typename To, typename From>
inline To matrix_bit_cast(const From& src) {
    static_assert(sizeof(To) == sizeof(From), "matrix_bit_cast requires equal sizes");
    To dst;
    std::memcpy(&dst, &src, sizeof(To));
    return dst;
}

// --- M2: deterministic MT partition helpers (CPU reduces) ---
// Fixed thread count from hardware_concurrency; deterministic contiguous chunking; ordered merge.
inline unsigned matrix_cpu_mt_threads() {
    unsigned hc = std::thread::hardware_concurrency();
    unsigned T = (hc == 0) ? 1u : hc;
    return (T > 8u) ? 8u : T;
}
inline bool matrix_cpu_use_mt(size_t n) { return n >= 262144u && matrix_cpu_mt_threads() > 1u; }
// Grouped MT guard: avoid OOM from per-thread partials (parts * num_groups * 8 bytes).
inline bool matrix_cpu_group_use_mt(size_t n, uint32_t num_groups) {
    if (!matrix_cpu_use_mt(n) || num_groups == 0) return false;
    const unsigned T = matrix_cpu_mt_threads();
    return (static_cast<uint64_t>(num_groups) * static_cast<uint64_t>(T)) <= (1u << 28);
}
inline void matrix_cpu_mt_for(size_t n, const std::function<void(size_t,size_t,unsigned)>& fn) {
    const unsigned T = matrix_cpu_mt_threads();
    const size_t chunk = (n + static_cast<size_t>(T) - 1) / static_cast<size_t>(T);
    std::vector<std::thread> threads;
    threads.reserve(T);
    try {
        for (unsigned t = 0; t < T; ++t) {
            const size_t begin = static_cast<size_t>(t) * chunk;
            if (begin >= n) break;
            const size_t end = std::min(n, begin + chunk);
            threads.emplace_back([&, begin, end, t]() { fn(begin, end, t); });
        }
    } catch (...) {
        const size_t started = threads.size();
        for (auto& th : threads) th.join();
        for (size_t t = started; t < static_cast<size_t>(T); ++t) {
            const size_t begin = t * chunk;
            if (begin >= n) break;
            const size_t end = std::min(n, begin + chunk);
            fn(begin, end, static_cast<unsigned>(t));
        }
        return;
    }
    for (auto& th : threads) th.join();
}

/**
 * @brief Pure virtual interface defining the compute engine's entry point.
 * Enables zero-copy, raw pointer processing over batch slices.
 *
 * Point ops are CPU-only by design: CPUMockEngine owns the page-ownership KV store.
 * CUDAGPUEngine provides scan/aggregate/grouped/typed acceleration on resident columns.
 * Router enforces CPU-only point-op dispatch; GPU point-op path is not supported.
 */
class ComputeInterface {
public:
    virtual ~ComputeInterface() = default;
    virtual void execute_batch(DatabaseQuery* batch_array, size_t count) = 0;

    // Run a single OP_SCAN over the resident column (sets q.transaction_id to the count).
    // Separate from execute_batch so scans run on their own thread/queue and stream and
    // don't head-of-line-block point ops. Touches only scan-path state (disjoint from
    // the point-op store/counters), so the two may run concurrently.
    virtual void execute_scan(DatabaseQuery& q) = 0;

    virtual uint64_t reads() const = 0;
    virtual uint64_t writes() const = 0;
    virtual uint64_t commits() const = 0; // writes actually applied to the store

    // OP_SCAN result accounting: how many scan queries ran, and the running sum of their
    // filter-count results. main asserts the sum against a known oracle to prove scans
    // flowed ring -> batcher -> execute_batch -> (GPU) scan kernel correctly.
    virtual uint64_t scans() const = 0;
    virtual uint64_t scan_result_sum() const = 0;

    // Wall time the engine spent inside OP_SCAN work. Lets the pipeline report point-op
    // and scan throughput separately — a single 64MB scan costs ~1000x a point op, so
    // one combined "ops/sec" number is meaningless once scans are mixed in.
    virtual double scan_time_s() const = 0;

    // Pure kernel time for OP_SCAN work (GPU: cudaEvent-measured, excludes launch/sync/
    // copy and host jitter; CPU: same as the compute loop). scan_time_s() - this =
    // per-scan overhead. The split attributes the integrated-vs-standalone gap.
    virtual double scan_kernel_time_s() const = 0;

    // Order-independent fingerprint of the whole store (sum of slot values). Lets
    // main.cpp assert CPU and GPU reach byte-identical state — the real test of the
    // ownership model, not just matching counts.
    virtual uint64_t store_checksum() const = 0;

    // Scan benchmark: allocate n resident values (value[i]=i), then time a single
    // filter-count scan (count of value[i] > threshold) over that resident data.
    // alloc+fill are NOT timed — the point is "data lives here, query scans it".
    // This is the GPU's home turf (bandwidth over data too big for CPU cache),
    // the opposite of the point-op path. Returns seconds; sets out_count.
    // out_count is deterministic (value[i]=i) so it must match across CPU and GPU.
    virtual double benchmark_scan(size_t n, uint64_t threshold, uint64_t& out_count) = 0;

    // Same scan over a uint32 column. Scan is bandwidth-bound, so halving bytes/value
    // should ~double values/sec at the same GB/s — the columnar "narrowest type" win.
    // If GB/s holds vs the uint64 scan, we are at the bandwidth wall (vectorized loads
    // won't help); if it drops, narrower loads underfill the bus and vectorizing is next.
    virtual double benchmark_scan_u32(size_t n, uint32_t threshold, uint64_t& out_count) = 0;

    // Vectorized uint32 scan (4 values per load via uint4). Tests the memory-level
    // parallelism theory: if this beats the scalar u32 GB/s, narrow scalar loads were
    // underfilling the bus (MLP-bound) and wider loads are the fix. If it doesn't, the
    // kernel is ALU-bound and we stop optimizing. CPU may treat this same as scalar.
    virtual double benchmark_scan_u32x4(size_t n, uint32_t threshold, uint64_t& out_count) = 0;

    // Items-per-thread scan (register blocking, ITEMS independent loads/thread before
    // comparing). CUB's BlockReduce lever. Tests whether deeper memory-level parallelism
    // per thread beats both scalar and uint4. CPU delegates (compiler auto-vectorizes).
    virtual double benchmark_scan_ipt(size_t n, uint32_t threshold, uint64_t& out_count) = 0;
};

// Which page owns a query's key. Single source of truth for both engines and the
// kernel: slot = key & STORE_MASK, page = slot / PAGE_SIZE.
inline size_t matrix_page_of(uint64_t key) {
    return (key & MATRIX_STORE_MASK) / MATRIX_PAGE_SIZE;
}

// OP_SCAN carries its filter threshold in the query payload, and may target a specific
// catalog column: threshold at payload[0] (u32), column id at payload[8] (u64). Column
// id 0 == the legacy fixed scan column. payload begins 8-byte aligned (DatabaseQuery
// starts with u64 fields, payload is at offset 32), so the u64 at payload+8 is aligned.
// One codec used by both engines so they decode identically.
inline void matrix_set_scan_target(DatabaseQuery& q, uint32_t threshold, uint64_t column_id) {
    q.opcode = OP_SCAN;
    *reinterpret_cast<uint32_t*>(q.payload) = threshold;
    *reinterpret_cast<uint64_t*>(q.payload + 8) = column_id;
}
inline uint64_t matrix_get_scan_column_id(const DatabaseQuery& q) {
    return *reinterpret_cast<const uint64_t*>(q.payload + 8);
}
inline void matrix_set_scan_threshold(DatabaseQuery& q, uint32_t threshold) {
    matrix_set_scan_target(q, threshold, 0); // legacy: target the fixed column (id 0)
}
inline uint32_t matrix_get_scan_threshold(const DatabaseQuery& q) {
    return *reinterpret_cast<const uint32_t*>(q.payload);
}

// OP_SCAN's aggregate op lives at payload offset 16 (u32). Default 0 == AGG_COUNT (the original
// count semantics), so a query built with only set_scan_target/set_scan_threshold reduces by COUNT.
inline void matrix_set_scan_agg_op(DatabaseQuery& q, MatrixAggOp op) {
    *reinterpret_cast<uint32_t*>(q.payload + 16) = static_cast<uint32_t>(op);
}
inline MatrixAggOp matrix_get_scan_agg_op(const DatabaseQuery& q) {
    return static_cast<MatrixAggOp>(*reinterpret_cast<const uint32_t*>(q.payload + 16));
}

// HTAP dirty-tile bitmap: 1 bit per 1024-row tile. Bit set => tile contains >=1 overridden row.
// 67M rows => 65430 tiles => ~8KB. Used to skip exclusion checks on clean tiles (>99%).
constexpr size_t MATRIX_HTAP_TILE_ROWS = 1024;
inline size_t matrix_htap_bitmap_bytes(size_t n_rows) {
    const size_t tiles = (n_rows + MATRIX_HTAP_TILE_ROWS - 1) / MATRIX_HTAP_TILE_ROWS;
    return (tiles + 7) / 8;
}
inline void matrix_htap_build_bitmap(const uint32_t* excl, size_t excl_n, size_t n_rows, uint8_t* bm) {
    const size_t bytes = matrix_htap_bitmap_bytes(n_rows);
    std::memset(bm, 0, bytes);
    for (size_t i = 0; i < excl_n; ++i) {
        const uint32_t idx = excl[i];
        if ((size_t)idx >= n_rows) continue;
        const size_t tile = (size_t)idx / MATRIX_HTAP_TILE_ROWS;
        bm[tile >> 3] |= static_cast<uint8_t>(1u << (tile & 7));
    }
}
inline bool matrix_htap_tile_dirty(const uint8_t* bm, size_t tile) {
    return ((bm[tile >> 3] >> (tile & 7)) & 1u) != 0;
}

// Filtered reduction over a uint32 column: reduce the values matching the predicate
// (value > threshold) by `op`. One tight loop per op (dispatch OUTSIDE the loop, so the COUNT
// loop stays exactly as fast as the original scan). Empty match-set sentinels: COUNT/SUM -> 0,
// MIN -> UINT64_MAX, MAX -> 0 (matched values are > threshold >= 0, i.e. >= 1, so 0 / UINT64_MAX
// unambiguously signal "no match"). SUM accumulates in u64 (no overflow for the engine's columns).
inline uint64_t matrix_cpu_reduce(const uint32_t* v, size_t n, uint32_t threshold, MatrixAggOp op) {
    switch (op) {
        case AGG_SUM: { uint64_t s = 0; for (size_t i = 0; i < n; ++i) if (v[i] > threshold) s += v[i]; return s; }
        case AGG_MIN: { uint64_t m = UINT64_MAX; for (size_t i = 0; i < n; ++i) if (v[i] > threshold && v[i] < m) m = v[i]; return m; }
        case AGG_MAX: { uint64_t m = 0; for (size_t i = 0; i < n; ++i) if (v[i] > threshold && v[i] > m) m = v[i]; return m; }
        case AGG_COUNT:
        default:      { uint64_t c = 0; for (size_t i = 0; i < n; ++i) c += (v[i] > threshold); return c; }
    }
}

// Unfiltered scalar reduction (aggregate ALL values; the no-WHERE companion to matrix_cpu_reduce).
// COUNT -> n; SUM -> Σv (u64); MIN/MAX over all (empty sentinels MIN UINT64_MAX / MAX 0 reachable
// only when n==0). Separate from matrix_cpu_reduce (which always filters value>threshold) — clearer
// than threading if constexpr through its four per-op loops.
inline uint64_t matrix_cpu_reduce_all(const uint32_t* __restrict v, size_t n, MatrixAggOp op) {
    if (op == AGG_COUNT) return n;
    if (!matrix_cpu_use_mt(n)) {
        switch (op) {
            case AGG_SUM: { uint64_t s = 0; for (size_t i = 0; i < n; ++i) s += v[i]; return s; }
            case AGG_MIN: { uint64_t m = UINT64_MAX; for (size_t i = 0; i < n; ++i) { const uint32_t x = v[i]; if (x < m) m = x; } return m; }
            case AGG_MAX: { uint64_t m = 0; for (size_t i = 0; i < n; ++i) { const uint32_t x = v[i]; if (x > m) m = x; } return m; }
            default:      return n;
        }
    }
    const unsigned T = matrix_cpu_mt_threads();
    const size_t chunk = (n + static_cast<size_t>(T) - 1) / static_cast<size_t>(T);
    const unsigned parts = static_cast<unsigned>((n + chunk - 1) / chunk);
    std::vector<uint64_t> partials(parts, (op == AGG_MIN) ? UINT64_MAX : 0);
    std::vector<std::thread> threads;
    threads.reserve(parts);
    for (unsigned t = 0; t < parts; ++t) {
        const size_t begin = static_cast<size_t>(t) * chunk;
        const size_t end = std::min(n, begin + chunk);
        threads.emplace_back([&, begin, end, t]() {
            switch (op) {
                case AGG_SUM: { uint64_t s = 0; const uint32_t* __restrict p = v + begin; const size_t c = end - begin; for (size_t i = 0; i < c; ++i) s += p[i]; partials[t] = s; break; }
                case AGG_MIN: { uint64_t m = UINT64_MAX; const uint32_t* __restrict p = v + begin; const size_t c = end - begin; for (size_t i = 0; i < c; ++i) { const uint32_t x = p[i]; if (x < m) m = x; } partials[t] = m; break; }
                case AGG_MAX: { uint64_t m = 0; const uint32_t* __restrict p = v + begin; const size_t c = end - begin; for (size_t i = 0; i < c; ++i) { const uint32_t x = p[i]; if (x > m) m = x; } partials[t] = m; break; }
                default:      partials[t] = (end - begin); break;
            }
        });
    }
    for (auto& th : threads) th.join();
    // Ordered merge (deterministic).
    switch (op) {
        case AGG_SUM: { uint64_t s = 0; for (unsigned t = 0; t < parts; ++t) s += partials[t]; return s; }
        case AGG_MIN: { uint64_t m = UINT64_MAX; for (unsigned t = 0; t < parts; ++t) if (partials[t] < m) m = partials[t]; return m; }
        case AGG_MAX: { uint64_t m = 0; for (unsigned t = 0; t < parts; ++t) if (partials[t] > m) m = partials[t]; return m; }
        default:      return n;
    }
}

// Null-aware unfiltered scalar reduce over a uint32 column (DM-3j): rows where nulls[i] != 0 are SKIPPED
// (SQL NULL semantics — COUNT counts non-null, SUM/MIN/MAX ignore nulls). Empty/all-null sentinels match
// matrix_cpu_reduce (COUNT/SUM 0, MIN UINT64_MAX, MAX 0). `nulls` has one byte per row.
inline uint64_t matrix_cpu_reduce_all_nullable(const uint32_t* __restrict v, size_t n, MatrixAggOp op, const uint8_t* __restrict nulls) {
    if (!nulls) return matrix_cpu_reduce_all(v, n, op);
    if (!matrix_cpu_use_mt(n)) {
        switch (op) {
            case AGG_SUM: { uint64_t s = 0; for (size_t i = 0; i < n; ++i) if (!nulls[i]) s += v[i]; return s; }
            case AGG_MIN: { uint64_t m = UINT64_MAX; for (size_t i = 0; i < n; ++i) { const uint32_t x = v[i]; if (!nulls[i] && x < m) m = x; } return m; }
            case AGG_MAX: { uint64_t m = 0; for (size_t i = 0; i < n; ++i) { const uint32_t x = v[i]; if (!nulls[i] && x > m) m = x; } return m; }
            case AGG_COUNT:
            default:      { uint64_t c = 0; for (size_t i = 0; i < n; ++i) c += (!nulls[i]); return c; }
        }
    }
    const unsigned T = matrix_cpu_mt_threads();
    const size_t chunk = (n + static_cast<size_t>(T) - 1) / static_cast<size_t>(T);
    const unsigned parts = static_cast<unsigned>((n + chunk - 1) / chunk);
    std::vector<uint64_t> partials(parts, (op == AGG_MIN) ? UINT64_MAX : 0);
    std::vector<std::thread> threads;
    threads.reserve(parts);
    for (unsigned t = 0; t < parts; ++t) {
        const size_t begin = static_cast<size_t>(t) * chunk;
        const size_t end = std::min(n, begin + chunk);
        threads.emplace_back([&, begin, end, t]() {
            const uint32_t* __restrict pv = v + begin;
            const uint8_t* __restrict pn = nulls + begin;
            const size_t c = end - begin;
            switch (op) {
                case AGG_SUM: { uint64_t s = 0; for (size_t i = 0; i < c; ++i) if (!pn[i]) s += pv[i]; partials[t] = s; break; }
                case AGG_MIN: { uint64_t m = UINT64_MAX; for (size_t i = 0; i < c; ++i) { const uint32_t x = pv[i]; if (!pn[i] && x < m) m = x; } partials[t] = m; break; }
                case AGG_MAX: { uint64_t m = 0; for (size_t i = 0; i < c; ++i) { const uint32_t x = pv[i]; if (!pn[i] && x > m) m = x; } partials[t] = m; break; }
                case AGG_COUNT:
                default: { uint64_t cnt = 0; for (size_t i = 0; i < c; ++i) cnt += (!pn[i]); partials[t] = cnt; break; }
            }
        });
    }
    for (auto& th : threads) th.join();
    switch (op) {
        case AGG_SUM: { uint64_t s = 0; for (unsigned t = 0; t < parts; ++t) s += partials[t]; return s; }
        case AGG_MIN: { uint64_t m = UINT64_MAX; for (unsigned t = 0; t < parts; ++t) if (partials[t] < m) m = partials[t]; return m; }
        case AGG_MAX: { uint64_t m = 0; for (unsigned t = 0; t < parts; ++t) if (partials[t] > m) m = partials[t]; return m; }
        case AGG_COUNT:
        default: { uint64_t s = 0; for (unsigned t = 0; t < parts; ++t) s += partials[t]; return s; }
    }
}

// Per-column element type. U32 == 0 is the default (an untagged column is uint32). int64 columns
// (DM-3a) hold signed 64-bit values — negatives and values beyond UINT32_MAX, which uint32 cannot.
enum class MatrixType : uint32_t { U32 = 0, I64, F64 };   // F64 == 2 (DM-3e)

// Signed unfiltered scalar reduce over an int64 column (the int64 sibling of matrix_cpu_reduce_all).
// COUNT -> n; SUM -> Σv (int64; see the overflow note in the design); MIN/MAX over all (empty
// sentinels MIN INT64_MAX / MAX INT64_MIN, reachable only when n == 0).
inline int64_t matrix_cpu_reduce_all_i64(const int64_t* __restrict v, size_t n, MatrixAggOp op) {
    if (op == AGG_COUNT) return static_cast<int64_t>(n);
    if (!matrix_cpu_use_mt(n)) {
        switch (op) {
            case AGG_SUM: { int64_t s = 0; for (size_t i = 0; i < n; ++i) s += v[i]; return s; }
            case AGG_MIN: { int64_t m = INT64_MAX; for (size_t i = 0; i < n; ++i) { const int64_t x = v[i]; if (x < m) m = x; } return m; }
            case AGG_MAX: { int64_t m = INT64_MIN; for (size_t i = 0; i < n; ++i) { const int64_t x = v[i]; if (x > m) m = x; } return m; }
            default:      return static_cast<int64_t>(n);
        }
    }
    const unsigned T = matrix_cpu_mt_threads();
    const size_t chunk = (n + static_cast<size_t>(T) - 1) / static_cast<size_t>(T);
    const unsigned parts = static_cast<unsigned>((n + chunk - 1) / chunk);
    std::vector<int64_t> partials(parts, (op == AGG_MIN) ? INT64_MAX : (op == AGG_MAX ? INT64_MIN : 0));
    std::vector<std::thread> threads;
    threads.reserve(parts);
    for (unsigned t = 0; t < parts; ++t) {
        const size_t begin = static_cast<size_t>(t) * chunk;
        const size_t end = std::min(n, begin + chunk);
        threads.emplace_back([&, begin, end, t]() {
            const int64_t* __restrict p = v + begin;
            const size_t c = end - begin;
            switch (op) {
                case AGG_SUM: { int64_t s = 0; for (size_t i = 0; i < c; ++i) s += p[i]; partials[t] = s; break; }
                case AGG_MIN: { int64_t m = INT64_MAX; for (size_t i = 0; i < c; ++i) { const int64_t x = p[i]; if (x < m) m = x; } partials[t] = m; break; }
                case AGG_MAX: { int64_t m = INT64_MIN; for (size_t i = 0; i < c; ++i) { const int64_t x = p[i]; if (x > m) m = x; } partials[t] = m; break; }
                default:      partials[t] = static_cast<int64_t>(c); break;
            }
        });
    }
    for (auto& th : threads) th.join();
    switch (op) {
        case AGG_SUM: { int64_t s = 0; for (unsigned t = 0; t < parts; ++t) s += partials[t]; return s; }
        case AGG_MIN: { int64_t m = INT64_MAX; for (unsigned t = 0; t < parts; ++t) if (partials[t] < m) m = partials[t]; return m; }
        case AGG_MAX: { int64_t m = INT64_MIN; for (unsigned t = 0; t < parts; ++t) if (partials[t] > m) m = partials[t]; return m; }
        default:      return static_cast<int64_t>(n);
    }
}

// Null-aware int64 reduce (DM-3j across types): skip rows where nulls[i] != 0. Sentinels match
// matrix_cpu_reduce_all_i64 (SUM/COUNT 0, MIN INT64_MAX, MAX INT64_MIN).
inline int64_t matrix_cpu_reduce_all_i64_nullable(const int64_t* __restrict v, size_t n, MatrixAggOp op, const uint8_t* __restrict nulls) {
    if (!nulls) return matrix_cpu_reduce_all_i64(v, n, op);
    if (!matrix_cpu_use_mt(n)) {
        switch (op) {
            case AGG_SUM: { int64_t s = 0; for (size_t i = 0; i < n; ++i) if (!nulls[i]) s += v[i]; return s; }
            case AGG_MIN: { int64_t m = INT64_MAX; for (size_t i = 0; i < n; ++i) { const int64_t x = v[i]; if (!nulls[i] && x < m) m = x; } return m; }
            case AGG_MAX: { int64_t m = INT64_MIN; for (size_t i = 0; i < n; ++i) { const int64_t x = v[i]; if (!nulls[i] && x > m) m = x; } return m; }
            case AGG_COUNT:
            default:      { int64_t c = 0; for (size_t i = 0; i < n; ++i) c += (!nulls[i]); return c; }
        }
    }
    const unsigned T = matrix_cpu_mt_threads();
    const size_t chunk = (n + static_cast<size_t>(T) - 1) / static_cast<size_t>(T);
    const unsigned parts = static_cast<unsigned>((n + chunk - 1) / chunk);
    std::vector<int64_t> partials(parts, (op == AGG_MIN) ? INT64_MAX : (op == AGG_MAX ? INT64_MIN : 0));
    std::vector<std::thread> threads;
    threads.reserve(parts);
    for (unsigned t = 0; t < parts; ++t) {
        const size_t begin = static_cast<size_t>(t) * chunk;
        const size_t end = std::min(n, begin + chunk);
        threads.emplace_back([&, begin, end, t]() {
            const int64_t* __restrict pv = v + begin;
            const uint8_t* __restrict pn = nulls + begin;
            const size_t c = end - begin;
            switch (op) {
                case AGG_SUM: { int64_t s = 0; for (size_t i = 0; i < c; ++i) if (!pn[i]) s += pv[i]; partials[t] = s; break; }
                case AGG_MIN: { int64_t m = INT64_MAX; for (size_t i = 0; i < c; ++i) { const int64_t x = pv[i]; if (!pn[i] && x < m) m = x; } partials[t] = m; break; }
                case AGG_MAX: { int64_t m = INT64_MIN; for (size_t i = 0; i < c; ++i) { const int64_t x = pv[i]; if (!pn[i] && x > m) m = x; } partials[t] = m; break; }
                case AGG_COUNT:
                default: { int64_t cnt = 0; for (size_t i = 0; i < c; ++i) cnt += (!pn[i]); partials[t] = cnt; break; }
            }
        });
    }
    for (auto& th : threads) th.join();
    switch (op) {
        case AGG_SUM: { int64_t s = 0; for (unsigned t = 0; t < parts; ++t) s += partials[t]; return s; }
        case AGG_MIN: { int64_t m = INT64_MAX; for (unsigned t = 0; t < parts; ++t) if (partials[t] < m) m = partials[t]; return m; }
        case AGG_MAX: { int64_t m = INT64_MIN; for (unsigned t = 0; t < parts; ++t) if (partials[t] > m) m = partials[t]; return m; }
        case AGG_COUNT:
        default: { int64_t s = 0; for (unsigned t = 0; t < parts; ++t) s += partials[t]; return s; }
    }
}

enum class MatrixCmp : uint32_t { GT = 0, GE, LT, LE, EQ, NE, BETWEEN }; // GT == 0 == the default

// A value predicate for WHERE. `a` = primary bound (threshold; inclusive lower for BETWEEN);
// `b` = inclusive upper for BETWEEN (ignored otherwise). uint32 to match the column element type.
struct MatrixPredicate { MatrixCmp cmp = MatrixCmp::GT; uint32_t a = 0; uint32_t b = 0; };

inline bool matrix_pred_match(uint32_t v, const MatrixPredicate& p) {
    switch (p.cmp) {
        case MatrixCmp::GE:      return v >= p.a;
        case MatrixCmp::LT:      return v <  p.a;
        case MatrixCmp::LE:      return v <= p.a;
        case MatrixCmp::EQ:      return v == p.a;
        case MatrixCmp::NE:      return v != p.a;
        case MatrixCmp::BETWEEN: return v >= p.a && v <= p.b;   // inclusive [a, b]
        case MatrixCmp::GT:
        default:                 return v >  p.a;
    }
}
inline bool matrix_pred_match(uint32_t v, MatrixCmp cmp, uint32_t a, uint32_t b) {
    return matrix_pred_match(v, MatrixPredicate{cmp, a, b});
}

// M8: vector top-K result (exact). Ordered by score desc, row_id asc.
struct VectorTopKHit { uint32_t row_id = 0; float score = 0.0f; };

// M10: multi-AND filter (col=index into row_vals[M]; EQ:lo==value, LE:val<=hi, BETWEEN:lo<=val<=hi)
struct M10Filter { enum Kind : uint8_t { EQ=0, LE=1, BETWEEN=2, NEQ=3, LT=4, LTE=5, GT=6, GTE=7, IN=8 }; Kind kind; uint8_t group_id; uint8_t dtype; uint8_t _pad; uint32_t col; uint64_t lo; uint64_t hi; uint64_t in_vals[16]; int in_count; };
// Predicate-aware filtered scalar reduce — the general sibling of matrix_cpu_reduce. Same empty-set
// sentinels (COUNT/SUM 0, MIN UINT64_MAX, MAX 0; see the MAX caveat in the design). matrix_cpu_reduce
// (the GT fast path) is intentionally left untouched so the id-0 oracle scan is byte-identical.
inline uint64_t matrix_cpu_reduce_pred(const uint32_t* __restrict v, size_t n, const MatrixPredicate& p, MatrixAggOp op,
                                       const uint8_t* __restrict nulls = nullptr) {
    if (!matrix_cpu_use_mt(n)) {
        switch (op) {
            case AGG_SUM: { uint64_t s = 0; for (size_t i = 0; i < n; ++i) if ((!nulls || !nulls[i]) && matrix_pred_match(v[i], p)) s += v[i]; return s; }
            case AGG_MIN: { uint64_t m = UINT64_MAX; for (size_t i = 0; i < n; ++i) if ((!nulls || !nulls[i]) && matrix_pred_match(v[i], p) && v[i] < m) m = v[i]; return m; }
            case AGG_MAX: { uint64_t m = 0; for (size_t i = 0; i < n; ++i) if ((!nulls || !nulls[i]) && matrix_pred_match(v[i], p) && v[i] > m) m = v[i]; return m; }
            case AGG_COUNT:
            default:      { uint64_t c = 0; for (size_t i = 0; i < n; ++i) c += ((!nulls || !nulls[i]) && matrix_pred_match(v[i], p)); return c; }
        }
    }
    const unsigned T = matrix_cpu_mt_threads();
    const size_t chunk = (n + static_cast<size_t>(T) - 1) / static_cast<size_t>(T);
    const unsigned parts = static_cast<unsigned>((n + chunk - 1) / chunk);
    std::vector<uint64_t> partials(parts, (op == AGG_MIN) ? UINT64_MAX : 0);
    std::vector<std::thread> threads;
    threads.reserve(parts);
    for (unsigned t = 0; t < parts; ++t) {
        const size_t begin = static_cast<size_t>(t) * chunk;
        const size_t end = std::min(n, begin + chunk);
        threads.emplace_back([&, begin, end, t]() {
            const uint32_t* __restrict pv = v + begin;
            const uint8_t* __restrict pn = nulls ? (nulls + begin) : nullptr;
            const size_t c = end - begin;
            switch (op) {
                case AGG_SUM: { uint64_t s = 0; for (size_t i = 0; i < c; ++i) { const uint32_t x = pv[i]; if ((!pn || !pn[i]) && matrix_pred_match(x, p)) s += x; } partials[t] = s; break; }
                case AGG_MIN: { uint64_t m = UINT64_MAX; for (size_t i = 0; i < c; ++i) { const uint32_t x = pv[i]; if ((!pn || !pn[i]) && matrix_pred_match(x, p) && x < m) m = x; } partials[t] = m; break; }
                case AGG_MAX: { uint64_t m = 0; for (size_t i = 0; i < c; ++i) { const uint32_t x = pv[i]; if ((!pn || !pn[i]) && matrix_pred_match(x, p) && x > m) m = x; } partials[t] = m; break; }
                case AGG_COUNT:
                default: { uint64_t cnt = 0; for (size_t i = 0; i < c; ++i) { const uint32_t x = pv[i]; cnt += ((!pn || !pn[i]) && matrix_pred_match(x, p)); } partials[t] = cnt; break; }
            }
        });
    }
    for (auto& th : threads) th.join();
    switch (op) {
        case AGG_SUM: { uint64_t s = 0; for (unsigned t = 0; t < parts; ++t) s += partials[t]; return s; }
        case AGG_MIN: { uint64_t m = UINT64_MAX; for (unsigned t = 0; t < parts; ++t) if (partials[t] < m) m = partials[t]; return m; }
        case AGG_MAX: { uint64_t m = 0; for (unsigned t = 0; t < parts; ++t) if (partials[t] > m) m = partials[t]; return m; }
        case AGG_COUNT:
        default: { uint64_t s = 0; for (unsigned t = 0; t < parts; ++t) s += partials[t]; return s; }
    }
}

// int64 value predicate for WHERE (the signed sibling of MatrixPredicate). a = primary bound / BETWEEN
// lower (inclusive); b = BETWEEN upper (inclusive). Signed comparisons so negatives order correctly.
struct MatrixPredicateI64 { MatrixCmp cmp = MatrixCmp::GT; int64_t a = 0; int64_t b = 0; };

inline bool matrix_pred_match_i64(int64_t v, const MatrixPredicateI64& p) {
    switch (p.cmp) {
        case MatrixCmp::GE:      return v >= p.a;
        case MatrixCmp::LT:      return v <  p.a;
        case MatrixCmp::LE:      return v <= p.a;
        case MatrixCmp::EQ:      return v == p.a;
        case MatrixCmp::NE:      return v != p.a;
        case MatrixCmp::BETWEEN: return v >= p.a && v <= p.b;
        case MatrixCmp::GT:
        default:                 return v >  p.a;
    }
}

// Filtered signed scalar reduce — the int64 sibling of matrix_cpu_reduce_pred. Same empty sentinels as
// matrix_cpu_reduce_all_i64 (SUM/COUNT 0, MIN INT64_MAX, MAX INT64_MIN; the MAX sentinel is ambiguous
// only for a column literally containing INT64_MIN — read COUNT).
inline int64_t matrix_cpu_reduce_pred_i64(const int64_t* __restrict v, size_t n, const MatrixPredicateI64& p, MatrixAggOp op,
                                          const uint8_t* __restrict nulls = nullptr) {
    if (!matrix_cpu_use_mt(n)) {
        switch (op) {
            case AGG_SUM: { int64_t s = 0; for (size_t i = 0; i < n; ++i) if ((!nulls || !nulls[i]) && matrix_pred_match_i64(v[i], p)) s += v[i]; return s; }
            case AGG_MIN: { int64_t m = INT64_MAX; for (size_t i = 0; i < n; ++i) if ((!nulls || !nulls[i]) && matrix_pred_match_i64(v[i], p) && v[i] < m) m = v[i]; return m; }
            case AGG_MAX: { int64_t m = INT64_MIN; for (size_t i = 0; i < n; ++i) if ((!nulls || !nulls[i]) && matrix_pred_match_i64(v[i], p) && v[i] > m) m = v[i]; return m; }
            case AGG_COUNT:
            default:      { int64_t c = 0; for (size_t i = 0; i < n; ++i) c += ((!nulls || !nulls[i]) && matrix_pred_match_i64(v[i], p)); return c; }
        }
    }
    const unsigned T = matrix_cpu_mt_threads();
    const size_t chunk = (n + static_cast<size_t>(T) - 1) / static_cast<size_t>(T);
    const unsigned parts = static_cast<unsigned>((n + chunk - 1) / chunk);
    std::vector<int64_t> partials(parts, (op == AGG_MIN) ? INT64_MAX : (op == AGG_MAX ? INT64_MIN : 0));
    std::vector<std::thread> threads;
    threads.reserve(parts);
    for (unsigned t = 0; t < parts; ++t) {
        const size_t begin = static_cast<size_t>(t) * chunk;
        const size_t end = std::min(n, begin + chunk);
        threads.emplace_back([&, begin, end, t]() {
            const int64_t* __restrict pv = v + begin;
            const uint8_t* __restrict pn = nulls ? (nulls + begin) : nullptr;
            const size_t c = end - begin;
            switch (op) {
                case AGG_SUM: { int64_t s = 0; for (size_t i = 0; i < c; ++i) { const int64_t x = pv[i]; if ((!pn || !pn[i]) && matrix_pred_match_i64(x, p)) s += x; } partials[t] = s; break; }
                case AGG_MIN: { int64_t m = INT64_MAX; for (size_t i = 0; i < c; ++i) { const int64_t x = pv[i]; if ((!pn || !pn[i]) && matrix_pred_match_i64(x, p) && x < m) m = x; } partials[t] = m; break; }
                case AGG_MAX: { int64_t m = INT64_MIN; for (size_t i = 0; i < c; ++i) { const int64_t x = pv[i]; if ((!pn || !pn[i]) && matrix_pred_match_i64(x, p) && x > m) m = x; } partials[t] = m; break; }
                case AGG_COUNT:
                default: { int64_t cnt = 0; for (size_t i = 0; i < c; ++i) { const int64_t x = pv[i]; cnt += ((!pn || !pn[i]) && matrix_pred_match_i64(x, p)); } partials[t] = cnt; break; }
            }
        });
    }
    for (auto& th : threads) th.join();
    switch (op) {
        case AGG_SUM: { int64_t s = 0; for (unsigned t = 0; t < parts; ++t) s += partials[t]; return s; }
        case AGG_MIN: { int64_t m = INT64_MAX; for (unsigned t = 0; t < parts; ++t) if (partials[t] < m) m = partials[t]; return m; }
        case AGG_MAX: { int64_t m = INT64_MIN; for (unsigned t = 0; t < parts; ++t) if (partials[t] > m) m = partials[t]; return m; }
        case AGG_COUNT:
        default: { int64_t s = 0; for (unsigned t = 0; t < parts; ++t) s += partials[t]; return s; }
    }
}

// Unfiltered scalar reduce over a double column. COUNT (double)n; SUM Σv; MIN/MAX over all (empty
// sentinels MIN +inf, MAX -inf). IEEE: NaN values are skipped by MIN/MAX (NaN compares false) and
// poison SUM (NaN propagates) — documented, not special-cased.
inline double matrix_cpu_reduce_all_f64(const double* __restrict v, size_t n, MatrixAggOp op) {
    if (op == AGG_COUNT) return static_cast<double>(n);
    if (!matrix_cpu_use_mt(n)) {
        switch (op) {
            case AGG_SUM: { double s = 0.0; for (size_t i = 0; i < n; ++i) s += v[i]; return s; }
            case AGG_MIN: { double m = std::numeric_limits<double>::infinity();  for (size_t i = 0; i < n; ++i) { const double x = v[i]; if (x < m) m = x; } return m; }
            case AGG_MAX: { double m = -std::numeric_limits<double>::infinity(); for (size_t i = 0; i < n; ++i) { const double x = v[i]; if (x > m) m = x; } return m; }
            default:      return static_cast<double>(n);
        }
    }
    const unsigned T = matrix_cpu_mt_threads();
    const size_t chunk = (n + static_cast<size_t>(T) - 1) / static_cast<size_t>(T);
    const unsigned parts = static_cast<unsigned>((n + chunk - 1) / chunk);
    std::vector<double> partials(parts, (op == AGG_MIN) ? std::numeric_limits<double>::infinity()
                                            : (op == AGG_MAX ? -std::numeric_limits<double>::infinity() : 0.0));
    std::vector<std::thread> threads;
    threads.reserve(parts);
    for (unsigned t = 0; t < parts; ++t) {
        const size_t begin = static_cast<size_t>(t) * chunk;
        const size_t end = std::min(n, begin + chunk);
        threads.emplace_back([&, begin, end, t]() {
            const double* __restrict p = v + begin;
            const size_t c = end - begin;
            switch (op) {
                case AGG_SUM: { double s = 0.0; for (size_t i = 0; i < c; ++i) s += p[i]; partials[t] = s; break; } // sequential chunk sum
                case AGG_MIN: { double m = std::numeric_limits<double>::infinity();  for (size_t i = 0; i < c; ++i) { const double x = p[i]; if (x < m) m = x; } partials[t] = m; break; }
                case AGG_MAX: { double m = -std::numeric_limits<double>::infinity(); for (size_t i = 0; i < c; ++i) { const double x = p[i]; if (x > m) m = x; } partials[t] = m; break; }
                default:      partials[t] = static_cast<double>(c); break;
            }
        });
    }
    for (auto& th : threads) th.join();
    // Ordered merge (deterministic per fixed T). f64 SUM merged left-to-right; not ST-identical (FP non-assoc) — expect epsilon, not bit-exact.
    switch (op) {
        case AGG_SUM: { double s = 0.0; for (unsigned t = 0; t < parts; ++t) s += partials[t]; return s; }
        case AGG_MIN: { double m = std::numeric_limits<double>::infinity();  for (unsigned t = 0; t < parts; ++t) if (partials[t] < m) m = partials[t]; return m; }
        case AGG_MAX: { double m = -std::numeric_limits<double>::infinity(); for (unsigned t = 0; t < parts; ++t) if (partials[t] > m) m = partials[t]; return m; }
        default:      return static_cast<double>(n);
    }
}

// Null-aware double reduce (DM-3j across types): skip rows where nulls[i] != 0. Sentinels match
// matrix_cpu_reduce_all_f64 (SUM/COUNT 0, MIN +inf, MAX -inf). COUNT returns the non-null count.
inline double matrix_cpu_reduce_all_f64_nullable(const double* __restrict v, size_t n, MatrixAggOp op, const uint8_t* __restrict nulls) {
    if (!nulls) return matrix_cpu_reduce_all_f64(v, n, op);
    if (!matrix_cpu_use_mt(n)) {
        switch (op) {
            case AGG_SUM: { double s = 0.0; for (size_t i = 0; i < n; ++i) if (!nulls[i]) s += v[i]; return s; }
            case AGG_MIN: { double m = std::numeric_limits<double>::infinity();  for (size_t i = 0; i < n; ++i) { const double x = v[i]; if (!nulls[i] && x < m) m = x; } return m; }
            case AGG_MAX: { double m = -std::numeric_limits<double>::infinity(); for (size_t i = 0; i < n; ++i) { const double x = v[i]; if (!nulls[i] && x > m) m = x; } return m; }
            case AGG_COUNT:
            default:      { double c = 0.0; for (size_t i = 0; i < n; ++i) c += (!nulls[i]) ? 1.0 : 0.0; return c; }
        }
    }
    const unsigned T = matrix_cpu_mt_threads();
    const size_t chunk = (n + static_cast<size_t>(T) - 1) / static_cast<size_t>(T);
    const unsigned parts = static_cast<unsigned>((n + chunk - 1) / chunk);
    std::vector<double> partials(parts, (op == AGG_MIN) ? std::numeric_limits<double>::infinity()
                                            : (op == AGG_MAX ? -std::numeric_limits<double>::infinity() : 0.0));
    std::vector<std::thread> threads;
    threads.reserve(parts);
    for (unsigned t = 0; t < parts; ++t) {
        const size_t begin = static_cast<size_t>(t) * chunk;
        const size_t end = std::min(n, begin + chunk);
        threads.emplace_back([&, begin, end, t]() {
            const double* __restrict pv = v + begin;
            const uint8_t* __restrict pn = nulls + begin;
            const size_t c = end - begin;
            switch (op) {
                case AGG_SUM: { double s = 0.0; for (size_t i = 0; i < c; ++i) if (!pn[i]) s += pv[i]; partials[t] = s; break; }
                case AGG_MIN: { double m = std::numeric_limits<double>::infinity();  for (size_t i = 0; i < c; ++i) { const double x = pv[i]; if (!pn[i] && x < m) m = x; } partials[t] = m; break; }
                case AGG_MAX: { double m = -std::numeric_limits<double>::infinity(); for (size_t i = 0; i < c; ++i) { const double x = pv[i]; if (!pn[i] && x > m) m = x; } partials[t] = m; break; }
                case AGG_COUNT:
                default: { double cnt = 0.0; for (size_t i = 0; i < c; ++i) cnt += (!pn[i]) ? 1.0 : 0.0; partials[t] = cnt; break; }
            }
        });
    }
    for (auto& th : threads) th.join();
    switch (op) {
        case AGG_SUM: { double s = 0.0; for (unsigned t = 0; t < parts; ++t) s += partials[t]; return s; } // ordered merge
        case AGG_MIN: { double m = std::numeric_limits<double>::infinity();  for (unsigned t = 0; t < parts; ++t) if (partials[t] < m) m = partials[t]; return m; }
        case AGG_MAX: { double m = -std::numeric_limits<double>::infinity(); for (unsigned t = 0; t < parts; ++t) if (partials[t] > m) m = partials[t]; return m; }
        case AGG_COUNT:
        default: { double s = 0.0; for (unsigned t = 0; t < parts; ++t) s += partials[t]; return s; }
    }
}

struct MatrixPredicateF64 { MatrixCmp cmp = MatrixCmp::GT; double a = 0.0; double b = 0.0; };
inline bool matrix_pred_match_f64(double v, const MatrixPredicateF64& p) {
    switch (p.cmp) {
        case MatrixCmp::GE:      return v >= p.a;
        case MatrixCmp::LT:      return v <  p.a;
        case MatrixCmp::LE:      return v <= p.a;
        case MatrixCmp::EQ:      return v == p.a;
        case MatrixCmp::NE:      return v != p.a;
        case MatrixCmp::BETWEEN: return v >= p.a && v <= p.b;
        case MatrixCmp::GT:
        default:                 return v >  p.a;
    }
}
inline double matrix_cpu_reduce_pred_f64(const double* __restrict v, size_t n, const MatrixPredicateF64& p, MatrixAggOp op,
                                         const uint8_t* __restrict nulls = nullptr) {
    if (!matrix_cpu_use_mt(n)) {
        switch (op) {
            case AGG_SUM: { double s = 0.0; for (size_t i = 0; i < n; ++i) if ((!nulls || !nulls[i]) && matrix_pred_match_f64(v[i], p)) s += v[i]; return s; }
            case AGG_MIN: { double m = std::numeric_limits<double>::infinity();  for (size_t i = 0; i < n; ++i) if ((!nulls || !nulls[i]) && matrix_pred_match_f64(v[i], p) && v[i] < m) m = v[i]; return m; }
            case AGG_MAX: { double m = -std::numeric_limits<double>::infinity(); for (size_t i = 0; i < n; ++i) if ((!nulls || !nulls[i]) && matrix_pred_match_f64(v[i], p) && v[i] > m) m = v[i]; return m; }
            case AGG_COUNT:
            default:      { double c = 0.0; for (size_t i = 0; i < n; ++i) c += ((!nulls || !nulls[i]) && matrix_pred_match_f64(v[i], p)) ? 1.0 : 0.0; return c; }
        }
    }
    const unsigned T = matrix_cpu_mt_threads();
    const size_t chunk = (n + static_cast<size_t>(T) - 1) / static_cast<size_t>(T);
    const unsigned parts = static_cast<unsigned>((n + chunk - 1) / chunk);
    std::vector<double> partials(parts, (op == AGG_MIN) ? std::numeric_limits<double>::infinity()
                                            : (op == AGG_MAX ? -std::numeric_limits<double>::infinity() : 0.0));
    std::vector<std::thread> threads;
    threads.reserve(parts);
    for (unsigned t = 0; t < parts; ++t) {
        const size_t begin = static_cast<size_t>(t) * chunk;
        const size_t end = std::min(n, begin + chunk);
        threads.emplace_back([&, begin, end, t]() {
            const double* __restrict pv = v + begin;
            const uint8_t* __restrict pn = nulls ? (nulls + begin) : nullptr;
            const size_t c = end - begin;
            switch (op) {
                case AGG_SUM: { double s = 0.0; for (size_t i = 0; i < c; ++i) { const double x = pv[i]; if ((!pn || !pn[i]) && matrix_pred_match_f64(x, p)) s += x; } partials[t] = s; break; }
                case AGG_MIN: { double m = std::numeric_limits<double>::infinity();  for (size_t i = 0; i < c; ++i) { const double x = pv[i]; if ((!pn || !pn[i]) && matrix_pred_match_f64(x, p) && x < m) m = x; } partials[t] = m; break; }
                case AGG_MAX: { double m = -std::numeric_limits<double>::infinity(); for (size_t i = 0; i < c; ++i) { const double x = pv[i]; if ((!pn || !pn[i]) && matrix_pred_match_f64(x, p) && x > m) m = x; } partials[t] = m; break; }
                case AGG_COUNT:
                default: { double cnt = 0.0; for (size_t i = 0; i < c; ++i) { const double x = pv[i]; cnt += ((!pn || !pn[i]) && matrix_pred_match_f64(x, p)) ? 1.0 : 0.0; } partials[t] = cnt; break; }
            }
        });
    }
    for (auto& th : threads) th.join();
    switch (op) {
        case AGG_SUM: { double s = 0.0; for (unsigned t = 0; t < parts; ++t) s += partials[t]; return s; } // ordered merge
        case AGG_MIN: { double m = std::numeric_limits<double>::infinity();  for (unsigned t = 0; t < parts; ++t) if (partials[t] < m) m = partials[t]; return m; }
        case AGG_MAX: { double m = -std::numeric_limits<double>::infinity(); for (unsigned t = 0; t < parts; ++t) if (partials[t] > m) m = partials[t]; return m; }
        case AGG_COUNT:
        default: { double s = 0.0; for (unsigned t = 0; t < parts; ++t) s += partials[t]; return s; }
    }
}

// A structured analytical query over catalog columns (value_col / key_col > 0). has_filter applies
// WHERE value <cmp> threshold (BETWEEN uses [threshold, upper]); grouped applies GROUP BY key_col into num_groups dense buckets.
struct MatrixQuery {
    uint64_t    value_col  = 0;
    MatrixAggOp agg        = AGG_COUNT;
    bool        has_filter = false;
    uint32_t    threshold  = 0;
    MatrixCmp   cmp        = MatrixCmp::GT;   // comparison op for the filter (default keeps value>threshold)
    uint32_t    upper      = 0;               // BETWEEN's inclusive upper bound (ignored for other ops)
    int64_t     lo_i64     = 0;   // int64 filter primary bound / BETWEEN lower (I64 columns)
    int64_t     hi_i64     = 0;   // int64 filter BETWEEN upper (I64 columns)
    double      lo_f64     = 0.0; // double filter primary bound / BETWEEN lower (F64 columns)
    double      hi_f64     = 0.0; // double filter BETWEEN upper (F64 columns)
    bool        grouped    = false;
    uint64_t    key_col    = 0;
    uint32_t    num_groups = 0;
    // limit crosses the wire (matrix_serialize_request round-trips it byte-for-byte) but has NO effect via
    // the network QUERY dispatch today: serve_core calls execute_query()/execute_query_impl(), which never
    // reads q.limit -- top-N (ORDER BY agg DESC LIMIT n) only exists via top_query(sql), a separate
    // SQL-string CLI helper that calls top_groups() directly and isn't reachable from the wire protocol.
    // A network client that sets limit gets a normal (non-top-N) query result, not silently wrong data,
    // but also not top-N -- this is a missing feature, not a data-corruption risk. Wiring top-N into
    // serve_core's QUERY case is the fix; not done here (out of scope for the field-dropping bug this
    // struct's other fields were fixed for).
    uint64_t    limit      = 0;
    uint64_t    filter_col = 0;   // cross-column WHERE: u32 column the filter reads (0 = filter the value column itself)
};

// Result of CPUMockEngine::execute_query — OK or a specific input-validation rejection (the query
// boundary never crashes on caller input; on any ERR the out vector is left empty).
enum class MatrixQueryStatus { OK, ERR_UNKNOWN_COLUMN, ERR_INVALID_GROUP, ERR_TOO_MANY_GROUPS, ERR_UNSUPPORTED_TYPE, ERR_PARSE };

// Grouped reduction core (GROUP BY key). Filtered==true applies WHERE matrix_pred_match(value, pred) (compiled
// out when false via if constexpr, so the unfiltered path is byte-identical to the original). Dense
// groups [0, num_groups); keys >= num_groups ignored; out initialized per op (empty-group sentinels
// match matrix_cpu_reduce: COUNT/SUM/MAX -> 0, MIN -> UINT64_MAX). SUM accumulates in u64. One pass;
// the op branch is inside the loop because grouped reduction is scatter-bound (random out[k] writes),
// not branch-bound.
template <bool Filtered>
inline void matrix_group_reduce_impl(const uint32_t* __restrict keys, const uint32_t* __restrict values, size_t n,
                                     uint32_t num_groups, MatrixAggOp op, const MatrixPredicate& pred, uint64_t* out,
                                     const uint8_t* __restrict nulls = nullptr) {
    const uint64_t init = (op == AGG_MIN) ? UINT64_MAX : 0;
    for (uint32_t g = 0; g < num_groups; ++g) out[g] = init;
    if (!matrix_cpu_group_use_mt(n, num_groups)) {
        for (size_t i = 0; i < n; ++i) {
            if (nulls && nulls[i]) continue;                     // NULL row: excluded from every group aggregate
            const uint32_t k = keys[i];
            if (k >= num_groups) continue;                       // out-of-range key: ignored
            const uint32_t v = values[i];
            if constexpr (Filtered) { if (!matrix_pred_match(v, pred)) continue; }  // WHERE predicate
            switch (op) {
                case AGG_SUM:   out[k] += v; break;
                case AGG_MIN:   if (v < out[k]) out[k] = v; break;
                case AGG_MAX:   if (v > out[k]) out[k] = v; break;
                case AGG_COUNT:
                default:        out[k] += 1; break;
            }
        }
        return;
    }
    // MT: per-thread partial out buffers (deterministic contiguous chunks), then ordered merge.
    const unsigned T = matrix_cpu_mt_threads();
    const size_t chunk = (n + static_cast<size_t>(T) - 1) / static_cast<size_t>(T);
    const unsigned parts = static_cast<unsigned>((n + chunk - 1) / chunk);
    std::vector<std::vector<uint64_t>> partials(parts, std::vector<uint64_t>(num_groups, init));
    std::vector<std::thread> threads;
    threads.reserve(parts);
    try {
        for (unsigned t = 0; t < parts; ++t) {
            const size_t begin = static_cast<size_t>(t) * chunk;
            const size_t end = std::min(n, begin + chunk);
            threads.emplace_back([&, begin, end, t]() {
                uint64_t* __restrict lo = partials[t].data();
                const uint32_t* __restrict pk = keys + begin;
                const uint32_t* __restrict pv = values + begin;
                const uint8_t* __restrict pn = nulls ? (nulls + begin) : nullptr;
                const size_t c = end - begin;
                for (size_t i = 0; i < c; ++i) {
                    if (pn && pn[i]) continue;
                    const uint32_t k = pk[i];
                    if (k >= num_groups) continue;
                    const uint32_t v = pv[i];
                    if constexpr (Filtered) { if (!matrix_pred_match(v, pred)) continue; }
                    switch (op) {
                        case AGG_SUM:   lo[k] += v; break;
                        case AGG_MIN:   if (v < lo[k]) lo[k] = v; break;
                        case AGG_MAX:   if (v > lo[k]) lo[k] = v; break;
                        case AGG_COUNT:
                        default:        lo[k] += 1; break;
                    }
                }
            });
        }
    } catch (...) {
        for (auto& th : threads) th.join();
        throw;
    }
    for (auto& th : threads) th.join();
    // Ordered merge (deterministic): combine partials in thread-index order.
    for (unsigned t = 0; t < parts; ++t) {
        const uint64_t* __restrict po = partials[t].data();
        switch (op) {
            case AGG_SUM:
            case AGG_COUNT:
                for (uint32_t g = 0; g < num_groups; ++g) out[g] += po[g];
                break;
            case AGG_MIN:
                for (uint32_t g = 0; g < num_groups; ++g) { const uint64_t v = po[g]; if (v < out[g]) out[g] = v; }
                break;
            case AGG_MAX:
            default:
                for (uint32_t g = 0; g < num_groups; ++g) { const uint64_t v = po[g]; if (v > out[g]) out[g] = v; }
                break;
        }
    }
}
// GROUP BY key (all rows). Unchanged signature from GBY-1 — now a thin wrapper. `nulls` (default none) skips NULL rows.
inline void matrix_cpu_group_reduce(const uint32_t* keys, const uint32_t* values, size_t n,
                                    uint32_t num_groups, MatrixAggOp op, uint64_t* out, const uint8_t* nulls = nullptr) {
    matrix_group_reduce_impl<false>(keys, values, n, num_groups, op, MatrixPredicate{}, out, nulls);
}
// GROUP BY key WHERE value > threshold.
inline void matrix_cpu_group_reduce_where(const uint32_t* keys, const uint32_t* values, size_t n,
                                          uint32_t num_groups, MatrixAggOp op, uint32_t threshold, uint64_t* out) {
    matrix_group_reduce_impl<true>(keys, values, n, num_groups, op, MatrixPredicate{MatrixCmp::GT, threshold, 0}, out);
}
inline void matrix_cpu_group_reduce_pred(const uint32_t* keys, const uint32_t* values, size_t n,
                                         uint32_t num_groups, MatrixAggOp op, const MatrixPredicate& pred, uint64_t* out,
                                         const uint8_t* nulls = nullptr) {
    matrix_group_reduce_impl<true>(keys, values, n, num_groups, op, pred, out, nulls);
}

// Grouped reduction over an int64 value column keyed by a uint32 key column (dense group ids). Same
// semantics as matrix_group_reduce_impl but values + accumulators are signed int64. Empty-group
// sentinels: COUNT/SUM 0, MIN INT64_MAX, MAX INT64_MIN. NOTE: MAX inits to INT64_MIN (not 0) because
// int64 values may be negative. Filtered applies the int64 predicate.
template <bool Filtered>
inline void matrix_group_reduce_i64_impl(const uint32_t* __restrict keys, const int64_t* __restrict values, size_t n,
                                         uint32_t num_groups, MatrixAggOp op, const MatrixPredicateI64& pred, int64_t* out,
                                         const uint8_t* __restrict nulls = nullptr) {
    const int64_t init = (op == AGG_MIN) ? INT64_MAX : (op == AGG_MAX ? INT64_MIN : 0);
    for (uint32_t g = 0; g < num_groups; ++g) out[g] = init;
    if (!matrix_cpu_group_use_mt(n, num_groups)) {
        for (size_t i = 0; i < n; ++i) {
            if (nulls && nulls[i]) continue;                     // NULL row: excluded
            const uint32_t k = keys[i];
            if (k >= num_groups) continue;
            const int64_t v = values[i];
            if constexpr (Filtered) { if (!matrix_pred_match_i64(v, pred)) continue; }
            switch (op) {
                case AGG_SUM:   out[k] += v; break;
                case AGG_MIN:   if (v < out[k]) out[k] = v; break;
                case AGG_MAX:   if (v > out[k]) out[k] = v; break;
                case AGG_COUNT:
                default:        out[k] += 1; break;
            }
        }
        return;
    }
    const unsigned T = matrix_cpu_mt_threads();
    const size_t chunk = (n + static_cast<size_t>(T) - 1) / static_cast<size_t>(T);
    const unsigned parts = static_cast<unsigned>((n + chunk - 1) / chunk);
    std::vector<std::vector<int64_t>> partials(parts, std::vector<int64_t>(num_groups, init));
    std::vector<std::thread> threads;
    threads.reserve(parts);
    try {
        for (unsigned t = 0; t < parts; ++t) {
            const size_t begin = static_cast<size_t>(t) * chunk;
            const size_t end = std::min(n, begin + chunk);
            threads.emplace_back([&, begin, end, t]() {
                int64_t* __restrict lo = partials[t].data();
                const uint32_t* __restrict pk = keys + begin;
                const int64_t* __restrict pv = values + begin;
                const uint8_t* __restrict pn = nulls ? (nulls + begin) : nullptr;
                const size_t c = end - begin;
                for (size_t i = 0; i < c; ++i) {
                    if (pn && pn[i]) continue;
                    const uint32_t k = pk[i];
                    if (k >= num_groups) continue;
                    const int64_t v = pv[i];
                    if constexpr (Filtered) { if (!matrix_pred_match_i64(v, pred)) continue; }
                    switch (op) {
                        case AGG_SUM:   lo[k] += v; break;
                        case AGG_MIN:   if (v < lo[k]) lo[k] = v; break;
                        case AGG_MAX:   if (v > lo[k]) lo[k] = v; break;
                        case AGG_COUNT:
                        default:        lo[k] += 1; break;
                    }
                }
            });
        }
    } catch (...) {
        for (auto& th : threads) th.join();
        throw;
    }
    for (auto& th : threads) th.join();
    for (unsigned t = 0; t < parts; ++t) {
        const int64_t* __restrict po = partials[t].data();
        switch (op) {
            case AGG_SUM:
            case AGG_COUNT:
                for (uint32_t g = 0; g < num_groups; ++g) out[g] += po[g];
                break;
            case AGG_MIN:
                for (uint32_t g = 0; g < num_groups; ++g) { const int64_t v = po[g]; if (v < out[g]) out[g] = v; }
                break;
            case AGG_MAX:
            default:
                for (uint32_t g = 0; g < num_groups; ++g) { const int64_t v = po[g]; if (v > out[g]) out[g] = v; }
                break;
        }
    }
}
inline void matrix_cpu_group_reduce_i64(const uint32_t* keys, const int64_t* values, size_t n,
                                        uint32_t num_groups, MatrixAggOp op, int64_t* out, const uint8_t* nulls = nullptr) {
    matrix_group_reduce_i64_impl<false>(keys, values, n, num_groups, op, MatrixPredicateI64{}, out, nulls);
}
inline void matrix_cpu_group_reduce_i64_pred(const uint32_t* keys, const int64_t* values, size_t n,
                                             uint32_t num_groups, MatrixAggOp op, const MatrixPredicateI64& pred, int64_t* out,
                                             const uint8_t* nulls = nullptr) {
    matrix_group_reduce_i64_impl<true>(keys, values, n, num_groups, op, pred, out, nulls);
}

// Grouped reduction over a double value column keyed by a uint32 key column (dense group ids). Double
// accumulators; empty-group sentinels COUNT/SUM 0.0, MIN +inf, MAX -inf (MAX inits -inf so a negative
// group yields the right max). Filtered applies the double predicate.
template <bool Filtered>
inline void matrix_group_reduce_f64_impl(const uint32_t* __restrict keys, const double* __restrict values, size_t n,
                                         uint32_t num_groups, MatrixAggOp op, const MatrixPredicateF64& pred, double* out,
                                         const uint8_t* __restrict nulls = nullptr) {
    const double init = (op == AGG_MIN) ? std::numeric_limits<double>::infinity()
                      : (op == AGG_MAX ? -std::numeric_limits<double>::infinity() : 0.0);
    for (uint32_t g = 0; g < num_groups; ++g) out[g] = init;
    if (!matrix_cpu_group_use_mt(n, num_groups)) {
        for (size_t i = 0; i < n; ++i) {
            if (nulls && nulls[i]) continue;                     // NULL row: excluded
            const uint32_t k = keys[i];
            if (k >= num_groups) continue;
            const double v = values[i];
            if constexpr (Filtered) { if (!matrix_pred_match_f64(v, pred)) continue; }
            switch (op) {
                case AGG_SUM:   out[k] += v; break;
                case AGG_MIN:   if (v < out[k]) out[k] = v; break;
                case AGG_MAX:   if (v > out[k]) out[k] = v; break;
                case AGG_COUNT:
                default:        out[k] += 1.0; break;
            }
        }
        return;
    }
    const unsigned T = matrix_cpu_mt_threads();
    const size_t chunk = (n + static_cast<size_t>(T) - 1) / static_cast<size_t>(T);
    const unsigned parts = static_cast<unsigned>((n + chunk - 1) / chunk);
    std::vector<std::vector<double>> partials(parts, std::vector<double>(num_groups, init));
    std::vector<std::thread> threads;
    threads.reserve(parts);
    try {
        for (unsigned t = 0; t < parts; ++t) {
            const size_t begin = static_cast<size_t>(t) * chunk;
            const size_t end = std::min(n, begin + chunk);
            threads.emplace_back([&, begin, end, t]() {
                double* __restrict lo = partials[t].data();
                const uint32_t* __restrict pk = keys + begin;
                const double* __restrict pv = values + begin;
                const uint8_t* __restrict pn = nulls ? (nulls + begin) : nullptr;
                const size_t c = end - begin;
                for (size_t i = 0; i < c; ++i) {
                    if (pn && pn[i]) continue;
                    const uint32_t k = pk[i];
                    if (k >= num_groups) continue;
                    const double v = pv[i];
                    if constexpr (Filtered) { if (!matrix_pred_match_f64(v, pred)) continue; }
                    switch (op) {
                        case AGG_SUM:   lo[k] += v; break;
                        case AGG_MIN:   if (v < lo[k]) lo[k] = v; break;
                        case AGG_MAX:   if (v > lo[k]) lo[k] = v; break;
                        case AGG_COUNT:
                        default:        lo[k] += 1.0; break;
                    }
                }
            });
        }
    } catch (...) {
        for (auto& th : threads) th.join();
        throw;
    }
    for (auto& th : threads) th.join();
    // Ordered merge (deterministic per fixed T). f64 SUM merged left-to-right per group; not ST-identical (FP non-assoc) — expect epsilon, not bit-exact.
    for (unsigned t = 0; t < parts; ++t) {
        const double* __restrict po = partials[t].data();
        switch (op) {
            case AGG_SUM:
            case AGG_COUNT:
                for (uint32_t g = 0; g < num_groups; ++g) out[g] += po[g];
                break;
            case AGG_MIN:
                for (uint32_t g = 0; g < num_groups; ++g) { const double v = po[g]; if (v < out[g]) out[g] = v; }
                break;
            case AGG_MAX:
            default:
                for (uint32_t g = 0; g < num_groups; ++g) { const double v = po[g]; if (v > out[g]) out[g] = v; }
                break;
        }
    }
}
inline void matrix_cpu_group_reduce_f64(const uint32_t* keys, const double* values, size_t n,
                                        uint32_t num_groups, MatrixAggOp op, double* out, const uint8_t* nulls = nullptr) {
    matrix_group_reduce_f64_impl<false>(keys, values, n, num_groups, op, MatrixPredicateF64{}, out, nulls);
}
inline void matrix_cpu_group_reduce_f64_pred(const uint32_t* keys, const double* values, size_t n,
                                             uint32_t num_groups, MatrixAggOp op, const MatrixPredicateF64& pred, double* out,
                                             const uint8_t* nulls = nullptr) {
    matrix_group_reduce_f64_impl<true>(keys, values, n, num_groups, op, pred, out, nulls);
}

// --- Cross-column scalar reduce: aggregate the VALUE column `a` over rows where the u32 filter predicate
// `p` holds on a DIFFERENT, aligned column `f` (the analytical "SELECT agg(value) WHERE other <pred>").
// Filter column is u32 (covers dict-encoded strings + u32 dims); value is u32/i64/f64. Same empty-set
// sentinels as matrix_cpu_reduce_all*. COUNT returns the number of rows matching the filter. ---
inline uint64_t matrix_cpu_reduce_filtered_by(const uint32_t* f, const MatrixPredicate& p, const uint32_t* a, size_t n, MatrixAggOp op) {
    switch (op) {
        case AGG_SUM: { uint64_t s = 0; for (size_t i = 0; i < n; ++i) if (matrix_pred_match(f[i], p)) s += a[i]; return s; }
        case AGG_MIN: { uint64_t m = UINT64_MAX; for (size_t i = 0; i < n; ++i) if (matrix_pred_match(f[i], p) && a[i] < m) m = a[i]; return m; }
        case AGG_MAX: { uint64_t m = 0; for (size_t i = 0; i < n; ++i) if (matrix_pred_match(f[i], p) && a[i] > m) m = a[i]; return m; }
        case AGG_COUNT:
        default:      { uint64_t c = 0; for (size_t i = 0; i < n; ++i) c += matrix_pred_match(f[i], p); return c; }
    }
}
inline int64_t matrix_cpu_reduce_filtered_by_i64(const uint32_t* f, const MatrixPredicate& p, const int64_t* a, size_t n, MatrixAggOp op) {
    switch (op) {
        case AGG_SUM: { int64_t s = 0; for (size_t i = 0; i < n; ++i) if (matrix_pred_match(f[i], p)) s += a[i]; return s; }
        case AGG_MIN: { int64_t m = INT64_MAX; for (size_t i = 0; i < n; ++i) if (matrix_pred_match(f[i], p) && a[i] < m) m = a[i]; return m; }
        case AGG_MAX: { int64_t m = INT64_MIN; for (size_t i = 0; i < n; ++i) if (matrix_pred_match(f[i], p) && a[i] > m) m = a[i]; return m; }
        case AGG_COUNT:
        default:      { int64_t c = 0; for (size_t i = 0; i < n; ++i) c += matrix_pred_match(f[i], p); return c; }
    }
}
inline double matrix_cpu_reduce_filtered_by_f64(const uint32_t* f, const MatrixPredicate& p, const double* a, size_t n, MatrixAggOp op) {
    switch (op) {
        case AGG_SUM: { double s = 0.0; for (size_t i = 0; i < n; ++i) if (matrix_pred_match(f[i], p)) s += a[i]; return s; }
        case AGG_MIN: { double m = std::numeric_limits<double>::infinity();  for (size_t i = 0; i < n; ++i) if (matrix_pred_match(f[i], p) && a[i] < m) m = a[i]; return m; }
        case AGG_MAX: { double m = -std::numeric_limits<double>::infinity(); for (size_t i = 0; i < n; ++i) if (matrix_pred_match(f[i], p) && a[i] > m) m = a[i]; return m; }
        case AGG_COUNT:
        default:      { double c = 0.0; for (size_t i = 0; i < n; ++i) c += matrix_pred_match(f[i], p); return c; }
    }
}

// --- Grouped cross-column reduce: GROUP BY `keys`, aggregate `values`, over rows where the u32 filter
// predicate `fp` holds on a separate aligned column `f` ("SELECT agg(value) WHERE dim <pred> GROUP BY key").
// Per-group out[] carries the same encoding/sentinels as matrix_cpu_group_reduce[_i64/_f64]. ---
inline void matrix_cpu_group_reduce_filtered_by(const uint32_t* keys, const uint32_t* f, const MatrixPredicate& fp,
                                                const uint32_t* values, size_t n, uint32_t num_groups, MatrixAggOp op, uint64_t* out) {
    for (uint32_t g = 0; g < num_groups; ++g) out[g] = (op == AGG_MIN) ? UINT64_MAX : 0;
    for (size_t i = 0; i < n; ++i) {
        const uint32_t k = keys[i];
        if (k >= num_groups || !matrix_pred_match(f[i], fp)) continue;
        const uint32_t v = values[i];
        switch (op) {
            case AGG_SUM: out[k] += v; break;
            case AGG_MIN: if (v < out[k]) out[k] = v; break;
            case AGG_MAX: if (v > out[k]) out[k] = v; break;
            case AGG_COUNT: default: out[k] += 1; break;
        }
    }
}
inline void matrix_cpu_group_reduce_filtered_by_i64(const uint32_t* keys, const uint32_t* f, const MatrixPredicate& fp,
                                                    const int64_t* values, size_t n, uint32_t num_groups, MatrixAggOp op, int64_t* out) {
    for (uint32_t g = 0; g < num_groups; ++g) out[g] = (op == AGG_MIN) ? INT64_MAX : (op == AGG_MAX ? INT64_MIN : 0);
    for (size_t i = 0; i < n; ++i) {
        const uint32_t k = keys[i];
        if (k >= num_groups || !matrix_pred_match(f[i], fp)) continue;
        const int64_t v = values[i];
        switch (op) {
            case AGG_SUM: out[k] += v; break;
            case AGG_MIN: if (v < out[k]) out[k] = v; break;
            case AGG_MAX: if (v > out[k]) out[k] = v; break;
            case AGG_COUNT: default: out[k] += 1; break;
        }
    }
}
inline void matrix_cpu_group_reduce_filtered_by_f64(const uint32_t* keys, const uint32_t* f, const MatrixPredicate& fp,
                                                    const double* values, size_t n, uint32_t num_groups, MatrixAggOp op, double* out) {
    const double inf = std::numeric_limits<double>::infinity();
    for (uint32_t g = 0; g < num_groups; ++g) out[g] = (op == AGG_MIN) ? inf : (op == AGG_MAX ? -inf : 0.0);
    for (size_t i = 0; i < n; ++i) {
        const uint32_t k = keys[i];
        if (k >= num_groups || !matrix_pred_match(f[i], fp)) continue;
        const double v = values[i];
        switch (op) {
            case AGG_SUM: out[k] += v; break;
            case AGG_MIN: if (v < out[k]) out[k] = v; break;
            case AGG_MAX: if (v > out[k]) out[k] = v; break;
            case AGG_COUNT: default: out[k] += 1.0; break;
        }
    }
}

/**
 * @brief Stable counting-sort of a batch by owning page (the "bin in the batcher" step).
 * Fills `binned` with the queries grouped by page — order within a page preserved, so
 * same-slot writes keep batch order and last-writer-wins is deterministic. `offsets`
 * is a CSR index: page p's queries are binned[offsets[p] .. offsets[p+1]).
 * Caller owns the buffers (binned >= count, offsets >= PAGE_COUNT+1) — zero alloc here.
 */
inline void matrix_bin_by_page(const DatabaseQuery* batch, size_t count,
                               DatabaseQuery* binned, uint32_t* offsets) {
    uint32_t counts[MATRIX_PAGE_COUNT] = {0};
    for (size_t i = 0; i < count; ++i) {
        counts[matrix_page_of(batch[i].query_id)]++;
    }
    offsets[0] = 0;
    for (size_t p = 0; p < MATRIX_PAGE_COUNT; ++p) {
        offsets[p + 1] = offsets[p] + counts[p];
    }
    uint32_t cursor[MATRIX_PAGE_COUNT];
    for (size_t p = 0; p < MATRIX_PAGE_COUNT; ++p) cursor[p] = offsets[p];
    for (size_t i = 0; i < count; ++i) {
        const size_t p = matrix_page_of(batch[i].query_id);
        binned[cursor[p]++] = batch[i];
    }
}
