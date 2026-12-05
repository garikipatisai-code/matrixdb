// M5 Step2: zero-borrow DEVICE delta merge for HTAP ColumnDeltas.
// Covers: appends, overwrites of min/max/sum rows, pred, NULL masks, 1000+ deltas.
// Asserts: GPU==CPU, cold_borrows==0, no HOST migrate (tier stays DEVICE).
// Build (Colab T4):
//   nvcc -std=c++17 -O3 -x cu -D_GNU_SOURCE -Xcompiler -pthread -DMATRIX_USE_CUDA test_gpu_htap_sync.cu -o /tmp/tght && /tmp/tght
#include "compute_mock.cpp"
#include "compute_cuda.cuh"
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

static const MatrixAggOp OPS[] = {AGG_COUNT, AGG_SUM, AGG_MIN, AGG_MAX};
static const char* ON[] = {"COUNT", "SUM", "MIN", "MAX"};

static uint64_t q(CPUMockEngine& eng, uint64_t id, MatrixAggOp op, bool has_filter=false, MatrixCmp cmp=MatrixCmp::GT, uint32_t th=0, uint32_t up=0) {
    MatrixQuery mq{}; mq.value_col = id; mq.agg = op; mq.has_filter = has_filter; mq.cmp = cmp; mq.threshold = th; mq.upper = up;
    std::vector<uint64_t> out; auto st = eng.execute_query(mq, out); assert(st == MatrixQueryStatus::OK && out.size()==1); return out[0];
}

static void check_eq(CPUMockEngine& gpu, CPUMockEngine& cpu, uint64_t id, const char* label) {
    for (int filt = 0; filt < 2; ++filt) {
        for (int k = 0; k < 4; ++k) {
            const bool hf = (filt == 1);
            const uint64_t g = q(gpu, id, OPS[k], hf, MatrixCmp::GT, 500, 0);
            const uint64_t c = q(cpu, id, OPS[k], hf, MatrixCmp::GT, 500, 0);
            std::printf("  [%s] %s %-5s GPU=%llu CPU=%llu %s\n", label, hf?"GT500":"all", ON[k],
                        (unsigned long long)g, (unsigned long long)c, g==c?"OK":"MISMATCH");
            assert(g == c && "GPU delta merge must match CPU");
        }
    }
}

static void assert_device_no_borrow(CPUMockEngine& eng, uint64_t id, uint64_t borrows_before, const char* label) {
    const auto st = eng.stats();
    std::printf("  [%s] tier=%d cold_borrows(before=%llu after=%llu) delta_count=%zu\n",
                label, (int)eng.column_tier(id), (unsigned long long)borrows_before,
                (unsigned long long)st.cold_borrows, eng.column_delta_count(id));
    assert(eng.column_tier(id) == MemorySpace::DEVICE && "column must remain DEVICE (no HOST migrate)");
    assert(st.cold_borrows == borrows_before && "no cold_borrows on DEVICE delta merge");
}

int main() {
    // --- Case 1: appends + overwrites of min/max/sum rows, no nulls ---
    {
        std::printf("CASE1: appends+overwrites (min/max/sum), no nulls\n");
        const size_t N = 1024;
        std::vector<uint32_t> base(N);
        for (size_t i = 0; i < N; ++i) base[i] = (uint32_t)(i % 1000); // 0..999, min=0 at i=0, max=999 at i=999
        CPUMockEngine gpu, cpu;
        gpu.load_scan_column(1, base.data(), N);
        cpu.load_scan_column(1, base.data(), N);
        gpu.enable_htap_sync(1);
        cpu.enable_htap_sync(1);
        assert(gpu.pin_device(1) && "pin_device failed");

        // overwrite min row (i=0, value 0 -> 500) and max row (i=999, value 999 -> 1)
        // and overwrite a middle row affecting SUM; add appends beyond range
        struct D { uint64_t k; uint64_t v; } deltas[] = {
            {0, 500},      // old min 0 -> 500
            {999, 1},      // old max 999 -> 1
            {10, 2000},    // bump a row
            {1024, 42},    // append
            {1025, 777},   // append (new max)
        };
        for (auto &d : deltas) { gpu.begin(); gpu.txn_put(d.k, d.v); gpu.commit(); cpu.begin(); cpu.txn_put(d.k, d.v); cpu.commit(); }

        const uint64_t b0 = gpu.stats().cold_borrows;
        check_eq(gpu, cpu, 1, "case1");
        assert_device_no_borrow(gpu, 1, b0, "case1");
    }

    // --- Case 2: predicate + 1000+ deltas (mix overwrites and appends) ---
    {
        std::printf("CASE2: 1000+ deltas with predicate\n");
        const size_t N = 4096;
        std::vector<uint32_t> base(N);
        for (size_t i = 0; i < N; ++i) base[i] = (uint32_t)(i % 1000);
        CPUMockEngine gpu, cpu;
        gpu.load_scan_column(2, base.data(), N);
        cpu.load_scan_column(2, base.data(), N);
        gpu.enable_htap_sync(2); cpu.enable_htap_sync(2);
        assert(gpu.pin_device(2));

        // 1200 deltas: overwrite first 600 rows, append 600 new rows
        for (uint64_t i = 0; i < 600; ++i) {
            uint64_t nv = (i % 2 == 0) ? 2000 : 10; // some pass GT500, some don't
            gpu.begin(); gpu.txn_put(i, nv); gpu.commit();
            cpu.begin(); cpu.txn_put(i, nv); cpu.commit();
        }
        for (uint64_t i = 0; i < 600; ++i) {
            uint64_t key = (uint64_t)N + i;
            uint64_t nv = (i % 3 == 0) ? 900 : 100;
            gpu.begin(); gpu.txn_put(key, nv); gpu.commit();
            cpu.begin(); cpu.txn_put(key, nv); cpu.commit();
        }
        assert(gpu.column_delta_count(2) == 1200);

        const uint64_t b0 = gpu.stats().cold_borrows;
        check_eq(gpu, cpu, 2, "case2");
        // also explicit pred checks
        for (int k=0;k<4;++k) {
            uint64_t g = q(gpu,2,OPS[k],true,MatrixCmp::LE,300,0);
            uint64_t c = q(cpu,2,OPS[k],true,MatrixCmp::LE,300,0);
            std::printf("  [case2] LE300 %-5s GPU=%llu CPU=%llu %s\n", ON[k], (unsigned long long)g,(unsigned long long)c,g==c?"OK":"MISMATCH");
            assert(g==c);
        }
        assert_device_no_borrow(gpu, 2, b0, "case2-1000+");
    }

    // --- Case 3: NULL masks + delta overwrites (overridden clears NULL) ---
    {
        std::printf("CASE3: NULL masks + delta override clears NULL\n");
        const size_t N = 256;
        std::vector<uint32_t> base(N);
        std::vector<uint8_t> nulls(N, 0);
        for (size_t i = 0; i < N; ++i) { base[i] = (uint32_t)(i + 1); nulls[i] = (i % 4 == 0) ? 1 : 0; } // every 4th is NULL
        CPUMockEngine gpu, cpu;
        gpu.load_scan_column(3, base.data(), N);
        cpu.load_scan_column(3, base.data(), N);
        gpu.set_column_nulls(3, nulls);
        cpu.set_column_nulls(3, nulls);
        gpu.enable_htap_sync(3); cpu.enable_htap_sync(3);
        assert(gpu.pin_device(3));

        // overwrite a NULL row (index 4 is NULL, base value 5) with a real value -> should become visible
        // overwrite a non-NULL row (index 5, value 6) with new value
        // append out-of-range
        struct D { uint64_t k; uint64_t v; } deltas[] = {
            {4, 100},   // was NULL, now 100 (overridden clears NULL)
            {8, 200},   // was NULL, now 200
            {5, 999},   // was non-null 6, now 999
            {300, 50},  // append
        };
        for (auto &d : deltas) { gpu.begin(); gpu.txn_put(d.k, d.v); gpu.commit(); cpu.begin(); cpu.txn_put(d.k, d.v); cpu.commit(); }

        const uint64_t b0 = gpu.stats().cold_borrows;
        check_eq(gpu, cpu, 3, "case3-nulls");
        // unfiltered explicit
        for (int k=0;k<4;++k) {
            uint64_t g=q(gpu,3,OPS[k]); uint64_t c=q(cpu,3,OPS[k]);
            std::printf("  [case3] all %-5s GPU=%llu CPU=%llu %s\n", ON[k], (unsigned long long)g,(unsigned long long)c,g==c?"OK":"MISMATCH");
            assert(g==c);
        }
        assert_device_no_borrow(gpu, 3, b0, "case3");
    }

    // --- Case 4: overwrite min/max/sum rows explicitly (stress) ---
    {
        std::printf("CASE4: overwrite min/max/sum rows\n");
        std::vector<uint32_t> base = {10, 20, 30, 40, 50};
        CPUMockEngine gpu, cpu;
        gpu.load_scan_column(4, base.data(), base.size());
        cpu.load_scan_column(4, base.data(), base.size());
        gpu.enable_htap_sync(4); cpu.enable_htap_sync(4);
        assert(gpu.pin_device(4));

        // overwrite max (idx 4 = 50) to small, overwrite min (idx 0 = 10) to large
        gpu.begin(); gpu.txn_put(4, 1); gpu.commit();
        cpu.begin(); cpu.txn_put(4, 1); cpu.commit();
        gpu.begin(); gpu.txn_put(0, 100); gpu.commit();
        cpu.begin(); cpu.txn_put(0, 100); cpu.commit();
        // overwrite middle affecting sum
        gpu.begin(); gpu.txn_put(2, 500); gpu.commit();
        cpu.begin(); cpu.txn_put(2, 500); cpu.commit();

        const uint64_t b0 = gpu.stats().cold_borrows;
        check_eq(gpu, cpu, 4, "case4");
        // specific expectations (CPU reference also checked, but be explicit)
        assert(q(gpu,4,AGG_SUM) == (100 + 20 + 500 + 40 + 1));
        assert(q(gpu,4,AGG_MIN) == 1);
        assert(q(gpu,4,AGG_MAX) == 500);
        assert(q(gpu,4,AGG_COUNT) == 5);
        assert_device_no_borrow(gpu, 4, b0, "case4");
    }

    std::printf("ALL M5 STEP2 GPU HTAP SYNC TESTS PASSED\n");
    return 0;
}
