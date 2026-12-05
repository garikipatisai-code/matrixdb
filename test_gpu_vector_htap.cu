// M8 Step1: VectorColumn + fused filtered top-K (CPU oracle + GPU dev path).
// TDD RED skeleton: expects FAIL until implementation lands.
// Build: nvcc -std=c++17 -O3 -x cu -D_GNU_SOURCE -Xcompiler -pthread -DMATRIX_USE_CUDA test_gpu_vector_htap.cu -o /tmp/tvht && /tmp/tvht
#include "compute_mock.cpp"
#include "compute_cuda.cuh"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <vector>

static bool feq(float a, float b, float eps=1e-4f){ return std::fabs(a-b) <= eps; }

static void assert_topk(const std::vector<VectorTopKHit>& got,
                         const std::vector<VectorTopKHit>& expect,
                         const char* label) {
    std::printf("  [%s] got=%zu expect=%zu\n", label, got.size(), expect.size());
    assert(got.size() == expect.size());
    for (size_t i = 0; i < expect.size(); ++i) {
        std::printf("    #%zu got(id=%u,score=%.6f) expect(id=%u,score=%.6f)\n",
                    i, got[i].row_id, got[i].score, expect[i].row_id, expect[i].score);
        assert(got[i].row_id == expect[i].row_id);
        assert(feq(got[i].score, expect[i].score));
    }
}

int main() {
    // --- Case 1: unfiltered exact dot top-K, D=4 for simplicity (generic D) ---
    {
        std::printf("CASE1: unfiltered dot topK\n");
        const size_t N = 6, D = 4;
        // rows: r0..r5
        std::vector<float> base = {
            1,0,0,0,   // r0 dot(q)=1
            0,1,0,0,   // r1 0
            0.5f,0.5f,0,0, // r2 1.0
            0,0,1,0,   // r3 0
            0.2f,0,0,0, // r4 0.2
            0.8f,0.2f,0,0 // r5 1.0 but tie-breaking by row_id asc after score desc
        };
        std::vector<float> query = {1,1,0,0};
        // dots: r0=1, r1=1, r2=1.0, r3=0, r4=0.2, r5=1.0 -> top10 by score desc,row asc: r0(1),r1(1),r2(1),r5(1),r4(0.2),r3(0)
        std::vector<uint32_t> meta(N, 1);
        CPUMockEngine eng;
        eng.load_vector_column(10, base.data(), N, D);
        eng.load_scan_column(20, meta.data(), N); // U32 metadata
        eng.enable_htap_sync(20);

        auto got = eng.vector_topk_cpu(10, 20, query.data(), D, 3, /*cosine=*/false,
                                       /*has_filter=*/false, MatrixCmp::EQ, 0, 0);
        std::vector<VectorTopKHit> expect = {{0,1.0f},{1,1.0f},{2,1.0f}};
        assert_topk(got, expect, "case1-unfiltered-dot");
        std::printf("CASE1 PASS\n");
    }

    // --- Case 2: filtered (meta EQ 7) + live-mutation LWW on metadata deltas ---
    {
        std::printf("CASE2: filtered + live-mutation LWW\n");
        const size_t N = 5, D = 4;
        std::vector<float> base = {
            1,0,0,0,  // r0
            0.9f,0,0,0, // r1
            0.8f,0,0,0, // r2
            0.7f,0,0,0, // r3
            0.6f,0,0,0  // r4
        };
        std::vector<uint32_t> meta = {7, 7, 1, 7, 1}; // passing EQ 7: r0,r1,r3
        std::vector<float> query = {1,0,0,0};
        CPUMockEngine eng;
        eng.load_vector_column(10, base.data(), N, D);
        eng.load_scan_column(20, meta.data(), N);
        eng.enable_htap_sync(20);

        auto got = eng.vector_topk_cpu(10, 20, query.data(), D, 10, false,
                                       true, MatrixCmp::EQ, 7, 0);
        std::vector<VectorTopKHit> expect = {{0,1.0f},{1,0.9f},{3,0.7f}};
        assert_topk(got, expect, "case2-filtered");

        // live mutation: r2 meta 1->7 (should enter), r0 meta 7->1 (should leave) via LWW deltas
        eng.begin(); eng.txn_put(2, 7); eng.commit();
        eng.begin(); eng.txn_put(0, 1); eng.commit();
        auto got2 = eng.vector_topk_cpu(10, 20, query.data(), D, 10, false,
                                        true, MatrixCmp::EQ, 7, 0);
        std::vector<VectorTopKHit> expect2 = {{1,0.9f},{2,0.8f},{3,0.7f}};
        assert_topk(got2, expect2, "case2-live-mutation");
        std::printf("CASE2 PASS\n");
    }

    // --- Case 3: cosine + GPU dev path (if CUDA) matches CPU, zero borrows ---
    {
        std::printf("CASE3: cosine + GPU dev\n");
        const size_t N = 128, D = 8;
        std::vector<float> base(N*D, 0.0f);
        std::vector<uint32_t> meta(N, 0);
        for (size_t i = 0; i < N; ++i) {
            for (size_t d = 0; d < D; ++d) base[i*D+d] = (float)((i + d) % 17) / 17.0f;
            meta[i] = (uint32_t)(i % 10); // 0..9
        }
        std::vector<float> query(D, 0.0f); for(size_t d=0; d<D; ++d) query[d] = (float)(d+1)/10.0f;
        CPUMockEngine cpu;
        cpu.load_vector_column(10, base.data(), N, D);
        cpu.load_scan_column(20, meta.data(), N);
        cpu.enable_htap_sync(20);
        // mutate some metadata: make some pass/fail
        for (uint64_t i = 0; i < 20; ++i) { cpu.begin(); cpu.txn_put(i, (i%2==0)?5:2); cpu.commit(); }

        auto cpu_res = cpu.vector_topk_cpu(10, 20, query.data(), D, 10, true,
                                           true, MatrixCmp::EQ, 5, 0);

        CPUMockEngine gpu;
        gpu.load_vector_column(10, base.data(), N, D);
        gpu.load_scan_column(20, meta.data(), N);
        gpu.enable_htap_sync(20);
        for (uint64_t i = 0; i < 20; ++i) { gpu.begin(); gpu.txn_put(i, (i%2==0)?5:2); gpu.commit(); }
        // pin to device for zero-borrow
        bool pinned_v = gpu.pin_vector_device(10);
        bool pinned_m = gpu.pin_device(20);
        std::printf("  pinned vector=%d meta=%d\n", (int)pinned_v, (int)pinned_m);
        const uint64_t borrows_before = gpu.stats().cold_borrows;
        auto gpu_res = gpu.vector_topk_gpu(10, 20, query.data(), D, 10, true,
                                           true, MatrixCmp::EQ, 5, 0);
        const uint64_t borrows_after = gpu.stats().cold_borrows;
        std::printf("  borrows before=%llu after=%llu\n", (unsigned long long)borrows_before, (unsigned long long)borrows_after);
        assert(borrows_after == borrows_before && "zero borrows");
        assert_topk(gpu_res, cpu_res, "case3-gpu==cpu-cosine");
        // also verify DEVICE tiers stayed
        assert(gpu.vector_column_tier(10) == MemorySpace::DEVICE);
        assert(gpu.column_tier(20) == MemorySpace::DEVICE);
        std::printf("CASE3 PASS\n");
    }

    // --- Case 4: HTAP filtered top-K live mutation on device (EQ filter) ---
    {
        std::printf("CASE4: filtered HTAP live mutation\n");
        const size_t N = 64, D = 8;
        std::vector<float> base(N*D, 0.0f);
        std::vector<uint32_t> meta(N, 0);
        for (size_t i = 0; i < N; ++i) {
            for (size_t d = 0; d < D; ++d) base[i*D+d] = (float)((i + d) % 17) / 17.0f;
            meta[i] = (uint32_t)(i % 10);
        }
        std::vector<float> query(D, 0.0f);
        query[0] = 1.0f;

        CPUMockEngine cpu;
        cpu.load_vector_column(10, base.data(), N, D);
        cpu.load_scan_column(20, meta.data(), N);
        cpu.enable_htap_sync(20);

        CPUMockEngine gpu;
        gpu.load_vector_column(10, base.data(), N, D);
        gpu.load_scan_column(20, meta.data(), N);
        gpu.enable_htap_sync(20);
        bool pinned_v = gpu.pin_vector_device(10);
        bool pinned_m = gpu.pin_device(20);
        std::printf("  pinned vector=%d meta=%d\n", (int)pinned_v, (int)pinned_m);

        auto cpu_res0 = cpu.vector_topk_cpu(10, 20, query.data(), D, 10, false,
                                            true, MatrixCmp::EQ, 5, 0);
        auto gpu_res0 = gpu.vector_topk_gpu(10, 20, query.data(), D, 10, false,
                                            true, MatrixCmp::EQ, 5, 0);
        assert_topk(gpu_res0, cpu_res0, "case4-initial");
        assert(!cpu_res0.empty());
        uint32_t top1 = cpu_res0[0].row_id;
        std::printf("  top1=%u\n", top1);

        const uint64_t borrows_before = gpu.stats().cold_borrows;
        cpu.begin(); cpu.txn_put(top1, 0); cpu.commit();
        gpu.begin(); gpu.txn_put(top1, 0); gpu.commit();

        auto cpu_res1 = cpu.vector_topk_cpu(10, 20, query.data(), D, 10, false,
                                            true, MatrixCmp::EQ, 5, 0);
        auto gpu_res1 = gpu.vector_topk_gpu(10, 20, query.data(), D, 10, false,
                                            true, MatrixCmp::EQ, 5, 0);
        for (size_t i = 0; i < cpu_res1.size(); ++i) assert(cpu_res1[i].row_id != top1);
        for (size_t i = 0; i < gpu_res1.size(); ++i) assert(gpu_res1[i].row_id != top1);
        assert_topk(gpu_res1, cpu_res1, "case4-after-remove");

        uint32_t candidate = 16;
        if (candidate == top1) candidate = 17;
        cpu.begin(); cpu.txn_put(candidate, 5); cpu.commit();
        gpu.begin(); gpu.txn_put(candidate, 5); gpu.commit();

        auto cpu_res2 = cpu.vector_topk_cpu(10, 20, query.data(), D, 10, false,
                                            true, MatrixCmp::EQ, 5, 0);
        auto gpu_res2 = gpu.vector_topk_gpu(10, 20, query.data(), D, 10, false,
                                            true, MatrixCmp::EQ, 5, 0);
        bool found = false;
        for (size_t i = 0; i < cpu_res2.size(); ++i) if (cpu_res2[i].row_id == candidate) found = true;
        assert(found && "candidate entered top-K");
        assert_topk(gpu_res2, cpu_res2, "case4-after-add");

        const uint64_t borrows_after = gpu.stats().cold_borrows;
        assert(borrows_after == borrows_before && "zero borrows");
        assert(gpu.vector_column_tier(10) == MemorySpace::DEVICE);
        assert(gpu.column_tier(20) == MemorySpace::DEVICE);
        std::printf("CASE4 PASS\n");
    }

    // --- Case 5: selectivity coverage (10% vs 50% EQ) live mutation on device ---
    {
        std::printf("CASE5: selectivity 10%% vs 50%% EQ live mutation\n");
        // 10% selectivity: meta = i % 10, filter EQ 5.
        {
            std::printf("  selectivity=10%%\n");
            const size_t N = 64, D = 8;
            std::vector<float> base(N*D, 0.0f);
            std::vector<uint32_t> meta(N, 0);
            for (size_t i = 0; i < N; ++i) {
                for (size_t d = 0; d < D; ++d) base[i*D+d] = (float)((i + d) % 17) / 17.0f;
                meta[i] = (uint32_t)(i % 10);
            }
            std::vector<float> query(D, 0.0f); query[0] = 1.0f;

            CPUMockEngine cpu;
            cpu.load_vector_column(10, base.data(), N, D);
            cpu.load_scan_column(20, meta.data(), N);
            cpu.enable_htap_sync(20);

            CPUMockEngine gpu;
            gpu.load_vector_column(10, base.data(), N, D);
            gpu.load_scan_column(20, meta.data(), N);
            gpu.enable_htap_sync(20);
            gpu.pin_vector_device(10);
            gpu.pin_device(20);

            auto cpu_res0 = cpu.vector_topk_cpu(10, 20, query.data(), D, 10, false, true, MatrixCmp::EQ, 5, 0);
            auto gpu_res0 = gpu.vector_topk_gpu(10, 20, query.data(), D, 10, false, true, MatrixCmp::EQ, 5, 0);
            assert_topk(gpu_res0, cpu_res0, "case5-10-initial");
            assert(!cpu_res0.empty());

            uint32_t top1 = cpu_res0[0].row_id;
            const uint64_t borrows_before = gpu.stats().cold_borrows;
            cpu.begin(); cpu.txn_put(top1, 0); cpu.commit();
            gpu.begin(); gpu.txn_put(top1, 0); gpu.commit();

            auto cpu_res1 = cpu.vector_topk_cpu(10, 20, query.data(), D, 10, false, true, MatrixCmp::EQ, 5, 0);
            auto gpu_res1 = gpu.vector_topk_gpu(10, 20, query.data(), D, 10, false, true, MatrixCmp::EQ, 5, 0);
            for (size_t i = 0; i < cpu_res1.size(); ++i) assert(cpu_res1[i].row_id != top1);
            for (size_t i = 0; i < gpu_res1.size(); ++i) assert(gpu_res1[i].row_id != top1);
            assert_topk(gpu_res1, cpu_res1, "case5-10-after-remove");

            uint32_t candidate = 16;
            if (candidate == top1) candidate = 17;
            cpu.begin(); cpu.txn_put(candidate, 5); cpu.commit();
            gpu.begin(); gpu.txn_put(candidate, 5); gpu.commit();

            auto cpu_res2 = cpu.vector_topk_cpu(10, 20, query.data(), D, 10, false, true, MatrixCmp::EQ, 5, 0);
            auto gpu_res2 = gpu.vector_topk_gpu(10, 20, query.data(), D, 10, false, true, MatrixCmp::EQ, 5, 0);
            bool found = false;
            for (size_t i = 0; i < cpu_res2.size(); ++i) if (cpu_res2[i].row_id == candidate) found = true;
            assert(found && "candidate entered top-K (10%)");
            assert_topk(gpu_res2, cpu_res2, "case5-10-after-add");

            const uint64_t borrows_after = gpu.stats().cold_borrows;
            assert(borrows_after == borrows_before && "zero borrows (10%)");
            assert(gpu.vector_column_tier(10) == MemorySpace::DEVICE);
            assert(gpu.column_tier(20) == MemorySpace::DEVICE);
        }
        // 50% selectivity: meta = (i%2==0)?5:7, filter EQ 5.
        {
            std::printf("  selectivity=50%%\n");
            const size_t N = 64, D = 8;
            std::vector<float> base(N*D, 0.0f);
            std::vector<uint32_t> meta(N, 0);
            for (size_t i = 0; i < N; ++i) {
                for (size_t d = 0; d < D; ++d) base[i*D+d] = (float)((i + d) % 17) / 17.0f;
                meta[i] = (i % 2 == 0) ? 5u : 7u;
            }
            std::vector<float> query(D, 0.0f); query[0] = 1.0f;

            CPUMockEngine cpu;
            cpu.load_vector_column(10, base.data(), N, D);
            cpu.load_scan_column(20, meta.data(), N);
            cpu.enable_htap_sync(20);

            CPUMockEngine gpu;
            gpu.load_vector_column(10, base.data(), N, D);
            gpu.load_scan_column(20, meta.data(), N);
            gpu.enable_htap_sync(20);
            gpu.pin_vector_device(10);
            gpu.pin_device(20);

            auto cpu_res0 = cpu.vector_topk_cpu(10, 20, query.data(), D, 10, false, true, MatrixCmp::EQ, 5, 0);
            auto gpu_res0 = gpu.vector_topk_gpu(10, 20, query.data(), D, 10, false, true, MatrixCmp::EQ, 5, 0);
            assert_topk(gpu_res0, cpu_res0, "case5-50-initial");
            assert(!cpu_res0.empty());

            uint32_t top1 = cpu_res0[0].row_id;
            const uint64_t borrows_before = gpu.stats().cold_borrows;
            cpu.begin(); cpu.txn_put(top1, 7); cpu.commit();
            gpu.begin(); gpu.txn_put(top1, 7); gpu.commit();

            auto cpu_res1 = cpu.vector_topk_cpu(10, 20, query.data(), D, 10, false, true, MatrixCmp::EQ, 5, 0);
            auto gpu_res1 = gpu.vector_topk_gpu(10, 20, query.data(), D, 10, false, true, MatrixCmp::EQ, 5, 0);
            for (size_t i = 0; i < cpu_res1.size(); ++i) assert(cpu_res1[i].row_id != top1);
            for (size_t i = 0; i < gpu_res1.size(); ++i) assert(gpu_res1[i].row_id != top1);
            assert_topk(gpu_res1, cpu_res1, "case5-50-after-remove");

            uint32_t candidate = 33;
            if (candidate == top1) candidate = 35;
            cpu.begin(); cpu.txn_put(candidate, 5); cpu.commit();
            gpu.begin(); gpu.txn_put(candidate, 5); gpu.commit();

            auto cpu_res2 = cpu.vector_topk_cpu(10, 20, query.data(), D, 10, false, true, MatrixCmp::EQ, 5, 0);
            auto gpu_res2 = gpu.vector_topk_gpu(10, 20, query.data(), D, 10, false, true, MatrixCmp::EQ, 5, 0);
            bool found = false;
            for (size_t i = 0; i < cpu_res2.size(); ++i) if (cpu_res2[i].row_id == candidate) found = true;
            assert(found && "candidate entered top-K (50%)");
            assert_topk(gpu_res2, cpu_res2, "case5-50-after-add");

            const uint64_t borrows_after = gpu.stats().cold_borrows;
            assert(borrows_after == borrows_before && "zero borrows (50%)");
            assert(gpu.vector_column_tier(10) == MemorySpace::DEVICE);
            assert(gpu.column_tier(20) == MemorySpace::DEVICE);
        }
        std::printf("CASE5 PASS\n");
    }

    std::printf("ALL M8 STEP2 VECTOR HTAP TESTS PASSED\n");
    return 0;
}
