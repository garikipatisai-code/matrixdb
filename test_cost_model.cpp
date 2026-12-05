// CPU-only unit test for the cost model + placement. No GPU, no engines.
// Build: clang++ -std=c++20 -O2 test_cost_model.cpp -o /tmp/tcm && /tmp/tcm
#include "cost_model.hpp"
#include "memory_model.hpp"
#include <cstdio>
#include <cassert>
#include "router.hpp"
#include "compute.hpp"
#include <vector>
#include "tier_model.hpp"

int main() {
    const MemoryModel discrete = MemoryModel::detect(/*gpu_available=*/true);
    CostModel cm(discrete);

    // 1. Point ops NEVER go to DEVICE (measured: PCIe < CPU cache).
    assert(cm.place_point() == MemorySpace::HOST && "point op must place HOST");

    // 2. A tiny scan stays HOST (GPU launch floor dominates below the crossover).
    assert(cm.place_scan(1024) == MemorySpace::HOST && "1KB scan must place HOST");

    // 3. A large scan goes DEVICE (GPU bandwidth wins far above the crossover).
    assert(cm.place_scan(64u * 1024 * 1024) == MemorySpace::DEVICE && "64MB scan must place DEVICE");

    // 4. The crossover is monotonic: there is a single size boundary, HOST below it,
    //    DEVICE at/above it (no oscillation).
    bool seen_device = false;
    MemorySpace prev = MemorySpace::HOST;
    for (size_t b = 256; b <= (1u << 27); b *= 2) {
        MemorySpace s = cm.place_scan(b);
        if (s == MemorySpace::DEVICE) seen_device = true;
        // once DEVICE, never back to HOST as size grows
        assert(!(prev == MemorySpace::DEVICE && s == MemorySpace::HOST) && "crossover not monotonic");
        prev = s;
    }
    assert(seen_device && "some large size must reach DEVICE");

    // 5. No-GPU machine: everything is HOST.
    CostModel cm_nogpu(discrete, /*gpu_available=*/false);
    assert(cm_nogpu.place_scan(64u * 1024 * 1024) == MemorySpace::HOST && "no-GPU must place HOST");

    // --- Router routing test with a fake engine that records what it received ---
    struct FakeEngine : ComputeInterface {
        uint64_t batch_calls = 0, scan_calls = 0, last_batch_n = 0;
        void execute_batch(DatabaseQuery*, size_t n) override { ++batch_calls; last_batch_n = n; }
        void execute_scan(DatabaseQuery& q) override { ++scan_calls; q.transaction_id = 42; }
        uint64_t reads() const override { return 0; }
        uint64_t writes() const override { return 0; }
        uint64_t commits() const override { return 0; }
        uint64_t scans() const override { return scan_calls; }
        uint64_t scan_result_sum() const override { return 0; }
        double scan_time_s() const override { return 0; }
        double scan_kernel_time_s() const override { return 0; }
        uint64_t store_checksum() const override { return 0; }
        double benchmark_scan(size_t, uint64_t, uint64_t&) override { return 0; }
        double benchmark_scan_u32(size_t, uint32_t, uint64_t&) override { return 0; }
        double benchmark_scan_u32x4(size_t, uint32_t, uint64_t&) override { return 0; }
        double benchmark_scan_ipt(size_t, uint32_t, uint64_t&) override { return 0; }
    };

    FakeEngine cpu_eng, gpu_eng;
    Router router(&cpu_eng, &gpu_eng, CostModel(discrete));

    // Point-op batch always routes to CPU (CPU-only by design: page-ownership KV store lives in CPU RAM).
    std::vector<DatabaseQuery> pts(4);
    for (auto& q : pts) q.opcode = OP_READ;
    router.route_batch(pts.data(), pts.size());
    assert(cpu_eng.batch_calls == 1 && gpu_eng.batch_calls == 0 && "point batch must hit CPU");
    // Even with a GPU present and multiple batches, point ops NEVER route to GPU.
    router.route_batch(pts.data(), pts.size());
    router.route_batch(pts.data(), pts.size());
    assert(cpu_eng.batch_calls == 3 && gpu_eng.batch_calls == 0 && "point batches must never hit GPU");

    // A scan over a DEVICE-placed column routes to GPU.
    const uint64_t big_id = router.place_scan_column(64u * 1024 * 1024); // returns a dataset id
    DatabaseQuery sbig{}; matrix_set_scan_threshold(sbig, 1);
    router.route_scan(sbig, big_id);
    assert(gpu_eng.scan_calls == 1 && cpu_eng.scan_calls == 0 && "big scan must hit GPU");

    // A scan over a HOST-placed column routes to CPU.
    const uint64_t small_id = router.place_scan_column(1024);
    DatabaseQuery ssmall{}; matrix_set_scan_threshold(ssmall, 1);
    router.route_scan(ssmall, small_id);
    assert(cpu_eng.scan_calls == 1 && "small scan must hit CPU");

    // --- M2: resident vs non-resident device scan cost ---
    {
        CostModel cmr(discrete);
        const size_t bytes = 64u * 1024 * 1024; // 64 MB
        // P2200 calibrated defaults (M5 retune): 26.6/157.9/9.0 GB/s
        const double host_1mb = cmr.host_scan_us(1000000);
        const double expected_host_1mb = 1000000.0 / 26600.0;
        assert(host_1mb > expected_host_1mb - 0.01 && host_1mb < expected_host_1mb + 0.01 && "host scan must use 26600 B/us (P2200)");
        const double dev_1mb = cmr.device_scan_us(1000000, true);
        const double expected_dev_1mb = 30.0 + 1000000.0 / 157940.0;
        assert(dev_1mb > expected_dev_1mb - 0.01 && dev_1mb < expected_dev_1mb + 0.01 && "device scan must use 157940 B/us (P2200)");
        const double res = cmr.device_scan_us(bytes, true);
        const double res_default = cmr.device_scan_us(bytes); // back-compat default (resident)
        assert(res == res_default && "default is resident (back-compat)");
        const double nonres = cmr.device_scan_us(bytes, false);
        assert(nonres > res && "non-resident must include PCIe H2D transfer");
        const double delta = nonres - res;
        const double expected_pcie = static_cast<double>(bytes) / 9020.0; // 9.02 GB/s = 9020 B/us (P2200 measured)
        const double err = delta > expected_pcie ? (delta - expected_pcie) : (expected_pcie - delta);
        assert(err < 1.0 && "PCIe delta must be bytes/9020 (9.02 GB/s P2200)");
        // monotonic in bytes for both modes
        bool mono_res = true, mono_nonres = true;
        double prev_r = 0.0, prev_n = 0.0;
        for (size_t b = 256; b <= (1u << 27); b *= 2) {
            const double r = cmr.device_scan_us(b, true);
            const double n = cmr.device_scan_us(b, false);
            if (b > 256) {
                if (r < prev_r) mono_res = false;
                if (n < prev_n) mono_nonres = false;
            }
            prev_r = r; prev_n = n;
        }
        assert(mono_res && "resident device_scan_us must be monotonic in bytes");
        assert(mono_nonres && "non-resident device_scan_us must be monotonic in bytes");
        // non-resident 64MB should be meaningfully slower (PCIe dominates over scan)
        assert(nonres > res * 2.0 && "64MB non-resident should be meaningfully slower (PCIe dominates)");
        std::printf("PASS: resident/non-resident cost model\n");
    }

    // --- Tier-aware cost: scan time per tier, and migration cost ---
    {
        CostModel tcm(discrete);
        const size_t bytes = 64u * 1024 * 1024; // 64 MB

        // Per-tier scan time ranks by bandwidth: DEVICE (VRAM) fastest, COLD (SSD) slowest.
        const double dev = tcm.scan_us(MemorySpace::DEVICE, bytes);
        const double host = tcm.scan_us(MemorySpace::HOST, bytes);
        const double cold = tcm.scan_us(MemorySpace::COLD, bytes);
        assert(dev < host && host < cold && "scan time must rank DEVICE < HOST < COLD");

        // Migration cost is non-negative and zero when source==dest (no move).
        assert(tcm.migration_us(MemorySpace::HOST, MemorySpace::HOST, bytes) == 0.0
               && "no-op migration costs 0");
        assert(tcm.migration_us(MemorySpace::HOST, MemorySpace::DEVICE, bytes) > 0.0
               && "real migration costs > 0");
    }

    std::printf("PASS: cost model placement decisions correct\n");
    return 0;
}
