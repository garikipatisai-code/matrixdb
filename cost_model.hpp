#pragma once

#include "memory_model.hpp"
#include "tier_model.hpp"
#include <cstddef>

// Cost-based placement: predict microseconds for a workload on each processor, choose
// the cheaper home. Constants are MEASURED on the target machine (defaults calibrated on
// Quadro P2200 CC6.1: host 26.6 GB/s, GPU 157.9 GB/s resident, PCIe H2D 9.02 GB/s).
// Retune with --calibrate on other hardware. Structure is the deliverable; constants are
// calibration targets.
class CostModel {
public:
    explicit CostModel(MemoryModel mm, bool gpu_available = true)
        : mm_(mm), gpu_available_(gpu_available) {}

    // Point ops: CPU always wins (PCIe slower than CPU cache, ~1 memory op/query).
    MemorySpace place_point() const { return MemorySpace::HOST; }

    // Scan of `bytes`: place where the predicted scan time is lower.
    MemorySpace place_scan(size_t bytes) const {
        if (!gpu_available_) return MemorySpace::HOST;
        return device_scan_us(bytes) < host_scan_us(bytes)
                   ? MemorySpace::DEVICE
                   : MemorySpace::HOST;
    }

    // Predicted microseconds (exposed for tests / future tuning).
    double host_scan_us(size_t bytes) const {
        return static_cast<double>(bytes) / CPU_SCAN_BPus;
    }
    double device_scan_us(size_t bytes, bool is_resident_on_device = true) const {
        // Transfer is 0 when resident (column already on device) or on unified memory (zero-copy).
        // When not resident on a discrete GPU, charge a one-time PCIe H2D transfer.
        const double transfer = (!is_resident_on_device && !mm_.is_unified())
                                    ? (static_cast<double>(bytes) / PCIE_H2D_BPus)
                                    : 0.0;
        return LAUNCH_US + transfer + static_cast<double>(bytes) / GPU_SCAN_BPus;
    }

    // Predicted scan time (us) for `bytes` resident in tier `s`. Uses each tier's measured
    // bandwidth from tier_model. This generalizes host_scan_us/device_scan_us to all tiers
    // (the existing two stay for the router's HOST/DEVICE fast path and back-compat).
    double scan_us(MemorySpace s, size_t bytes) const {
        const TierPhysics p = tier_physics(s);
        const double launch = (s == MemorySpace::DEVICE) ? LAUNCH_US : 0.0;
        return launch + static_cast<double>(bytes) / p.scan_bytes_per_us;
    }

    // Predicted one-time cost (us) to move `bytes` from tier `from` to tier `to`. Zero if
    // same tier (no move) or if memory is unified (zero-copy). Otherwise bounded by the
    // slower of read-from-source and write-to-dest bandwidth.
    double migration_us(MemorySpace from, MemorySpace to, size_t bytes) const {
        if (from == to) return 0.0;
        if (mm_.is_unified()) return 0.0; // unified pool: placement is zero-copy
        const double read_bw  = tier_physics(from).scan_bytes_per_us;
        const double write_bw = tier_physics(to).scan_bytes_per_us;
        const double slower = (read_bw < write_bw) ? read_bw : write_bw;
        return static_cast<double>(bytes) / slower;
    }

private:
    // --- measured constants (bytes per microsecond) — CALIBRATION TARGETS ---
    // Defaults: Quadro P2200 (CC6.1) measured 2026-12-05. Retune via --calibrate.
    static constexpr double CPU_SCAN_BPus  = 26'600.0;   // ~26.6 GB/s  (P2200 host, 12-thread)
    static constexpr double GPU_SCAN_BPus  = 157'940.0;  // ~157.9 GB/s (P2200 resident, 64MB)
    static constexpr double LAUNCH_US      = 30.0;       // per-scan GPU launch floor (measured)
    static constexpr double PCIE_H2D_BPus  = 9'020.0;    // ~9.02 GB/s  PCIe H2D (P2200 measured)

    MemoryModel mm_;
    bool gpu_available_;
};
