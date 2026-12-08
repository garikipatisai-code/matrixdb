#pragma once

// M11 T2 — Compactor: freeze-swap scatter + tile clear + WAL checkpoint.
//
// nvcc-only header (included from .cu / compiled with nvcc, like compute_cuda.cuh).
// CUDA is used unconditionally (cudaMalloc / H2D / kernel launch); there is no host
// fallback. The base column is never migrated to HOST by this class.
//
// ZERO borrows: the compactor holds only a device u32 base pointer (d_base_dev) and
// uploads pre-folded unique keys/vals via H2D. It never reads the base back and never
// calls TieredColumn::migrate_to(HOST). (Absence of a call cannot be static_assert'd;
// this comment is the contract.)
//
// Writer order (contract — note AFTER delta so the checkpoint never leads durable state;
// replay is idempotent because re-applying an LWW scatter is a no-op):
//     lsn = wal.append(col, row, val);   // 1. durable log first
//     col.append_delta(row, val);        // 2. publish delta
//     comp.note(lsn);                    // 3. record max durable lsn (mu_ only)
//     comp.notify();                     // 4. wake the worker (mu_ only)
//
// Lock ordering: mu_ -> delta_mu_ everywhere. The only nesting is compact_once step 1,
// snapshot_view, and the worker wait predicate — all take mu_ then delta_mu_ (via
// TieredColumn). note()/notify() take mu_ only; TieredColumn::append_delta takes
// delta_mu_ only. No inverse nesting exists. compact_mu_ serializes whole compactions
// (outer -> mu_ -> delta_mu_); note()/notify() never take compact_mu_.

#include "compute_cuda.cuh"
#include "wal.hpp"
#include "tiered_column.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

class Compactor {
public:
    // ok=false carries the CUDA error string; the library is never aborted.
    struct Result {
        bool ok = true;
        std::string error;
        size_t applied = 0;      // unique keys scattered this pass
        size_t oob_kept = 0;     // out-of-range keys kept as deltas (not scattered)
        uint64_t checkpoint = 0; // lsn now covered by the base
    };
    // Consistent reader view. Merge order: base -> flight -> active (LWW). Re-applying
    // flight over a base that already includes it is idempotent (same value wins).
    struct View {
        std::vector<ColumnDelta> flight; // extracted, being scattered
        std::vector<ColumnDelta> active; // pending, not yet extracted
    };

    Compactor(TieredColumn& col, WAL* wal = nullptr,
              size_t threshold = 2000,
              std::chrono::milliseconds interval = std::chrono::milliseconds(100))
        : col_(col), wal_(wal), threshold_(threshold), interval_(interval) {}

    ~Compactor() {
        stop();
        if (d_tile_bm_) cudaFree(d_tile_bm_);
    }

    Compactor(const Compactor&) = delete;
    Compactor& operator=(const Compactor&) = delete;

    // Writer path (mu_ only). Record the max durable lsn; never decreases.
    void note(uint64_t lsn) {
        std::lock_guard<std::mutex> g(mu_);
        if (lsn > noted_max_) noted_max_ = lsn;
    }

    // Writer path (mu_ only). Wake the background worker.
    void notify() {
        { std::lock_guard<std::mutex> g(mu_); notified_ = true; }
        cv_.notify_one();
    }

    // Freeze-swap one compaction pass. d_base_dev: device u32 base (row-indexed).
    // nrows: base row count; folded keys >= nrows are kept as sparse deltas (no OOB scatter).
    Result compact_once(uint32_t* d_base_dev, size_t nrows) {
        std::lock_guard<std::mutex> cm(compact_mu_); // serialize the whole swap

        std::vector<ColumnDelta> flight;
        uint64_t noted;
        {
            std::lock_guard<std::mutex> g(mu_);
            flight = col_.extract_deltas(); // freeze-swap (mu_ -> delta_mu_)
            in_flight_ = flight;            // publish for readers
            noted = noted_max_;             // read; noted_max_ stays (monotonic)
        }
        if (flight.empty()) {
            std::lock_guard<std::mutex> g(mu_);
            in_flight_.clear();
            return Result{true, "", 0, 0, checkpoint_lsn_};
        }

        // (3) Host-side keep-last fold: iterate in order, map[k]=v (last wins).
        std::unordered_map<uint64_t, uint64_t> last;
        last.reserve(flight.size());
        for (const auto& d : flight) last[d.key] = d.value;
        std::vector<uint64_t> hk;
        std::vector<uint64_t> hv;
        hk.reserve(last.size());
        hv.reserve(last.size());
        size_t oob_kept = 0;
        for (const auto& kv : last) {
            if (kv.first >= nrows) {          // OOB: keep as sparse delta (matches tiered_column keep-OOB-as-delta)
                if (!col_.append_delta(kv.first, kv.second)) return Result{false, "delta cap full on re-inject", 0, oob_kept, checkpoint_lsn_};
                ++oob_kept;
                continue;
            }
            hk.push_back(kv.first); hv.push_back(kv.second);
        }
        const size_t n = hk.size();

        // (4) Upload + scatter (outside mu_). Skipped entirely when n==0 (all rows
        // OOB): no cudaMalloc(0)/H2D/launch — the OOB guard below handles that case.
        if (n > 0) {
            uint64_t* dk = nullptr;
            uint64_t* dv = nullptr;
            cudaError_t e = cudaMalloc(reinterpret_cast<void**>(&dk), n * sizeof(uint64_t));
            if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&dv), n * sizeof(uint64_t));
            if (e == cudaSuccess)
                e = cudaMemcpy(dk, hk.data(), n * sizeof(uint64_t), cudaMemcpyHostToDevice);
            if (e == cudaSuccess)
                e = cudaMemcpy(dv, hv.data(), n * sizeof(uint64_t), cudaMemcpyHostToDevice);
            if (e == cudaSuccess) {
                matrix_scatter_lww_u32<<<(n + 255) / 256, 256>>>(d_base_dev, dk, dv, n);
                e = cudaGetLastError();
            }
            if (e == cudaSuccess) e = cudaDeviceSynchronize();
            if (dk) cudaFree(dk);
            if (dv) cudaFree(dv);
            if (e != cudaSuccess) {
                // M-4: re-inject the extracted flight as deltas before clearing; no
                // checkpoint advance, no truncate. Re-applying is LWW-idempotent.
                for (const auto& d : flight) { if (!col_.append_delta(d.key, d.value)) return Result{false, "delta cap full on re-inject", 0, oob_kept, checkpoint_lsn_}; }
                std::lock_guard<std::mutex> g(mu_);
                in_flight_.clear();
                return Result{false, cudaGetErrorString(e), 0, 0, checkpoint_lsn_};
            }
        }

        // (5) Tile update under mu_ (mu_ -> delta_mu_): set scattered tiles, then clear
        // in-flight tiles that have no remaining active delta (fully folded into base).
        {
            std::lock_guard<std::mutex> g(mu_);
            for (uint64_t k : hk) m11_tile_set(tile_bm_, static_cast<size_t>(k));
            std::vector<ColumnDelta> active = col_.snapshot_deltas();
            std::unordered_map<size_t, bool> active_tiles;
            for (const auto& d : active) active_tiles[static_cast<size_t>(d.key >> 10)] = true;
            for (uint64_t k : hk) {
                size_t t = static_cast<size_t>(k >> 10);
                if (!active_tiles.count(t)) m11_tile_clear(tile_bm_, t << 10);
            }
            if (!sync_tile_device_locked()) { // lazy cudaMalloc(realloc-on-grow) + H2D
                for (const auto& d : flight) { if (!col_.append_delta(d.key, d.value)) return Result{false, "delta cap full on re-inject", 0, oob_kept, checkpoint_lsn_}; } // M-4 re-inject
                in_flight_.clear();
                return Result{false, "tile device sync failed", 0, 0, checkpoint_lsn_};
            }
            in_flight_.clear();
        }

        // OOB rows = caller contract violation (row >= nrows), retained as deltas
        // above (memory-safe). HOLD the checkpoint and skip truncate so a crash replays
        // the WAL (crash-safe), and fail loudly.
        if (oob_kept > 0) {
            return Result{false, "OOB rows retained; checkpoint held", n, oob_kept, checkpoint_lsn_};
        }

        // (6) Checkpoint + WAL truncate (null WAL -> skip truncate).
        {
            std::lock_guard<std::mutex> g(mu_);
            checkpoint_lsn_ = noted;
        }
        if (wal_ && n > 0) {
            if (!wal_->commit())  // B-3: commit (fsync) BEFORE truncate; no truncate on failure
                return Result{false, "wal commit failed", n, oob_kept, checkpoint_lsn_};
            wal_->truncate_checkpoint(noted);
        }
        return Result{true, "", n, oob_kept, noted};
    }

    // Consistent reader view (mu_ -> delta_mu_).
    View snapshot_view() {
        std::lock_guard<std::mutex> g(mu_);
        View v;
        v.flight = in_flight_;
        v.active = col_.snapshot_deltas();
        return v;
    }

    // Spawn the background worker. d_base_dev is the device u32 base it compacts into.
    void start(uint32_t* d_base_dev, size_t nrows) {
        d_base_dev_ = d_base_dev;
        nrows_ = nrows;
        bool expected = false;
        if (!started_.compare_exchange_strong(expected, true)) return;
        worker_ = std::thread([this] {
            std::unique_lock<std::mutex> lk(mu_);
            for (;;) {
                cv_.wait_for(lk, interval_, [this] {
                    return stop_.load(std::memory_order_relaxed) ||
                           notified_ ||
                           col_.delta_count() >= threshold_;
                });
                if (stop_.load(std::memory_order_relaxed)) break;
                notified_ = false;
                lk.unlock();
                try {
                    compact_once(d_base_dev_, nrows_);
                } catch (const std::exception& ex) {
                    std::lock_guard<std::mutex> g(mu_);
                    last_error_ = ex.what();
                } catch (...) {
                    std::lock_guard<std::mutex> g(mu_);
                    last_error_ = "worker exception";
                }
                lk.lock();
            }
        });
    }

    // Set stop flag, wake, join. Idempotent.
    void stop() {
        stop_.store(true, std::memory_order_relaxed);
        cv_.notify_all();
        if (worker_.joinable()) worker_.join();
        started_.store(false, std::memory_order_relaxed);
    }

    uint64_t checkpoint_lsn() const {
        std::lock_guard<std::mutex> g(mu_);
        return checkpoint_lsn_;
    }
    std::vector<uint8_t> tile_bitmap() const {
        std::lock_guard<std::mutex> g(mu_);
        return tile_bm_;
    }
    uint8_t* tile_device() const {
        std::lock_guard<std::mutex> g(mu_);
        return d_tile_bm_;
    }
    std::string last_error() const {
        std::lock_guard<std::mutex> g(mu_);
        return last_error_;
    }

private:
    // mu_ held. Lazy cudaMalloc of the device tile mirror; realloc when the host
    // bitmap grows past device capacity (M-5). Returns false on CUDA error.
    bool sync_tile_device_locked() {
        if (tile_bm_.empty()) return true;
        if (tile_bm_.size() > d_tile_cap_) {
            if (d_tile_bm_) { cudaFree(d_tile_bm_); d_tile_bm_ = nullptr; }
            cudaError_t e = cudaMalloc(reinterpret_cast<void**>(&d_tile_bm_), tile_bm_.size());
            if (e != cudaSuccess) { d_tile_bm_ = nullptr; return false; }
            d_tile_cap_ = tile_bm_.size();
        }
        cudaError_t e = cudaMemcpy(d_tile_bm_, tile_bm_.data(), tile_bm_.size(), cudaMemcpyHostToDevice);
        return e == cudaSuccess;
    }

    TieredColumn& col_;
    WAL* wal_;
    size_t threshold_;
    std::chrono::milliseconds interval_;

    mutable std::mutex mu_; // mutable: const accessors lock it
    std::mutex compact_mu_;
    std::condition_variable cv_;
    std::atomic<bool> stop_{false};
    std::atomic<bool> started_{false};
    bool notified_ = false;              // guarded by mu_
    uint64_t noted_max_ = 0;             // guarded by mu_
    uint64_t checkpoint_lsn_ = 0;        // guarded by mu_
    std::vector<ColumnDelta> in_flight_; // guarded by mu_
    std::vector<uint8_t> tile_bm_;       // guarded by mu_ (1-bit-per-1024 rows)
    uint8_t* d_tile_bm_ = nullptr;       // device mirror (lazy)
    size_t d_tile_cap_ = 0;
    std::string last_error_;             // guarded by mu_
    uint32_t* d_base_dev_ = nullptr;     // set by start()
    size_t nrows_ = 0;
    std::thread worker_;
};