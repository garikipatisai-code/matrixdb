#pragma once

#include "memory_model.hpp"
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <string>
#include <vector>
#include <atomic>
#include <unordered_map>
#include <unistd.h>   // getpid — per-process COLD-file namespace
#if defined(MATRIX_USE_CUDA)
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#endif

// Append-only delta record for HTAP freshness (M4): a committed point-op write (key=row,
// value=new value) buffered against a registered column. Scans merge these into the result
// without copying the base column (no full re-copy per write).
struct ColumnDelta { uint64_t key = 0; uint64_t value = 0; };

// A column's bytes resident in exactly ONE tier (HOST/DEVICE/COLD). migrate_to() moves
// them by always staging through HOST: read the bytes to a host buffer, free the source
// tier, push to the destination. This collapses the 3x3 transition matrix into two halves
// and routes DEVICE<->COLD via HOST for free. The integrity invariant: checksum() is the
// same regardless of which tier holds the bytes. DEVICE requires a CUDA build.
class TieredColumn {
public:
    TieredColumn() : id_(0), size_(0), tier_(MemorySpace::HOST) {}
    TieredColumn(uint64_t id, const unsigned char* bytes, size_t n)
        : id_(id), size_(n), tier_(MemorySpace::HOST), host_(bytes, bytes + n) {}

    ~TieredColumn() { free_current(); }

    TieredColumn(const TieredColumn&) = delete;
    TieredColumn& operator=(const TieredColumn&) = delete;

    MemorySpace tier() const { return tier_; }
    size_t size_bytes() const { return size_; }
    size_t capacity_bytes() const { return capacity_bytes_; }
    uint64_t id() const { return id_; }
    bool oom() const { return oom_; }
    void clear_oom() { oom_ = false; }
    void truncate_bytes(size_t n) { if (n < size_) size_ = n; }

    // Pointer to the resident HOST bytes for in-place reads (e.g. a scan). Valid only while
    // tier()==HOST; nullptr otherwise (the bytes live on SSD/VRAM — migrate to HOST first).
    // Zero-copy: returns the live buffer, no allocation.
    const unsigned char* host_ptr() const {
        return tier_ == MemorySpace::HOST ? host_.data() : nullptr;
    }

    // Move the column's bytes to `dest` (no-op if already there). Always stages through HOST.
    void migrate_to(MemorySpace dest) {
        oom_ = false;
        if (dest == tier_) return;
        std::vector<unsigned char> staged = read_to_host(); // pull bytes from wherever we are
        if (oom_) return; // D2H failed: keep current tier/data intact
        free_current();                                     // release the source tier's resource
        tier_ = MemorySpace::HOST;                          // logically in HOST now (staged holds bytes)
        host_ = std::move(staged);
        if (dest == MemorySpace::HOST) return;
        if (dest == MemorySpace::COLD) {
            write_cold(host_);
            host_.clear(); host_.shrink_to_fit();
            tier_ = MemorySpace::COLD;
            return;
        }
        if (dest == MemorySpace::DEVICE) {
#if defined(MATRIX_USE_CUDA)
            if (!push_device(host_)) { oom_ = true; return; } // keep HOST + intact host_
            host_.clear(); host_.shrink_to_fit();
            tier_ = MemorySpace::DEVICE;
            return;
#else
            std::fprintf(stderr, "TieredColumn: DEVICE tier requires a CUDA build\n");
            std::abort();
#endif
        }
        std::fprintf(stderr, "TieredColumn: unsupported destination tier\n");
        std::abort();
    }

    // TieredColumn (public): append bytes to a HOST-resident column (grow in place). Caller ensures the
    // column is HOST (the engine borrows COLD->HOST first). size_ grows so checksum()/host_ptr() span it.
    void append_bytes(const unsigned char* b, size_t n) {
        oom_ = false;
        if (tier_ != MemorySpace::HOST) {
            std::fprintf(stderr, "TieredColumn::append_bytes requires HOST tier\n"); std::abort();
        }
        host_.insert(host_.end(), b, b + n);
        size_ += n;
    }

#if defined(MATRIX_USE_CUDA)
    // M18.5: pre-allocate device bytes for streaming append (no host staging).
    bool reserve_device_bytes(size_t total_bytes) {
        oom_ = false;
        void* newdev = nullptr;
        if (total_bytes) {
            if (cudaMalloc(&newdev, total_bytes) != cudaSuccess) {
                // partial alloc from THIS call: none (cudaMalloc failed). keep host data + tier.
                oom_ = true;
                return false;
            }
        }
        // success: install new buffer
        free_current();
        host_.clear(); host_.shrink_to_fit();
        device_ = newdev;
        size_ = 0;
        capacity_bytes_ = total_bytes;
        tier_ = MemorySpace::DEVICE;
        return true;
    }
    // M18.5: append bytes directly into device buffer (chunk-sized H2D only).
    bool append_device_bytes(const unsigned char* src, size_t nbytes) {
        oom_ = false;
        if (tier_ != MemorySpace::DEVICE) return false;
        if (nbytes == 0) return true;
        size_t need = size_ + nbytes;
        if (need > capacity_bytes_) {
            size_t newcap = capacity_bytes_ ? capacity_bytes_ * 2 : need;
            if (newcap < need) newcap = need;
            void* nd = nullptr;
            if (cudaMalloc(&nd, newcap) != cudaSuccess) { oom_ = true; return false; }
            if (device_ && size_ > 0) {
                cudaError_t e = cudaMemcpy(nd, device_, size_, cudaMemcpyDeviceToDevice);
                if (e != cudaSuccess) { cudaFree(nd); oom_ = true; return false; }
            }
            if (device_) cudaFree(device_);
            device_ = nd;
            capacity_bytes_ = newcap;
        }
        cudaError_t e = cudaMemcpy(static_cast<unsigned char*>(device_) + size_, src, nbytes, cudaMemcpyHostToDevice);
        if (e != cudaSuccess) { oom_ = true; return false; }
        size_ += nbytes;
        return true;
    }
    // Non-destructive pre-grow: on success capacity >= need_bytes; on any failure object untouched.
    bool grow_device_bytes(size_t need_bytes) {
        oom_ = false;
        if (need_bytes <= capacity_bytes_) return true;
        if (tier_ != MemorySpace::DEVICE) { oom_ = true; return false; }
        void* nd = nullptr;
        if (cudaMalloc(&nd, need_bytes) != cudaSuccess) { oom_ = true; return false; }
        if (device_ && size_ > 0) {
            cudaError_t e = cudaMemcpy(nd, device_, size_, cudaMemcpyDeviceToDevice);
            if (e != cudaSuccess) { cudaFree(nd); oom_ = true; return false; }
        }
        if (device_) cudaFree(device_);
        device_ = nd;
        capacity_bytes_ = need_bytes;
        return true;
    }
#endif

    // Byte checksum wherever the column lives (DEVICE copies back to host first).
    uint64_t checksum() const {
        const std::vector<unsigned char> b = read_to_host();
        uint64_t sum = 0;
        for (unsigned char c : b) sum += c;
        return sum;
    }

    // --- HTAP ColumnDelta buffer (append-only, thread-safe) ---
    // Cap to bound memory under a write-flood (M4 DoS hardening). On hit the caller folds/compacts.
    static constexpr size_t MAX_DELTAS = 1u << 20; // 1,048,576 deltas (~16 MiB)

    // Append a committed point write. No base-column copy; deltas merge at scan time.
    // Returns false when the cap is reached (caller must compact then retry).
    bool append_delta(uint64_t key, uint64_t value) {
        std::lock_guard<std::mutex> lk(delta_mu_);
        if (deltas_.size() >= MAX_DELTAS) return false;
        deltas_.push_back(ColumnDelta{key, value});
        return true;
    }
    // Snapshot the pending deltas under lock (so scans can merge a stable view).
    std::vector<ColumnDelta> snapshot_deltas() const {
        std::lock_guard<std::mutex> lk(delta_mu_);
        return deltas_;
    }
    size_t delta_count() const {
        std::lock_guard<std::mutex> lk(delta_mu_);
        return deltas_.size();
    }
    // Drop all pending deltas (caller holds no delta_mu_).
    void clear_deltas() {
        std::lock_guard<std::mutex> lk(delta_mu_);
        deltas_.clear();
    }
    // Atomic snapshot+clear (M11 freeze-swap): single lock moves deltas_ out and
    // resets it, so concurrent appends go to the fresh vector and are never lost.
    std::vector<ColumnDelta> extract_deltas() {
        std::lock_guard<std::mutex> lk(delta_mu_);
        std::vector<ColumnDelta> out = std::move(deltas_);
        deltas_.clear();
        return out;
    }
    // Fold pending u32 deltas into the HOST base (last-write-wins), then clear deltas.
    // In-range keys overwrite base cells. OOB keys are kept as deltas (sparse) to avoid
    // materializing gaps / resize explosion. Invalid keys/values (not representable as U32)
    // are skipped and counted. Requires HOST. Returns number of deltas remaining.
    size_t compact_u32_deltas() {
        std::lock_guard<std::mutex> lk(delta_mu_);
        if (deltas_.empty()) return 0;
        if (tier_ != MemorySpace::HOST) return deltas_.size();
        std::unordered_map<uint64_t, uint64_t> ov;
        ov.reserve(deltas_.size());
        for (const auto& d : deltas_) ov[d.key] = d.value; // LWW
        deltas_.clear();
        const size_t nvals = size_ / sizeof(uint32_t);
        uint32_t* base = reinterpret_cast<uint32_t*>(host_.data());
        for (const auto& kv : ov) {
            // U32-only gate / truncation guard: key and value must fit uint32.
            if (kv.first > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) ||
                kv.second > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
                ++compact_skipped_;
                continue; // skip invalid (cannot represent as U32 row/value)
            }
            if (kv.first < static_cast<uint64_t>(nvals)) {
                base[kv.first] = static_cast<uint32_t>(kv.second);
            } else {
                // Sparse OOB: keep as delta (no base extension / no gap materialization).
                // Guard runaway OOB growth: if too many OOB deltas, skip + count.
                if (deltas_.size() < MAX_DELTAS) {
                    deltas_.push_back(ColumnDelta{kv.first, kv.second});
                } else {
                    ++compact_skipped_;
                }
            }
        }
        return deltas_.size();
    }
    // Fold pending I64 deltas into the HOST base (LWW), then clear deltas.
    // In-range keys overwrite base cells. OOB keys are kept as sparse deltas (no gap materialization).
    // Keys that cannot address an in-range int64 row (overflow / absurd) are skipped+counted when OOB store is full.
    // Values are raw int64 bit patterns (uint64_t transport). Requires HOST.
    size_t compact_i64_deltas() {
        std::lock_guard<std::mutex> lk(delta_mu_);
        if (deltas_.empty()) return 0;
        if (tier_ != MemorySpace::HOST) return deltas_.size();
        std::unordered_map<uint64_t, uint64_t> ov;
        ov.reserve(deltas_.size());
        for (const auto& d : deltas_) ov[d.key] = d.value; // LWW
        deltas_.clear();
        const size_t nvals = size_ / sizeof(int64_t);
        int64_t* base = reinterpret_cast<int64_t*>(host_.data());
        for (const auto& kv : ov) {
            if (kv.first < static_cast<uint64_t>(nvals)) {
                base[kv.first] = static_cast<int64_t>(kv.second);
            } else {
                // Sparse OOB: keep as delta (no base extension / no gap materialization).
                if (deltas_.size() < MAX_DELTAS) {
                    deltas_.push_back(ColumnDelta{kv.first, kv.second});
                } else {
                    ++compact_skipped_;
                }
            }
        }
        return deltas_.size();
    }
    // Fold pending F64 deltas into the HOST base (LWW), then clear deltas.
    // In-range keys overwrite base cells. OOB keys are kept as sparse deltas (no gap materialization).
    // Values are raw double bit patterns (uint64_t transport, bit_cast). Requires HOST.
    size_t compact_f64_deltas() {
        std::lock_guard<std::mutex> lk(delta_mu_);
        if (deltas_.empty()) return 0;
        if (tier_ != MemorySpace::HOST) return deltas_.size();
        std::unordered_map<uint64_t, uint64_t> ov;
        ov.reserve(deltas_.size());
        for (const auto& d : deltas_) ov[d.key] = d.value; // LWW
        deltas_.clear();
        const size_t nvals = size_ / sizeof(double);
        double* base = reinterpret_cast<double*>(host_.data());
        for (const auto& kv : ov) {
            if (kv.first < static_cast<uint64_t>(nvals)) {
                double v;
                std::memcpy(&v, &kv.second, sizeof(v)); // bit_cast<uint64_t,double>
                base[kv.first] = v;
            } else {
                // Sparse OOB: keep as delta (no base extension / no gap materialization).
                if (deltas_.size() < MAX_DELTAS) {
                    deltas_.push_back(ColumnDelta{kv.first, kv.second});
                } else {
                    ++compact_skipped_;
                }
            }
        }
        return deltas_.size();
    }
    uint64_t compact_skipped() const {
        std::lock_guard<std::mutex> lk(delta_mu_);
        return compact_skipped_;
    }

#if defined(MATRIX_USE_CUDA)
    const void* device_ptr() const { return device_; } // valid only while tier()==DEVICE
#endif

private:
    // Process-unique serial so two columns (even with the same logical id, even in two engine
    // instances) never share a COLD file. Assigned once at construction, stable for the object's
    // life (so HOST<->COLD round-trips hit the same path).
    static uint64_t next_serial() {
        static std::atomic<uint64_t> counter{0};
        return counter.fetch_add(1, std::memory_order_relaxed);
    }

    std::string cold_path() const {
        // pid + per-object serial: unique within and across engine instances/processes.
        return std::string("/tmp/matrixdb_tcol_")
             + std::to_string(static_cast<long long>(getpid())) + "_"
             + std::to_string(serial_) + ".bin";
    }

    std::vector<unsigned char> read_to_host() const {
        if (tier_ == MemorySpace::HOST) return host_;
        if (tier_ == MemorySpace::COLD) {
            std::vector<unsigned char> b(size_);
            FILE* f = std::fopen(cold_path().c_str(), "rb");
            if (!f) { std::fprintf(stderr, "TieredColumn: cold read failed %s\n", cold_path().c_str()); std::abort(); }
            const size_t got = std::fread(b.data(), 1, size_, f);
            std::fclose(f);
            if (got != size_) { std::fprintf(stderr, "TieredColumn: short cold read\n"); std::abort(); }
            return b;
        }
#if defined(MATRIX_USE_CUDA)
        if (tier_ == MemorySpace::DEVICE) {
            std::vector<unsigned char> b(size_);
            cudaError_t e = cudaMemcpy(b.data(), device_, size_, cudaMemcpyDeviceToHost);
            if (e != cudaSuccess) { oom_ = true; return {}; }
            return b;
        }
#endif
        std::fprintf(stderr, "TieredColumn: read from unsupported tier\n");
        std::abort();
    }

    void write_cold(const std::vector<unsigned char>& b) {
        FILE* f = std::fopen(cold_path().c_str(), "wb");
        if (!f) { std::fprintf(stderr, "TieredColumn: cold write failed %s\n", cold_path().c_str()); std::abort(); }
        const size_t wrote = std::fwrite(b.data(), 1, b.size(), f);
        std::fclose(f);
        // Fail loud on a short write (e.g. disk full) rather than leave a truncated cold
        // copy that only surfaces as corruption on read-back — symmetric with read_to_host.
        if (wrote != b.size()) {
            std::fprintf(stderr, "TieredColumn: short cold write (%zu/%zu)\n", wrote, b.size());
            std::abort();
        }
    }

    void free_current() {
        if (tier_ == MemorySpace::COLD) std::remove(cold_path().c_str());
#if defined(MATRIX_USE_CUDA)
        if (tier_ == MemorySpace::DEVICE && device_) { cudaFree(device_); device_ = nullptr; }
#endif
        // HOST: host_ vector frees itself / is overwritten by the caller.
    }

#if defined(MATRIX_USE_CUDA)
    bool push_device(const std::vector<unsigned char>& b) {
        device_ = nullptr;
        if (size_ > 0) {
            if (cudaMalloc(&device_, size_) != cudaSuccess) { device_ = nullptr; oom_ = true; return false; }
            cudaError_t e = cudaMemcpy(device_, b.data(), size_, cudaMemcpyHostToDevice);
            if (e != cudaSuccess) { cudaFree(device_); device_ = nullptr; oom_ = true; return false; }
        }
        return true;
    }
    void* device_ = nullptr;
#endif

    uint64_t id_;
    size_t size_;
    size_t capacity_bytes_ = 0;
    MemorySpace tier_;
    const uint64_t serial_ = next_serial();
    std::vector<unsigned char> host_;
    // HTAP: append-only committed-write deltas (merged on scan). Guarded for concurrent
    // writers (commit) and readers (scan) — (b) race-free under TSan.
    mutable std::mutex delta_mu_;
    std::vector<ColumnDelta> deltas_;
    uint64_t compact_skipped_ = 0; // invalid/out-of-bounds deltas skipped during compaction
    mutable bool oom_ = false;
};

// M8: N×D float32 vector column, HOST/DEVICE resident (like TieredColumn).
// D is generic (D=128 primary). No delta buffer (metadata deltas live on the U32 TieredColumn).
// M10: extended with dtype (FP32/FP16/INT8) + DEVICE buffers for quantized storage; float32 ctor/API preserved.
class VectorColumn {
public:
    enum class DType { FP32 = 0, FP16, INT8 };

    VectorColumn(uint64_t id, const float* data, size_t nrows, size_t dim)
        : id_(id), rows_(nrows), dim_(dim), dtype_(DType::FP32),
          size_(nrows * dim * sizeof(float)),
          tier_(MemorySpace::HOST), host_(data, data + nrows * dim) {}

    ~VectorColumn() { free_current(); }
    VectorColumn(const VectorColumn&) = delete;
    VectorColumn& operator=(const VectorColumn&) = delete;

    MemorySpace tier() const { return tier_; }
    size_t rows() const { return rows_; }
    size_t dim() const { return dim_; }
    size_t size_bytes() const { return size_; }
    uint64_t id() const { return id_; }
    DType dtype() const { return dtype_; }
    void set_dtype(DType d) { dtype_ = d; }
    bool oom() const { return oom_; }
    void clear_oom() { oom_ = false; }
    void truncate_rows(size_t n) {
        if (n < rows_) rows_ = n;
        const size_t w = (dtype_ == DType::FP32) ? sizeof(float)
                        : (dtype_ == DType::FP16) ? (size_t)2
                        : (size_t)1;
        size_ = rows_ * dim_ * w;
    }

    const float* host_ptr() const { return tier_ == MemorySpace::HOST ? host_.data() : nullptr; }
#if defined(MATRIX_USE_CUDA)
    const float* device_ptr() const { return (tier_ == MemorySpace::DEVICE) ? static_cast<const float*>(device_) : nullptr; }
    // M10: quantized device buffers (DEVICE tier only).
    const void* device_fp16() const { return device_fp16_; }
    void* device_fp16() { return device_fp16_; }
    void set_device_fp16(void* p) { device_fp16_ = p; }
    const void* device_int8() const { return device_int8_; }
    void* device_int8() { return device_int8_; }
    void set_device_int8(void* p) { device_int8_ = p; }
    float* scale() const { return scale_; }
    void set_scale(float* s) { scale_ = s; }
    float global_scale() const { return global_scale_; }
    void set_global_scale(float s) { global_scale_ = s; }

    // M18.5: pre-allocate device storage for total_rows (dtype-aware). No host staging.
    bool reserve_device(size_t total_rows) {
        oom_ = false;
        if (dtype_ == DType::FP32) {
            void* newdev = nullptr;
            size_t bytes = total_rows * dim_ * sizeof(float);
            if (bytes && cudaMalloc(&newdev, bytes) != cudaSuccess) { oom_ = true; return false; }
            free_current();
            host_.clear(); host_.shrink_to_fit();
            device_ = newdev;
            rows_ = 0;
            capacity_rows_ = total_rows;
            size_ = 0;
            tier_ = MemorySpace::DEVICE;
            return true;
        } else if (dtype_ == DType::FP16) {
            void* newfp16 = nullptr;
            size_t bytes = total_rows * dim_ * sizeof(__half);
            if (bytes && cudaMalloc(&newfp16, bytes) != cudaSuccess) { oom_ = true; return false; }
            free_current();
            host_.clear(); host_.shrink_to_fit();
            device_fp16_ = newfp16;
            rows_ = 0;
            capacity_rows_ = total_rows;
            size_ = 0;
            tier_ = MemorySpace::DEVICE;
            return true;
        } else { // INT8
            void* newint8 = nullptr;
            float* newscale = nullptr;
            size_t bytes = total_rows * dim_ * sizeof(signed char);
            if (bytes && cudaMalloc(&newint8, bytes) != cudaSuccess) { oom_ = true; return false; }
            if (total_rows && cudaMalloc(&newscale, total_rows * sizeof(float)) != cudaSuccess) {
                if (newint8) cudaFree(newint8);
                oom_ = true;
                return false;
            }
            free_current();
            host_.clear(); host_.shrink_to_fit();
            device_int8_ = newint8;
            scale_ = newscale;
            rows_ = 0;
            capacity_rows_ = total_rows;
            size_ = 0;
            tier_ = MemorySpace::DEVICE;
            return true;
        }
    }

    // M18.5: append one chunk directly to device (no full-column D2H). Staging is chunk-sized only.
    bool append_device_chunk(const float* host_chunk, size_t nrows, bool cosine_norm) {
        oom_ = false;
        if (tier_ != MemorySpace::DEVICE) return false;
        if (nrows == 0) return true;
        size_t need = rows_ + nrows;
        if (need > capacity_rows_) {
            size_t newcap = capacity_rows_ ? capacity_rows_ * 2 : need;
            if (newcap < need) newcap = need;
            if (!grow_device(newcap)) { oom_ = true; return false; }
        }
        const size_t chunk_floats = nrows * dim_;
        std::vector<float> tmp;
        const float* src = host_chunk;
        if (cosine_norm) {
            tmp.assign(host_chunk, host_chunk + chunk_floats);
            for (size_t r = 0; r < nrows; ++r) {
                float* row = tmp.data() + r * dim_;
                double nrm = 0.0;
                for (size_t d = 0; d < dim_; ++d) nrm += (double)row[d] * row[d];
                nrm = std::sqrt(nrm);
                if (nrm > 0.0) for (size_t d = 0; d < dim_; ++d) row[d] = (float)(row[d] / nrm);
            }
            src = tmp.data();
        }
        if (dtype_ == DType::FP32) {
            cudaError_t e = cudaMemcpy(static_cast<float*>(device_) + rows_ * dim_, src,
                                       chunk_floats * sizeof(float), cudaMemcpyHostToDevice);
            if (e != cudaSuccess) { oom_ = true; return false; }
        } else if (dtype_ == DType::FP16) {
            std::vector<__half> staging(chunk_floats);
            for (size_t i = 0; i < chunk_floats; ++i) staging[i] = __float2half(src[i]);
            cudaError_t e = cudaMemcpy(static_cast<__half*>(device_fp16_) + rows_ * dim_, staging.data(),
                                       chunk_floats * sizeof(__half), cudaMemcpyHostToDevice);
            if (e != cudaSuccess) { oom_ = true; return false; }
        } else { // INT8
            std::vector<signed char> q(chunk_floats);
            std::vector<float> sc(nrows);
            for (size_t r = 0; r < nrows; ++r) {
                float mx = 0.0f;
                for (size_t d = 0; d < dim_; ++d) { float av = std::fabs(src[r*dim_+d]); if (av > mx) mx = av; }
                float s = (mx > 0.0f) ? (mx / 127.0f) : (global_scale_ != 0.0f ? global_scale_ : 0.01f);
                sc[r] = s;
                for (size_t d = 0; d < dim_; ++d) {
                    float v = (s != 0.0f) ? (src[r*dim_+d] / s) : 0.0f;
                    int qi = (int)std::lround(v);
                    if (qi > 127) qi = 127; if (qi < -127) qi = -127;
                    q[r*dim_+d] = (signed char)qi;
                }
            }
            cudaError_t e1 = cudaMemcpy(static_cast<signed char*>(device_int8_) + rows_ * dim_, q.data(),
                                        chunk_floats * sizeof(signed char), cudaMemcpyHostToDevice);
            if (e1 != cudaSuccess) { oom_ = true; return false; }
            cudaError_t e2 = cudaMemcpy(scale_ + rows_, sc.data(), nrows * sizeof(float), cudaMemcpyHostToDevice);
            if (e2 != cudaSuccess) { oom_ = true; return false; }
        }
        rows_ += nrows;
        size_ = rows_ * dim_ * sizeof(float);
        return true;
    }

    size_t capacity_rows() const { return capacity_rows_; }
#endif

    void migrate_to(MemorySpace dest) {
        oom_ = false;
        if (dest == tier_) return;
        std::vector<float> staged = read_to_host();
        if (oom_) return;
        free_current();
        tier_ = MemorySpace::HOST;
        host_ = std::move(staged);
        if (dest == MemorySpace::HOST) return;
        if (dest == MemorySpace::DEVICE) {
#if defined(MATRIX_USE_CUDA)
            if (!push_device(host_)) { oom_ = true; return; }
            host_.clear(); host_.shrink_to_fit();
            tier_ = MemorySpace::DEVICE;
            return;
#else
            std::fprintf(stderr, "VectorColumn: DEVICE tier requires a CUDA build\n");
            std::abort();
#endif
        }
        std::fprintf(stderr, "VectorColumn: unsupported destination tier\n");
        std::abort();
    }

private:
    std::vector<float> read_to_host() const {
        if (tier_ == MemorySpace::HOST) return host_;
#if defined(MATRIX_USE_CUDA)
        if (tier_ == MemorySpace::DEVICE) {
            if (dtype_ == DType::FP32) {
                std::vector<float> b(rows_ * dim_);
                cudaError_t e = cudaMemcpy(b.data(), device_, size_, cudaMemcpyDeviceToHost);
                if (e != cudaSuccess) { oom_ = true; return {}; }
                return b;
            } else if (dtype_ == DType::FP16) {
                std::vector<__half> h(rows_ * dim_);
                cudaError_t e = cudaMemcpy(h.data(), device_fp16_, rows_ * dim_ * sizeof(__half), cudaMemcpyDeviceToHost);
                if (e != cudaSuccess) { oom_ = true; return {}; }
                std::vector<float> b(rows_ * dim_);
                for (size_t i = 0; i < rows_ * dim_; ++i) b[i] = __half2float(h[i]);
                return b;
            } else {
                std::vector<signed char> q(rows_ * dim_);
                std::vector<float> sc(rows_);
                cudaError_t e1 = cudaMemcpy(q.data(), device_int8_, rows_ * dim_ * sizeof(signed char), cudaMemcpyDeviceToHost);
                if (e1 != cudaSuccess) { oom_ = true; return {}; }
                cudaError_t e2 = cudaMemcpy(sc.data(), scale_, rows_ * sizeof(float), cudaMemcpyDeviceToHost);
                if (e2 != cudaSuccess) { oom_ = true; return {}; }
                std::vector<float> b(rows_ * dim_);
                for (size_t r = 0; r < rows_; ++r)
                    for (size_t d = 0; d < dim_; ++d)
                        b[r * dim_ + d] = sc[r] * (float)q[r * dim_ + d];
                return b;
            }
        }
#endif
        std::fprintf(stderr, "VectorColumn: read from unsupported tier\n");
        std::abort();
    }
    void free_current() {
#if defined(MATRIX_USE_CUDA)
        if (tier_ == MemorySpace::DEVICE && device_) { cudaFree(device_); device_ = nullptr; }
        if (device_fp16_) { cudaFree(device_fp16_); device_fp16_ = nullptr; }
        if (device_int8_) { cudaFree(device_int8_); device_int8_ = nullptr; }
        if (scale_) { cudaFree(scale_); scale_ = nullptr; }
#endif
    }
#if defined(MATRIX_USE_CUDA)
public:
    bool grow_device(size_t newcap) {
        oom_ = false;
        if (newcap <= capacity_rows_) return true;
        if (dtype_ == DType::FP32) {
            void* nd = nullptr;
            if (cudaMalloc(&nd, newcap * dim_ * sizeof(float)) != cudaSuccess) { oom_ = true; return false; }
            if (device_ && rows_ > 0) {
                cudaError_t e = cudaMemcpy(nd, device_, rows_ * dim_ * sizeof(float), cudaMemcpyDeviceToDevice);
                if (e != cudaSuccess) { cudaFree(nd); oom_ = true; return false; }
            }
            if (device_) cudaFree(device_);
            device_ = nd;
        } else if (dtype_ == DType::FP16) {
            void* nd = nullptr;
            if (cudaMalloc(&nd, newcap * dim_ * sizeof(__half)) != cudaSuccess) { oom_ = true; return false; }
            if (device_fp16_ && rows_ > 0) {
                cudaError_t e = cudaMemcpy(nd, device_fp16_, rows_ * dim_ * sizeof(__half), cudaMemcpyDeviceToDevice);
                if (e != cudaSuccess) { cudaFree(nd); oom_ = true; return false; }
            }
            if (device_fp16_) cudaFree(device_fp16_);
            device_fp16_ = nd;
        } else { // INT8
            void* nq = nullptr; float* ns = nullptr;
            if (cudaMalloc(&nq, newcap * dim_ * sizeof(signed char)) != cudaSuccess) { oom_ = true; return false; }
            if (cudaMalloc(&ns, newcap * sizeof(float)) != cudaSuccess) { cudaFree(nq); oom_ = true; return false; }
            if (device_int8_ && rows_ > 0) {
                cudaError_t e = cudaMemcpy(nq, device_int8_, rows_ * dim_ * sizeof(signed char), cudaMemcpyDeviceToDevice);
                if (e != cudaSuccess) { cudaFree(nq); cudaFree(ns); oom_ = true; return false; }
            }
            if (scale_ && rows_ > 0) {
                cudaError_t e = cudaMemcpy(ns, scale_, rows_ * sizeof(float), cudaMemcpyDeviceToDevice);
                if (e != cudaSuccess) { cudaFree(nq); cudaFree(ns); oom_ = true; return false; }
            }
            if (device_int8_) cudaFree(device_int8_);
            if (scale_) cudaFree(scale_);
            device_int8_ = nq; scale_ = ns;
        }
        capacity_rows_ = newcap;
        return true;
    }

private:
    bool push_device(const std::vector<float>& b) {
        if (dtype_ == DType::FP32) {
            device_ = nullptr;
            if (cudaMalloc(&device_, size_) != cudaSuccess) { device_ = nullptr; oom_ = true; return false; }
            cudaError_t e = cudaMemcpy(device_, b.data(), size_, cudaMemcpyHostToDevice);
            if (e != cudaSuccess) { cudaFree(device_); device_ = nullptr; oom_ = true; return false; }
        } else if (dtype_ == DType::FP16) {
            device_fp16_ = nullptr;
            size_t bytes = rows_ * dim_ * sizeof(__half);
            if (cudaMalloc(&device_fp16_, bytes) != cudaSuccess) { device_fp16_ = nullptr; oom_ = true; return false; }
            std::vector<__half> staging(rows_ * dim_);
            for (size_t i = 0; i < rows_ * dim_; ++i) staging[i] = __float2half(b[i]);
            cudaError_t e = cudaMemcpy(device_fp16_, staging.data(), bytes, cudaMemcpyHostToDevice);
            if (e != cudaSuccess) { cudaFree(device_fp16_); device_fp16_ = nullptr; oom_ = true; return false; }
        } else {
            device_int8_ = nullptr;
            scale_ = nullptr;
            std::vector<float> scales(rows_);
            std::vector<signed char> q(rows_ * dim_);
            for (size_t r = 0; r < rows_; ++r) {
                float mx = 0.0f;
                for (size_t d = 0; d < dim_; ++d) {
                    float av = std::fabs(b[r * dim_ + d]);
                    if (av > mx) mx = av;
                }
                float sc = 0.0f;
                if (mx > 0.0f) sc = mx / 127.0f;
                else sc = (global_scale_ != 0.0f ? global_scale_ : 0.01f);
                scales[r] = sc;
                for (size_t d = 0; d < dim_; ++d) {
                    float v = (sc != 0.0f) ? (b[r * dim_ + d] / sc) : 0.0f;
                    int qi = (int)std::lround(v);
                    if (qi > 127) qi = 127;
                    if (qi < -127) qi = -127;
                    q[r * dim_ + d] = (signed char)qi;
                }
            }
            size_t qbytes = rows_ * dim_ * sizeof(signed char);
            if (cudaMalloc(&device_int8_, qbytes) != cudaSuccess) { device_int8_ = nullptr; oom_ = true; return false; }
            if (cudaMalloc(&scale_, rows_ * sizeof(float)) != cudaSuccess) { cudaFree(device_int8_); device_int8_ = nullptr; scale_ = nullptr; oom_ = true; return false; }
            cudaError_t e1 = cudaMemcpy(device_int8_, q.data(), qbytes, cudaMemcpyHostToDevice);
            if (e1 != cudaSuccess) { cudaFree(device_int8_); cudaFree(scale_); device_int8_ = nullptr; scale_ = nullptr; oom_ = true; return false; }
            cudaError_t e2 = cudaMemcpy(scale_, scales.data(), rows_ * sizeof(float), cudaMemcpyHostToDevice);
            if (e2 != cudaSuccess) { cudaFree(device_int8_); cudaFree(scale_); device_int8_ = nullptr; scale_ = nullptr; oom_ = true; return false; }
        }
        return true;
    }
    void* device_ = nullptr;
    void* device_fp16_ = nullptr;
    void* device_int8_ = nullptr;
    float* scale_ = nullptr;
    float global_scale_ = 1.0f;
#endif

    uint64_t id_;
    size_t rows_;
    size_t dim_;
    size_t size_;
    size_t capacity_rows_ = 0;
    DType dtype_ = DType::FP32;
    MemorySpace tier_;
    std::vector<float> host_;
    mutable bool oom_ = false;
};

// M10: dictionary-encoded string column. Reuses TieredColumn (HOST/DEVICE/COLD) for the
// u32 code column; strings interned to codes. Delta buffer merged on scan (HTAP).
struct DictStringColumn {
    std::unordered_map<std::string, uint32_t> str2id;
    std::vector<std::string> id2str;
    TieredColumn codes;
    uint32_t intern(const std::string& s) {
        auto it = str2id.find(s);
        if (it != str2id.end()) return it->second;
        uint32_t id = static_cast<uint32_t>(id2str.size());
        str2id[s] = id;
        id2str.push_back(s);
        codes.append_bytes(reinterpret_cast<const unsigned char*>(&id), sizeof(id));
        return id;
    }
    uint32_t id_of(const std::string& s) const {
        auto it = str2id.find(s);
        return it == str2id.end() ? UINT32_MAX : it->second;
    }
    TieredColumn& code_column() { return codes; }
};
