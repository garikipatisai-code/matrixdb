#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include <string>
#include <functional>
#include <tuple>
#include <unistd.h>          // fsync, fileno
#include "cold_store.hpp"    // matrix_crc32 (reuse, no fork)

// Fixed-header write-ahead log (M11 T1). Each record is a flat 36-byte little-endian
// struct: [magic u32][lsn u64][col_id u32][row_id u64][value u64][crc32 u32].
// Same-machine LE persistence (column_io.hpp precedent). CRC32 covers the first 32 bytes.
// Append-only; replay tolerates a torn tail and stops at the first corruption.

static constexpr uint32_t WAL_MAGIC     = 0x57414C31u; // 'WAL1'
static constexpr size_t   WAL_REC_BYTES = 36;

struct WalRecord {
    uint32_t magic;
    uint64_t lsn;
    uint32_t col_id;
    uint64_t row_id;
    uint64_t value;
    uint32_t crc;
};

enum class WalSync { SYNC_EVERY_WRITE, GROUP_COMMIT };

class WAL {
public:
    struct ReplayStats {
        uint64_t replayed;
        uint64_t last_lsn;
        uint64_t truncated_bytes;
    };

    WAL() = default;
    ~WAL() { flush(); close(); }

    WAL(const WAL&) = delete;
    WAL& operator=(const WAL&) = delete;

    bool open(const std::string& path, WalSync sync) {
        path_ = path;
        sync_ = sync;
        next_lsn_ = 1;
        fp_ = std::fopen(path.c_str(), "ab");
        if (!fp_) return false;
        // Recover max LSN from the existing log so a reopened WAL resumes at
        // max+1 (never reuses LSNs). Reuses replay's torn-tail-stop scan; a
        // missing/empty file yields last_lsn 0 -> next_lsn_ stays 1. Monotonic.
        ReplayStats st = replay(nullptr);
        if (st.last_lsn + 1 > next_lsn_) next_lsn_ = st.last_lsn + 1;
        return true;
    }

    // Assigns lsn = next_lsn_++, serializes, and (per sync policy) writes through or buffers.
    uint64_t append(uint32_t col, uint64_t row, uint64_t value) {
        WalRecord r;
        r.magic  = WAL_MAGIC;
        r.lsn    = next_lsn_++;
        r.col_id = col;
        r.row_id = row;
        r.value  = value;
        r.crc    = 0;

        uint8_t buf[WAL_REC_BYTES];
        serialize(r, buf);
        uint32_t c = matrix_crc32(buf, 32);
        std::memcpy(buf + 32, &c, sizeof(c));

        if (sync_ == WalSync::GROUP_COMMIT) {
            pending_.push_back(r);
        } else {
            std::fwrite(buf, 1, WAL_REC_BYTES, fp_);
            ::fsync(::fileno(fp_));
        }
        return r.lsn;
    }

    void append_group(const std::vector<std::tuple<uint32_t, uint64_t, uint64_t>>& rows) {
        for (const auto& t : rows)
            append(std::get<0>(t), std::get<1>(t), std::get<2>(t));
    }

    // Flush buffered group-commit records with a single fsync.
    void commit() {
        if (sync_ != WalSync::GROUP_COMMIT || pending_.empty()) return;
        for (const auto& r : pending_) {
            uint8_t buf[WAL_REC_BYTES];
            serialize(r, buf);
            uint32_t c = matrix_crc32(buf, 32);
            std::memcpy(buf + 32, &c, sizeof(c));
            std::fwrite(buf, 1, WAL_REC_BYTES, fp_);
        }
        ::fsync(::fileno(fp_));
        pending_.clear();
    }

    // Sequential scan. A short read (<36B) is a torn tail; a CRC mismatch or an
    // out-of-sequence lsn marks the corruption start. Both add the remaining file
    // bytes to truncated_bytes and stop. cb fires once per valid record.
    ReplayStats replay(const std::function<void(const WalRecord&)>& cb) {
        ReplayStats st{0, 0, 0};
        std::FILE* r = std::fopen(path_.c_str(), "rb");
        if (!r) return st;

        std::fseek(r, 0, SEEK_END);
        long file_size = std::ftell(r);
        std::fseek(r, 0, SEEK_SET);

        uint64_t expected = 0;                               // 0 = unset: first valid record sets the baseline (checkpointed logs start >1)
        uint8_t buf[WAL_REC_BYTES];
        for (;;) {
            long start = std::ftell(r);
            size_t n = std::fread(buf, 1, WAL_REC_BYTES, r);
            if (n == 0) break;                                   // clean EOF
            if (n < WAL_REC_BYTES) {                             // torn tail
                st.truncated_bytes += static_cast<uint64_t>(file_size - start);
                break;
            }
            WalRecord rec = deserialize(buf);
            uint32_t want = matrix_crc32(buf, 32);
            uint32_t got;
            std::memcpy(&got, buf + 32, sizeof(got));
            if (rec.crc != want || (expected != 0 && rec.lsn != expected)) {  // corruption start (first record sets baseline)
                st.truncated_bytes += static_cast<uint64_t>(file_size - start);
                break;
            }
            if (cb) cb(rec);
            expected = rec.lsn + 1;
            st.last_lsn = rec.lsn;
            ++st.replayed;
        }
        std::fclose(r);
        return st;
    }

    // Compact-rewrite: keep only records with lsn > checkpoint. next_lsn_ stays monotonic.
    void truncate_checkpoint(uint64_t checkpoint) {
        std::vector<WalRecord> keep;
        replay([&](const WalRecord& rec) {
            if (rec.lsn > checkpoint) keep.push_back(rec);
        });

        std::FILE* w = std::fopen(path_.c_str(), "wb");
        if (!w) return;
        uint64_t max_lsn = 0;
        for (const auto& rec : keep) {
            uint8_t buf[WAL_REC_BYTES];
            serialize(rec, buf);
            uint32_t c = matrix_crc32(buf, 32);
            std::memcpy(buf + 32, &c, sizeof(c));
            std::fwrite(buf, 1, WAL_REC_BYTES, w);
            if (rec.lsn > max_lsn) max_lsn = rec.lsn;
        }
        ::fsync(::fileno(w));
        std::fclose(w);

        if (max_lsn + 1 > next_lsn_) next_lsn_ = max_lsn + 1;
    }

    uint64_t next_lsn() const { return next_lsn_; }

private:
    static void serialize(const WalRecord& r, uint8_t* out) {
        std::memcpy(out + 0,  &r.magic,  4);
        std::memcpy(out + 4,  &r.lsn,    8);
        std::memcpy(out + 12, &r.col_id, 4);
        std::memcpy(out + 16, &r.row_id, 8);
        std::memcpy(out + 24, &r.value,  8);
        std::memcpy(out + 32, &r.crc,    4);
    }
    static WalRecord deserialize(const uint8_t* in) {
        WalRecord r;
        std::memcpy(&r.magic,  in + 0,  4);
        std::memcpy(&r.lsn,    in + 4,  8);
        std::memcpy(&r.col_id, in + 12, 4);
        std::memcpy(&r.row_id, in + 16, 8);
        std::memcpy(&r.value,  in + 24, 8);
        std::memcpy(&r.crc,    in + 32, 4);
        return r;
    }

    void flush()  { commit(); }
    void close()  { if (fp_) { std::fclose(fp_); fp_ = nullptr; } }

    std::string path_;
    WalSync     sync_ = WalSync::SYNC_EVERY_WRITE;
    uint64_t    next_lsn_ = 1;
    std::FILE*  fp_ = nullptr;

    std::vector<WalRecord> pending_;
};