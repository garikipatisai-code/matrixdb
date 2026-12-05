#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include <string>
#include <functional>
#include <tuple>
#include <mutex>
#include <unistd.h>          // fsync, fileno
#include <cstdlib>           // mkstemp (F3: unpredictable tmp name)
#include <fcntl.h>           // open, O_DIRECTORY (dir fsync)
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

// GROUP_COMMIT: durable only after commit(); compactor commits before truncate;
// checkpoint covers only committed prefix.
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

    bool ok() const { return ok_; }
    std::string last_error() const { return last_error_; }

    bool open(const std::string& path, WalSync sync) {
        path_ = path;
        sync_ = sync;
        next_lsn_ = 1;
        fp_ = std::fopen(path.c_str(), "ab");
        if (!fp_) { ok_ = false; last_error_ = "open failed"; return false; }
        // Recover max LSN from the existing log so a reopened WAL resumes at
        // max+1 (never reuses LSNs). Reuses replay's torn-tail-stop scan; a
        // missing/empty file yields last_lsn 0 -> next_lsn_ stays 1. Monotonic.
        ReplayStats st = replay_nolock(nullptr);
        if (st.last_lsn + 1 > next_lsn_) next_lsn_ = st.last_lsn + 1;
        return true;
    }

    // Assigns lsn = next_lsn_++, serializes, and (per sync policy) writes through or buffers.
    uint64_t append(uint32_t col, uint64_t row, uint64_t value) {
        std::lock_guard<std::mutex> lk(wal_mu_);
        return append_nolock(col, row, value);
    }

    void append_group(const std::vector<std::tuple<uint32_t, uint64_t, uint64_t>>& rows) {
        std::lock_guard<std::mutex> lk(wal_mu_);
        for (const auto& t : rows)
            append_nolock(std::get<0>(t), std::get<1>(t), std::get<2>(t));
    }

    // Flush buffered group-commit records with a single fsync. Returns false on I/O error.
    bool commit() {
        std::lock_guard<std::mutex> lk(wal_mu_);
        if (sync_ != WalSync::GROUP_COMMIT || pending_.empty()) return ok_;
        for (const auto& r : pending_) {
            uint8_t buf[WAL_REC_BYTES];
            serialize(r, buf);
            uint32_t c = matrix_crc32(buf, 32);
            std::memcpy(buf + 32, &c, sizeof(c));
            if (std::fwrite(buf, 1, WAL_REC_BYTES, fp_) != WAL_REC_BYTES) {
                ok_ = false; last_error_ = "fwrite short"; return false;
            }
        }
        if (::fflush(fp_) != 0) { ok_ = false; last_error_ = "fflush failed"; return false; }
        if (::fsync(::fileno(fp_)) != 0) {
            ok_ = false; last_error_ = "fsync failed"; return false;
        }
        pending_.clear();
        return true;
    }

    // Sequential scan. A short read (<36B) is a torn tail; a CRC mismatch or an
    // out-of-sequence lsn marks the corruption start. Both add the remaining file
    // bytes to truncated_bytes and stop. cb fires once per valid record.
    ReplayStats replay(const std::function<void(const WalRecord&)>& cb) {
        std::lock_guard<std::mutex> lk(wal_mu_);
        return replay_nolock(cb);
    }

    // Compact-rewrite: keep only records with lsn > checkpoint. next_lsn_ stays monotonic.
    void truncate_checkpoint(uint64_t checkpoint) {
        std::lock_guard<std::mutex> lk(wal_mu_);
        std::vector<WalRecord> keep;
        replay_nolock([&](const WalRecord& rec) {
            if (rec.lsn > checkpoint) keep.push_back(rec);
        });

        // Atomic rewrite: mkstemp unpredictable tmp (0600, umask-respecting), fsync fd,
        // rename over path; dir fsync best-effort for rename durability.
        std::string tmpl = path_ + ".XXXXXX";   // mkstemp mutates in place; 0600 via mkstemp
        std::vector<char> tbuf(tmpl.begin(), tmpl.end());
        tbuf.push_back('\0');
        int fd = ::mkstemp(tbuf.data());         // O_CREAT|O_EXCL, mode 0600 & ~umask
        if (fd < 0) { ok_ = false; last_error_ = "truncate open failed"; return; }
        std::string tmp(tbuf.data());
        std::FILE* w = ::fdopen(fd, "wb");
        if (!w) { ::close(fd); ok_ = false; last_error_ = "truncate open failed"; std::remove(tmp.c_str()); return; }
        uint64_t max_lsn = 0;
        bool werr = false;
        for (const auto& rec : keep) {
            uint8_t buf[WAL_REC_BYTES];
            serialize(rec, buf);
            uint32_t c = matrix_crc32(buf, 32);
            std::memcpy(buf + 32, &c, sizeof(c));
            if (std::fwrite(buf, 1, WAL_REC_BYTES, w) != WAL_REC_BYTES) { werr = true; break; }
            if (rec.lsn > max_lsn) max_lsn = rec.lsn;
        }
        if (!werr && ::fflush(w) != 0) werr = true;
        if (!werr && ::fsync(fd) != 0) werr = true;   // fsync the file fd (not a re-open)
        std::fclose(w);                                // closes fd
        if (werr) { ok_ = false; last_error_ = "truncate write failed"; std::remove(tmp.c_str()); return; }
        if (std::rename(tmp.c_str(), path_.c_str()) != 0) {
            ok_ = false; last_error_ = "truncate rename failed"; std::remove(tmp.c_str()); return;
        }
        // Best-effort dir fsync for rename durability; ignore failure (not all FS support it).
        std::string dir = ".";
        auto slash = path_.find_last_of('/');
        if (slash != std::string::npos) dir = (slash == 0) ? "/" : path_.substr(0, slash);
        int dfd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY);
        if (dfd >= 0) { ::fsync(dfd); ::close(dfd); }  // best-effort durability

        if (max_lsn + 1 > next_lsn_) next_lsn_ = max_lsn + 1;
    }

    uint64_t next_lsn() const {
        std::lock_guard<std::mutex> lk(wal_mu_);
        return next_lsn_;
    }

private:
    // Unlocked core of append(); caller must hold wal_mu_. L-2: store computed crc
    // into r.crc before buffering so the pending record carries its own checksum.
    uint64_t append_nolock(uint32_t col, uint64_t row, uint64_t value) {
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
        r.crc = c;

        if (sync_ == WalSync::GROUP_COMMIT) {
            pending_.push_back(r);
        } else {
            if (std::fwrite(buf, 1, WAL_REC_BYTES, fp_) != WAL_REC_BYTES) {
                ok_ = false; last_error_ = "fwrite short"; return 0;
            }
            if (::fflush(fp_) != 0) { ok_ = false; last_error_ = "fflush failed"; return 0; }
            if (::fsync(::fileno(fp_)) != 0) {
                ok_ = false; last_error_ = "fsync failed"; return 0;
            }
        }
        return r.lsn;
    }

    // Unlocked core of replay(); caller must hold wal_mu_ (or be in open() before
    // the WAL is shared). Separated so open()'s recovery scan never re-locks.
    ReplayStats replay_nolock(const std::function<void(const WalRecord&)>& cb) {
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
            if (rec.magic != WAL_MAGIC || rec.crc != want || (expected != 0 && rec.lsn != expected)) {  // corruption start (magic + crc + lsn; first record sets baseline)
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
    bool        ok_ = true;
    std::string last_error_;

    std::vector<WalRecord> pending_;
    mutable std::mutex wal_mu_;   // guards next_lsn_/pending_/fp_ I/O; mutable for const next_lsn()
};