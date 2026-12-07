#pragma once
// M20 B1a: DeltaBuffer for O(1) append-only inserts (no rebuild).
#include <cstddef>
#include <cstdint>
#include <vector>

struct DeltaBuffer {
    size_t base_rows = 0;
    std::vector<float> vecs;
    std::vector<uint32_t> u32meta;
    std::vector<int64_t> i64meta;
    std::vector<double> f64meta;
    size_t nrows_ = 0;

    size_t rows() const { return nrows_; }
    void clearOnCompact(size_t new_base_rows = 0) {
        vecs.clear();
        u32meta.clear();
        i64meta.clear();
        f64meta.clear();
        nrows_ = 0;
        base_rows = new_base_rows;
    }
};

// Tombstone helpers: host bitmap is std::vector<char> (tomb_), device mirror is
// void* d_tomb_ (1 byte per row). On insert/delete mirror 1 byte via cudaMemcpy H2D (fail-loud).
inline void tombstone_set(std::vector<char>& tomb, size_t row, bool v) {
    if (row >= tomb.size()) tomb.resize(row + 1, 0);
    tomb[row] = v ? 1 : 0;
}


