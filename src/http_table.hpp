#pragma once
// M20 B1a: DeltaBuffer for O(1) append-only inserts (no rebuild).
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "../compute.hpp"

struct DeltaBuffer {
    size_t base_rows = 0;
    std::vector<float> vecs;
    std::vector<uint32_t> u32meta;
    std::vector<int64_t> i64meta;
    std::vector<double> f64meta;
    size_t nrows_ = 0;
    // Deterministic meta+dict column order for u32meta stride/off (meta then dict).
    std::vector<std::string> col_order;
    size_t col_meta_n = 0;

    size_t rows() const { return nrows_; }
    void clearOnCompact(size_t new_base_rows = 0) {
        vecs.clear();
        u32meta.clear();
        i64meta.clear();
        f64meta.clear();
        nrows_ = 0;
        base_rows = new_base_rows;
        col_order.clear();
        col_meta_n = 0;
    }
};

inline bool eval_delta_dnf(const DeltaBuffer& delta, size_t di, size_t dstride, const M10Filter* fs, int fM, const std::vector<std::string>& fnames) {
    if (fM <= 0) return true;
    if (dstride == 0) return false;
    bool gpass[8] = {true, true, true, true, true, true, true, true};
    bool gseen[8] = {false, false, false, false, false, false, false, false};
    for (int fi = 0; fi < fM; ++fi) {
        const M10Filter& f = fs[fi];
        int g = (int)f.group_id;
        if (g < 0 || g >= 8) { g = 0; }
        // find coff
        int coff = -1;
        for (size_t c = 0; c < delta.col_order.size(); ++c) {
            if (delta.col_order[c] == fnames[(size_t)fi]) { coff = (int)c; break; }
        }
        if (coff < 0) {
            gseen[g] = true;
            gpass[g] = false;
            continue;
        }
        uint64_t val = 0;
        if (f.dtype == 0 || f.dtype == 1) {
            val = delta.u32meta[di * dstride + (size_t)coff];
        } else if (f.dtype == 2) {
            val = (uint64_t)delta.i64meta[di * dstride + (size_t)coff];
        } else if (f.dtype == 3) {
            double d = delta.f64meta[di * dstride + (size_t)coff];
            std::memcpy(&val, &d, sizeof(val));
        }
        bool ok = false;
        if (f.dtype == 0 || f.dtype == 1) {
            switch (f.kind) {
                case M10Filter::EQ:
                case M10Filter::NEQ:
                case M10Filter::LT:
                case M10Filter::LTE:
                case M10Filter::LE:
                case M10Filter::GT:
                case M10Filter::GTE:
                    if (f.kind == M10Filter::BETWEEN) {
                        ok = (val >= f.lo && val <= f.hi);
                    } else {
                        // For LT/LTE/GT/GTE bounds are in hi or lo; handle below
                        if (f.kind == M10Filter::LT) ok = val < f.hi;
                        else if (f.kind == M10Filter::LTE || f.kind == M10Filter::LE) ok = val <= f.hi;
                        else if (f.kind == M10Filter::GT) ok = val > f.lo;
                        else if (f.kind == M10Filter::GTE) ok = val >= f.lo;
                        else if (f.kind == M10Filter::EQ) ok = val == f.lo;
                        else if (f.kind == M10Filter::NEQ) ok = val != f.lo;
                    }
                    break;
                case M10Filter::BETWEEN:
                    ok = (val >= f.lo && val <= f.hi);
                    break;
                case M10Filter::IN: {
                    ok = false;
                    for (int k = 0; k < f.in_count; ++k) {
                        if (val == f.in_vals[k]) { ok = true; break; }
                    }
                    break;
                }
                default:
                    ok = false;
                    break;
            }
        } else if (f.dtype == 2) {
            int64_t v = (int64_t)val;
            int64_t lo = (int64_t)f.lo;
            int64_t hi = (int64_t)f.hi;
            switch (f.kind) {
                case M10Filter::EQ: ok = v == lo; break;
                case M10Filter::NEQ: ok = v != lo; break;
                case M10Filter::LT: ok = v < (int64_t)f.hi; break;
                case M10Filter::LTE:
                case M10Filter::LE: ok = v <= (int64_t)f.hi; break;
                case M10Filter::GT: ok = v > (int64_t)f.lo; break;
                case M10Filter::GTE: ok = v >= (int64_t)f.lo; break;
                case M10Filter::BETWEEN: ok = (v >= lo && v <= hi); break;
                case M10Filter::IN: {
                    ok = false;
                    for (int k = 0; k < f.in_count; ++k) {
                        if (v == (int64_t)f.in_vals[k]) { ok = true; break; }
                    }
                    break;
                }
                default: ok = false; break;
            }
        } else if (f.dtype == 3) {
            double v, lo, hi;
            std::memcpy(&v, &val, sizeof(v));
            std::memcpy(&lo, &f.lo, sizeof(lo));
            std::memcpy(&hi, &f.hi, sizeof(hi));
            switch (f.kind) {
                case M10Filter::EQ: ok = v == lo; break;
                case M10Filter::NEQ: ok = v != lo; break;
                case M10Filter::LT: {
                    double b; std::memcpy(&b, &f.hi, sizeof(b)); ok = v < b; break;
                }
                case M10Filter::LTE:
                case M10Filter::LE: {
                    double b; std::memcpy(&b, &f.hi, sizeof(b)); ok = v <= b; break;
                }
                case M10Filter::GT: {
                    double b; std::memcpy(&b, &f.lo, sizeof(b)); ok = v > b; break;
                }
                case M10Filter::GTE: {
                    double b; std::memcpy(&b, &f.lo, sizeof(b)); ok = v >= b; break;
                }
                case M10Filter::BETWEEN: ok = (v >= lo && v <= hi); break;
                case M10Filter::IN: {
                    ok = false;
                    for (int k = 0; k < f.in_count; ++k) {
                        double b; std::memcpy(&b, &f.in_vals[k], sizeof(b));
                        if (v == b) { ok = true; break; }
                    }
                    break;
                }
                default: ok = false; break;
            }
        }
        gseen[g] = true;
        if (!ok) gpass[g] = false;
    }
    for (int g = 0; g < 8; ++g) {
        if (gseen[g] && gpass[g]) return true;
    }
    // if no group seen? fM>0 so seen. But handle: if no seen group, false
    return false;
}

// Tombstone helpers: host bitmap is std::vector<char> (tomb_), device mirror is
// void* d_tomb_ (1 byte per row). On insert/delete mirror 1 byte via cudaMemcpy H2D (fail-loud).
inline void tombstone_set(std::vector<char>& tomb, size_t row, bool v) {
    if (row >= tomb.size()) tomb.resize(row + 1, 0);
    tomb[row] = v ? 1 : 0;
}


