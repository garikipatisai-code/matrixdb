#include "../include/matrixdb_c.h"

#include "../tiered_column.hpp"
#include "../wal.hpp"
#include "../compactor.hpp"
#if defined(MATRIX_USE_CUDA)
#include "../compute_cuda.cuh"
#endif

#include <cstdio>
#include <cstring>
#include <cstdint>
#include <cerrno>
#include <exception>
#include <algorithm>
#include <chrono>
#include <memory>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <unordered_map>
#include <vector>

struct mdb_table {
    std::string name;
    std::unique_ptr<VectorColumn> vecs;
    std::vector<std::unique_ptr<TieredColumn>> metas;
    std::vector<std::string> meta_names;
    std::vector<std::unique_ptr<WAL>> meta_wals;
    std::vector<std::unique_ptr<Compactor>> meta_comps;

    struct D {
        std::string name;
        std::unique_ptr<DictStringColumn> dict;
        std::vector<std::string> strings;
        std::unique_ptr<WAL> wal;
        std::unique_ptr<Compactor> comp;
        D() : dict(std::make_unique<DictStringColumn>()) {}
    };
    std::vector<std::unique_ptr<D>> dicts;

    std::mutex mu;
    size_t rows = 0;
    size_t dim = 0;
};

struct mdb_db {
    std::string wal_dir;
    std::unordered_map<std::string, std::unique_ptr<mdb_table>> tables;
    std::mutex mu;
    std::string last_err;
};

static void set_err(mdb_db_t db, const std::string& msg) {
    if (db) {
        std::lock_guard<std::mutex> lk(db->mu);
        db->last_err = msg;
    }
}

static int fail(mdb_db_t db, int code, const std::string& msg) {
    set_err(db, msg);
    return code;
}

static bool valid_name(const char* s) {
    if (!s) return false;
    size_t n = 0;
    for (const char* p = s; *p; ++p, ++n) {
        char c = *p;
        bool ok = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '-';
        if (!ok) return false;
        if (n >= 64) return false;
    }
    return n >= 1 && n <= 64;
}

extern "C" {

int mdb_open(const char* wal_dir, mdb_db_t* out_db) {
    if (!wal_dir || !out_db) return MDB_ERR_NULL;
    try {
        // mkdir wal_dir (ignore EEXIST)
        if (::mkdir(wal_dir, 0755) != 0) {
            if (errno != EEXIST) {
                // try to report but still need a db? no db yet
                return MDB_ERR_IO;
            }
        }
        std::unique_ptr<mdb_db> db(new mdb_db());
        db->wal_dir = wal_dir;
        *out_db = db.release();
        return MDB_OK;
    } catch (const std::exception& e) {
        // no db to set error on
        (void)e;
        return MDB_ERR_UNKNOWN;
    } catch (...) {
        return MDB_ERR_UNKNOWN;
    }
}

int mdb_close(mdb_db_t db) {
    if (!db) return MDB_ERR_NULL;
    try {
        delete db;
        return MDB_OK;
    } catch (const std::exception& e) {
        (void)e;
        return MDB_ERR_UNKNOWN;
    } catch (...) {
        return MDB_ERR_UNKNOWN;
    }
}

int mdb_load_table(mdb_db_t db, const char* name, const float* vecs_f32, int dtype, size_t nrows, size_t dim,
                   const uint32_t** metas, const char** meta_names, size_t nmeta,
                   const uint32_t** dict_codes, const char** dict_names, const char*** dict_strings, const size_t* dict_nstr, size_t ndict,
                   mdb_table_t* out_table) {
    if (!db || !name || !vecs_f32 || !out_table) return fail(db, MDB_ERR_NULL, "null arg");
    if (!valid_name(name)) return fail(db, MDB_ERR_BOUNDS, "bad table name");
    if (nmeta > 0 && (!metas || !meta_names)) return fail(db, MDB_ERR_NULL, "null meta args");
    if (ndict > 0 && (!dict_codes || !dict_names || !dict_strings || !dict_nstr)) return fail(db, MDB_ERR_NULL, "null dict args");
    try {
        if (nrows < 1 || nrows > 64000000) return fail(db, MDB_ERR_BOUNDS, "nrows out of range");
        if (dim < 1 || dim > 4096) return fail(db, MDB_ERR_BOUNDS, "dim out of range");
        if (dtype < 0 || dtype > 2) return fail(db, MDB_ERR_BOUNDS, "dtype out of range");
        if (nmeta > 32) return fail(db, MDB_ERR_BOUNDS, "nmeta > 32");
        if (ndict > 32) return fail(db, MDB_ERR_BOUNDS, "ndict > 32");

        // validate per-meta/dict pointers
        for (size_t i = 0; i < nmeta; ++i) {
            if (!metas[i] || !meta_names[i]) return fail(db, MDB_ERR_NULL, "null meta entry");
        }
        for (size_t i = 0; i < ndict; ++i) {
            if (!dict_codes[i] || !dict_names[i] || !dict_strings[i]) return fail(db, MDB_ERR_NULL, "null dict entry");
            // dict_strings[i] may be valid with dict_nstr[i]==0
            for (size_t j = 0; j < dict_nstr[i]; ++j) {
                if (!dict_strings[i][j]) return fail(db, MDB_ERR_NULL, "null dict string");
            }
        }

        std::unique_ptr<mdb_table> t(new mdb_table());
        t->name = name;
        t->rows = nrows;
        t->dim = dim;

        // Vector column: build on HOST, set dtype before migrate (quantize on push)
        t->vecs.reset(new VectorColumn(0, vecs_f32, nrows, dim));
        VectorColumn::DType vdt = VectorColumn::DType::FP32;
        if (dtype == 1) vdt = VectorColumn::DType::FP16;
        else if (dtype == 2) vdt = VectorColumn::DType::INT8;
        t->vecs->set_dtype(vdt);
        t->vecs->migrate_to(MemorySpace::DEVICE);

        // Meta columns (u32)
        t->metas.clear();
        t->meta_names.clear();
        t->meta_wals.clear();
        t->meta_comps.clear();
        for (size_t i = 0; i < nmeta; ++i) {
            auto col = std::make_unique<TieredColumn>(
                static_cast<uint64_t>(i + 1),
                reinterpret_cast<const unsigned char*>(metas[i]),
                nrows * sizeof(uint32_t));
            col->migrate_to(MemorySpace::DEVICE);

            std::string wal_path = db->wal_dir + "/" + t->name + "_meta_" + std::string(meta_names[i]) + ".wal";
            auto w = std::make_unique<WAL>();
            if (!w->open(wal_path, WalSync::GROUP_COMMIT)) {
                return fail(db, MDB_ERR_IO, "wal open failed: " + wal_path);
            }
            auto comp = std::make_unique<Compactor>(*col, w.get(), 2000, std::chrono::milliseconds(50));
            // compactor NOT started (on-demand compact_once before reads)

            t->metas.push_back(std::move(col));
            t->meta_names.push_back(meta_names[i]);
            t->meta_wals.push_back(std::move(w));
            t->meta_comps.push_back(std::move(comp));
        }

        // Dict columns
        t->dicts.clear();
        for (size_t i = 0; i < ndict; ++i) {
            std::unique_ptr<mdb_table::D> d(new mdb_table::D());
            d->name = dict_names[i];
            d->strings.clear();
            d->strings.reserve(dict_nstr[i]);
            d->dict->str2id.clear();
            d->dict->id2str.clear();
            d->dict->id2str.reserve(dict_nstr[i]);
            for (size_t j = 0; j < dict_nstr[i]; ++j) {
                std::string s = dict_strings[i][j];
                d->dict->str2id[s] = static_cast<uint32_t>(d->dict->id2str.size());
                d->dict->id2str.push_back(s);
                d->strings.push_back(s);
            }
            // Load codes into the dict's TieredColumn (HOST then migrate)
            d->dict->codes.append_bytes(reinterpret_cast<const unsigned char*>(dict_codes[i]), nrows * sizeof(uint32_t));
            d->dict->codes.migrate_to(MemorySpace::DEVICE);

            std::string wal_path = db->wal_dir + "/" + t->name + "_dict_" + d->name + ".wal";
            d->wal = std::make_unique<WAL>();
            if (!d->wal->open(wal_path, WalSync::GROUP_COMMIT)) {
                return fail(db, MDB_ERR_IO, "wal open failed: " + wal_path);
            }
            d->comp = std::make_unique<Compactor>(d->dict->codes, d->wal.get(), 2000, std::chrono::milliseconds(50));
            // compactor NOT started

            t->dicts.push_back(std::move(d));
        }

        mdb_table* raw = t.get();
        {
            std::lock_guard<std::mutex> lk(db->mu);
            db->tables[t->name] = std::move(t);
        }
        *out_table = raw;
        return MDB_OK;
    } catch (const std::exception& e) {
        return fail(db, MDB_ERR_UNKNOWN, std::string("load_table: ") + e.what());
    } catch (...) {
        return fail(db, MDB_ERR_UNKNOWN, "load_table: unknown exception");
    }
}

int mdb_upsert_batch(mdb_db_t db, mdb_table_t t, const uint32_t* col_ids, const uint64_t* row_ids, const uint64_t* values, size_t count) {
    if (!db || !t) return fail(db, MDB_ERR_NULL, "null arg");
    if (count < 1 || count > 100000) return fail(db, MDB_ERR_BOUNDS, "bad count");
    if (!col_ids || !row_ids || !values) return fail(db, MDB_ERR_NULL, "null arg");
    std::lock_guard<std::mutex> lk(t->mu);

    struct Item { TieredColumn* col; WAL* wal; Compactor* comp; uint32_t cid; uint64_t row; uint64_t val; uint64_t lsn; };
    std::vector<Item> plan;
    plan.reserve(count);
    // Validate ALL before mutating (no append/delta/note/commit/notify).
    for (size_t i = 0; i < count; ++i) {
        uint32_t cid = col_ids[i]; uint64_t row = row_ids[i]; uint64_t val = values[i];
        if (row >= t->rows) return fail(db, MDB_ERR_BOUNDS, "row OOB");
        TieredColumn* col = nullptr; WAL* wal = nullptr; Compactor* comp = nullptr;
        if (cid < t->metas.size()) {
            if (val > (uint64_t)UINT32_MAX) return fail(db, MDB_ERR_BOUNDS, "u32 val OOB");
            col = t->metas[cid].get(); wal = t->meta_wals[cid].get(); comp = t->meta_comps[cid].get();
        } else {
            size_t di = cid - t->metas.size();
            if (di < t->dicts.size()) {
                auto& d = t->dicts[di];
                if (val >= d->dict->id2str.size()) return fail(db, MDB_ERR_BOUNDS, "dict val OOB");
                col = &d->dict->codes; wal = d->wal.get(); comp = d->comp.get();
            } else return fail(db, MDB_ERR_BOUNDS, "col OOB");
        }
        if (!col || !wal || !comp) return fail(db, MDB_ERR_NULL, "null column state");
        plan.push_back(Item{col, wal, comp, cid, row, val, 0});
    }

    // Append all to WALs (durable log) before publishing deltas.
    std::vector<WAL*> used_wals;
    used_wals.reserve(plan.size());
    for (auto& it : plan) {
        it.lsn = it.wal->append(it.cid, it.row, it.val);
        if (it.lsn == 0 || !it.wal->ok()) return fail(db, MDB_ERR_IO, "wal append");
        bool seen = false; for (auto* w : used_wals) if (w == it.wal) { seen = true; break; }
        if (!seen) used_wals.push_back(it.wal);
    }

    // Commit all WALs before publishing deltas (ACK durability boundary).
    for (auto* w : used_wals) if (!w->commit()) return fail(db, MDB_ERR_IO, "wal commit");

    // Publish deltas (compact + retry once on cap), then note.
    std::vector<Compactor*> used_comps;
    used_comps.reserve(plan.size());
    for (auto& it : plan) {
        if (!it.col->append_delta(it.row, it.val)) {
            auto r = it.comp->compact_once((uint32_t*)it.col->device_ptr(), t->rows);
            if (!r.ok) return fail(db, MDB_ERR_UNKNOWN, r.error.c_str());
            if (!it.col->append_delta(it.row, it.val)) return fail(db, MDB_ERR_UNKNOWN, "delta cap");
        }
        it.comp->note(it.lsn);
        bool seen = false; for (auto* c : used_comps) if (c == it.comp) { seen = true; break; }
        if (!seen) used_comps.push_back(it.comp);
    }

    // Notify after publish+note.
    for (auto* c : used_comps) c->notify();
    return MDB_OK;
}

int mdb_vector_search(mdb_db_t db, mdb_table_t t, const float* query, int k, int quant, const mdb_filter_t* filters, int nfilters,
                      uint32_t* out_ids, float* out_scores, int* out_n, float* out_gpu_ms, uint64_t* out_borrows) {
    if (!db || !t) return fail(db, MDB_ERR_NULL, "null arg");
    if (!query || !out_ids || !out_scores || !out_n || !out_gpu_ms || !out_borrows) return fail(db, MDB_ERR_NULL, "null arg");
    if (k < 1 || k > 32) return fail(db, MDB_ERR_BOUNDS, "k out of range");
    if (nfilters < 0 || nfilters > 4) return fail(db, MDB_ERR_BOUNDS, "nfilters out of range");
    if (quant < 0 || quant > 2) return fail(db, MDB_ERR_BOUNDS, "quant out of range");
    if (nfilters > 0 && !filters) return fail(db, MDB_ERR_NULL, "null filters");
    VectorColumn* vc = t->vecs.get();
    if (!vc) return fail(db, MDB_ERR_NULL, "no vectors");
    int want_q = quant;
    if ((int)vc->dtype() != want_q) return fail(db, MDB_ERR_BOUNDS, "quant mismatch");
    const size_t rows = t->rows;
    const size_t dim = t->dim;
    const size_t nmeta = t->metas.size();

    // Validate filters before any cudaMalloc / lock? filters reference table state; lock first for consistency.
    std::lock_guard<std::mutex> lk(t->mu);

    // D4: compact metas/dicts with pending deltas
    for (size_t i = 0; i < t->metas.size(); ++i) {
        if (t->metas[i]->delta_count() > 0) {
            auto r = t->meta_comps[i]->compact_once((uint32_t*)t->metas[i]->device_ptr(), t->rows);
            if (!r.ok) return fail(db, MDB_ERR_UNKNOWN, r.error.c_str());
        }
    }
    for (size_t i = 0; i < t->dicts.size(); ++i) {
        auto& d = t->dicts[i];
        if (d->dict->codes.delta_count() > 0) {
            auto r = d->comp->compact_once((uint32_t*)d->dict->codes.device_ptr(), t->rows);
            if (!r.ok) return fail(db, MDB_ERR_UNKNOWN, r.error.c_str());
        }
    }

    // Build filters (validate before any cudaMalloc)
    std::vector<const uint32_t*> hf;
    std::vector<M10Filter> hm;
    hf.clear(); hm.clear();
    for (int f = 0; f < nfilters; ++f) {
        const mdb_filter_t mf = filters[f];
        const uint32_t col = mf.col;
        const uint32_t kind = mf.kind;
        const uint32_t lo = mf.lo;
        const uint32_t hi = mf.hi;
        if (kind == 0) { /* EQ */ }
        else if (kind == 1) { /* LE */ }
        else if (kind == 2) { if (lo > hi) return fail(db, MDB_ERR_BOUNDS, "filter lo>hi"); }
        else return fail(db, MDB_ERR_BOUNDS, "bad filter kind");
        const uint32_t* colptr = nullptr;
        if (col < nmeta) {
            colptr = (const uint32_t*)t->metas[col]->device_ptr();
        } else {
            size_t di = (size_t)col - nmeta;
            if (di >= t->dicts.size()) return fail(db, MDB_ERR_BOUNDS, "filter col OOB");
            auto& d = t->dicts[di];
            // dict: code required: EQ use lo, validate lo < dict.id2str.size()
            if (kind != 0) return fail(db, MDB_ERR_BOUNDS, "dict filter must be EQ");
            if (lo >= d->dict->id2str.size()) return fail(db, MDB_ERR_BOUNDS, "dict code OOB");
            colptr = (const uint32_t*)d->dict->codes.device_ptr();
        }
        if (!colptr) return fail(db, MDB_ERR_NULL, "filter col not resident");
        hf.push_back(colptr);
        uint32_t elo = lo, ehi = hi;
        if (kind == 1 /*LE*/) { ehi = elo > ehi ? elo : ehi; elo = 0; }
        hm.push_back(M10Filter{(M10Filter::Kind)kind, 0, 0, 0, (uint32_t)f, (uint64_t)elo, (uint64_t)ehi, {}, 0});
    }

    const int M = (int)hf.size();
    const int N = (int)rows;
    const int D = (int)dim;
    const int K = k;
    const int grid = (int)((rows + 255) / 256);
    const int g = grid < 1024 ? grid : 1024;
    const size_t cand = (size_t)(g < 1 ? 1 : g) * (size_t)(K < 1 ? 1 : K);

    auto t0 = std::chrono::high_resolution_clock::now();

    // upload query
    float* d_q = nullptr;
    cudaMalloc((void**)&d_q, dim * sizeof(float));
    cudaMemcpy(d_q, query, dim * sizeof(float), cudaMemcpyHostToDevice);

    // upload filters to device (all quants; devfilt variants need device pointers)
    uint32_t** d_fptrs = nullptr;
    M10Filter* d_fs = nullptr;
    if (M > 0) {
        cudaMalloc((void**)&d_fptrs, (size_t)M * sizeof(uint32_t*));
        cudaMemcpy(d_fptrs, hf.data(), (size_t)M * sizeof(uint32_t*), cudaMemcpyHostToDevice);
        cudaMalloc((void**)&d_fs, (size_t)M * sizeof(M10Filter));
        cudaMemcpy(d_fs, hm.data(), (size_t)M * sizeof(M10Filter), cudaMemcpyHostToDevice);
    }

    std::vector<uint32_t> h_ids;
    std::vector<float> h_scores;
    int hn = 0;

    if (want_q == 0) {
        // fp32
        uint32_t* d_ids = nullptr; float* d_scores = nullptr; unsigned* d_n = nullptr;
        cudaMalloc((void**)&d_ids, cand * sizeof(uint32_t));
        cudaMalloc((void**)&d_scores, cand * sizeof(float));
        cudaMalloc((void**)&d_n, sizeof(unsigned));
        matrix_gpu_vector_topk_dev_mand_devfilt((const float*)vc->device_ptr(), rows, dim,
                                                (const uint32_t* const*)d_fptrs, d_fs, M,
                                                d_q, K, false,
                                                d_ids, d_scores, d_n);
        unsigned dn = 0;
        cudaMemcpy(&dn, d_n, sizeof(unsigned), cudaMemcpyDeviceToHost);
        hn = (int)dn;
        if (hn < 0) hn = 0;
        if ((size_t)hn > cand) hn = (int)cand;
        h_ids.assign((size_t)hn, 0);
        h_scores.assign((size_t)hn, 0.0f);
        if (hn > 0) {
            cudaMemcpy(h_ids.data(), d_ids, (size_t)hn * sizeof(uint32_t), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_scores.data(), d_scores, (size_t)hn * sizeof(float), cudaMemcpyDeviceToHost);
        }
        cudaFree(d_ids); cudaFree(d_scores); cudaFree(d_n);
    } else if (want_q == 1) {
        std::vector<VectorTopKHit> out((size_t)cand);
        int on = 0;
        matrix_gpu_vector_topk_dev_fp16_devfilt((const __half*)vc->device_fp16(), d_q, nullptr,
                                                (const uint32_t* const*)d_fptrs, d_fs, M,
                                                N, D, K,
                                                out.data(), &on,
                                                nullptr, nullptr, nullptr, true, (size_t)cand);
        hn = on;
        if (hn < 0) hn = 0;
        if ((size_t)hn > out.size()) hn = (int)out.size();
        h_ids.resize((size_t)hn); h_scores.resize((size_t)hn);
        for (int i = 0; i < hn; ++i) { h_ids[i] = out[i].row_id; h_scores[i] = out[i].score; }
    } else {
        std::vector<VectorTopKHit> out((size_t)cand);
        int on = 0;
        matrix_gpu_vector_topk_dev_int8_devfilt((const int8_t*)vc->device_int8(), vc->scale(), vc->global_scale(),
                                                d_q, nullptr,
                                                (const uint32_t* const*)d_fptrs, d_fs, M,
                                                N, D, K,
                                                out.data(), &on,
                                                nullptr, nullptr, nullptr, true, (size_t)cand);
        hn = on;
        if (hn < 0) hn = 0;
        if ((size_t)hn > out.size()) hn = (int)out.size();
        h_ids.resize((size_t)hn); h_scores.resize((size_t)hn);
        for (int i = 0; i < hn; ++i) { h_ids[i] = out[i].row_id; h_scores[i] = out[i].score; }
    }

    cudaFree(d_q);
    if (d_fptrs) cudaFree(d_fptrs);
    if (d_fs) cudaFree(d_fs);

    auto t1 = std::chrono::high_resolution_clock::now();
    const float gpu_ms = std::chrono::duration<float, std::milli>(t1 - t0).count();

    // sort desc score asc id
    std::vector<std::pair<float,uint32_t>> pairs;
    pairs.reserve((size_t)hn);
    for (int i = 0; i < hn; ++i) pairs.push_back({h_scores[i], h_ids[i]});
    std::sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& b){
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });
    const int out_count = (int)pairs.size() < K ? (int)pairs.size() : K;
    for (int i = 0; i < out_count; ++i) { out_ids[i] = pairs[i].second; out_scores[i] = pairs[i].first; }
    *out_n = out_count;
    *out_gpu_ms = gpu_ms;
    *out_borrows = 0;
    return MDB_OK;
}

int mdb_aggregate(mdb_db_t db, mdb_table_t t, uint32_t val_col, int op, uint32_t grp_col, int has_group, uint32_t* out_ngroups, uint64_t* out_vals) {
  if (!db || !t) return fail(db, MDB_ERR_NULL, "null handle");
  if (!out_ngroups || !out_vals) return fail(db, MDB_ERR_NULL, "null out");
  if (op != 0 && op != 1) return fail(db, MDB_ERR_BOUNDS, "bad op");
  std::lock_guard<std::mutex> lk(t->mu);
  size_t nmeta = t->metas.size();
  auto col_of = [&](uint32_t cid, TieredColumn*& col, Compactor*& comp) -> bool {
    if (cid < nmeta) { col = t->metas[cid].get(); comp = t->meta_comps[cid].get(); return true; }
    uint32_t di = cid - (uint32_t)nmeta;
    if (di < t->dicts.size()) { col = &t->dicts[di]->dict->codes; comp = t->dicts[di]->comp.get(); return true; }
    return false;
  };
  TieredColumn *vcol = nullptr, *gcol = nullptr; Compactor *vcomp = nullptr, *gcomp = nullptr;
  if (!col_of(val_col, vcol, vcomp)) return fail(db, MDB_ERR_BOUNDS, "val col OOB");
  if (has_group) { if (!col_of(grp_col, gcol, gcomp)) return fail(db, MDB_ERR_BOUNDS, "grp col OOB"); if (!gcol) return fail(db, MDB_ERR_BOUNDS, "grp col OOB"); }
  if (vcol->delta_count() > 0) { auto r = vcomp->compact_once((uint32_t*)vcol->device_ptr(), t->rows); if (!r.ok) return fail(db, MDB_ERR_UNKNOWN, r.error.c_str()); }
  if (gcol && gcol->delta_count() > 0) { auto r = gcomp->compact_once((uint32_t*)gcol->device_ptr(), t->rows); if (!r.ok) return fail(db, MDB_ERR_UNKNOWN, r.error.c_str()); }
  MatrixPredicate pred; pred.cmp = MatrixCmp::EQ; pred.a = 0; pred.b = 0;
  MatrixAggOp aop = (op == 1 ? AGG_COUNT : AGG_SUM);
  const void* vdev = vcol->device_ptr(); size_t n = t->rows;
  if (!has_group) {
    uint64_t r = matrix_gpu_reduce_dev_u32(vdev, n, pred, aop, false, nullptr, nullptr, 0, nullptr);
    cudaDeviceSynchronize();
    *out_ngroups = 1; out_vals[0] = r; return MDB_OK;
  }
  const void* kdev = gcol->device_ptr();
  uint32_t ngroups = 4096;
  if (grp_col >= (uint32_t)nmeta) {
    uint32_t di = grp_col - (uint32_t)nmeta;
    if (di < t->dicts.size()) {
      auto* d = t->dicts[di].get();
      ngroups = (uint32_t)d->dict->id2str.size();
      if (ngroups == 0 || ngroups > 4096) return fail(db, MDB_ERR_BOUNDS, "dict ngroups OOB");
    }
  }
  // Pre-validate all group keys < ngroups before any GPU group work (defensive: no silent OOB).
  {
    std::vector<uint32_t> hkeys(n);
    cudaError_t ce = cudaMemcpy(hkeys.data(), kdev, n * sizeof(uint32_t), cudaMemcpyDeviceToHost);
    if (ce != cudaSuccess) return fail(db, MDB_ERR_UNKNOWN, "cudaMemcpy keys");
    for (size_t i = 0; i < n; ++i) {
      if (hkeys[i] >= ngroups) return fail(db, MDB_ERR_BOUNDS, "group key OOB");
    }
  }
  *out_ngroups = ngroups;
  std::vector<uint64_t> out(ngroups, 0);
  matrix_gpu_group_reduce_dev(kdev, vdev, n, ngroups, aop, pred, false, out.data(), nullptr, nullptr, 0, nullptr);
  cudaDeviceSynchronize();
  for (uint32_t g = 0; g < ngroups; ++g) out_vals[g] = out[g];
  return MDB_OK;
}

int mdb_last_error(mdb_db_t db, char* buf, size_t n) {
    if (!db || !buf || n == 0) return MDB_ERR_NULL;
    try {
        std::lock_guard<std::mutex> lk(db->mu);
        std::snprintf(buf, n, "%s", db->last_err.c_str());
        return MDB_OK;
    } catch (...) {
        // best effort
        if (n > 0) buf[0] = '\0';
        return MDB_ERR_UNKNOWN;
    }
}

} // extern "C"
