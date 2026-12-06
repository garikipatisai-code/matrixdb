#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct mdb_db* mdb_db_t;
typedef struct mdb_table* mdb_table_t;
typedef struct { uint32_t col; uint32_t kind; uint32_t lo; uint32_t hi; } mdb_filter_t; /* kind: 0=EQ 1=LE 2=BETWEEN; col=index into filter col ptr array. LE: threshold may be in lo or hi (max taken); EQ uses lo; BETWEEN uses lo..hi. */
enum { MDB_OK=0, MDB_ERR_NULL=1, MDB_ERR_BOUNDS=2, MDB_ERR_CUDA=3, MDB_ERR_IO=4, MDB_ERR_UNKNOWN=5 };
int mdb_open(const char* wal_dir, mdb_db_t* out_db);
int mdb_close(mdb_db_t db);
int mdb_load_table(mdb_db_t db, const char* name, const float* vecs_f32, int dtype, size_t nrows, size_t dim, const uint32_t** metas, const char** meta_names, size_t nmeta, const uint32_t** dict_codes, const char** dict_names, const char*** dict_strings, const size_t* dict_nstr, size_t ndict, mdb_table_t* out_table);
/* dtype: 0=FP32 1=FP16 2=INT8. metas: array of nmeta u32 buffers (nrows each). dict_codes: array of ndict u32 buffers; dict_strings: array of string arrays; dict_nstr: counts. */
int mdb_upsert_batch(mdb_db_t db, mdb_table_t t, const uint32_t* col_ids, const uint64_t* row_ids, const uint64_t* values, size_t count);
int mdb_vector_search(mdb_db_t db, mdb_table_t t, const float* query, int k, int quant, const mdb_filter_t* filters, int nfilters, uint32_t* out_ids, float* out_scores, int* out_n, float* out_gpu_ms, uint64_t* out_borrows);
/* Aggregate over u32 column val_col. op: 0=SUM, 1=COUNT. Scalar (has_group==0): *out_ngroups=1, out_vals[0]=result (caller: >=1 u64). Grouped (has_group!=0): grp_col selects keys (dict codes device or u32 meta device); dict groups: ngroups=id2str.size(); u32 groups: ngroups capped at 4096 (keys must be < 4096); out_vals[g] per group (caller: >=4096 u64). */
int mdb_aggregate(mdb_db_t db, mdb_table_t t, uint32_t val_col, int op, uint32_t grp_col, int has_group, uint32_t* out_ngroups, uint64_t* out_vals);
int mdb_last_error(mdb_db_t db, char* buf, size_t n);
#ifdef __cplusplus
}
#endif
