#!/usr/bin/env python3
"""M14 L4 "monster" benchmark (10M/20M, embedded C ABI, no commit).

Compares MatrixDB embedded (fp16/int8) vs DuckDB (10M only) on a unified
workload: filtered vector top-K + GROUP BY SUM(price) by tenant, with 10k live
mutations (incl. top-1 revoke). Ground truth = numpy chunked matvec.

Usage:
  MATRIXDB_LIB=./libmatrixdb_embedded.so python3 benchmarks/bench_m14_l4_monster.py \
      --rows 10000000 --quant fp16 --vec-source auto --seed 42 --out /tmp/m14_monster.json

Free-only. No secrets. No production code touched.
"""
import argparse
import ctypes
import json
import os
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

DIM = 128
K = 10
N_MUT = 10000
WARMUP = 2
RUNS = 10
DUCKDB_THREADS = 12
DUCKDB_TIMEOUT_S = 60
TENANT_NAMES = ["acme", "globex", "initech", "umbrella"]
ACL_NAMES = ["public", "private"]
# Filter: tenant==acme (0) AND acl==public (0) AND price<=800 => ~10% combined
# (0.25 tenant * 0.5 acl independent * 0.801 price) = ~0.100125
FILTER_TENANT = "acme"
FILTER_ACL = "public"
FILTER_PRICE_LE = 800
SIFT_URLS = [
    "https://huggingface.co/datasets/KShivendu/sift-128-euclidean/resolve/main/sift_base.fvecs?download=true",
    "http://corpus-texmex.irisa.fr/ins_sift/sift_base.fvecs",
]
SIFT_HDF5_DEFAULT = "/tmp/sift-128-euclidean.hdf5"

# --- C ABI (include/matrixdb_c.h) ---
# dtype: 0=FP32 1=FP16 2=INT8
# mdb_filter_t: {uint32_t col; uint32_t kind; uint32_t lo; uint32_t hi;}
# kind: 0=EQ 1=LE 2=BETWEEN. LE: threshold may be in lo or hi (max taken).
# col: index into filter col ptr array (meta cols first, then dict cols).
#   meta[0]=price -> col 0; dict[0]=tenant -> col 1; dict[1]=acl -> col 2.
# mdb_vector_search quant must match table dtype (0/1/2).

class MDBFilter(ctypes.Structure):
    _fields_ = [
        ("col", ctypes.c_uint32),
        ("kind", ctypes.c_uint32),
        ("lo", ctypes.c_uint32),
        ("hi", ctypes.c_uint32),
    ]

MDB_OK = 0
KIND_EQ = 0
KIND_LE = 1
DTYPE_FP32 = 0
DTYPE_FP16 = 1
DTYPE_INT8 = 2
QUANT_MAP = {"fp16": DTYPE_FP16, "int8": DTYPE_INT8}


def pct(v, p):
    if not v:
        return 0.0
    s = sorted(v)
    k = (p / 100.0) * (len(s) - 1)
    lo = int(k)
    hi = min(len(s) - 1, lo + 1)
    return s[lo] * (1 - k + lo) + s[hi] * (k - lo)


def median(v):
    return float(statistics.median(v)) if v else 0.0


def git_rev_short():
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5)
        if r.returncode == 0:
            return r.stdout.strip() or "unknown"
    except Exception:
        pass
    return "unknown"


def nvidia_smi_name():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True, timeout=5)
        if r.returncode == 0:
            names = [l.strip() for l in r.stdout.strip().splitlines() if l.strip()]
            return "|".join(names) if names else "unknown"
    except Exception:
        pass
    return "unknown"


def read_fvecs(path_or_bytes, max_rows=1_000_000):
    """Read fvecs format: int32 dim then dim float32 per row."""
    if isinstance(path_or_bytes, (str, Path)):
        data = Path(path_or_bytes).read_bytes()
    else:
        data = path_or_bytes
    rows = []
    off = 0
    nbytes = len(data)
    while off + 4 <= nbytes and len(rows) < max_rows:
        (d,) = struct.unpack_from("<i", data, off)
        off += 4
        if d <= 0 or d > 100000:
            raise ValueError(f"bad fvecs dim {d} at row {len(rows)}")
        need = d * 4
        if off + need > nbytes:
            break
        vals = struct.unpack_from("<" + "f" * d, data, off)
        off += need
        rows.append(vals)
    if not rows:
        raise ValueError("no fvecs rows parsed")
    arr = np.array(rows, dtype=np.float32)
    if arr.shape[1] != DIM:
        # Allow different dim only if matches; spec says 128D
        raise ValueError(f"expected dim {DIM}, got {arr.shape[1]}")
    return arr


def try_load_sift(max_rows=1_000_000):
    for url in SIFT_URLS:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "matrixdb-bench/1.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = resp.read()
            vecs = read_fvecs(data, max_rows=max_rows)
            return vecs, url
        except Exception as e:
            print(f"[sift] failed {url}: {e}", file=sys.stderr)
    return None, None


def try_load_sift_hdf5(path, max_rows=1_000_000):
    """Load ANN-Benchmarks SIFT HDF5 (train/test). Returns (vecs, path) or (None, None)."""
    p = Path(path)
    if not p.exists():
        return None, None
    try:
        import h5py  # optional; only needed for --vec-source sift-hdf5 / auto+file
    except ImportError as e:
        print(f"[sift-hdf5] h5py not available: {e}", file=sys.stderr)
        return None, None
    try:
        with h5py.File(str(p), "r") as f:
            if "train" not in f:
                raise ValueError("HDF5 missing 'train' dataset")
            ds = f["train"]
            n = min(int(ds.shape[0]), max_rows)
            vecs = np.array(ds[:n], dtype=np.float32)
        if vecs.ndim != 2 or vecs.shape[1] != DIM:
            raise ValueError(f"expected (*,{DIM}), got {vecs.shape}")
        return vecs, str(p)
    except Exception as e:
        print(f"[sift-hdf5] failed {p}: {e}", file=sys.stderr)
        return None, None


def normalize_rows(x):
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return x / norms


def make_synthetic_base(n, seed):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, DIM), dtype=np.float32)
    return normalize_rows(x.astype(np.float32))


def build_dataset(rows, seed, vec_source, sift_hdf5_path=SIFT_HDF5_DEFAULT):
    """Return (vecs_f32, tenant_codes, acl_codes, price_u32, source_name, tiling_desc).

    Meta: tenant=(i+tile)%4 (rotation per tile), acl=rng(seed+777).integers(0,2) 50/50
    independent of (i+tile), price=(i*7919+tile*131)%1000. Vectors tiled from base with
    jitter 0.01*tile*randn(seed+tile) and renormed.
    """
    source_name = None
    base = None
    sift_url = None
    # Priority: sift-hdf5 (explicit or auto+file exists) -> sift fvecs (HF/texmex) -> synthetic.
    if vec_source == "sift-hdf5" or (vec_source == "auto" and Path(sift_hdf5_path).exists()):
        base, sift_url = try_load_sift_hdf5(sift_hdf5_path, max_rows=1_000_000)
        if base is not None:
            source_name = "sift-hdf5-annbenchmarks"
        elif vec_source == "sift-hdf5":
            print(f"[vec] sift-hdf5 requested but unavailable ({sift_hdf5_path}); falling through to fvecs/synthetic", file=sys.stderr)
    if base is None and vec_source in ("auto", "sift", "sift-hdf5"):
        base, sift_url = try_load_sift(max_rows=1_000_000)
        if base is not None:
            source_name = "sift-tiled"
    if base is None:
        if vec_source in ("sift", "sift-hdf5"):
            print(f"[vec] {vec_source} requested but unavailable; falling back to synthetic", file=sys.stderr)
        base = make_synthetic_base(min(rows, 1_000_000), seed)
        source_name = "synthetic-unit-norm"

    base_len = len(base)
    # For small smoke rows, slice base directly (no tiling needed beyond 1 tile).
    tiles = (rows + base_len - 1) // base_len
    tiling_desc = f"base={base_len} tiles={tiles} rows={rows} jitter=0.01*tile*randn(seed+tile) renormed; meta: tenant=(i+tile)%4 acl=rng(seed+777).integers(0,2) 50/50 independent price=(i*7919+tile*131)%1000"
    if sift_url:
        tiling_desc += f" sift_url={sift_url}"

    vecs = np.empty((rows, DIM), dtype=np.float32)
    tenant = np.empty(rows, dtype=np.uint32)
    acl = np.empty(rows, dtype=np.uint32)
    price = np.empty(rows, dtype=np.uint32)

    # Dedicated RNG for acl so vec rng stream is untouched and acl is independent of (i+tile).
    rng_acl = np.random.default_rng(seed + 777)

    filled = 0
    for tile in range(tiles):
        take = min(base_len, rows - filled)
        chunk = base[:take].astype(np.float32, copy=True)
        if tile > 0:
            rng = np.random.default_rng(seed + tile)
            jitter = rng.standard_normal((take, DIM), dtype=np.float32) * (0.01 * tile)
            chunk = chunk + jitter
            chunk = normalize_rows(chunk)
        # metadata per-tile (i is index within tile)
        i = np.arange(take, dtype=np.uint32)
        t = np.uint32(tile)
        tenant[filled:filled + take] = (i + t) % np.uint32(4)
        # acl independent of (i+tile): 50/50 via dedicated rng (deterministic, not derived from index).
        acl[filled:filled + take] = rng_acl.integers(0, 2, size=take, endpoint=False, dtype=np.uint32)
        price[filled:filled + take] = (i * np.uint32(7919) + t * np.uint32(131)) % np.uint32(1000)
        vecs[filled:filled + take] = chunk
        filled += take
    assert filled == rows
    return vecs, tenant, acl, price, source_name, tiling_desc


def compute_filter_mask(tenant, acl, price):
    return (tenant == 0) & (acl == 0) & (price <= FILTER_PRICE_LE)


def topk_filtered(vecs, query, mask, k, chunk_rows=4_000_000):
    """Exact fp32 dot top-k over masked rows; chunked. Returns (ids, scores)."""
    n = vecs.shape[0]
    best_scores = None
    best_ids = None
    q = query.astype(np.float32).reshape(-1)
    for start in range(0, n, chunk_rows):
        end = min(n, start + chunk_rows)
        m = mask[start:end]
        if not np.any(m):
            continue
        idx_local = np.nonzero(m)[0]
        scores = vecs[start:end][idx_local] @ q
        ids = idx_local.astype(np.uint32) + np.uint32(start)
        if best_scores is None:
            best_scores = scores
            best_ids = ids
        else:
            best_scores = np.concatenate([best_scores, scores])
            best_ids = np.concatenate([best_ids, ids])
        # keep only top candidates to bound memory
        if best_scores.shape[0] > k * 4:
            sel = np.argpartition(-best_scores, k - 1)[:k * 4]
            best_scores = best_scores[sel]
            best_ids = best_ids[sel]
    if best_scores is None or best_scores.shape[0] == 0:
        return np.array([], dtype=np.uint32), np.array([], dtype=np.float32)
    # final top-k with tie-break by id asc
    order = np.lexsort((best_ids, -best_scores))
    order = order[:k]
    return best_ids[order].astype(np.uint32), best_scores[order].astype(np.float32)


def build_mutations(tenant, acl, price, top1_row, n_mut, seed):
    """Return (col_ids, row_ids, values_u64) for upsert_batch.
    col_id: 0=price (meta), 1=tenant(dict), 2=acl(dict).
    Mix price+acl; includes top-1 revoke (acl -> private=1) that survives."""
    rng = np.random.default_rng(seed)
    rows = rng.integers(0, len(price), size=n_mut, dtype=np.uint64)
    col_ids = np.empty(n_mut, dtype=np.uint32)
    values = np.empty(n_mut, dtype=np.uint64)
    for j in range(n_mut):
        r = int(rows[j])
        if j % 2 == 0:
            # acl flip: 0->1 or 1->0 based on current (pre-mutation) state
            col_ids[j] = 2
            values[j] = np.uint64(1 - int(acl[r]))
        else:
            # price change
            col_ids[j] = 0
            values[j] = np.uint64(int(rng.integers(0, 1000)))
    # Force top-1 revoke (acl -> private=1). Place as first AND ensure no later
    # acl update to same row flips it back.
    col_ids[0] = 2
    rows[0] = np.uint64(int(top1_row))
    values[0] = np.uint64(1)
    for j in range(1, n_mut):
        if int(rows[j]) == int(top1_row) and int(col_ids[j]) == 2:
            values[j] = np.uint64(1)  # keep revoked
    return col_ids, rows, values


def apply_mutations_numpy(tenant, acl, price, col_ids, row_ids, values):
    tenant2 = tenant.copy()
    acl2 = acl.copy()
    price2 = price.copy()
    for c, r, v in zip(col_ids.tolist(), row_ids.tolist(), values.tolist()):
        r = int(r)
        if c == 0:
            price2[r] = np.uint32(v)
        elif c == 1:
            tenant2[r] = np.uint32(v)
        elif c == 2:
            acl2[r] = np.uint32(v)
        else:
            raise ValueError(f"bad col {c}")
    return tenant2, acl2, price2


def split_mutations_by_col(col_ids, row_ids, values):
    price_rows, price_vals = [], []
    tenant_rows, tenant_vals = [], []
    acl_rows, acl_vals = [], []
    for c, r, v in zip(col_ids.tolist(), row_ids.tolist(), values.tolist()):
        c = int(c); r = int(r); v = int(v)
        if c == 0:
            price_rows.append(r); price_vals.append(v)
        elif c == 1:
            tenant_rows.append(r); tenant_vals.append(v)
        elif c == 2:
            acl_rows.append(r); acl_vals.append(v)
        else:
            raise ValueError(f"bad col {c}")
    return (price_rows, price_vals), (tenant_rows, tenant_vals), (acl_rows, acl_vals)


def apply_mutations_duckdb(con, table, col_ids, row_ids, values, chunk=1000):
    (pr, pv), (tr, tv), (ar, av) = split_mutations_by_col(col_ids, row_ids, values)

    def run_updates(colname, rows, vals, is_str, names):
        for i in range(0, len(rows), chunk):
            rr = rows[i:i + chunk]
            vv = vals[i:i + chunk]
            if is_str:
                pairs = ",".join(f"({int(r)},'{names[int(v)]}')" for r, v in zip(rr, vv))
            else:
                pairs = ",".join(f"({int(r)},{int(v)})" for r, v in zip(rr, vv))
            con.execute(
                f"UPDATE {table} SET {colname}=m.v FROM (VALUES {pairs}) AS m(r,v) WHERE {table}.row_id=m.r"
            )

    if pr:
        run_updates("price", pr, pv, False, None)
    if tr:
        run_updates("tenant", tr, tv, True, TENANT_NAMES)
    if ar:
        run_updates("acl", ar, av, True, ACL_NAMES)


class MatrixDBEmbedded:
    def __init__(self, lib_path):
        self.lib = ctypes.CDLL(lib_path)
        self._bind()
        self.db = ctypes.c_void_p()
        self.table = ctypes.c_void_p()

    def _bind(self):
        L = self.lib
        c_char_pp = ctypes.POINTER(ctypes.c_char_p)
        c_char_ppp = ctypes.POINTER(c_char_pp)
        c_u32_p = ctypes.POINTER(ctypes.c_uint32)
        c_u32_pp = ctypes.POINTER(c_u32_p)
        c_u64_p = ctypes.POINTER(ctypes.c_uint64)
        c_f_p = ctypes.POINTER(ctypes.c_float)
        c_size_p = ctypes.POINTER(ctypes.c_size_t)

        L.mdb_open.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
        L.mdb_open.restype = ctypes.c_int
        L.mdb_close.argtypes = [ctypes.c_void_p]
        L.mdb_close.restype = ctypes.c_int
        L.mdb_load_table.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p,
            c_f_p, ctypes.c_int, ctypes.c_size_t, ctypes.c_size_t,
            c_u32_pp, c_char_pp, ctypes.c_size_t,
            c_u32_pp, c_char_pp, c_char_ppp, c_size_p, ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        L.mdb_load_table.restype = ctypes.c_int
        L.mdb_upsert_batch.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p,
            c_u32_p, c_u64_p, c_u64_p, ctypes.c_size_t,
        ]
        L.mdb_upsert_batch.restype = ctypes.c_int
        L.mdb_vector_search.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p,
            c_f_p, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(MDBFilter), ctypes.c_int,
            c_u32_p, c_f_p, ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint64),
        ]
        L.mdb_vector_search.restype = ctypes.c_int
        L.mdb_aggregate.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32, ctypes.c_int,
            c_u32_p, c_u64_p,
        ]
        L.mdb_aggregate.restype = ctypes.c_int
        L.mdb_last_error.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
        L.mdb_last_error.restype = ctypes.c_int

        self._c_char_pp = c_char_pp
        self._c_char_ppp = c_char_ppp
        self._c_u32_p = c_u32_p
        self._c_u32_pp = c_u32_pp
        self._c_size_p = c_size_p

    def last_error(self):
        buf = ctypes.create_string_buffer(4096)
        rc = self.lib.mdb_last_error(self.db, buf, ctypes.c_size_t(len(buf)))
        if rc != MDB_OK:
            return f"(mdb_last_error rc={rc})"
        return buf.value.decode("utf-8", errors="replace")

    def _check(self, rc, what):
        if rc != MDB_OK:
            err = self.last_error() if self.db else "(no db)"
            raise RuntimeError(f"{what} failed rc={rc} err={err}")

    def open(self, wal_dir):
        self._check(self.lib.mdb_open(wal_dir.encode("utf-8"), ctypes.byref(self.db)), "mdb_open")

    def close(self):
        if self.db:
            self.lib.mdb_close(self.db)
            self.db = ctypes.c_void_p()
            self.table = ctypes.c_void_p()

    def load_table(self, name, vecs_f32, dtype, tenant_codes, acl_codes, price_u32):
        nrows, dim = vecs_f32.shape
        assert dim == DIM
        assert vecs_f32.dtype == np.float32
        assert price_u32.dtype == np.uint32
        assert tenant_codes.dtype == np.uint32
        assert acl_codes.dtype == np.uint32
        # meta: price (u32), col 0
        price_ptr = price_u32.ctypes.data_as(self._c_u32_p)
        metas_arr = (self._c_u32_p * 1)(price_ptr)
        meta_names_arr = (ctypes.c_char_p * 1)(b"price")

        # dicts: tenant (col 1), acl (col 2)
        tenant_ptr = tenant_codes.ctypes.data_as(self._c_u32_p)
        acl_ptr = acl_codes.ctypes.data_as(self._c_u32_p)
        dict_codes_arr = (self._c_u32_p * 2)(tenant_ptr, acl_ptr)
        dict_names_arr = (ctypes.c_char_p * 2)(b"tenant", b"acl")

        def make_str_array(strs):
            arr = (ctypes.c_char_p * len(strs))()
            for i, s in enumerate(strs):
                arr[i] = s.encode("utf-8")
            return arr

        tenant_strs = make_str_array(TENANT_NAMES)
        acl_strs = make_str_array(ACL_NAMES)
        # const char*** dict_strings: pointer to array of (const char**)
        dict_strings_arr = (self._c_char_pp * 2)()
        dict_strings_arr[0] = ctypes.cast(tenant_strs, self._c_char_pp)
        dict_strings_arr[1] = ctypes.cast(acl_strs, self._c_char_pp)
        dict_nstr_arr = (ctypes.c_size_t * 2)(len(TENANT_NAMES), len(ACL_NAMES))

        vec_ptr = np.ascontiguousarray(vecs_f32).ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        # Need to keep the contiguous array alive too
        vecs_c = np.ascontiguousarray(vecs_f32)
        vec_ptr = vecs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

        rc = self.lib.mdb_load_table(
            self.db, name.encode("utf-8"),
            vec_ptr, ctypes.c_int(int(dtype)), ctypes.c_size_t(int(nrows)), ctypes.c_size_t(int(dim)),
            ctypes.cast(metas_arr, self._c_u32_pp),
            ctypes.cast(meta_names_arr, self._c_char_pp),
            ctypes.c_size_t(1),
            ctypes.cast(dict_codes_arr, self._c_u32_pp),
            ctypes.cast(dict_names_arr, self._c_char_pp),
            ctypes.cast(dict_strings_arr, self._c_char_ppp),
            ctypes.cast(dict_nstr_arr, self._c_size_p),
            ctypes.c_size_t(2),
            ctypes.byref(self.table),
        )
        # keep references alive for duration of table
        self._refs = (vecs_c, price_u32, tenant_codes, acl_codes, price_ptr, metas_arr, meta_names_arr,
                      tenant_ptr, acl_ptr, dict_codes_arr, dict_names_arr, tenant_strs, acl_strs,
                      dict_strings_arr, dict_nstr_arr, vec_ptr)
        self._check(rc, "mdb_load_table")

    def upsert_batch(self, col_ids, row_ids, values):
        col_ids = np.ascontiguousarray(col_ids, dtype=np.uint32)
        row_ids = np.ascontiguousarray(row_ids, dtype=np.uint64)
        values = np.ascontiguousarray(values, dtype=np.uint64)
        n = int(col_ids.shape[0])
        rc = self.lib.mdb_upsert_batch(
            self.db, self.table,
            col_ids.ctypes.data_as(self._c_u32_p),
            row_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            values.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            ctypes.c_size_t(n),
        )
        self._check(rc, f"mdb_upsert_batch(n={n})")

    def vector_search(self, query_f32, k, quant, filters):
        q = np.ascontiguousarray(query_f32, dtype=np.float32).reshape(-1)
        assert q.shape[0] == DIM
        nfilters = len(filters)
        filt_arr = (MDBFilter * nfilters)()
        for i, (col, kind, lo, hi) in enumerate(filters):
            filt_arr[i].col = int(col)
            filt_arr[i].kind = int(kind)
            filt_arr[i].lo = int(lo)
            filt_arr[i].hi = int(hi)
        out_ids = (ctypes.c_uint32 * k)()
        out_scores = (ctypes.c_float * k)()
        out_n = ctypes.c_int(0)
        out_gpu_ms = ctypes.c_float(0.0)
        out_borrows = ctypes.c_uint64(0)
        rc = self.lib.mdb_vector_search(
            self.db, self.table,
            q.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_int(int(k)), ctypes.c_int(int(quant)),
            filt_arr, ctypes.c_int(nfilters),
            out_ids, out_scores, ctypes.byref(out_n),
            ctypes.byref(out_gpu_ms), ctypes.byref(out_borrows),
        )
        self._check(rc, "mdb_vector_search")
        n = int(out_n.value)
        ids = [int(out_ids[i]) for i in range(n)]
        scores = [float(out_scores[i]) for i in range(n)]
        return {
            "ids": ids,
            "scores": scores,
            "n": n,
            "gpu_ms": float(out_gpu_ms.value),
            "cold_borrows": int(out_borrows.value),
        }

    def aggregate_sum_by_tenant(self):
        # op: 0=SUM, val_col=0 (price), grp_col=1 (tenant dict), has_group=1
        out_ngroups = ctypes.c_uint32(0)
        # header says "caller: >=4096 u64" for grouped; dict groups returns ngroups=dict size
        out_vals = (ctypes.c_uint64 * 4096)()
        rc = self.lib.mdb_aggregate(
            self.db, self.table,
            ctypes.c_uint32(0), ctypes.c_int(0),
            ctypes.c_uint32(1), ctypes.c_int(1),
            ctypes.byref(out_ngroups), out_vals,
        )
        self._check(rc, "mdb_aggregate")
        ng = int(out_ngroups.value)
        return {TENANT_NAMES[i] if i < len(TENANT_NAMES) else str(i): int(out_vals[i]) for i in range(ng)}


def duckdb_bench(vecs, tenant_codes, acl_codes, price, query, post_truth_ids, k, rows,
                  col_ids, row_ids, values):
    """Run DuckDB benchmark (10M only). Returns dict.

    Fairness: builds table from PRE-mutation arrays, then applies the SAME mutation
    triple (timed, 3 runs median) before search/groupby. Recall measured vs
    post-mutation truth. Filtered GROUP BY uses M13 semantics: WHERE acl='public'
    GROUP BY tenant (no tenant/price filter).
    """
    try:
        import duckdb as _duckdb
    except Exception as e:
        return {"engine": "duckdb", "rows": rows, "available": False, "note": f"IMPORT: {e}"}
    res = {"engine": "duckdb", "rows": rows, "note": "", "available": True}
    if rows > 10_000_000:
        res["note"] = "skipped: rows>10000000"
        res["available"] = False
        return res
    try:
        con = _duckdb.connect(database=":memory:")
        con.execute(f"PRAGMA threads={DUCKDB_THREADS}")
        # Build arrow table from PRE-mutation arrays
        import pyarrow as pa
        tenant_str = np.array([TENANT_NAMES[i] for i in tenant_codes], dtype=object)
        acl_str = np.array([ACL_NAMES[i] for i in acl_codes], dtype=object)
        flat = pa.array(vecs.reshape(-1), type=pa.float32())
        vec_arr = pa.FixedSizeListArray.from_arrays(flat, DIM)
        tbl = pa.table({
            "row_id": pa.array(np.arange(rows, dtype=np.uint32), type=pa.uint32()),
            "tenant": pa.array(tenant_str, type=pa.string()),
            "acl": pa.array(acl_str, type=pa.string()),
            "price": pa.array(price, type=pa.uint32()),
            "vec": vec_arr,
        })
        con.register("t", tbl)
        # Materialize pre-mutation baseline (kept as source for timed P1 runs)
        con.execute("CREATE TABLE data_pre AS SELECT row_id, tenant, acl, price, vec FROM t")
        con.unregister("t")
        del tbl, flat, vec_arr, tenant_str, acl_str

        # P1 write: apply SAME mutation triple. 3 runs median; each run starts from pre.
        p1_times = []
        for _ in range(3):
            con.execute("DROP TABLE IF EXISTS data")
            con.execute("CREATE TABLE data AS SELECT * FROM data_pre")
            t0 = time.perf_counter()
            apply_mutations_duckdb(con, "data", col_ids, row_ids, values)
            t1 = time.perf_counter()
            p1_times.append((t1 - t0) * 1000.0)
        res["p1_write_ms_median"] = median(p1_times)
        res["p1_write_ms_runs"] = p1_times
        res["n_mut"] = int(len(col_ids))

        qlist = "[" + ",".join(f"{float(x):.8g}" for x in query.reshape(-1)) + "]"
        # version-tolerant dot product fn name
        dot_fn = None
        for cand in ("array_dot_product", "array_inner_product", "list_inner_product"):
            try:
                con.execute(f"SELECT {cand}([1.0,2.0]::FLOAT[2], [3.0,4.0]::FLOAT[2])").fetchall()
                dot_fn = cand
                break
            except Exception:
                continue
        if dot_fn is None:
            return {"engine": "duckdb", "rows": rows, "available": False, "note": "no dot-product fn (tried array_dot_product/array_inner_product/list_inner_product)"}
        res["dot_fn"] = dot_fn
        # Search uses same filter as MatrixDB; recall measured vs POST-mutation truth.
        sql = (
            "SELECT row_id, {dot}(vec, {ql}::FLOAT[{d}]) AS s "
            "FROM data WHERE tenant='{tenant}' AND acl='{acl}' AND price <= {price} "
            "ORDER BY s DESC, row_id ASC LIMIT {k}"
        ).format(dot=dot_fn, ql=qlist, d=DIM, tenant=FILTER_TENANT, acl=FILTER_ACL, price=FILTER_PRICE_LE, k=k)

        def run_once():
            return con.execute(sql).fetchall()

        # warmup
        for _ in range(WARMUP):
            run_once()

        times = []
        last_rows = None
        for _ in range(RUNS):
            box = {}
            err = {}

            def worker():
                try:
                    t0 = time.perf_counter()
                    r = run_once()
                    t1 = time.perf_counter()
                    box["r"] = r
                    box["ms"] = (t1 - t0) * 1000.0
                except Exception as e:
                    err["e"] = e

            th = threading.Thread(target=worker)
            th.daemon = True
            th.start()
            th.join(timeout=DUCKDB_TIMEOUT_S)
            if th.is_alive():
                res["note"] = f"TIMEOUT>{DUCKDB_TIMEOUT_S}s"
                res["search_median_ms"] = None
                res["search_p99_ms"] = None
                res["recall_at_10"] = None
                try:
                    con.interrupt()
                except Exception:
                    pass
                con.close()
                return res
            if "e" in err:
                raise err["e"]
            times.append(box["ms"])
            last_rows = box["r"]

        ids = [int(r[0]) for r in (last_rows or [])]
        truth = list(map(int, post_truth_ids))
        recall = len(set(ids) & set(truth)) / float(k) if k > 0 else 0.0
        res["search_median_ms"] = median(times)
        res["search_p99_ms"] = pct(times, 99)
        res["search_times_ms"] = times
        res["ids"] = ids
        res["recall_at_10"] = recall

        # GROUP BY filtered = M13 semantics: WHERE acl='public' GROUP BY tenant
        # (no tenant/price filter). Includes all tenants that have public rows.
        t0 = time.perf_counter()
        gsql = (
            "SELECT tenant, SUM(price) AS s FROM data "
            "WHERE acl='{acl}' "
            "GROUP BY tenant ORDER BY tenant"
        ).format(acl=FILTER_ACL)
        grows = con.execute(gsql).fetchall()
        t1 = time.perf_counter()
        res["group_by_filtered_ms"] = (t1 - t0) * 1000.0
        res["group_by_filtered"] = {str(r[0]): int(r[1]) for r in grows}
        res["group_by_filtered_semantics"] = "WHERE acl='public' GROUP BY tenant (M13)"

        # Also unfiltered group by for reference (apples-to-apples parity with MatrixDB)
        t0 = time.perf_counter()
        grows2 = con.execute("SELECT tenant, SUM(price) AS s FROM data GROUP BY tenant ORDER BY tenant").fetchall()
        t1 = time.perf_counter()
        res["group_by_unfiltered_ms"] = (t1 - t0) * 1000.0
        res["group_by_unfiltered"] = {str(r[0]): int(r[1]) for r in grows2}

        con.close()
        return res
    except MemoryError as e:
        return {"engine": "duckdb", "rows": rows, "available": False, "note": f"OOM: {e}"}
    except Exception as e:
        return {"engine": "duckdb", "rows": rows, "available": False, "note": f"ERROR: {type(e).__name__}: {e}"}


def run_matrixdb(vecs, tenant, acl, price, query, pre_truth_ids, post_truth_ids, k, quant_name, rows,
                 col_ids, row_ids, values, tenant2, acl2, price2):
    """Run MatrixDB embedded: load PRE, search, timed upsert_batch(same triple), search+aggregate.

    Fairness: loads PRE-mutation arrays, applies SAME mutation triple via timed upsert_batch,
    then verifies recall vs POST-mutation truth computed by main.
    """
    lib_path = os.environ.get("MATRIXDB_LIB", "./libmatrixdb_embedded.so")
    dtype = QUANT_MAP[quant_name]
    mdb = MatrixDBEmbedded(lib_path)
    wal_dir = tempfile.mkdtemp(prefix="mdb_m14_")
    out = {"engine": "matrixdb_embedded", "quant": quant_name, "rows": rows}
    try:
        mdb.open(wal_dir)
        t0 = time.perf_counter()
        mdb.load_table("bench", vecs, dtype, tenant, acl, price)
        t1 = time.perf_counter()
        out["load_s"] = t1 - t0

        filters = [
            (1, KIND_EQ, 0, 0),      # tenant == acme (code 0)
            (2, KIND_EQ, 0, 0),      # acl == public (code 0)
            (0, KIND_LE, FILTER_PRICE_LE, FILTER_PRICE_LE),  # price <= FILTER_PRICE_LE
        ]

        # warmup
        for _ in range(WARMUP):
            mdb.vector_search(query, k, dtype, filters)

        times = []
        last = None
        for _ in range(RUNS):
            t0 = time.perf_counter()
            r = mdb.vector_search(query, k, dtype, filters)
            t1 = time.perf_counter()
            r["wall_ms"] = (t1 - t0) * 1000.0
            times.append(r["wall_ms"])
            last = r

        pre_ids = last["ids"] if last else []
        out["pre_search_median_ms"] = median(times)
        out["pre_search_p99_ms"] = pct(times, 99)
        out["pre_search_times_ms"] = times
        out["pre_ids"] = pre_ids
        out["pre_scores"] = last["scores"] if last else []
        out["gpu_ms_last"] = last["gpu_ms"] if last else None
        out["cold_borrows"] = last["cold_borrows"] if last else None
        out["pre_recall_at_10"] = len(set(pre_ids) & set(map(int, pre_truth_ids))) / float(k) if k > 0 else 0.0

        # mutations: SAME triple as DuckDB (built by main). Timed upsert.
        top1 = int(pre_truth_ids[0]) if len(pre_truth_ids) > 0 else 0
        t0 = time.perf_counter()
        mdb.upsert_batch(col_ids, row_ids, values)
        t1 = time.perf_counter()
        out["upsert_ms"] = (t1 - t0) * 1000.0
        out["n_mut"] = int(len(col_ids))
        out["top1_pre"] = top1
        out["post_truth_ids"] = [int(x) for x in post_truth_ids]
        out["top1_revoked_survived"] = bool(int(top1) not in set(int(x) for x in post_truth_ids))

        # post-mutation search
        times2 = []
        last2 = None
        for _ in range(RUNS):
            t0 = time.perf_counter()
            r = mdb.vector_search(query, k, dtype, filters)
            t1 = time.perf_counter()
            r["wall_ms"] = (t1 - t0) * 1000.0
            times2.append(r["wall_ms"])
            last2 = r
        post_ids = last2["ids"] if last2 else []
        out["post_search_median_ms"] = median(times2)
        out["post_search_p99_ms"] = pct(times2, 99)
        out["post_ids"] = post_ids
        out["post_scores"] = last2["scores"] if last2 else []
        out["recall_at_10"] = len(set(post_ids) & set(int(x) for x in post_truth_ids)) / float(k) if k > 0 else 0.0
        out["cold_borrows_post"] = last2["cold_borrows"] if last2 else None

        # aggregate (group by tenant, SUM(price)) - unfiltered full-table aggregate per C ABI
        agg = mdb.aggregate_sum_by_tenant()
        out["aggregate_by_tenant"] = agg
        # numpy reference (full table, post-mutation)
        ref_agg = {}
        for i, name in enumerate(TENANT_NAMES):
            ref_agg[name] = int(np.sum(price2[tenant2 == i], dtype=np.uint64))
        out["aggregate_ref"] = ref_agg
        out["aggregate_parity"] = (agg == ref_agg)
    finally:
        mdb.close()
        # best-effort cleanup wal dir
        try:
            for p in sorted(Path(wal_dir).glob("*"), reverse=True):
                p.unlink()
            Path(wal_dir).rmdir()
        except Exception:
            pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=10_000_000)
    ap.add_argument("--quant", choices=["fp16", "int8"], default="fp16")
    ap.add_argument("--vec-source", choices=["auto", "sift", "sift-hdf5", "synth"], default="auto")
    ap.add_argument("--sift-path", default=SIFT_HDF5_DEFAULT, help="Path to ANN-Benchmarks sift-128-euclidean.hdf5 (train/test datasets)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="/tmp/m14_monster.json")
    ap.add_argument("--k", type=int, default=K)
    args = ap.parse_args()

    rows = args.rows
    quant = args.quant
    vec_source = args.vec_source  # auto|sift|sift-hdf5|synth
    seed = args.seed
    k = args.k

    print(f"M14 L4 monster | rows={rows} quant={quant} vec_source={args.vec_source} seed={seed} k={k}")
    print(f"git={git_rev_short()} gpu={nvidia_smi_name()} duckdb_threads={DUCKDB_THREADS}")

    t0 = time.perf_counter()
    vecs, tenant, acl, price, source_name, tiling_desc = build_dataset(rows, seed, vec_source, sift_hdf5_path=args.sift_path)
    t1 = time.perf_counter()
    print(f"dataset: source={source_name} build_s={t1-t0:.2f} tiling={tiling_desc}")

    # deterministic query: normalize a fixed random vector
    rng_q = np.random.default_rng(seed + 12345)
    query = rng_q.standard_normal(DIM).astype(np.float32)
    query = query / (np.linalg.norm(query) or 1.0)

    # ground truth (pre-mutation) - used for MatrixDB pre-search recall and top1 revoke target
    mask_pre = compute_filter_mask(tenant, acl, price)
    pre_truth_ids, _pre_truth_scores = topk_filtered(vecs, query, mask_pre, k)
    pre_truth_ids = [int(x) for x in pre_truth_ids]
    selectivity_pre = float(int(mask_pre.sum())) / float(rows)
    print(f"truth_pre top{k}={pre_truth_ids[:min(k,10)]} selectivity_pre={float(mask_pre.sum())}/{rows} ({selectivity_pre:.6f})")

    # Hoist ONE mutation set (same triple for both engines) + post-mutation truth ONCE.
    # Scale mutation count with rows: full N_MUT at 1M+; smaller proportional count at smoke sizes.
    n_mut = N_MUT if rows >= 1_000_000 else min(N_MUT, max(200, rows // 20))
    top1 = int(pre_truth_ids[0]) if len(pre_truth_ids) > 0 else 0
    col_ids, row_ids, values = build_mutations(tenant, acl, price, top1, n_mut, seed + 999)
    tenant2, acl2, price2 = apply_mutations_numpy(tenant, acl, price, col_ids, row_ids, values)
    mask_post = compute_filter_mask(tenant2, acl2, price2)
    post_truth_ids, _post_truth_scores = topk_filtered(vecs, query, mask_post, k)
    post_truth_ids = [int(x) for x in post_truth_ids]
    selectivity_post = float(int(mask_post.sum())) / float(rows)
    print(f"truth_post top{k}={post_truth_ids[:min(k,10)]} selectivity_post={float(mask_post.sum())}/{rows} ({selectivity_post:.6f})")
    print(f"mutations: n={n_mut} top1_pre={top1} top1_revoked_survived={int(top1) not in set(post_truth_ids)}")

    mdb_res = run_matrixdb(vecs, tenant, acl, price, query, pre_truth_ids, post_truth_ids, k, quant, rows,
                           col_ids, row_ids, values, tenant2, acl2, price2)
    print(f"matrixdb: load_s={mdb_res.get('load_s'):.3f} pre_recall@10={mdb_res.get('pre_recall_at_10'):.4f} "
          f"post_recall@10={mdb_res.get('recall_at_10'):.4f} cold_borrows={mdb_res.get('cold_borrows')} "
          f"cold_borrows_post={mdb_res.get('cold_borrows_post')} parity={mdb_res.get('aggregate_parity')}")
    print(f"matrixdb: pre_median_ms={mdb_res.get('pre_search_median_ms'):.3f} post_median_ms={mdb_res.get('post_search_median_ms'):.3f} "
          f"upsert_ms={mdb_res.get('upsert_ms'):.3f} top1_revoked_survived={mdb_res.get('top1_revoked_survived')}")

    ddb_res = duckdb_bench(vecs, tenant, acl, price, query, post_truth_ids, k, rows, col_ids, row_ids, values)
    if ddb_res.get("available"):
        print(f"duckdb: median_ms={ddb_res.get('search_median_ms'):.3f} p99_ms={ddb_res.get('search_p99_ms'):.3f} "
              f"recall@10={ddb_res.get('recall_at_10'):.4f} dot_fn={ddb_res.get('dot_fn')} "
              f"p1_write_ms_median={ddb_res.get('p1_write_ms_median'):.3f}")
        print(f"duckdb: group_by_filtered={ddb_res.get('group_by_filtered')} (semantics={ddb_res.get('group_by_filtered_semantics')})")
    else:
        print(f"duckdb: SKIPPED/UNAVAILABLE note={ddb_res.get('note')}")

    result = {
        "git": git_rev_short(),
        "gpu": nvidia_smi_name(),
        "rows": rows,
        "dim": DIM,
        "k": k,
        "quant": quant,
        "vec_source_arg": args.vec_source,
        "vec_source": source_name,
        "tiling": tiling_desc,
        "seed": seed,
        "n_mut": int(n_mut),
        "filter": {"tenant": FILTER_TENANT, "acl": FILTER_ACL, "price_le": FILTER_PRICE_LE},
        "selectivity_pre": selectivity_pre,
        "selectivity_post": selectivity_post,
        "selectivity": selectivity_post,
        "truth_pre_ids": pre_truth_ids,
        "truth_post_ids": post_truth_ids,
        "mutations_applied": "pre-arrays+timed-upsert both engines (same triple)",
        "p1_note": "MatrixDB: timed mdb_upsert_batch on pre-loaded table; DuckDB: timed UPDATE-from-VALUES on pre-built table (3 runs median, same triple).",
        "matrixdb": mdb_res,
        "duckdb": ddb_res,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    print(f"OUT={out_path}")
    # explicit summary lines for easy grepping
    print(f"SUMMARY post_recall@10_matrixdb={mdb_res.get('recall_at_10')} post_recall@10_duckdb={ddb_res.get('recall_at_10')} "
          f"cold_borrows={mdb_res.get('cold_borrows')} parity={mdb_res.get('aggregate_parity')} vec_source={source_name}")
    print(f"SUMMARY selectivity_pre={selectivity_pre:.6f} selectivity_post={selectivity_post:.6f} "
          f"p1_matrixdb_upsert_ms={mdb_res.get('upsert_ms')} p1_duckdb_write_ms_median={ddb_res.get('p1_write_ms_median')}")

    # Smoke-friendly assertions (fail loudly)
    if not (0.08 <= selectivity_pre <= 0.12):
        raise SystemExit(f"ASSERT selectivity_pre {selectivity_pre:.6f} not in [0.08,0.12]")
    # post drifts slightly at small N (fewer rows => coarser selectivity); 10M unaffected.
    if not (0.07 <= selectivity_post <= 0.13):
        raise SystemExit(f"ASSERT selectivity_post {selectivity_post:.6f} not in [0.07,0.13]")
    if mdb_res.get("recall_at_10") != 1.0:
        raise SystemExit(f"ASSERT matrixdb post recall@10 != 1.0: {mdb_res.get('recall_at_10')}")
    if ddb_res.get("available"):
        if ddb_res.get("recall_at_10") != 1.0:
            raise SystemExit(f"ASSERT duckdb post recall@10 != 1.0: {ddb_res.get('recall_at_10')}")
        if ddb_res.get("p1_write_ms_median") is None:
            raise SystemExit("ASSERT duckdb p1_write_ms_median missing")
        gb = ddb_res.get("group_by_filtered") or {}
        missing = [t for t in TENANT_NAMES if t not in gb]
        if missing:
            raise SystemExit(f"ASSERT duckdb filtered GROUP BY missing tenants: {missing} got={gb}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
