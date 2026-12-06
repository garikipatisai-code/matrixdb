"""Embedded MatrixDB client via ctypes (mirrors matrixdb_c.h / T1a ABI).

Stdlib ctypes + numpy only. Keeps numpy arrays alive during calls.
"""
import ctypes
import os
import numpy as np

c_u32 = ctypes.c_uint32
c_u64 = ctypes.c_uint64
c_f32 = ctypes.c_float
c_size_t = ctypes.c_size_t
c_int = ctypes.c_int
c_char_p = ctypes.c_char_p
c_void_p = ctypes.c_void_p


class MdbFilter(ctypes.Structure):
    _fields_ = [("col", c_u32), ("kind", c_u32), ("lo", c_u32), ("hi", c_u32)]


mdb_db_t = c_void_p
mdb_table_t = c_void_p

_DTYPE = {"fp32": 0, "fp16": 1, "int8": 2}
_OP = {"sum": 0, "count": 1}


def _load_lib(lib_path=None):
    path = lib_path or os.environ.get("MATRIXDB_LIB", "./libmatrixdb_embedded.so")
    lib = ctypes.CDLL(path)
    lib.mdb_open.argtypes = [c_char_p, ctypes.POINTER(mdb_db_t)]
    lib.mdb_open.restype = c_int
    lib.mdb_close.argtypes = [mdb_db_t]
    lib.mdb_close.restype = c_int
    lib.mdb_load_table.argtypes = [
        mdb_db_t, c_char_p,
        ctypes.POINTER(c_f32), c_int, c_size_t, c_size_t,
        ctypes.POINTER(ctypes.POINTER(c_u32)), ctypes.POINTER(c_char_p), c_size_t,
        ctypes.POINTER(ctypes.POINTER(c_u32)), ctypes.POINTER(c_char_p),
        ctypes.POINTER(ctypes.POINTER(c_char_p)), ctypes.POINTER(c_size_t), c_size_t,
        ctypes.POINTER(mdb_table_t),
    ]
    lib.mdb_load_table.restype = c_int
    lib.mdb_upsert_batch.argtypes = [
        mdb_db_t, mdb_table_t,
        ctypes.POINTER(c_u32), ctypes.POINTER(c_u64), ctypes.POINTER(c_u64), c_size_t,
    ]
    lib.mdb_upsert_batch.restype = c_int
    lib.mdb_vector_search.argtypes = [
        mdb_db_t, mdb_table_t,
        ctypes.POINTER(c_f32), c_int, c_int,
        ctypes.POINTER(MdbFilter), c_int,
        ctypes.POINTER(c_u32), ctypes.POINTER(c_f32), ctypes.POINTER(c_int),
        ctypes.POINTER(c_f32), ctypes.POINTER(c_u64),
    ]
    lib.mdb_vector_search.restype = c_int
    lib.mdb_aggregate.argtypes = [
        mdb_db_t, mdb_table_t, c_u32, c_int, c_u32, c_int,
        ctypes.POINTER(c_u32), ctypes.POINTER(c_u64),
    ]
    lib.mdb_aggregate.restype = c_int
    lib.mdb_last_error.argtypes = [mdb_db_t, c_char_p, c_size_t]
    lib.mdb_last_error.restype = c_int
    return lib


def _validate_table_name(name):
    if not isinstance(name, str):
        raise ValueError("table name must be str")
    if not (1 <= len(name) <= 64):
        raise ValueError("table name length must be 1..64")
    import re
    if not re.match(r'^[A-Za-z0-9_-]+$', name):
        raise ValueError("table name must match [A-Za-z0-9_-]{1,64}")
    return name


class EmbeddedMatrixDB:
    def __init__(self, lib_path=None):
        self._lib = _load_lib(lib_path)
        self._db = mdb_db_t()
        self._tables = {}
        self._dims = {}
        self._handle_dims = {}

    def open(self, wal_dir):
        rc = self._lib.mdb_open(
            wal_dir.encode("utf-8") if isinstance(wal_dir, str) else wal_dir,
            ctypes.byref(self._db),
        )
        self._err(rc, "mdb_open")
        return self

    def _err(self, rc, where):
        if rc == 0:
            return
        buf = ctypes.create_string_buffer(1024)
        try:
            self._lib.mdb_last_error(self._db, buf, 1024)
            msg = buf.value.decode("utf-8", errors="ignore")
        except Exception:
            msg = ""
        raise RuntimeError(f"{where} rc={rc} err={msg}")

    def load_table(self, name, vecs_np, dtype="fp32", metas=None, dicts=None):
        name = _validate_table_name(name)
        metas = metas or {}
        dicts = dicts or {}
        vecs = np.ascontiguousarray(vecs_np, dtype=np.float32)
        nrows, dim = vecs.shape
        dtype_i = _DTYPE[dtype] if isinstance(dtype, str) else int(dtype)

        # metas
        meta_names = list(metas.keys())
        meta_bufs = [np.ascontiguousarray(metas[k], dtype=np.uint32) for k in meta_names]
        nmeta = len(meta_names)
        if nmeta:
            MetasArr = ctypes.POINTER(c_u32) * nmeta
            metas_arr = MetasArr(*[b.ctypes.data_as(ctypes.POINTER(c_u32)) for b in meta_bufs])
            MetaNamesArr = c_char_p * nmeta
            meta_names_arr = MetaNamesArr(*[c_char_p(k.encode("utf-8")) for k in meta_names])
        else:
            metas_arr = ctypes.POINTER(ctypes.POINTER(c_u32))()
            meta_names_arr = ctypes.POINTER(c_char_p)()

        # dicts: dict name -> (codes np uint32, strings list[str])
        dict_names = list(dicts.keys())
        dict_code_bufs = []
        dict_str_arrays = []  # keep alive
        dict_str_ptrs = []
        dict_nstrs = []
        for k in dict_names:
            codes, strings = dicts[k]
            codes = np.ascontiguousarray(codes, dtype=np.uint32)
            dict_code_bufs.append(codes)
            s_arr_t = c_char_p * len(strings)
            s_arr = s_arr_t(*[c_char_p(s.encode("utf-8") if isinstance(s, str) else s) for s in strings])
            dict_str_arrays.append(s_arr)
            dict_str_ptrs.append(ctypes.cast(s_arr, ctypes.POINTER(c_char_p)))
            dict_nstrs.append(len(strings))
        ndict = len(dict_names)
        if ndict:
            DictCodesArr = ctypes.POINTER(c_u32) * ndict
            dict_codes_arr = DictCodesArr(*[b.ctypes.data_as(ctypes.POINTER(c_u32)) for b in dict_code_bufs])
            DictNamesArr = c_char_p * ndict
            dict_names_arr = DictNamesArr(*[c_char_p(k.encode("utf-8")) for k in dict_names])
            DictStringsArr = ctypes.POINTER(c_char_p) * ndict
            dict_strings_arr = DictStringsArr(*dict_str_ptrs)
            nstr_arr = (c_size_t * ndict)(*dict_nstrs)
        else:
            dict_codes_arr = ctypes.POINTER(ctypes.POINTER(c_u32))()
            dict_names_arr = ctypes.POINTER(c_char_p)()
            dict_strings_arr = ctypes.POINTER(ctypes.POINTER(c_char_p))()
            nstr_arr = ctypes.POINTER(c_size_t)()

        t = mdb_table_t()
        rc = self._lib.mdb_load_table(
            self._db, name.encode("utf-8") if isinstance(name, str) else name,
            vecs.ctypes.data_as(ctypes.POINTER(c_f32)),
            c_int(dtype_i), c_size_t(nrows), c_size_t(dim),
            metas_arr, meta_names_arr, c_size_t(nmeta),
            dict_codes_arr, dict_names_arr, dict_strings_arr, nstr_arr, c_size_t(ndict),
            ctypes.byref(t),
        )
        self._err(rc, "mdb_load_table")
        # keep refs alive for safety (vecs/metas/dicts backing memory)
        self._tables[name] = {
            "handle": t, "vecs": vecs, "meta_bufs": meta_bufs, "dict_code_bufs": dict_code_bufs,
            "dict_str_arrays": dict_str_arrays, "dim": int(dim),
        }
        self._dims[name] = int(dim)
        try:
            self._handle_dims[int(t.value)] = int(dim)
        except Exception:
            pass
        return t

    def upsert_batch(self, table, col_ids, row_ids, values):
        col_l = list(col_ids); row_l = list(row_ids); val_l = list(values)
        n = len(col_l)
        if not (len(row_l) == n and len(val_l) == n):
            raise ValueError("upsert_batch: col/row/val lengths must match")
        if not (1 <= n <= 100000):
            raise ValueError("upsert_batch: n must be in 1..100000")
        col = np.ascontiguousarray(col_l, dtype=np.uint32)
        rows = np.ascontiguousarray(row_l, dtype=np.uint64)
        vals = np.ascontiguousarray(val_l, dtype=np.uint64)
        rc = self._lib.mdb_upsert_batch(
            self._db, table,
            col.ctypes.data_as(ctypes.POINTER(c_u32)),
            rows.ctypes.data_as(ctypes.POINTER(c_u64)),
            vals.ctypes.data_as(ctypes.POINTER(c_u64)),
            c_size_t(n),
        )
        self._err(rc, "mdb_upsert_batch")
        return n

    def vector_search(self, table, query, k, quant=1, filters=None):
        filters = filters or []
        k = int(k)
        if not (1 <= k <= 32):
            raise ValueError("vector_search: k must be in 1..32")
        q = np.asarray(query, dtype=np.float32).ravel()
        # resolve expected dim from name or handle
        dim = None
        if isinstance(table, str):
            dim = self._dims.get(table)
        else:
            try:
                dim = self._handle_dims.get(int(table.value))
            except Exception:
                dim = None
        if dim is not None and q.shape[0] != dim:
            raise ValueError(f"vector_search: query dim {q.shape[0]} != table dim {dim}")
        q = np.ascontiguousarray(q, dtype=np.float32)
        out_ids = (c_u32 * k)()
        out_scores = (c_f32 * k)()
        out_n = c_int(0)
        gpu_ms = c_f32(0.0)
        borrows = c_u64(0)
        nf = len(filters)
        if nf:
            filt_arr_t = MdbFilter * nf
            filt_arr = filt_arr_t(*[
                MdbFilter(col=int(f[0]), kind=int(f[1]), lo=int(f[2]), hi=int(f[3]))
                if not isinstance(f, MdbFilter) else f
                for f in filters
            ])
        else:
            filt_arr = ctypes.POINTER(MdbFilter)()
        rc = self._lib.mdb_vector_search(
            self._db, table,
            q.ctypes.data_as(ctypes.POINTER(c_f32)),
            c_int(k), c_int(int(quant)),
            filt_arr, c_int(nf),
            out_ids, out_scores, ctypes.byref(out_n),
            ctypes.byref(gpu_ms), ctypes.byref(borrows),
        )
        self._err(rc, "mdb_vector_search")
        n = out_n.value
        ids = np.array([int(out_ids[i]) for i in range(n)], dtype=np.uint32)
        scores = np.array([float(out_scores[i]) for i in range(n)], dtype=np.float32)
        return ids, scores, float(gpu_ms.value), int(borrows.value)

    def aggregate(self, table, col, op="sum", group_by=None):
        op_i = _OP[op] if isinstance(op, str) else int(op)
        ng = c_u32(0)
        out_vals = (c_u64 * 4096)()
        has_group = 0 if group_by is None else 1
        grp_col = 0 if group_by is None else int(group_by)
        rc = self._lib.mdb_aggregate(
            self._db, table, c_u32(int(col)), c_int(op_i), c_u32(grp_col), c_int(has_group),
            ctypes.byref(ng), out_vals,
        )
        self._err(rc, "mdb_aggregate")
        if not has_group:
            return int(out_vals[0])
        n = int(ng.value)
        return {i: int(out_vals[i]) for i in range(n)}

    def close(self):
        if self._db:
            rc = self._lib.mdb_close(self._db)
            self._err(rc, "mdb_close")
            self._db = mdb_db_t()
        return True
