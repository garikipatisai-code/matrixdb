"""MatrixDB Python SDK — stdlib HTTP client with pyarrow Parquet ingest."""

import http.client
import json
import struct
from urllib.parse import urlparse

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

_ALLOWED_HOSTS = ("127.0.0.1", "localhost")


def _jsonable(o):
    """Recursively convert numpy arrays/scalars to JSON-safe Python types."""
    if isinstance(o, np.ndarray):
        return [_jsonable(x) for x in o.tolist()]
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(x) for x in o]
    return o


def _meta_kind(dtype):
    """Map a numpy/pyarrow dtype to (kind, numpy cast dtype) for u32/i64/f64."""
    if isinstance(dtype, pa.DataType):
        if pa.types.is_uint32(dtype):
            return "u32", np.uint32
        if pa.types.is_uint64(dtype) or pa.types.is_int64(dtype):
            return "i64", np.int64
        if pa.types.is_floating(dtype):
            return "f64", np.float64
        raise TypeError(f"unsupported meta dtype: {dtype!r}")
    dt = np.dtype(dtype)
    if dt.kind in ("u", "i"):
        if dt.itemsize <= 4:
            return "u32", np.uint32
        return "i64", np.int64
    if dt.kind == "f":
        return "f64", np.float64
    raise TypeError(f"unsupported meta dtype: {dtype!r}")


class MatrixDBClient:
    """Single-threaded HTTP client (connection reuse is not thread-safe)."""

    def __init__(self, base_url="http://127.0.0.1:8080"):
        parsed = urlparse(base_url)
        if parsed.scheme != "http" or parsed.hostname not in _ALLOWED_HOSTS:
            raise ValueError(
                f"base_url must be http on {', '.join(_ALLOWED_HOSTS)}: {base_url!r}"
            )
        self._host = parsed.hostname
        self._port = parsed.port or 80
        self._conn = None

    def close(self):
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def _request(self, method, path, body=None, content_type=None):
        headers = {}
        if content_type is not None:
            headers["Content-Type"] = content_type
        last_err = None
        for attempt in range(2):
            if self._conn is None:
                self._conn = http.client.HTTPConnection(self._host, self._port, timeout=300)
            conn = self._conn
            try:
                conn.request(method, path, body=body, headers=headers)
                resp = conn.getresponse()
                status = resp.status
                data = resp.read()
                # Server may signal close; drop conn so next call reconnects cleanly.
                if resp.will_close:
                    self.close()
                last_err = None
                break
            except Exception as e:
                last_err = e
                self.close()
                if attempt == 1:
                    raise
        if last_err is not None:
            raise last_err
        if status < 200 or status >= 300:
            raise RuntimeError(
                f"HTTP {status} for {method} {path}: "
                f"{data.decode('utf-8', 'replace')}"
            )
        return data

    def _post(self, path, body, content_type="application/octet-stream"):
        return self._request("POST", path, body=body, content_type=content_type)

    def _json(self, path, payload):
        body = json.dumps(_jsonable(payload), separators=(",", ":")).encode("utf-8")
        data = self._post(path, body, content_type="application/json")
        return json.loads(data.decode("utf-8"))

    def health(self):
        data = self._request("GET", "/health")
        return json.loads(data.decode("utf-8"))

    def load_parquet(
        self,
        table,
        parquet_path,
        vector="vector",
        dim=None,
        meta=None,
        quant="fp16",
        dicts=None,
    ):
        meta = list(meta or [])
        dicts = list(dicts or [])
        tbl = pq.read_table(parquet_path)
        rows = tbl.num_rows

        columns = []
        raw_parts = []
        off = 0

        for name in meta:
            kind, cast = _meta_kind(tbl[name].type)
            values = np.asarray(tbl[name].to_pylist(), dtype=cast)
            part = values.tobytes()
            columns.append(
                {"name": name, "kind": kind, "bytes": len(part), "offset": off}
            )
            raw_parts.append(part)
            off += len(part)

        for name in dicts:
            strings = []
            index = {}
            codes = np.empty(rows, dtype=np.uint32)
            for i, value in enumerate(tbl[name].to_pylist()):
                code = index.get(value)
                if code is None:
                    code = len(strings)
                    index[value] = code
                    strings.append(value)
                codes[i] = code
            part = codes.tobytes()
            columns.append(
                {
                    "name": name,
                    "kind": "dict",
                    "strings": strings,
                    "bytes": len(part),
                    "offset": off,
                }
            )
            raw_parts.append(part)
            off += len(part)

        vec_dtype = {"fp16": "FP16", "int8": "INT8", "fp32": "FP32"}.get(
            str(quant).lower(), "FP32"
        )
        if vector is not None:
            col = tbl[vector]
            arr = col.combine_chunks() if hasattr(col, "combine_chunks") else col
            flat = arr.flatten().to_numpy(zero_copy_only=False).astype(np.float32)
            vec_dim = dim if dim is not None else (rows and flat.size // rows)
            part = np.ascontiguousarray(flat, dtype=np.float32).tobytes()
            columns.append(
                {
                    "name": vector,
                    "kind": "vec",
                    "dim": vec_dim,
                    "dtype": vec_dtype,
                    "bytes": len(part),
                    "offset": off,
                }
            )
            raw_parts.append(part)
            off += len(part)

        header = {"table": table, "rows": rows, "quant": quant, "columns": columns}
        header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        body = struct.pack("<I", len(header_bytes)) + header_bytes + b"".join(raw_parts)
        return json.loads(
            self._post(f"/tables/{table}/load_raw", body).decode("utf-8")
        )

    def upsert(self, table, col, row_id, value):
        payload = {"col": col, "row": row_id}
        if isinstance(value, str):
            payload["value_str"] = value
        else:
            payload["value"] = _jsonable(value)
        return self._json(f"/tables/{table}/upsert", payload)

    def upsert_batch(self, table, updates):
        norm = []
        for item in updates:
            if isinstance(item, tuple):
                col, row, val = item
                d = {"col": col, "row": row}
                if isinstance(val, str):
                    d["value_str"] = val
                else:
                    d["value"] = _jsonable(val)
                norm.append(d)
            elif isinstance(item, dict):
                norm.append(item)
            else:
                raise TypeError(f"unsupported upsert_batch item type: {type(item)!r}")
        return self._json(f"/tables/{table}/upsert_batch", {"updates": norm})

    def vector_search(
        self,
        table,
        query_vec,
        k=10,
        filters=None,
        quant="fp16",
        vec="vector",
        cosine=False,
    ):
        payload = {
            "vec": vec,
            "query": _jsonable(list(map(float, query_vec))),
            "k": k,
            "quant": quant,
            "filters": _jsonable(filters or []),
            "cosine": cosine,
        }
        return self._json(f"/tables/{table}/vector_search", payload)

    def delete(self, table, row_id):
        return self._json(f"/tables/{table}/delete", {"row": int(row_id)})

    def insert(self, table, vec, **fields):
        body = {"vec": [float(x) for x in vec]}
        body.update(fields)
        return self._json(f"/tables/{table}/insert", body)

    def aggregate(self, table, col, op="sum", group_by=None, where=None):
        payload = _jsonable(
            {"col": col, "op": op, "group_by": group_by, "where": where}
        )
        return self._json(f"/tables/{table}/aggregate", payload)