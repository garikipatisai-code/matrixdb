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

    def __init__(self, base_url="http://127.0.0.1:8080", api_key=None, ssl_context=None, verify_tls=True):
        """Create a client.

        Args:
            base_url: HTTP/HTTPS endpoint (localhost/127.0.0.1 only).
            api_key: Optional Bearer token.
            ssl_context: Optional ssl.SSLContext for HTTPS. When provided, it is
                used as-is and verify_tls is ignored.
            verify_tls: When True (default), HTTPS verifies certs/hostname using a
                default context. When False and ssl_context is None, verification is
                disabled (opt-in insecure mode). Has no effect for HTTP.
        """
        parsed = urlparse(base_url)
        if parsed.scheme not in ("http", "https") or parsed.hostname not in _ALLOWED_HOSTS:
            raise ValueError(
                f"base_url must be http/https on {', '.join(_ALLOWED_HOSTS)}: {base_url!r}"
            )
        self._scheme = parsed.scheme
        self._host = parsed.hostname
        self._port = parsed.port or (443 if parsed.scheme == "https" else 80)
        self._api_key = api_key
        self._ssl_context = ssl_context
        self._verify_tls = verify_tls
        self._conn = None

    def close(self):
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def _request(self, method, path, body=None, content_type=None, accept=None):
        headers = {}
        if content_type is not None:
            headers["Content-Type"] = content_type
        if accept is not None:
            headers["Accept"] = accept
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        last_err = None
        for attempt in range(2):
            if self._conn is None:
                if self._scheme == "https":
                    ctx = self._ssl_context
                    if ctx is None:
                        import ssl
                        ctx = ssl.create_default_context()
                        if not self._verify_tls:
                            ctx.check_hostname = False
                            ctx.verify_mode = ssl.CERT_NONE
                    self._conn = http.client.HTTPSConnection(self._host, self._port, timeout=300, context=ctx)
                else:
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

    def aggregate(self, table, col, op="sum", group_by=None, where=None, filter_groups=None, order_by=None, desc=False, limit=None):
        payload = {
            "col": col, "op": op, "group_by": group_by, "where": where,
        }
        if filter_groups is not None:
            payload["filter_groups"] = filter_groups
        if order_by is not None:
            payload["order_by"] = order_by
        if desc:
            payload["desc"] = True
        if limit is not None:
            payload["limit"] = limit
        return self._json(f"/tables/{table}/aggregate", _jsonable(payload))

    def load_chunk(self, table, raw_bytes):
        return json.loads(
            self._post(f"/tables/{table}/load_chunk", raw_bytes).decode("utf-8")
        )

    def build_ivf(self, table, nlist, pq_m=0):
        return self._json(f"/tables/{table}/build_ivf", {"nlist": int(nlist), "pq_m": int(pq_m)})

    def search_batch(self, table, queries, k, quant="fp16", nprobe=0, cosine=True, filters=None):
        payload = {
            "queries": _jsonable(queries),
            "k": int(k),
            "quant": quant,
            "nprobe": int(nprobe),
            "cosine": bool(cosine),
            "filters": _jsonable(filters or []),
        }
        return self._json(f"/tables/{table}/search_batch", payload)

    def search_batch_raw(
        self,
        table,
        queries_np,
        k=10,
        vec="v",
        quant="fp16",
        cosine=True,
        nprobe=None,
        filters=None,
        filter_groups=None,
    ):
        """Binary search_batch: POST queries as float32 bytes, parse binary response.

        Args:
            table: table name.
            queries_np: numpy array of shape (B, dim), float32-compatible.
            k: top-k.
            vec: vector column name.
            quant: quantization mode (e.g. "fp16").
            cosine: cosine similarity flag.
            nprobe: IVF nprobe (optional).
            filters: filter list (optional).
            filter_groups: filter groups (optional).

        Returns:
            (ids, scores, meta) where ids is uint32[B,k], scores is float32[B,k],
            and meta is the response JSON dict.
        """
        q = np.ascontiguousarray(queries_np, dtype=np.float32)
        if q.ndim == 1:
            q = q.reshape(1, -1)
        if q.ndim != 2:
            raise ValueError(f"queries_np must be 1D or 2D, got shape {queries_np.shape!r}")
        batch, dim = q.shape
        if batch < 1 or batch > 512:
            raise ValueError(f"batch must be in 1..512, got {batch}")
        if dim < 1:
            raise ValueError(f"dim must be >= 1, got {dim}")

        header = {
            "vec": vec,
            "batch": int(batch),
            "dim": int(dim),
            "k": int(k),
            "quant": quant,
            "cosine": bool(cosine),
        }
        if nprobe is not None:
            header["nprobe"] = int(nprobe)
        if filters is not None:
            header["filters"] = _jsonable(filters)
        if filter_groups is not None:
            header["filter_groups"] = _jsonable(filter_groups)

        header_bytes = json.dumps(_jsonable(header), separators=(",", ":")).encode("utf-8")
        body = struct.pack("<I", len(header_bytes)) + header_bytes + q.tobytes()
        data = self._request(
            "POST",
            f"/tables/{table}/search_batch_raw",
            body=body,
            content_type="application/octet-stream",
            accept="application/octet-stream",
        )

        if len(data) < 4:
            raise RuntimeError("search_batch_raw: response too short")
        (json_len,) = struct.unpack("<I", data[:4])
        if len(data) < 4 + json_len:
            raise RuntimeError("search_batch_raw: truncated JSON header")
        meta = json.loads(data[4 : 4 + json_len].decode("utf-8"))
        if not meta.get("ok", False):
            raise RuntimeError(f"search_batch_raw: server error: {meta}")

        b = int(meta.get("B", batch))
        kk = int(meta.get("k", k))
        expected = b * kk
        off = 4 + json_len
        ids_bytes = expected * 4
        scores_bytes = expected * 4
        if len(data) != off + ids_bytes + scores_bytes:
            raise RuntimeError(
                f"search_batch_raw: bad response size {len(data)} "
                f"(expected {off + ids_bytes + scores_bytes} for B={b} k={kk})"
            )
        ids = np.frombuffer(data, dtype=np.uint32, count=expected, offset=off).reshape(b, kk).copy()
        scores = (
            np.frombuffer(data, dtype=np.float32, count=expected, offset=off + ids_bytes)
            .reshape(b, kk)
            .copy()
        )
        return ids, scores, meta

    def compact(self, table):
        return self._json(f"/tables/{table}/compact", {})

    def ready(self):
        data = self._request("GET", "/ready")
        return json.loads(data.decode("utf-8"))

    def metrics(self):
        data = self._request("GET", "/metrics")
        return data.decode("utf-8")