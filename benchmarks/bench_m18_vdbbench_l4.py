#!/usr/bin/env python3
"""M18 VectorDBBench-protocol benchmark (MatrixDB) — single-table chunked + IVF + batched QPS.
Delta from m17: one table per case (load_raw then load_chunk append), build_ivf + nprobe,
direct per-table search (no shard merge), qps via search_batch B=32 + serial p50/p99.
Modes: --mode smoke (50k synthetic) | --full (Cohere 1M/10M official).
Cases: A 1M FP16+INT8 k=10/100 | B 10M INT8 k=10/100 | C label-1p + int-head-99sel.
Recall only vs official ground truth; synthetic smoke labeled SYNTHETIC_TRUTH.
Measured values only; single-table chunked + IVF disclosed in JSON + METRICS_LEDGER.
"""
import argparse, json, os, shutil, signal, socket, struct, subprocess, sys, threading, time, urllib.error, urllib.request
from pathlib import Path

import numpy as np

SEED = 7
DIM = 768
SMOKE_ROWS = 50_000
SMOKE_NQ = 5
SMOKE_CHUNK = 25_000
CHUNK_ROWS = 250_000
TENANTS = ["acme", "globex"]
ACLS = ["public", "private"]
U32MAX = 4294967295
DEFAULT_BIN_CANDIDATES = ["/tmp/m18_ivf", "/tmp/m17_matrixdbd", "/tmp/m15f_gpu_k100", "/tmp/m15f_gpu"]
OFFICIAL_S3_ROOT = "assets.zilliz.com/benchmark"


def log(msg):
    print(msg, flush=True)


def http_json(method, url, payload=None, timeout=120):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read()
        return resp.status, json.loads(body.decode()) if body else {}


def http_raw(method, url, raw, timeout=1200):
    req = urllib.request.Request(url, data=raw, method=method)
    req.add_header("Content-Type", "application/octet-stream")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read()
            return resp.status, json.loads(body.decode()) if body else {}
    except urllib.error.HTTPError as e:
        raise RuntimeError("HTTP %d: %s" % (e.code, e.read()[:400]))


def pick_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


def find_bin():
    env = os.environ.get("MATRIXDBD_BIN")
    if env:
        return env
    for c in DEFAULT_BIN_CANDIDATES:
        if os.path.exists(c) and os.access(c, os.X_OK):
            return c
    return DEFAULT_BIN_CANDIDATES[-1]


def gpu_tag_from_name(name):
    n = (name or "").upper()
    for tag in ("T4", "L4", "A100"):
        if tag in n:
            return tag
    # sanitized exact name (e.g. P2200) - alnum only, compact
    cleaned = "".join(ch for ch in (name or "unknown") if ch.isalnum())
    return cleaned[:32] or "unknown"


def nvidia_smi_mb():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            text=True, timeout=10).strip().splitlines()
        if out:
            parts = [p.strip() for p in out[0].split(",")]
            name = parts[0] if len(parts) > 0 else "unknown"
            total_mb = int(parts[1]) if len(parts) > 1 else 0
            return {"name": name, "total_mb": total_mb, "vram_mb": total_mb,
                    "gpu_tag": gpu_tag_from_name(name), "used_mb": None}
    except Exception as e:
        return {"error": str(e), "note": "nvidia-smi unavailable", "gpu_tag": "unknown", "vram_mb": 0}
    return {"error": "no gpu line", "gpu_tag": "unknown", "vram_mb": 0}


def start_daemon(bin_path, base, data_dir, wal_dir, port):
    shutil.rmtree(data_dir, ignore_errors=True); shutil.rmtree(wal_dir, ignore_errors=True)
    os.makedirs(data_dir, exist_ok=True)
    logf = open(os.path.join(data_dir, "daemon.log"), "ab")
    p = subprocess.Popen([bin_path, str(port), "--http", "--data-dir", data_dir, "--wal", wal_dir], stdout=logf, stderr=logf)
    for _ in range(300):
        try:
            c, _ = http_json("GET", base + "/health", timeout=2)
            if c == 200:
                return p, logf
        except Exception:
            pass
        time.sleep(0.2)
    stop_daemon(p, logf)
    raise RuntimeError("daemon start timeout")


def stop_daemon(p, logf=None):
    try:
        p.send_signal(signal.SIGKILL)
    except Exception:
        pass
    try:
        p.wait(timeout=10)
    except Exception:
        pass
    try:
        if logf:
            logf.close()
    except Exception:
        pass


def envelope(vecs, price, tenant, acl, dtype="FP16", dim=DIM, extra=None):
    rows = vecs.shape[0]
    vec_bytes = rows * dim * 4
    cols = [
        {"name": "v", "kind": "vec", "dim": int(dim), "dtype": dtype, "offset": 0, "bytes": vec_bytes, "metric": "cosine"},
        {"name": "price", "kind": "u32", "offset": vec_bytes, "bytes": rows * 4},
        {"name": "tenant", "kind": "dict", "offset": vec_bytes + rows * 4, "bytes": rows * 4, "strings": TENANTS},
        {"name": "acl", "kind": "dict", "offset": vec_bytes + rows * 8, "bytes": rows * 4, "strings": ACLS},
    ]
    desc = {"rows": int(rows), "columns": cols}
    if extra:
        desc.update(extra)
    jb = json.dumps(desc).encode()
    raw = (vecs.astype(np.float32).tobytes() + price.astype(np.uint32).tobytes() +
           tenant.astype(np.uint32).tobytes() + acl.astype(np.uint32).tobytes())
    return struct.pack("<I", len(jb)) + jb + raw


def server_normalize(V):
    V = V.astype(np.float32, copy=True)
    n = np.linalg.norm(V, axis=1, keepdims=True)
    nz = (n[:, 0] > 0.0)
    V[nz] /= n[nz]
    return V


def make_vectors(rows, dim=DIM, seed=SEED):
    rng = np.random.default_rng(seed)
    vecs = rng.standard_normal((rows, dim), dtype=np.float32)
    return server_normalize(vecs)


def make_queries(nq, dim=DIM, seed=SEED + 1):
    rng = np.random.default_rng(seed)
    qs = []
    for _ in range(nq):
        q = rng.standard_normal(dim).astype(np.float32)
        n = float(np.linalg.norm(q))
        qs.append(q / n if n > 0 else q)
    return qs


def exact_topk(vecs, q, k, mask=None):
    scores = vecs @ q
    if mask is not None:
        scores = np.where(mask, scores, -np.inf)
    k = min(k, int(np.isfinite(scores).sum())) if mask is not None else min(k, len(scores))
    if k <= 0:
        return []
    top = np.argpartition(-scores, k - 1)[:k]
    top = top[np.argsort(-scores[top], kind="stable")]
    return top.astype(int).tolist()


def recall_at_k(got, ref, k):
    if not ref or k <= 0:
        return None
    kk = min(k, len(ref))
    return len(set(got[:kk]) & set(ref[:kk])) / float(kk)


def percentile(vals, p):
    if not vals:
        return None
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return float(s[idx])


def ensure_cache_dir(cache_dir):
    os.makedirs(cache_dir, exist_ok=True)
    # vectordb-bench respects DATASET_LOCAL_DIR in some versions; also set common envs.
    os.environ.setdefault("VDB_CACHE_DIR", cache_dir)
    os.environ.setdefault("DATASET_LOCAL_DIR", cache_dir)
    return cache_dir


def cache_status(cache_dir, dataset_dir_name):
    # Heuristic: if dataset dir exists with files, treat as reuse.
    candidates = [
        os.path.join(cache_dir, dataset_dir_name),
        os.path.join(os.path.expanduser("~"), ".cache", "vectordb-bench", dataset_dir_name),
        os.path.join(os.path.expanduser("~"), ".vectordb-bench", dataset_dir_name),
    ]
    for c in candidates:
        if os.path.isdir(c) and os.listdir(c):
            return "reuse", c
    return "downloaded_or_unknown", None


def official_prepare(size, k_need=100, label_pct=None, int_rate=None, with_labels=False, cache_dir="/tmp/vdb_cache"):
    """Official VectorDBBench S3 loader. label_pct e.g. 0.01 (LabelFilter, 1% pass,
    gt neighbors_labels_label_1p). int_rate e.g. 0.01 (IntFilter id>=size*rate,
    99% pass, gt neighbors_head_1p). Returns tests/gt/label_map/source."""
    ensure_cache_dir(cache_dir)
    from vectordb_bench.backend.dataset import Dataset, DatasetSource
    filt = None
    filt_desc = "none"
    if label_pct is not None:
        from vectordb_bench.backend.filter import LabelFilter
        filt = LabelFilter(label_pct)
        filt_desc = "LabelFilter(%s)" % label_pct
    elif int_rate is not None:
        from vectordb_bench.backend.filter import IntFilter
        filt = IntFilter(filter_rate=int_rate, int_field="id", int_value=int(size * int_rate))
        filt_desc = "IntFilter(%s)" % int_rate
    ds = Dataset.COHERE.get(size)
    mgr = Dataset.COHERE.manager(size)
    cs, cpath = cache_status(cache_dir, ds.dir_name)
    log("VDB_CACHE=%s dir=%s path=%s" % (cs, cache_dir, cpath))
    kw = dict(source=DatasetSource.S3, k=k_need)
    if filt is not None:
        kw["filters"] = filt
    if with_labels:
        kw["with_scalar_labels"] = True
    ok = mgr.prepare(**kw)
    if not ok:
        raise RuntimeError("VDB_PREPARE_FAIL size=%d filter=%s" % (size, filt_desc))
    tests = []
    for v in mgr.test_data:
        t = np.asarray(v, dtype=np.float32)
        n = float(np.linalg.norm(t))
        tests.append(t / n if n > 0 else t)
    gt = [np.asarray(r).astype(np.int64) for r in mgr.gt_data.iter_rows()]
    wmin = min(len(g) for g in gt)
    if wmin < 100:
        raise RuntimeError("VDB_GT_WIDTH %d <100 (k=100 unmeasurable)" % wmin)
    label_map = None
    if with_labels:
        sl = mgr.scalar_labels
        label_map = dict(zip([int(x) for x in sl["id"].to_list()], [str(x) for x in sl["labels"].to_list()]))
    return {"mgr": mgr, "tests": tests, "gt": gt, "gt_width_min": int(wmin),
            "label_map": label_map, "filter": filt_desc, "size": size,
            "source": "s3:%s/%s" % (OFFICIAL_S3_ROOT, ds.dir_name),
            "cache_status": cs}


def ingest_single(base, prefix, mgr_or_vecs, dtype, chunk_rows=CHUNK_ROWS, tenant_of=None, is_synthetic=False):
    """Stream train batches (or synthetic vecs) into ONE table.
    All chunks (incl off==0) POST /tables/{t}/load_chunk with append/row_offset/total_rows/finalize.
    Returns {"table","total","load_s","cold_borrows","ids_all" (original ids in order)}.
    No memmap (server returns global ids — no merge needed).
    """
    table = "%s_single" % prefix
    ids_all = []
    total_load_s = 0.0
    borrows = []
    off = 0

    def flush_chunk(V, ids_chunk):
        nonlocal off, total_load_s
        V = server_normalize(np.asarray(V, dtype=np.float32))
        ids_chunk = np.asarray(ids_chunk, dtype=np.int64)
        n = len(ids_chunk)
        price = ids_chunk.astype(np.uint32)
        tenant = tenant_of(ids_chunk) if tenant_of is not None else (ids_chunk % 2).astype(np.uint32)
        acl = np.zeros((n,), dtype=np.uint32)
        finalize = bool(off + n >= size)
        extra = {"append": True, "row_offset": int(off), "total_rows": int(size), "finalize": finalize}
        env = envelope(V, price, tenant, acl, dtype=dtype, dim=DIM, extra=extra)
        url = base + "/tables/%s/load_chunk" % table
        t0 = time.perf_counter()
        st, j = http_raw("POST", url, env, timeout=1200)
        dt = time.perf_counter() - t0
        if st != 200 or not (isinstance(j, dict) and j.get("ok")):
            raise RuntimeError("LOAD_FAIL %s off=%d: %s %s" % (table, off, st, str(j)[:300]))
        total_load_s += dt
        borrows.append(j.get("cold_borrows"))
        ids_all.extend([int(x) for x in ids_chunk.tolist()])
        off += n
        log("VDB_CHUNK table=%s off=%d n=%d load_s=%.3f endpoint=load_chunk total_rows=%d finalize=%s" % (table, off - n, n, dt, int(size), str(finalize).lower()))

    if is_synthetic:
        vecs = mgr_or_vecs
        size = vecs.shape[0]
        pos = 0
        while pos < size:
            n = min(chunk_rows, size - pos)
            flush_chunk(vecs[pos:pos + n], np.arange(pos, pos + n, dtype=np.int64))
            pos += n
    else:
        mgr = mgr_or_vecs
        size = mgr.data.size
        acc_v, acc_ids = [], []
        for b in mgr.iter_batches(20000):
            be = b["emb"]
            bi = b["id"].to_numpy(dtype=np.int64)
            for i in range(len(b)):
                acc_v.append(np.asarray(be.iloc[i], dtype=np.float32))
                acc_ids.append(int(bi[i]))
                if len(acc_ids) >= chunk_rows:
                    flush_chunk(np.stack(acc_v), np.array(acc_ids, dtype=np.int64))
                    acc_v, acc_ids = [], []
        if acc_ids:
            flush_chunk(np.stack(acc_v), np.array(acc_ids, dtype=np.int64))
        assert off == size, "ingest count %d != size %d" % (off, size)

    return {"table": table, "total": off, "load_s": total_load_s,
            "cold_borrows": borrows, "ids_all": np.array(ids_all, dtype=np.int64)}


def build_ivf_index(base, table, nlist):
    if nlist <= 0:
        return {"skipped": True, "nlist": nlist, "build_s": 0.0}
    t0 = time.perf_counter()
    st, j = http_json("POST", base + "/tables/%s/build_ivf" % table, {"nlist": int(nlist)}, timeout=3600)
    dt = time.perf_counter() - t0
    if st != 200 or not (isinstance(j, dict) and j.get("ok")):
        raise RuntimeError("BUILD_IVF_FAIL %s: %s %s" % (table, st, str(j)[:300]))
    return {"skipped": False, "nlist": int(nlist), "build_s": dt, "response": j}


def _filters_payload(tenant_eq=None, price_lo=None):
    fl = []
    if tenant_eq is not None:
        fl.append({"col": "tenant", "kind": "eq", "value": tenant_eq})
    if price_lo is not None:
        fl.append({"col": "price", "kind": "between", "lo": int(price_lo), "hi": U32MAX})
    return fl


def search_one(base, table, query, k, quant, nprobe, tenant_eq=None, price_lo=None):
    body = {"vec": "v", "query": [float(x) for x in query], "k": int(k), "quant": quant, "cosine": True}
    if nprobe is not None and int(nprobe) > 0:
        body["nprobe"] = int(nprobe)
    fl = _filters_payload(tenant_eq, price_lo)
    if fl:
        body["filters"] = fl
    req = urllib.request.Request(base + "/tables/%s/vector_search" % table,
                                 data=json.dumps(body).encode(), method="POST")
    req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            j = json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        raise RuntimeError("HTTP %d: %s" % (e.code, e.read()[:400]))
    if not j.get("ok"):
        raise RuntimeError("vector_search failed: %s" % str(j)[:300])
    return [int(x) for x in j.get("ids", [])], [float(x) for x in j.get("scores", [])]


def search_batch_call(base, table, queries, k, quant, nprobe, tenant_eq=None, price_lo=None):
    """Single search_batch call for a batch of queries. Returns list of (ids,scores) per query."""
    body = {"vec": "v", "queries": [[float(x) for x in q] for q in queries],
            "k": int(k), "quant": quant, "cosine": True}
    if nprobe is not None and int(nprobe) > 0:
        body["nprobe"] = int(nprobe)
    fl = _filters_payload(tenant_eq, price_lo)
    if fl:
        body["filters"] = fl
    req = urllib.request.Request(base + "/tables/%s/search_batch" % table,
                                 data=json.dumps(body).encode(), method="POST")
    req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            j = json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        raise RuntimeError("HTTP %d: %s" % (e.code, e.read()[:400]))
    if not j.get("ok"):
        raise RuntimeError("search_batch failed: %s" % str(j)[:300])
    # Flexible response shapes: results[{ids,scores}] or ids/scores as list-of-lists
    if "results" in j and isinstance(j["results"], list):
        out = []
        for r in j["results"]:
            out.append(([int(x) for x in r.get("ids", [])], [float(x) for x in r.get("scores", [])]))
        return out
    if "ids" in j and j["ids"] and isinstance(j["ids"][0], list):
        ids_ll = j["ids"]
        sc_ll = j.get("scores") or [[] for _ in ids_ll]
        return [([int(x) for x in ids], [float(x) for x in sc]) for ids, sc in zip(ids_ll, sc_ll)]
    # Fallback: single-result shape repeated? treat as one
    return [([int(x) for x in j.get("ids", [])], [float(x) for x in j.get("scores", [])])]


def search_batch_raw_call(base, table, queries, k, quant, nprobe, tenant_eq=None, price_lo=None, auth_token=None):
    """Binary search_batch: 4B LE json_len + JSON + B*dim*float32; returns list of (ids,scores)."""
    if not queries:
        return []
    if auth_token is None:
        auth_token = os.environ.get("MATRIXDB_AUTH_TOKEN")
    dim = len(queries[0])
    bcount = len(queries)
    body = {"vec": "v", "batch": int(bcount), "dim": int(dim), "k": int(k),
            "quant": quant, "cosine": True}
    if nprobe is not None and int(nprobe) > 0:
        body["nprobe"] = int(nprobe)
    fl = _filters_payload(tenant_eq, price_lo)
    if fl:
        body["filters"] = fl
    jbytes = json.dumps(body).encode()
    # Payload: contiguous float32 B*dim in row-major order
    import array
    arr = array.array("f")
    for q in queries:
        if len(q) != dim:
            raise RuntimeError("search_batch_raw dim mismatch: %d vs %d" % (len(q), dim))
        arr.extend(float(x) for x in q)
    payload = struct.pack("<I", len(jbytes)) + jbytes + arr.tobytes()
    req = urllib.request.Request(base + "/tables/%s/search_batch_raw" % table,
                                 data=payload, method="POST")
    req.add_header("Content-Type", "application/octet-stream")
    if auth_token:
        req.add_header("Authorization", "Bearer %s" % auth_token)
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            raw = resp.read()
    except urllib.error.HTTPError as e:
        raise RuntimeError("HTTP %d: %s" % (e.code, e.read()[:400]))
    if len(raw) < 4:
        raise RuntimeError("search_batch_raw: short response")
    (rjlen,) = struct.unpack("<I", raw[:4])
    if len(raw) < 4 + rjlen:
        raise RuntimeError("search_batch_raw: truncated json")
    j = json.loads(raw[4:4 + rjlen].decode())
    if not j.get("ok"):
        raise RuntimeError("search_batch_raw failed: %s" % str(j)[:300])
    off = 4 + rjlen
    need = bcount * int(k) * 4
    if len(raw) < off + need * 2:
        raise RuntimeError("search_batch_raw: truncated payload (have=%d need>=%d)" % (len(raw), off + need * 2))
    ids_flat = struct.unpack("<%dI" % (bcount * int(k)), raw[off:off + need])
    off += need
    scores_flat = struct.unpack("<%df" % (bcount * int(k)), raw[off:off + need])
    out = []
    for bi in range(bcount):
        s = bi * int(k)
        e = s + int(k)
        out.append((list(int(x) for x in ids_flat[s:e]), list(float(x) for x in scores_flat[s:e])))
    return out


def map_ids_to_original(ids, ids_all):
    out = []
    n = len(ids_all)
    for rid in ids:
        rid = int(rid)
        if 0 <= rid < n:
            out.append(int(ids_all[rid]))
        else:
            out.append(rid)
    return out


def run_serial(base, ing, queries, k, quant, nprobe, tenant_eq=None, price_lo=None):
    lats, result_ids = [], []
    for q in queries:
        t0 = time.perf_counter()
        ids, _scores = search_one(base, ing["table"], q, k, quant, nprobe, tenant_eq=tenant_eq, price_lo=price_lo)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        lats.append(dt_ms)
        result_ids.append(map_ids_to_original(ids, ing["ids_all"]))
    return result_ids, {"p50_ms": percentile(lats, 50), "p99_ms": percentile(lats, 99), "n": len(lats)}


def run_qps_batch(base, ing, queries, k, quant, nprobe, tenant_eq=None, price_lo=None,
                  threads=4, repeats=1, batch_size=128, auth_token=None):
    """QPS burst via search_batch raw binary (B=batch_size), threads=4. Measures GPU throughput w/o ASCII parsing."""
    if auth_token is None:
        auth_token = os.environ.get("MATRIXDB_AUTH_TOKEN")
    total_queries = len(queries) * repeats
    # build batches of query indices
    batches = []
    cur = []
    for i in range(total_queries):
        cur.append(i % len(queries))
        if len(cur) >= batch_size:
            batches.append(cur)
            cur = []
    if cur:
        batches.append(cur)

    lats, errs, idx = [], [], [0]
    lock = threading.Lock()

    def worker():
        while True:
            with lock:
                if idx[0] >= len(batches):
                    return
                my = idx[0]; idx[0] += 1
            bidx = batches[my]
            qs = [queries[i] for i in bidx]
            t0 = time.perf_counter()
            try:
                _res = search_batch_raw_call(base, ing["table"], qs, k, quant, nprobe,
                                             tenant_eq=tenant_eq, price_lo=price_lo,
                                             auth_token=auth_token)
                dt = (time.perf_counter() - t0) * 1000.0
                per_q = dt / max(1, len(qs))
                with lock:
                    lats.append({"batch_ms": dt, "per_query_ms": per_q, "batch_n": len(qs)})
            except Exception as e:
                with lock:
                    errs.append(str(e))

    t0 = time.perf_counter()
    ts = [threading.Thread(target=worker) for _ in range(min(threads, len(batches)))]
    for t in ts: t.start()
    for t in ts: t.join()
    wall = time.perf_counter() - t0
    per_query_lats = [x["per_query_ms"] for x in lats]
    batch_lats = [x["batch_ms"] for x in lats]
    ok_queries = sum(x["batch_n"] for x in lats)
    qps = (ok_queries / wall) if wall > 0 else None
    err_sample = errs[:1]
    if ok_queries == 0 and err_sample:
        log("VDB_QPS_BATCH_ERROR case=%s err=%s" % (ing.get("table"), err_sample[0]))
    out = {"threads": threads, "batch_size": batch_size, "total_queries": total_queries,
            "ok_queries": ok_queries, "wall_s": round(wall, 4),
            "qps_batch": round(qps, 4) if qps is not None else None,
            "p50_ms_per_query_implied": percentile(per_query_lats, 50),
            "p99_ms_per_query_implied": percentile(per_query_lats, 99),
            "p50_ms_batch": percentile(batch_lats, 50),
            "p99_ms_batch": percentile(batch_lats, 99),
            "errors": len(errs), "error_sample": err_sample,
            "batch_protocol": "search_batch_raw"}
    if ok_queries == 0 and err_sample:
        out["error"] = err_sample[0]
    return out


def run_qps_conc_single(base, ing, queries, k, quant, nprobe, tenant_eq=None, price_lo=None,
                        threads=32, iters=None):
    """QPS via concurrent threads of single vector_search (exercises micro-batcher)."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    nq = len(queries) if queries else 1
    total = nq if iters is None else max(1, int(threads) * int(iters))
    errs = []
    lock = threading.Lock()
    sample = {"q": None, "ids": None}

    def one(idx):
        q = queries[idx % nq]
        ret = search_one(base, ing["table"], q, k, quant, nprobe,
                         tenant_eq=tenant_eq, price_lo=price_lo)
        ids = ret[0] if isinstance(ret, (tuple, list)) else ret
        return q, ids

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=threads) as ex:
        futs = [ex.submit(one, i) for i in range(total)]
        for fut in as_completed(futs):
            try:
                q, ids = fut.result()
                with lock:
                    if sample["ids"] is None:
                        sample["q"] = q
                        sample["ids"] = ids
            except Exception as e:
                with lock:
                    errs.append(str(e))
    wall = time.perf_counter() - t0
    errors = len(errs)
    ok = total - errors
    qps = (ok / wall) if (wall > 0 and ok > 0) else None
    if ok == 0:
        raise AssertionError("all conc_single queries failed: %s" % (errs[:1],))
    # validate one sample ids vs a fresh single search (allow FP16/FP32 boundary ties)
    if sample["ids"] is not None:
        ref = search_one(base, ing["table"], sample["q"], k, quant, nprobe,
                         tenant_eq=tenant_eq, price_lo=price_lo)
        ref_ids = ref[0] if isinstance(ref, (tuple, list)) else ref
        ov = len(set(sample["ids"]) & set(ref_ids)) / float(max(1, len(ref_ids)))
        assert ov >= 0.95, (ov, sample["ids"][:10], ref_ids[:10])
    return {"threads": threads, "iters": iters, "total_queries": total,
            "ok_queries": ok, "wall_s": round(wall, 4),
            "qps_conc_single": round(qps, 4) if qps is not None else None,
            "errors": errors, "error_sample": errs[:1],
            "sample_ids": sample["ids"]}


def recall_lists(got_list, gt_lists, k):
    rs = []
    for got, ref in zip(got_list, gt_lists):
        r = recall_at_k([int(x) for x in got], [int(x) for x in ref], k)
        if r is not None:
            rs.append(r)
    return {"mean": sum(rs) / len(rs) if rs else None,
            "min": min(rs) if rs else None, "n": len(rs)}


def vram_note(rows, dim, dtype):
    bpp = 2 if dtype.upper() == "FP16" else 1
    est = rows * dim * bpp
    return {"estimated_vec_bytes": est, "estimated_vec_gib": round(est / (1024 ** 3), 4),
            "note": "ESTIMATED (vec only, excludes overhead)"}


base_G = None
batch_size_G = 128
qps_threads_G = 4


def run_group(ing, queries, gt, quant, nprobe, tenant_eq, price_lo, truth_label, source, case_name):
    got100, _ser = run_serial(base_G, ing, queries, 100, quant, nprobe, tenant_eq=tenant_eq, price_lo=price_lo)
    # serial metrics from the same run (we already have per-query lats inside run_serial; recompute cleanly)
    # run_serial returned result_ids and serial stats; but we need lats - adjust by calling again? no.
    # Instead restructure: capture lats in run_serial. (done above)
    serial = _ser
    rec10 = recall_lists([g[:10] for g in got100], gt, 10)
    rec100 = recall_lists([g[:100] for g in got100], gt, 100)
    burst = run_qps_batch(base_G, ing, queries, 100, quant, nprobe, tenant_eq=tenant_eq,
                          price_lo=price_lo, threads=qps_threads_G, repeats=1, batch_size=batch_size_G,
                          auth_token=os.environ.get("MATRIXDB_AUTH_TOKEN"))
    conc = run_qps_conc_single(base_G, ing, queries, 100, quant, nprobe, tenant_eq=tenant_eq,
                               price_lo=price_lo, threads=32)
    burst["qps_conc_single"] = conc.get("qps_conc_single")
    log("VDB_QPS_CONC_SINGLE=%s" % conc.get("qps_conc_single"))
    # also provide serial-implied qps for convenience
    p50 = serial.get("p50_ms")
    serial_qps_implied = (1000.0 / p50) if p50 and p50 > 0 else None
    vram_peak = nvidia_smi_mb()
    return {"serial": serial, "serial_qps_implied": round(serial_qps_implied, 4) if serial_qps_implied else None,
            "recall10": rec10, "recall100": rec100, "qps_burst": burst, "qps_conc_single": conc,
            "vram_peak_mb": vram_peak,
            "nprobe": nprobe, "truth": truth_label, "source": source, "case_name": case_name}


def _vdb_table_rows(results):
    rows = []
    for r in results:
        ser = r.get("serial", {}) or {}
        qps = r.get("qps_burst", {}) or {}
        rec10 = r.get("recall10", {}) or {}
        rec100 = r.get("recall100", {}) or {}
        vram = r.get("vram_peak_mb", {}) or {}
        vram_mb = vram.get("vram_mb", vram.get("total_mb"))
        qcs = r.get("qps_conc_single")
        if isinstance(qcs, dict):
            qcs = qcs.get("qps_conc_single")
        if qcs is None:
            qcs = qps.get("qps_conc_single")
        rows.append({
            "case": r.get("case"), "quant": r.get("quant"),
            "qps_conc_single": qcs,
            "qps_batch": qps.get("qps_batch"),
            "p50": ser.get("p50_ms"), "p99": ser.get("p99_ms"),
            "R@10": rec10.get("mean"), "R@100": rec100.get("mean"),
            "load_s": r.get("load_s"), "build_ivf_s": r.get("build_ivf_s"),
            "VRAM_MB": vram_mb, "cold_borrows": r.get("cold_borrows"),
            "status": r.get("status")})
    return rows


def print_vdb_table(results, label="VDB_TABLE"):
    rows = _vdb_table_rows(results)
    cols = ["case", "quant", "qps_conc_single", "qps_batch", "p50", "p99", "R@10", "R@100", "load_s", "build_ivf_s", "VRAM_MB", "cold_borrows", "status"]
    log("%s_BEGIN" % label)
    log("| " + " | ".join(cols) + " |")
    log("|" + "|".join(["---"] * len(cols)) + "|")
    for row in rows:
        log("| " + " | ".join(str(row.get(c, "")) for c in cols) + " |")
    log("%s_END" % label)


def log_vdb_result(r):
    if r.get("status") == "OK":
        rec10 = r.get("recall10", {}) or {}
        rec100 = r.get("recall100", {}) or {}
        ser = r.get("serial", {}) or {}
        qps = r.get("qps_burst", {}) or {}
        log("VDB_RESULT case=%s quant=%s rows=%s load_s=%s build_ivf_s=%s nprobe=%s p50_ms=%s p99_ms=%s qps_batch=%s qps_serial_implied=%s recall10=%s recall100=%s cold_borrows=%s truth=%s filter=%s single_table=%s" %
            (r.get("case"), r.get("quant"), r.get("rows"), r.get("load_s"), r.get("build_ivf_s"),
             r.get("nprobe"), ser.get("p50_ms"), ser.get("p99_ms"), qps.get("qps_batch"),
             r.get("serial_qps_implied"), rec10.get("mean"), rec100.get("mean"),
             r.get("cold_borrows"), r.get("truth"), r.get("filter", r.get("tenant_filter")),
             r.get("single_table")))
    else:
        log("VDB_RESULT case=%s status=%s reason=%s" % (r.get("case"), r.get("status"), str(r.get("error", ""))[:200]))
    print_vdb_table([r], "VDB_CASE_TABLE")


def parse_nprobes(s):
    out = []
    for p in s.split(","):
        p = p.strip()
        if not p:
            continue
        out.append(int(p))
    return out or [32, 64]


def nprobes_for_quant(quant, mode, explicit_nprobes=None):
    """Resolve nprobe list per quant. Explicit --nprobe overrides all.
    Full defaults: fp16=[32,64], int8=[64,96]. Smoke: [16,32]."""
    if explicit_nprobes is not None:
        return list(explicit_nprobes)
    if mode == "smoke":
        return [16, 32]
    if str(quant).lower() == "fp16":
        return [32, 64]
    return [64, 96]  # int8 full default


def default_nlist(rows, mode):
    if mode == "smoke":
        return 64
    if rows >= 10_000_000:
        return 4096
    if rows >= 1_000_000:
        return 1024
    return 256


def main():
    global base_G, batch_size_G, qps_threads_G
    ap = argparse.ArgumentParser(description="M18 VectorDBBench-protocol (MatrixDB) single-table + IVF + batch")
    ap.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    ap.add_argument("--case", default="A,B,C")
    ap.add_argument("--quant", default="fp16,int8")
    ap.add_argument("--chunk-rows", type=int, default=CHUNK_ROWS)
    ap.add_argument("--nlist", type=int, default=None, help="IVF nlist; 0=skip IVF exact-only. Default: 64 smoke / 1024 1M / 4096 10M")
    ap.add_argument("--nprobe", default=None, help="comma-separated nprobe list override (default: smoke 16,32; full fp16 32,64 / int8 64,96)")
    ap.add_argument("--batch-size", type=int, default=128, help="search_batch batch size (default 128)")
    ap.add_argument("--threads", type=int, default=4, help="QPS burst threads (default 4)")
    ap.add_argument("--cache-dir", default="/tmp/vdb_cache")
    ap.add_argument("--bin", default=None)
    ap.add_argument("--out", default="benchmarks/results_m18_vdbbench_l4.json")
    args = ap.parse_args()
    quants = [q.strip().lower() for q in args.quant.split(",") if q.strip()]
    if "both" in quants:
        quants = ["fp16", "int8"]
    cases = [c.strip().upper() for c in args.case.split(",") if c.strip()]
    if "ALL" in cases:
        cases = ["A", "B", "C"]
    nprobe_explicit = parse_nprobes(args.nprobe) if args.nprobe is not None else None
    if args.nprobe is None:
        nprobe_arg = "16,32" if args.mode == "smoke" else "fp16:32,64;int8:64,96"
    else:
        nprobe_arg = args.nprobe
    # Global list kept for logging/JSON; per-quant resolution happens at each case.
    nprobes = nprobe_explicit if nprobe_explicit is not None else ([16, 32] if args.mode == "smoke" else [64, 96])
    nprobes_by_quant = {
        "fp16": nprobes_for_quant("fp16", args.mode, nprobe_explicit),
        "int8": nprobes_for_quant("int8", args.mode, nprobe_explicit),
    }
    batch_size = max(1, int(args.batch_size))
    qps_threads = max(1, int(args.threads))
    batch_size_G = batch_size
    qps_threads_G = qps_threads
    bin_path = args.bin or find_bin()
    hw = nvidia_smi_mb()
    nm = str(hw.get("name", ""))
    hw_label = "L4" if isinstance(hw.get("total_mb"), int) and hw["total_mb"] >= 20000 else ("T4" if "T4" in nm else ("P2200" if "P2200" in nm else "unknown"))
    log("VDB_START mode=%s case=%s quant=%s nprobe=%s nlist=%s chunk_rows=%s cache_dir=%s batch_size=%s threads=%s" % (
        args.mode, args.case, args.quant, nprobe_arg, args.nlist, args.chunk_rows, args.cache_dir, batch_size, qps_threads))
    log("VDB_BIN=%s" % bin_path)
    log("VDB_HW=%s" % json.dumps(hw))
    log("VDB_HW_LABEL=%s" % hw_label)
    ensure_cache_dir(args.cache_dir)
    results = []

    def do_daemon(prefix, fn):
        global base_G
        port = pick_port()
        base = "http://127.0.0.1:%d" % port
        data_dir = "/tmp/m18d_%s" % prefix
        wal_dir = "/tmp/m18w_%s" % prefix
        vram_before = nvidia_smi_mb()
        p, logf = start_daemon(bin_path, base, data_dir, wal_dir, port)
        base_G = base
        try:
            r = fn()
            r["vram_before_mb"] = vram_before
            r["vram_after_queries_mb"] = nvidia_smi_mb()
            return r
        finally:
            stop_daemon(p, logf)
            base_G = None

    def nlist_for(rows):
        return args.nlist if args.nlist is not None else default_nlist(rows, args.mode)

    if args.mode == "smoke":
        vecs = make_vectors(SMOKE_ROWS, DIM, SEED)
        queries = make_queries(SMOKE_NQ, DIM, SEED + 1)
        for quant in quants:
            dtype = "FP16" if quant == "fp16" else "INT8"
            nprobes_q = nprobes_for_quant(quant, args.mode, nprobe_explicit)

            def fn(dtype=dtype, quant=quant, nprobes_q=nprobes_q):
                ing = ingest_single(base_G, "smoke_%s" % quant, vecs, dtype,
                                    chunk_rows=min(args.chunk_rows, SMOKE_CHUNK), is_synthetic=True)
                nlist = nlist_for(SMOKE_ROWS)
                binfo = build_ivf_index(base_G, ing["table"], nlist)
                gt = [np.array(exact_topk(vecs, q, 10), dtype=np.int64) for q in queries]
                per_nprobe = {}
                last = None
                for npb in nprobes_q:
                    r = run_group(ing, queries, gt, quant, npb, None, None,
                                  "SYNTHETIC_TRUTH_NUMPY_EXACT", "synthetic_seed7", "SMOKE")
                    per_nprobe[str(npb)] = r
                    last = r
                # primary = highest nprobe (or last)
                primary_npb = max(nprobes_q)
                r = dict(per_nprobe[str(primary_npb)])
                r["per_nprobe"] = per_nprobe
                r["build_ivf_s"] = binfo.get("build_s")
                r["build_ivf"] = binfo
                r["load_s"] = ing["load_s"]
                r["cold_borrows"] = ing["cold_borrows"]
                r["chunk_rows"] = min(args.chunk_rows, SMOKE_CHUNK)
                r["single_table"] = True
                r["nprobe_primary"] = primary_npb
                r["nprobe_list"] = list(nprobes_q)
                return r
            try:
                r = do_daemon("smoke_%s" % quant, fn)
                r.update({"case": "SMOKE", "dtype": dtype, "quant": quant, "mode": "smoke",
                          "status": "OK", "rows": SMOKE_ROWS, "truth": "SYNTHETIC_TRUTH_NUMPY_EXACT",
                          "single_table": True})
            except Exception as e:
                r = {"case": "SMOKE", "quant": quant, "status": "ERROR", "error": str(e)[:500], "single_table": True}
            results.append(r)
            ok = r.get("status") == "OK"
            rec = (r.get("recall10") or {})
            ser = (r.get("serial") or {})
            qps = (r.get("qps_burst") or {})
            log("VDB_RESULT case=SMOKE quant=%s rows=%d load_s=%s build_ivf_s=%s nprobe=%s p50_ms=%s qps_batch=%s qps_serial_implied=%s recall10=%s cold_borrows=%s single_table=true status=%s" %
                (quant, SMOKE_ROWS, r.get("load_s"), r.get("build_ivf_s"), r.get("nprobe"),
                 ser.get("p50_ms"), qps.get("qps_batch"), r.get("serial_qps_implied"),
                 rec.get("mean"), r.get("cold_borrows"), r.get("status")))
            print_vdb_table([r], "VDB_CASE_TABLE")
            log("VDB_SMOKE_%s" % ("OK" if ok else "FAIL"))
    else:
        # VRAM gates for 10M: INT8 needs >=14500MB, FP16 needs >=22000MB; L4 runs all.
        def vram_guard_10m(size, case_name, dtype="INT8"):
            if size < 10_000_000:
                return None
            total = hw.get("total_mb")
            is_l4 = hw_label == "L4"
            need = 22000 if str(dtype).upper() == "FP16" else 14500
            if is_l4 or (isinstance(total, int) and total >= need):
                return None
            msg = ("VRAM gate: %s %d rows dtype=%s requires total_mb>=%d (L4 runs all); "
                   "hw_label=%s total_mb=%s" % (case_name, size, dtype, need, hw_label, total))
            log("VDB_GUARD %s" % msg)
            return msg

        if "A" in cases:
            prep = official_prepare(1_000_000, k_need=100, cache_dir=args.cache_dir)
            log("VDB_DS case=A source=%s gt_min_width=%d nq=%d" % (prep["source"], prep["gt_width_min"], len(prep["tests"])))
            for quant in quants:
                dtype = "FP16" if quant == "fp16" else "INT8"
                nprobes_q = nprobes_for_quant(quant, args.mode, nprobe_explicit)

                def fn(dtype=dtype, quant=quant, nprobes_q=nprobes_q):
                    ing = ingest_single(base_G, "a_%s" % quant, prep["mgr"], dtype,
                                        chunk_rows=args.chunk_rows, is_synthetic=False)
                    nlist = nlist_for(1_000_000)
                    binfo = build_ivf_index(base_G, ing["table"], nlist)
                    per_nprobe = {}
                    for npb in nprobes_q:
                        per_nprobe[str(npb)] = run_group(ing, prep["tests"], prep["gt"], quant, npb,
                                                         None, None, "OFFICIAL_GROUND_TRUTH", prep["source"], "A")
                    primary_npb = max(nprobes_q)
                    r = dict(per_nprobe[str(primary_npb)])
                    r["per_nprobe"] = per_nprobe
                    r["build_ivf_s"] = binfo.get("build_s")
                    r["build_ivf"] = binfo
                    r["load_s"] = ing["load_s"]
                    r["cold_borrows"] = ing["cold_borrows"]
                    r["vram_est"] = vram_note(ing["total"], DIM, dtype)
                    r["chunk_rows"] = args.chunk_rows
                    r["single_table"] = True
                    r["nprobe_primary"] = primary_npb
                    r["nprobe_list"] = list(nprobes_q)
                    # assert cold borrows == 0
                    cb = ing["cold_borrows"]
                    if any(x != 0 for x in cb if x is not None):
                        raise AssertionError("cold_borrows!=0: %s" % (cb,))
                    return r
                try:
                    r = do_daemon("a_%s" % quant, fn)
                    r.update({"case": "A", "dtype": dtype, "quant": quant, "mode": "full",
                              "status": "OK", "rows": 1_000_000, "truth": "OFFICIAL_GROUND_TRUTH",
                              "source": prep["source"], "single_table": True})
                except Exception as e:
                    r = {"case": "A", "quant": quant, "status": "ERROR", "error": str(e)[:500], "single_table": True}
                results.append(r)
                log_vdb_result(r)
        if "B" in cases:
            if "int8" not in quants:
                log("VDB_SKIP case=B quant filter excludes int8")
            else:
                guard = vram_guard_10m(10_000_000, "B", "INT8")
                if guard:
                    r = {"case": "B", "quant": "int8", "status": "SKIP_VRAM_GATE", "error": guard,
                         "rows": 10_000_000, "single_table": True}
                    results.append(r)
                    log_vdb_result(r)
                else:
                    prep = official_prepare(10_000_000, k_need=100, cache_dir=args.cache_dir)
                    log("VDB_DS case=B source=%s gt_min_width=%d nq=%d" % (prep["source"], prep["gt_width_min"], len(prep["tests"])))

                    nprobes_q = nprobes_for_quant("int8", args.mode, nprobe_explicit)

                    def fnB(nprobes_q=nprobes_q):
                        ing = ingest_single(base_G, "b_int8", prep["mgr"], "INT8",
                                            chunk_rows=args.chunk_rows, is_synthetic=False)
                        nlist = nlist_for(10_000_000)
                        binfo = build_ivf_index(base_G, ing["table"], nlist)
                        per_nprobe = {}
                        for npb in nprobes_q:
                            per_nprobe[str(npb)] = run_group(ing, prep["tests"], prep["gt"], "int8", npb,
                                                             None, None, "OFFICIAL_GROUND_TRUTH", prep["source"], "B")
                        primary_npb = max(nprobes_q)
                        r = dict(per_nprobe[str(primary_npb)])
                        r["per_nprobe"] = per_nprobe
                        r["build_ivf_s"] = binfo.get("build_s")
                        r["build_ivf"] = binfo
                        r["load_s"] = ing["load_s"]
                        r["cold_borrows"] = ing["cold_borrows"]
                        r["vram_est"] = vram_note(ing["total"], DIM, "INT8")
                        r["chunk_rows"] = args.chunk_rows
                        r["single_table"] = True
                        r["nprobe_primary"] = primary_npb
                        r["nprobe_list"] = list(nprobes_q)
                        cb = ing["cold_borrows"]
                        if any(x != 0 for x in cb if x is not None):
                            raise AssertionError("cold_borrows!=0: %s" % (cb,))
                        return r
                    try:
                        r = do_daemon("b_int8", fnB)
                        r.update({"case": "B", "dtype": "INT8", "quant": "int8", "mode": "full",
                                  "status": "OK", "rows": 10_000_000, "truth": "OFFICIAL_GROUND_TRUTH",
                                  "source": prep["source"], "single_table": True})
                    except Exception as e:
                        r = {"case": "B", "quant": "int8", "status": "ERROR", "error": str(e)[:500], "single_table": True}
                    results.append(r)
                    log_vdb_result(r)
        if "C" in cases:
            for size, tag in ((1_000_000, "1M"), (10_000_000, "10M")):
                if size == 10_000_000 and "int8" not in quants:
                    continue
                guard = vram_guard_10m(size, "C_%s" % tag, "INT8")
                if guard:
                    results.append({"case": "C_%s" % tag, "status": "SKIP_VRAM_GATE", "error": guard,
                                    "rows": size, "single_table": True})
                    log("VDB_RESULT case=C_%s status=SKIP_VRAM_GATE reason=%s" % (tag, guard))
                    continue
                prepL = official_prepare(size, k_need=100, label_pct=0.01, with_labels=True, cache_dir=args.cache_dir)
                log("VDB_DS case=C%s-label source=%s gt_min_width=%d nq=%d" % (tag, prepL["source"], prepL["gt_width_min"], len(prepL["tests"])))
                prepI = official_prepare(size, k_need=100, int_rate=0.01, cache_dir=args.cache_dir)
                log("VDB_DS case=C%s-int source=%s gt_min_width=%d" % (tag, prepI["source"], prepI["gt_width_min"]))
                lab1 = set(i for i, L in prepL["label_map"].items() if L == "label_1p")
                assert prepL["mgr"].train_files == prepI["mgr"].train_files, "C train stream mismatch"

                nprobes_q_int8 = nprobes_for_quant("int8", args.mode, nprobe_explicit)

                def fnC(size=size, tag=tag, prepL=prepL, prepI=prepI, lab1=lab1, nprobes_q_int8=nprobes_q_int8):
                    ing = ingest_single(base_G, "c%s" % tag.lower(), prepL["mgr"], "INT8",
                                        chunk_rows=args.chunk_rows, is_synthetic=False,
                                        tenant_of=(lambda ids, _lab1=lab1: np.array([0 if int(x) in _lab1 else 1 for x in ids], dtype=np.uint32)))
                    nlist = nlist_for(size)
                    binfo = build_ivf_index(base_G, ing["table"], nlist)
                    cb = ing["cold_borrows"]
                    if any(x != 0 for x in cb if x is not None):
                        raise AssertionError("cold_borrows!=0: %s" % (cb,))
                    out = {}
                    for key, tenant_eq, price_lo, gt, qset, filt_desc, case_name, key_nprobes in [
                        ("label1p", "acme", None, prepL["gt"], prepL["tests"],
                         "tenant==acme (label_1p, 1% selectivity, official LabelFilter(0.01) gt)",
                         "C_%s_1p" % tag, [0]),
                        ("int99sel", None, int(size * 0.01), prepI["gt"], prepI["tests"],
                         "price>=%d (id>=size*0.01, 99%% pass, official IntFilter(0.01) head gt)" % int(size * 0.01),
                         "C_%s_99sel" % tag, list(nprobes_q_int8)),
                    ]:
                        per_nprobe = {}
                        for npb in key_nprobes:
                            rr = run_group(ing, qset, gt, "int8", npb, tenant_eq, price_lo,
                                           "OFFICIAL_GROUND_TRUTH", prepL["source"], case_name)
                            rr["filter"] = filt_desc
                            per_nprobe[str(npb)] = rr
                        primary_npb = max(key_nprobes)
                        r = dict(per_nprobe[str(primary_npb)])
                        r["per_nprobe"] = per_nprobe
                        r["filter"] = filt_desc
                        r["nprobe_list_case"] = list(key_nprobes)
                        out[key] = r
                    out["_meta"] = {
                        "build_ivf_s": binfo.get("build_s"), "build_ivf": binfo,
                        "load_s": ing["load_s"], "cold_borrows": ing["cold_borrows"],
                        "vram_est": vram_note(ing["total"], DIM, "INT8"),
                        "chunk_rows": args.chunk_rows, "single_table": True,
                        "nprobe_primary": max(nprobes_q_int8),
                    }
                    return out
                try:
                    rr = do_daemon("c%s" % tag.lower(), fnC)
                    meta = rr["_meta"]
                    for key, flt in (("label1p", "label_1p"), ("int99sel", "int_head_99pass")):
                        r = rr[key]
                        r.update({"case": "C_%s_%s" % (tag, flt), "dtype": "INT8", "quant": "int8",
                                  "mode": "full", "status": "OK", "rows": size,
                                  "truth": "OFFICIAL_GROUND_TRUTH", "source": prepL["source"]})
                        r.update(meta)
                        results.append(r)
                        log_vdb_result(r)
                except Exception as e:
                    results.append({"case": "C_%s" % tag, "status": "ERROR", "error": str(e)[:500], "single_table": True})
                    log("VDB_RESULT case=C_%s status=ERROR %s" % (tag, str(e)[:200]))

    out = {"benchmark": "m18_vdbbench", "mode": args.mode, "hw": hw, "hw_label": hw_label,
           "bin": bin_path, "seed": SEED, "dim": DIM, "cases_requested": args.case,
           "quant_requested": args.quant, "chunk_rows": args.chunk_rows, "nlist_arg": args.nlist,
           "nprobe_list": nprobes, "nprobe_by_quant": nprobes_by_quant,
           "nprobe_explicit": nprobe_explicit, "batch_size": batch_size, "qps_threads": qps_threads,
           "batch_protocol": "search_batch_raw",
           "cache_dir": args.cache_dir,
           "results": results,
           "notes": ["Measured values only; no fabrication.",
                     "Official source: vectordb-bench S3 assets.zilliz.com/benchmark (cohere_medium_1m / cohere_large_10m), test.parquet + official neighbors gt.",
                     "Single-table chunked ingest (load_chunk row_offset=running with total_rows+finalize); no shard merge.",
                     "IVF: build_ivf after ingest (nlist default 256 smoke / 1024 1M / 4096 10M; --nlist 0 skip). nprobe passed per search; per-nprobe results recorded.",
                     "nprobe defaults (when --nprobe not set): smoke 16,32; full fp16 32,64; full int8 64,96. Explicit --nprobe overrides. C label_1p fixed nprobe=0; C 99sel uses int8 nprobe list.",
                     "QPS: search_batch raw binary B=%d (threads=%d) via search_batch_raw_call (4B LE json_len + JSON + float32 vectors; response 4B LE json + u32 ids + f32 scores) to measure GPU throughput w/o ASCII parsing; serial p50/p99 and qps_conc_single remain on /vector_search JSON. qps_batch and qps_serial_implied reported." % (batch_size, qps_threads),
                     "C_1p: label_1p tenant filter (official LabelFilter(0.01) gt) uses nprobe=0 exact fallback; C_99sel: price>=size*0.01 (official IntFilter(0.01) head gt, 99%% pass) uses normal nprobe list. No 99%% label exists in official package (max label_50p) — disclosed.",
                     "VRAM gates for 10M: total_mb>=14500 allows INT8, total_mb>=22000 allows FP16; L4 runs all. SKIP with reason when gate not met.",
                     "Parquet/S3 cache: --cache-dir (default /tmp/vdb_cache); vectordb-bench cache reused when present; never deleted/fabricated. VDB_CACHE logged.",
                     "JSON merge by (case,quant) key: existing result entries preserved when rerunning subsets.",
                     "HW this run: %s %s." % (hw_label, nm)]}
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    merged = list(results)
    if out_path.exists():
        try:
            prev = json.loads(out_path.read_text())
            prev_results = prev.get("results", []) if isinstance(prev, dict) else []
            if not isinstance(prev_results, list):
                prev_results = []
            by_key = {}
            order = []
            for r in prev_results:
                if isinstance(r, dict):
                    k = (r.get("case"), r.get("quant"))
                    if k not in by_key:
                        order.append(k)
                    by_key[k] = r
            for r in results:
                if isinstance(r, dict):
                    k = (r.get("case"), r.get("quant"))
                    if k not in by_key:
                        order.append(k)
                    by_key[k] = r
            merged = [by_key[k] for k in order]
            log("VDB_MERGE merged existing=%d new=%d total=%d path=%s" % (len(prev_results), len(results), len(merged), out_path))
        except Exception as e:
            log("VDB_MERGE_WARN corrupt_or_unreadable path=%s err=%s (using new results only)" % (out_path, str(e)[:200]))
    else:
        log("VDB_MERGE no_existing path=%s (writing new results)" % out_path)
    out["results"] = merged
    out_path.write_text(json.dumps(out, indent=1))
    log("VDB_SAVED=%s" % out_path)
    gpu_tag = (hw.get("gpu_tag") or gpu_tag_from_name(hw.get("name"))) if isinstance(hw, dict) else "unknown"
    gpu_out = out_path.parent / ("results_matrixdb_%s.json" % gpu_tag)
    gpu_out.write_text(json.dumps(out, indent=1))
    log("VDB_SAVED_GPU_TAG=%s" % gpu_out)
    print_vdb_table(merged, "VDB_TABLE")
    ok = sum(1 for r in results if r.get("status") == "OK")
    log("VDB_SUMMARY ok=%d total=%d mode=%s hw=%s single_table=true" % (ok, len(results), args.mode, hw_label))
    return 0 if ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
