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


def nvidia_smi_mb():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,name", "--format=csv,noheader,nounits"],
            text=True, timeout=10).strip().splitlines()
        if out:
            parts = [p.strip() for p in out[0].split(",")]
            return {"used_mb": int(parts[0]), "total_mb": int(parts[1]), "name": parts[2] if len(parts) > 2 else "unknown"}
    except Exception as e:
        return {"error": str(e), "note": "nvidia-smi unavailable"}
    return {"error": "no gpu line"}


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
                  threads=8, repeats=1, batch_size=32):
    """QPS burst via search_batch B=32 split into batches of 32; threads=8."""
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
                _res = search_batch_call(base, ing["table"], qs, k, quant, nprobe,
                                         tenant_eq=tenant_eq, price_lo=price_lo)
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
    return {"threads": threads, "batch_size": batch_size, "total_queries": total_queries,
            "ok_queries": ok_queries, "wall_s": round(wall, 4),
            "qps_batch": round(qps, 4) if qps is not None else None,
            "p50_ms_per_query_implied": percentile(per_query_lats, 50),
            "p99_ms_per_query_implied": percentile(per_query_lats, 99),
            "p50_ms_batch": percentile(batch_lats, 50),
            "p99_ms_batch": percentile(batch_lats, 99),
            "errors": len(errs), "error_sample": errs[:1]}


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


def run_group(ing, queries, gt, quant, nprobe, tenant_eq, price_lo, truth_label, source, case_name):
    got100, _ser = run_serial(base_G, ing, queries, 100, quant, nprobe, tenant_eq=tenant_eq, price_lo=price_lo)
    # serial metrics from the same run (we already have per-query lats inside run_serial; recompute cleanly)
    # run_serial returned result_ids and serial stats; but we need lats - adjust by calling again? no.
    # Instead restructure: capture lats in run_serial. (done above)
    serial = _ser
    rec10 = recall_lists([g[:10] for g in got100], gt, 10)
    rec100 = recall_lists([g[:100] for g in got100], gt, 100)
    burst = run_qps_batch(base_G, ing, queries, 100, quant, nprobe, tenant_eq=tenant_eq,
                          price_lo=price_lo, threads=8, repeats=1, batch_size=32)
    # also provide serial-implied qps for convenience
    p50 = serial.get("p50_ms")
    serial_qps_implied = (1000.0 / p50) if p50 and p50 > 0 else None
    vram_peak = nvidia_smi_mb()
    return {"serial": serial, "serial_qps_implied": round(serial_qps_implied, 4) if serial_qps_implied else None,
            "recall10": rec10, "recall100": rec100, "qps_burst": burst, "vram_peak_mb": vram_peak,
            "nprobe": nprobe, "truth": truth_label, "source": source, "case_name": case_name}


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


def parse_nprobes(s):
    out = []
    for p in s.split(","):
        p = p.strip()
        if not p:
            continue
        out.append(int(p))
    return out or [0, 16]


def default_nlist(rows, mode):
    if mode == "smoke":
        return 64
    if rows >= 10_000_000:
        return 4096
    if rows >= 1_000_000:
        return 1024
    return 256


def main():
    global base_G
    ap = argparse.ArgumentParser(description="M18 VectorDBBench-protocol (MatrixDB) single-table + IVF + batch")
    ap.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    ap.add_argument("--case", default="A,B,C")
    ap.add_argument("--quant", default="fp16,int8")
    ap.add_argument("--chunk-rows", type=int, default=CHUNK_ROWS)
    ap.add_argument("--nlist", type=int, default=None, help="IVF nlist; 0=skip IVF exact-only. Default: 64 smoke / 1024 1M / 4096 10M")
    ap.add_argument("--nprobe", default="0,16", help="comma-separated nprobe list (default 0,16)")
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
    nprobes = parse_nprobes(args.nprobe)
    bin_path = args.bin or find_bin()
    hw = nvidia_smi_mb()
    nm = str(hw.get("name", ""))
    hw_label = "L4" if isinstance(hw.get("total_mb"), int) and hw["total_mb"] >= 20000 else ("T4" if "T4" in nm else ("P2200" if "P2200" in nm else "unknown"))
    log("VDB_START mode=%s case=%s quant=%s nprobe=%s nlist=%s chunk_rows=%s cache_dir=%s" % (
        args.mode, args.case, args.quant, args.nprobe, args.nlist, args.chunk_rows, args.cache_dir))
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

            def fn(dtype=dtype, quant=quant):
                ing = ingest_single(base_G, "smoke_%s" % quant, vecs, dtype,
                                    chunk_rows=min(args.chunk_rows, SMOKE_CHUNK), is_synthetic=True)
                nlist = nlist_for(SMOKE_ROWS)
                binfo = build_ivf_index(base_G, ing["table"], nlist)
                gt = [np.array(exact_topk(vecs, q, 10), dtype=np.int64) for q in queries]
                per_nprobe = {}
                last = None
                for npb in nprobes:
                    r = run_group(ing, queries, gt, quant, npb, None, None,
                                  "SYNTHETIC_TRUTH_NUMPY_EXACT", "synthetic_seed7", "SMOKE")
                    per_nprobe[str(npb)] = r
                    last = r
                # primary = highest nprobe (or last)
                primary_npb = max(nprobes)
                r = dict(per_nprobe[str(primary_npb)])
                r["per_nprobe"] = per_nprobe
                r["build_ivf_s"] = binfo.get("build_s")
                r["build_ivf"] = binfo
                r["load_s"] = ing["load_s"]
                r["cold_borrows"] = ing["cold_borrows"]
                r["chunk_rows"] = min(args.chunk_rows, SMOKE_CHUNK)
                r["single_table"] = True
                r["nprobe_primary"] = primary_npb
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
            log("VDB_SMOKE_%s" % ("OK" if ok else "FAIL"))
    else:
        # L4-only guard for 10M stays
        def l4_guard(size, case_name):
            if size >= 10_000_000 and hw_label != "L4":
                msg = "L4-only guard: %s %d rows requires L4 hw_label=%s" % (case_name, size, hw_label)
                log("VDB_GUARD %s" % msg)
                return msg
            return None

        if "A" in cases:
            prep = official_prepare(1_000_000, k_need=100, cache_dir=args.cache_dir)
            log("VDB_DS case=A source=%s gt_min_width=%d nq=%d" % (prep["source"], prep["gt_width_min"], len(prep["tests"])))
            for quant in quants:
                dtype = "FP16" if quant == "fp16" else "INT8"

                def fn(dtype=dtype, quant=quant):
                    ing = ingest_single(base_G, "a_%s" % quant, prep["mgr"], dtype,
                                        chunk_rows=args.chunk_rows, is_synthetic=False)
                    nlist = nlist_for(1_000_000)
                    binfo = build_ivf_index(base_G, ing["table"], nlist)
                    per_nprobe = {}
                    for npb in nprobes:
                        per_nprobe[str(npb)] = run_group(ing, prep["tests"], prep["gt"], quant, npb,
                                                         None, None, "OFFICIAL_GROUND_TRUTH", prep["source"], "A")
                    primary_npb = max(nprobes)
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
                guard = l4_guard(10_000_000, "B")
                if guard:
                    r = {"case": "B", "quant": "int8", "status": "SKIP_L4_ONLY", "error": guard,
                         "rows": 10_000_000, "single_table": True}
                    results.append(r)
                    log_vdb_result(r)
                else:
                    prep = official_prepare(10_000_000, k_need=100, cache_dir=args.cache_dir)
                    log("VDB_DS case=B source=%s gt_min_width=%d nq=%d" % (prep["source"], prep["gt_width_min"], len(prep["tests"])))

                    def fnB():
                        ing = ingest_single(base_G, "b_int8", prep["mgr"], "INT8",
                                            chunk_rows=args.chunk_rows, is_synthetic=False)
                        nlist = nlist_for(10_000_000)
                        binfo = build_ivf_index(base_G, ing["table"], nlist)
                        per_nprobe = {}
                        for npb in nprobes:
                            per_nprobe[str(npb)] = run_group(ing, prep["tests"], prep["gt"], "int8", npb,
                                                             None, None, "OFFICIAL_GROUND_TRUTH", prep["source"], "B")
                        primary_npb = max(nprobes)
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
                guard = l4_guard(size, "C_%s" % tag)
                if guard:
                    results.append({"case": "C_%s" % tag, "status": "SKIP_L4_ONLY", "error": guard,
                                    "rows": size, "single_table": True})
                    log("VDB_RESULT case=C_%s status=SKIP_L4_ONLY reason=%s" % (tag, guard))
                    continue
                prepL = official_prepare(size, k_need=100, label_pct=0.01, with_labels=True, cache_dir=args.cache_dir)
                log("VDB_DS case=C%s-label source=%s gt_min_width=%d nq=%d" % (tag, prepL["source"], prepL["gt_width_min"], len(prepL["tests"])))
                prepI = official_prepare(size, k_need=100, int_rate=0.01, cache_dir=args.cache_dir)
                log("VDB_DS case=C%s-int source=%s gt_min_width=%d" % (tag, prepI["source"], prepI["gt_width_min"]))
                lab1 = set(i for i, L in prepL["label_map"].items() if L == "label_1p")
                assert prepL["mgr"].train_files == prepI["mgr"].train_files, "C train stream mismatch"

                def fnC(size=size, tag=tag, prepL=prepL, prepI=prepI, lab1=lab1):
                    ing = ingest_single(base_G, "c%s" % tag.lower(), prepL["mgr"], "INT8",
                                        chunk_rows=args.chunk_rows, is_synthetic=False,
                                        tenant_of=(lambda ids, _lab1=lab1: np.array([0 if int(x) in _lab1 else 1 for x in ids], dtype=np.uint32)))
                    nlist = nlist_for(size)
                    binfo = build_ivf_index(base_G, ing["table"], nlist)
                    cb = ing["cold_borrows"]
                    if any(x != 0 for x in cb if x is not None):
                        raise AssertionError("cold_borrows!=0: %s" % (cb,))
                    out = {}
                    for key, tenant_eq, price_lo, gt, qset, filt_desc, case_name in [
                        ("label1p", "acme", None, prepL["gt"], prepL["tests"],
                         "tenant==acme (label_1p, 1% selectivity, official LabelFilter(0.01) gt)",
                         "C_%s_1p" % tag),
                        ("int99sel", None, int(size * 0.01), prepI["gt"], prepI["tests"],
                         "price>=%d (id>=size*0.01, 99%% pass, official IntFilter(0.01) head gt)" % int(size * 0.01),
                         "C_%s_99sel" % tag),
                    ]:
                        per_nprobe = {}
                        for npb in nprobes:
                            rr = run_group(ing, qset, gt, "int8", npb, tenant_eq, price_lo,
                                           "OFFICIAL_GROUND_TRUTH", prepL["source"], case_name)
                            rr["filter"] = filt_desc
                            per_nprobe[str(npb)] = rr
                        primary_npb = max(nprobes)
                        r = dict(per_nprobe[str(primary_npb)])
                        r["per_nprobe"] = per_nprobe
                        r["filter"] = filt_desc
                        out[key] = r
                    out["_meta"] = {
                        "build_ivf_s": binfo.get("build_s"), "build_ivf": binfo,
                        "load_s": ing["load_s"], "cold_borrows": ing["cold_borrows"],
                        "vram_est": vram_note(ing["total"], DIM, "INT8"),
                        "chunk_rows": args.chunk_rows, "single_table": True,
                        "nprobe_primary": max(nprobes),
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
           "nprobe_list": nprobes, "cache_dir": args.cache_dir,
           "results": results,
           "notes": ["Measured values only; no fabrication.",
                     "Official source: vectordb-bench S3 assets.zilliz.com/benchmark (cohere_medium_1m / cohere_large_10m), test.parquet + official neighbors gt.",
                     "Single-table chunked ingest (load_chunk row_offset=running with total_rows+finalize); no shard merge.",
                     "IVF: build_ivf after ingest (nlist default 256 smoke / 1024 1M / 4096 10M; --nlist 0 skip). nprobe passed per search; per-nprobe results recorded.",
                     "QPS: search_batch B=32 (threads=8) + serial p50/p99 concurrency=1; both qps_batch and qps_serial_implied reported.",
                     "C_1p: label_1p tenant filter (official LabelFilter(0.01) gt); C_99sel: price>=size*0.01 (official IntFilter(0.01) head gt, 99% pass). No 99% label exists in official package (max label_50p) — disclosed.",
                     "L4-only guard for 10M stays (SKIP_L4_ONLY when hw_label!=L4).",
                     "Parquet/S3 cache: --cache-dir (default /tmp/vdb_cache); vectordb-bench cache reused when present; never deleted/fabricated. VDB_CACHE logged.",
                     "HW this run: %s %s." % (hw_label, nm)]}
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=1))
    log("VDB_SAVED=%s" % out_path)
    ok = sum(1 for r in results if r.get("status") == "OK")
    log("VDB_SUMMARY ok=%d total=%d mode=%s hw=%s single_table=true" % (ok, len(results), args.mode, hw_label))
    return 0 if ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
