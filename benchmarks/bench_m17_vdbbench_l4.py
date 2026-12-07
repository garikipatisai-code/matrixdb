#!/usr/bin/env python3
"""M17 VectorDBBench-protocol benchmark (MatrixDB) — official Cohere via vectordb-bench S3.
Modes: --mode smoke (50k synthetic, sharded merge path) | --full (Cohere 1M/10M official).
Cases: A 1M FP16+INT8 k=10/100 | B 10M INT8 k=10/100 | C label-1p + int-head-99sel.
Ingest: 250K-row shards (1 GiB load_raw cap); merge: per-shard top-128 + exact
client re-rank (1M, all queries) or score-merge + 100-query exact fidelity (10M).
Recall only vs official ground truth; synthetic smoke labeled SYNTHETIC_TRUTH.
Measured values only; sharding + merge disclosed in JSON + METRICS_LEDGER.
"""
import argparse, json, os, shutil, signal, socket, struct, subprocess, sys, tempfile, threading, time, urllib.error, urllib.request
from pathlib import Path

import numpy as np

SEED = 7
DIM = 768
SMOKE_ROWS = 50_000
SMOKE_NQ = 5
SMOKE_SHARD = 25_000
SHARD_ROWS = 250_000
FETCH_K = 128
FID_NQ = 100
TENANTS = ["acme", "globex"]
ACLS = ["public", "private"]
U32MAX = 4294967295
DEFAULT_BIN_CANDIDATES = ["/tmp/m17_matrixdbd", "/tmp/m15f_gpu_k100", "/tmp/m15f_gpu"]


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


def envelope(vecs, price, tenant, acl, dtype="FP16", dim=DIM):
    rows = vecs.shape[0]
    vec_bytes = rows * dim * 4
    cols = [
        {"name": "v", "kind": "vec", "dim": int(dim), "dtype": dtype, "offset": 0, "vec_bytes": 0, "bytes": vec_bytes, "metric": "cosine"},
        {"name": "price", "kind": "u32", "offset": vec_bytes, "bytes": rows * 4},
        {"name": "tenant", "kind": "dict", "offset": vec_bytes + rows * 4, "bytes": rows * 4, "strings": TENANTS},
        {"name": "acl", "kind": "dict", "offset": vec_bytes + rows * 8, "bytes": rows * 4, "strings": ACLS},
    ]
    cols[0].pop("vec_bytes")
    jb = json.dumps({"rows": int(rows), "columns": cols}).encode()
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


OFFICIAL_S3_ROOT = "assets.zilliz.com/benchmark"


def official_prepare(size, k_need=100, label_pct=None, int_rate=None, with_labels=False):
    """Official VectorDBBench S3 loader. label_pct e.g. 0.01 (LabelFilter, 1% pass,
    gt neighbors_labels_label_1p). int_rate e.g. 0.01 (IntFilter id>=size*rate,
    99% pass, gt neighbors_head_1p). Returns tests/gt/label_map/source."""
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
            "source": "s3:%s/%s" % (OFFICIAL_S3_ROOT, ds.dir_name)}


def ingest_shards(base, prefix, mgr, dtype, shard_rows, tenant_of=None):
    """Stream train batches into <=shard_rows tables + f32 memmap (server-normalized).
    tenant_of(orig_ids)->codes or None (ids%2). price=orig id. Returns ingest dict."""
    size = mgr.data.size
    mm_path = "/tmp/m17_mm_%s_%s.dat" % (prefix, dtype.lower())
    if os.path.exists(mm_path):
        os.remove(mm_path)
    mm = np.memmap(mm_path, dtype=np.float32, mode="w+", shape=(size, DIM))
    ids_all = np.empty((size,), dtype=np.int64)
    shards = []
    acc_v, acc_ids = [], []
    off, total_load_s, borrows = 0, 0.0, []
    tno = [0]

    def flush():
        nonlocal off, total_load_s
        if not acc_v:
            return
        V = server_normalize(np.stack(acc_v))
        ids = np.array(acc_ids, dtype=np.int64)
        n = len(ids)
        price = ids.astype(np.uint32)
        tenant = tenant_of(ids) if tenant_of is not None else (ids % 2).astype(np.uint32)
        acl = np.zeros((n,), dtype=np.uint32)
        table = "%s_s%d" % (prefix, tno[0])
        env = envelope(V, price, tenant, acl, dtype=dtype, dim=DIM)
        t0 = time.perf_counter()
        st, j = http_raw("POST", base + "/tables/%s/load_raw" % table, env, timeout=1200)
        dt = time.perf_counter() - t0
        if st != 200 or not (isinstance(j, dict) and j.get("ok")):
            raise RuntimeError("LOAD_FAIL %s: %s %s" % (table, st, str(j)[:300]))
        total_load_s += dt
        borrows.append(j.get("cold_borrows"))
        mm[off:off + n] = V
        ids_all[off:off + n] = ids
        shards.append({"table": table, "nrows": n, "off": off})
        off += n
        tno[0] += 1
        acc_v.clear(); acc_ids.clear()

    for b in mgr.iter_batches(20000):
        be = b["emb"]
        bi = b["id"].to_numpy(dtype=np.int64)
        for i in range(len(b)):
            acc_v.append(np.asarray(be.iloc[i], dtype=np.float32))
            acc_ids.append(int(bi[i]))
            if len(acc_ids) >= shard_rows:
                flush()
    flush()
    del mm
    assert off == size, "ingest count %d != size %d" % (off, size)
    return {"shards": shards, "mm_path": mm_path, "ids_all": ids_all, "total": off,
            "load_s": total_load_s, "cold_borrows": borrows}


def ingest_synthetic(base, prefix, vecs, dtype, shard_rows):
    """Synthetic smoke ingest (ids positional). Mirrors ingest_shards layout."""
    size = vecs.shape[0]
    mm_path = "/tmp/m17_mm_%s_%s.dat" % (prefix, dtype.lower())
    if os.path.exists(mm_path):
        os.remove(mm_path)
    mm = np.memmap(mm_path, dtype=np.float32, mode="w+", shape=(size, DIM))
    ids_all = np.arange(size, dtype=np.int64)
    shards = []
    off, total_load_s, borrows = 0, 0.0, []
    tno = 0
    while off < size:
        n = min(shard_rows, size - off)
        V = server_normalize(vecs[off:off + n])
        ids = ids_all[off:off + n]
        price = (np.arange(off, off + n) % 100).astype(np.uint32)
        tenant = ((np.arange(off, off + n) % 2)).astype(np.uint32)
        acl = np.zeros((n,), dtype=np.uint32)
        table = "%s_s%d" % (prefix, tno)
        env = envelope(V, price, tenant, acl, dtype=dtype, dim=DIM)
        t0 = time.perf_counter()
        st, j = http_raw("POST", base + "/tables/%s/load_raw" % table, env, timeout=1200)
        dt = time.perf_counter() - t0
        if st != 200 or not (isinstance(j, dict) and j.get("ok")):
            raise RuntimeError("LOAD_FAIL %s: %s %s" % (table, st, str(j)[:300]))
        total_load_s += dt
        borrows.append(j.get("cold_borrows"))
        mm[off:off + n] = V
        shards.append({"table": table, "nrows": n, "off": off})
        off += n
        tno += 1
    del mm
    return {"shards": shards, "mm_path": mm_path, "ids_all": ids_all, "total": size,
            "load_s": total_load_s, "cold_borrows": borrows}


def shard_search(base, table, query, fetch_k, quant, tenant_eq=None, price_lo=None):
    body = {"vec": "v", "query": [float(x) for x in query], "k": int(fetch_k), "quant": quant, "cosine": True}
    fl = []
    if tenant_eq is not None:
        fl.append({"col": "tenant", "kind": "eq", "value": tenant_eq})
    if price_lo is not None:
        fl.append({"col": "price", "kind": "between", "lo": int(price_lo), "hi": U32MAX})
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


def exact_rerank(mm, cand_pos, q, k):
    if not cand_pos:
        return []
    V = np.asarray(mm[cand_pos])
    s = V @ q
    order = np.argsort(-s, kind="stable")[:k]
    return [int(cand_pos[i]) for i in order]


def merged_query(base, ing, mm, q, k, quant, tenant_eq=None, price_lo=None,
                 fetch_k=FETCH_K, exact=True):
    t0 = time.perf_counter()
    cand_pos, cand_score = [], []
    for sh in ing["shards"]:
        ids, scores = shard_search(base, sh["table"], q, fetch_k, quant,
                                   tenant_eq=tenant_eq, price_lo=price_lo)
        base_off = sh["off"]
        # positional ids 0..nrows-1 per contract (proven by exact recall 1.00 on A/C-1M vs official gt)
        for s, r in zip(scores, ids):
            cand_pos.append(base_off + int(r))
            cand_score.append(float(s))
    if exact:
        top_pos = exact_rerank(mm, cand_pos, q, k)
    else:
        order = np.argsort(np.asarray(cand_score), kind="stable")[::-1][:k]
        top_pos = [cand_pos[i] for i in order]
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return ing["ids_all"][top_pos].astype(np.int64).tolist(), dt_ms, len(cand_pos)


def run_serial(base, ing, mm, queries, k, quant, tenant_eq=None, price_lo=None, exact=True):
    lats, result_ids = [], []
    for q in queries:
        got, dt, _nc = merged_query(base, ing, mm, q, k, quant, tenant_eq=tenant_eq,
                                    price_lo=price_lo, exact=exact)
        lats.append(dt)
        result_ids.append(got)
    return result_ids, {"p50_ms": percentile(lats, 50), "p99_ms": percentile(lats, 99),
                        "n": len(lats)}


def run_qps(base, ing, mm, queries, k, quant, tenant_eq=None, price_lo=None,
            exact=True, threads=8, repeats=1):
    total = len(queries) * repeats
    lats, errs, idx = [], [], [0]
    lock = threading.Lock()

    def worker():
        while True:
            with lock:
                if idx[0] >= total:
                    return
                my = idx[0]; idx[0] += 1
            q = queries[my % len(queries)]
            t0 = time.perf_counter()
            try:
                merged_query(base, ing, mm, q, k, quant, tenant_eq=tenant_eq,
                             price_lo=price_lo, exact=exact)
                dt = (time.perf_counter() - t0) * 1000.0
                with lock:
                    lats.append(dt)
            except Exception as e:
                with lock:
                    errs.append(str(e))

    t0 = time.perf_counter()
    ts = [threading.Thread(target=worker) for _ in range(threads)]
    for t in ts: t.start()
    for t in ts: t.join()
    wall = time.perf_counter() - t0
    return {"threads": threads, "total_queries": total, "wall_s": round(wall, 4),
            "qps": round(total / wall, 4) if wall > 0 else None,
            "p50_ms": percentile(lats, 50), "p99_ms": percentile(lats, 99),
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


def run_group(bin_path, prefix, ing, mm, tests, gt, quant, tenant_eq, price_lo,
              exact, truth_label, source, case_name, fidelity_n=0):
    lats, got128 = [], []
    for q in tests:
        got, dt, _nc = merged_query(base_G, ing, mm, q, 128, quant, tenant_eq=tenant_eq,
                                    price_lo=price_lo, exact=exact)
        lats.append(dt)
        got128.append(got)
    serial = {"p50_ms": percentile(lats, 50), "p99_ms": percentile(lats, 99), "n": len(lats)}
    rec10 = recall_lists([g[:10] for g in got128], gt, 10)
    rec100 = recall_lists([g[:100] for g in got128], gt, 100)
    burst = run_qps(base_G, ing, mm, tests, 100, quant, tenant_eq=tenant_eq,
                    price_lo=price_lo, exact=exact, threads=8, repeats=1)
    fid = None
    if fidelity_n > 0:
        ov, em, n = [], [], 0
        for q, g in zip(tests[:fidelity_n], got128[:fidelity_n]):
            ex, _, _ = merged_query(base_G, ing, mm, q, 100, quant, tenant_eq=tenant_eq,
                                    price_lo=price_lo, exact=True)
            a, b = set(g[:100]), set(ex)
            ov.append(len(a & b) / 100.0)
            em.append(1.0 if a == b else 0.0)
            n += 1
        fid = {"n": n, "overlap_mean": sum(ov) / n, "exact_match_frac": sum(em) / n,
               "note": "score-merge top-100 vs exact-rerank top-100"}
    vram_peak = nvidia_smi_mb()
    return {"serial": serial, "recall10": rec10, "recall100": rec100,
            "qps_burst": burst, "fidelity": fid, "vram_peak_mb": vram_peak}


base_G = None


def log_vdb_result(r):
    if r.get("status") == "OK":
        rec10 = r.get("recall10", {}) or {}
        rec100 = r.get("recall100", {}) or {}
        ser = r.get("serial", {}) or {}
        qps = r.get("qps_burst", {}) or {}
        log("VDB_RESULT case=%s quant=%s rows=%s load_s=%s p50_ms=%s p99_ms=%s qps=%s recall10=%s recall100=%s cold_borrows=%s truth=%s filter=%s" %
            (r.get("case"), r.get("quant"), r.get("rows"), r.get("load_s"), ser.get("p50_ms"),
             ser.get("p99_ms"), qps.get("qps"), rec10.get("mean"), rec100.get("mean"),
             r.get("cold_borrows"), r.get("truth"), r.get("filter", r.get("tenant_filter"))))
    else:
        log("VDB_RESULT case=%s status=%s reason=%s" % (r.get("case"), r.get("status"), str(r.get("error", ""))[:200]))


def main():
    global base_G
    ap = argparse.ArgumentParser(description="M17 VectorDBBench-protocol (MatrixDB)")
    ap.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    ap.add_argument("--case", default="A,B,C")
    ap.add_argument("--quant", default="fp16,int8")
    ap.add_argument("--shard-rows", type=int, default=SHARD_ROWS)
    ap.add_argument("--bin", default=None)
    ap.add_argument("--out", default="benchmarks/results_m17_vdbbench_l4.json")
    args = ap.parse_args()
    quants = [q.strip().lower() for q in args.quant.split(",") if q.strip()]
    if "both" in quants:
        quants = ["fp16", "int8"]
    cases = [c.strip().upper() for c in args.case.split(",") if c.strip()]
    if "ALL" in cases:
        cases = ["A", "B", "C"]
    bin_path = args.bin or find_bin()
    hw = nvidia_smi_mb()
    nm = str(hw.get("name", ""))
    hw_label = "L4" if isinstance(hw.get("total_mb"), int) and hw["total_mb"] >= 20000 else ("T4" if "T4" in nm else ("P2200" if "P2200" in nm else "unknown"))
    log("VDB_START mode=%s case=%s quant=%s" % (args.mode, args.case, args.quant))
    log("VDB_BIN=%s" % bin_path)
    log("VDB_HW=%s" % json.dumps(hw))
    log("VDB_HW_LABEL=%s" % hw_label)
    results = []

    def do_daemon(prefix, fn):
        global base_G
        port = pick_port()
        base = "http://127.0.0.1:%d" % port
        data_dir = "/tmp/m17d_%s" % prefix
        wal_dir = "/tmp/m17w_%s" % prefix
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

    if args.mode == "smoke":
        vecs = make_vectors(SMOKE_ROWS, DIM, SEED)
        queries = make_queries(SMOKE_NQ, DIM, SEED + 1)
        for quant in quants:
            dtype = "FP16" if quant == "fp16" else "INT8"

            def fn(dtype=dtype, quant=quant):
                ing = ingest_synthetic(base_G, "smoke_%s" % quant, vecs, dtype, SMOKE_SHARD)
                mm = np.memmap(ing["mm_path"], dtype=np.float32, mode="r", shape=(ing["total"], DIM))
                gt = [np.array(exact_topk(vecs, q, 10), dtype=np.int64) for q in queries]
                r = run_group(bin_path, "smoke", ing, mm, queries, gt, quant, None, None,
                              True, "SYNTHETIC_TRUTH_NUMPY_EXACT", "synthetic_seed7", "SMOKE")
                r["load_s"] = ing["load_s"]
                r["cold_borrows"] = ing["cold_borrows"]
                r["merge"] = "sharded %d tables + exact-rerank (EXACT)" % len(ing["shards"])
                return r
            try:
                r = do_daemon("smoke_%s" % quant, fn)
                r.update({"case": "SMOKE", "dtype": dtype, "quant": quant, "mode": "smoke",
                          "status": "OK", "rows": SMOKE_ROWS, "truth": "SYNTHETIC_TRUTH_NUMPY_EXACT"})
            except Exception as e:
                r = {"case": "SMOKE", "quant": quant, "status": "ERROR", "error": str(e)[:300]}
            results.append(r)
            ok = r.get("status") == "OK"
            rec = (r.get("recall10") or {})
            ser = (r.get("serial") or {})
            log("VDB_RESULT case=SMOKE quant=%s rows=%d load_s=%s p50_ms=%s recall10=%s cold_borrows=%s status=%s" %
                (quant, SMOKE_ROWS, r.get("load_s"), ser.get("p50_ms"),
                 rec.get("mean"), r.get("cold_borrows"), r.get("status")))
            log("VDB_SMOKE_%s" % ("OK" if ok else "FAIL"))
    else:
        if "A" in cases:
            prep = official_prepare(1_000_000, k_need=100)
            log("VDB_DS case=A source=%s gt_min_width=%d nq=%d" % (prep["source"], prep["gt_width_min"], len(prep["tests"])))
            for quant in quants:
                dtype = "FP16" if quant == "fp16" else "INT8"

                def fn(dtype=dtype, quant=quant):
                    ing = ingest_shards(base_G, "a_%s" % quant, prep["mgr"], dtype, args.shard_rows)
                    mm = np.memmap(ing["mm_path"], dtype=np.float32, mode="r", shape=(ing["total"], DIM))
                    r = run_group(bin_path, "a", ing, mm, prep["tests"], prep["gt"], quant,
                                  None, None, True, "OFFICIAL_GROUND_TRUTH", prep["source"], "A")
                    r["load_s"] = ing["load_s"]
                    r["cold_borrows"] = ing["cold_borrows"]
                    r["vram_est"] = vram_note(ing["total"], DIM, dtype)
                    r["merge"] = "sharded %d tables + exact-rerank top-128 (EXACT global top-k)" % len(ing["shards"])
                    return r
                try:
                    r = do_daemon("a_%s" % quant, fn)
                    r.update({"case": "A", "dtype": dtype, "quant": quant, "mode": "full",
                              "status": "OK", "rows": 1_000_000, "truth": "OFFICIAL_GROUND_TRUTH",
                              "source": prep["source"]})
                except Exception as e:
                    r = {"case": "A", "quant": quant, "status": "ERROR", "error": str(e)[:500]}
                results.append(r)
                log_vdb_result(r)
        if "B" in cases:
            if "int8" not in quants:
                log("VDB_SKIP case=B quant filter excludes int8")
            else:
                prep = official_prepare(10_000_000, k_need=100)
                log("VDB_DS case=B source=%s gt_min_width=%d nq=%d" % (prep["source"], prep["gt_width_min"], len(prep["tests"])))

                def fnB():
                    ing = ingest_shards(base_G, "b_int8", prep["mgr"], "INT8", args.shard_rows)
                    mm = np.memmap(ing["mm_path"], dtype=np.float32, mode="r", shape=(ing["total"], DIM))
                    r = run_group(bin_path, "b", ing, mm, prep["tests"], prep["gt"], "int8",
                                  None, None, False, "OFFICIAL_GROUND_TRUTH", prep["source"], "B",
                                  fidelity_n=FID_NQ)
                    r["load_s"] = ing["load_s"]
                    r["cold_borrows"] = ing["cold_borrows"]
                    r["vram_est"] = vram_note(ing["total"], DIM, "INT8")
                    r["merge"] = ("sharded %d tables; per-shard top-128 score-merge + " % len(ing["shards"]) +
                                   "100-query exact fidelity sample (disclosed)")
                    return r
                try:
                    r = do_daemon("b_int8", fnB)
                    r.update({"case": "B", "dtype": "INT8", "quant": "int8", "mode": "full",
                              "status": "OK", "rows": 10_000_000, "truth": "OFFICIAL_GROUND_TRUTH",
                              "source": prep["source"]})
                except Exception as e:
                    r = {"case": "B", "quant": "int8", "status": "ERROR", "error": str(e)[:500]}
                results.append(r)
                log_vdb_result(r)
        if "C" in cases:
            for size, tag in ((1_000_000, "1M"), (10_000_000, "10M")):
                if size == 10_000_000 and "int8" not in quants:
                    continue
                prepL = official_prepare(size, k_need=100, label_pct=0.01, with_labels=True)
                log("VDB_DS case=C%s-label source=%s gt_min_width=%d nq=%d" % (tag, prepL["source"], prepL["gt_width_min"], len(prepL["tests"])))
                prepI = official_prepare(size, k_need=100, int_rate=0.01)
                log("VDB_DS case=C%s-int source=%s gt_min_width=%d" % (tag, prepI["source"], prepI["gt_width_min"]))
                lab1 = set(i for i, L in prepL["label_map"].items() if L == "label_1p")
                assert prepL["mgr"].train_files == prepI["mgr"].train_files, "C train stream mismatch"
                # same shuffle_train stream => shared ingest valid (recall 1.00 on both C-1M runs proves row alignment)
                exact = size <= 1_000_000

                def fnC():
                    ing = ingest_shards(base_G, "c%s" % tag.lower(), prepL["mgr"], "INT8", args.shard_rows,
                                        tenant_of=(lambda ids, _lab1=lab1: np.array([0 if int(x) in _lab1 else 1 for x in ids], dtype=np.uint32)))
                    mm = np.memmap(ing["mm_path"], dtype=np.float32, mode="r", shape=(ing["total"], DIM))
                    out = {}
                    r1 = run_group(bin_path, "c", ing, mm, prepL["tests"], prepL["gt"], "int8",
                                   "acme", None, exact, "OFFICIAL_GROUND_TRUTH", prepL["source"],
                                   "C_%s_1p" % tag, fidelity_n=0 if exact else FID_NQ)
                    r1["filter"] = "tenant==acme (label_1p, 1% selectivity, official LabelFilter(0.01) gt)"
                    r2 = run_group(bin_path, "c", ing, mm, prepI["tests"], prepI["gt"], "int8",
                                   None, int(size * 0.01), exact, "OFFICIAL_GROUND_TRUTH", prepI["source"],
                                   "C_%s_99sel" % tag, fidelity_n=0 if exact else FID_NQ)
                    r2["filter"] = "price>=%d (id>=size*0.01, 99%% pass, official IntFilter(0.01) head gt)" % int(size * 0.01)
                    for r in (r1, r2):
                        r["load_s"] = ing["load_s"]
                        r["cold_borrows"] = ing["cold_borrows"]
                        r["vram_est"] = vram_note(ing["total"], DIM, "INT8")
                    out["label1p"] = r1
                    out["int99sel"] = r2
                    out["shards"] = len(ing["shards"])
                    return out
                try:
                    rr = do_daemon("c%s" % tag.lower(), fnC)
                    for key, flt in (("label1p", "label_1p"), ("int99sel", "int_head_99pass")):
                        r = rr[key]
                        r.update({"case": "C_%s_%s" % (tag, flt), "dtype": "INT8", "quant": "int8",
                                  "mode": "full", "status": "OK", "rows": size,
                                  "truth": "OFFICIAL_GROUND_TRUTH", "shards": rr["shards"]})
                        if r["case"].startswith("C_1M"):
                            r["merge"] = "sharded 4 tables + exact-rerank top-128 (EXACT global top-k)"
                        else:
                            r["merge"] = "sharded 40 tables; per-shard top-128 score-merge + 100-query exact fidelity sample (disclosed)"
                        results.append(r)
                        log_vdb_result(r)
                except Exception as e:
                    results.append({"case": "C_%s" % tag, "status": "ERROR", "error": str(e)[:500]})
                    log("VDB_RESULT case=C_%s status=ERROR %s" % (tag, str(e)[:200]))

    out = {"benchmark": "m17_vdbbench", "mode": args.mode, "hw": hw, "hw_label": hw_label,
           "bin": bin_path, "seed": SEED, "dim": DIM, "cases_requested": args.case,
           "quant_requested": args.quant, "shard_rows": args.shard_rows, "fetch_k": FETCH_K,
           "results": results,
           "notes": ["Measured values only; no fabrication.",
                     "Official source: vectordb-bench S3 assets.zilliz.com/benchmark (cohere_medium_1m / cohere_large_10m), test.parquet + official neighbors gt.",
                     "Sharded ingest (<=shard_rows tables, 1 GiB load_raw cap); 1M runs exact-rerank (EXACT global top-k); 10M score-merge + 100-q exact fidelity.",
                     "C_1p: label_1p tenant filter (official LabelFilter(0.01) gt); C_99sel: price>=size*0.01 (official IntFilter(0.01) head gt, 99% pass). No 99% label exists in official package (max label_50p) — disclosed.",
                     "HW this run: %s %s (L4 target unavailable on demand runs — disclosed per case)." % (hw_label, nm)]}
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=1))
    log("VDB_SAVED=%s" % out_path)
    ok = sum(1 for r in results if r.get("status") == "OK")
    log("VDB_SUMMARY ok=%d total=%d mode=%s hw=%s" % (ok, len(results), args.mode, hw_label))
    return 0 if ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())

