#!/usr/bin/env python3
"""M17 VectorDBBench-protocol L4 benchmark (MatrixDB).

Modes: --mode smoke (50k×768 seed7, P2200-safe) | --full (Cohere 1M/10M).
Cases: A 1M FP16+INT8 k=10/100 | B 10M INT8 k=10/100 (L4-only) | C label-filter 1%/99%.
Stdlib+urllib+numpy only; vectordb-bench/HF imports are LAZY (smoke needs none).
No fabricated ground truth: recall only vs official loaded truth, or synthetic numpy-exact
labeled SYNTHETIC_TRUTH. Measured values only.
"""
import argparse, json, os, shutil, signal, socket, struct, subprocess, sys, tempfile, threading, time, urllib.error, urllib.request
from pathlib import Path

import numpy as np

SEED = 7
DIM = 768
SMOKE_ROWS = 50_000
SMOKE_NQ = 5
FULL_NQ = 1000  # official VDB query-set size (trimmed if loader yields fewer)
K_LIST_DEFAULT = [10, 100]
TENANTS = ["rare", "common"]  # rare=1%, common=99% for Case C
ACLS = ["public", "private"]
DEFAULT_BIN_CANDIDATES = ["/tmp/m15f_gpu_k100", "/tmp/m15f_gpu"]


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


def http_raw(method, url, raw, timeout=600):
    req = urllib.request.Request(url, data=raw, method=method)
    req.add_header("Content-Type", "application/octet-stream")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read()
        return resp.status, json.loads(body.decode()) if body else {}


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
        {"name": "v", "kind": "vec", "dim": int(dim), "dtype": dtype, "offset": 0, "bytes": vec_bytes, "metric": "cosine"},
        {"name": "price", "kind": "u32", "offset": vec_bytes, "bytes": rows * 4},
        {"name": "tenant", "kind": "dict", "offset": vec_bytes + rows * 4, "bytes": rows * 4, "strings": TENANTS},
        {"name": "acl", "kind": "dict", "offset": vec_bytes + rows * 8, "bytes": rows * 4, "strings": ACLS},
    ]
    jb = json.dumps({"rows": int(rows), "columns": cols}).encode()
    raw = (vecs.astype(np.float32).tobytes() + price.astype(np.uint32).tobytes() +
           tenant.astype(np.uint32).tobytes() + acl.astype(np.uint32).tobytes())
    return struct.pack("<I", len(jb)) + jb + raw


def make_vectors(rows, dim=DIM, seed=SEED):
    rng = np.random.default_rng(seed)
    vecs = rng.standard_normal((rows, dim), dtype=np.float32)
    norms = np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-9)
    return (vecs / norms).astype(np.float32)


def make_queries(nq, dim=DIM, seed=SEED + 1):
    rng = np.random.default_rng(seed)
    qs = []
    for _ in range(nq):
        q = rng.standard_normal(dim).astype(np.float32)
        q = q / max(float(np.linalg.norm(q)), 1e-9)
        qs.append(q)
    return qs


def make_labels(rows, mode="case_a"):
    # Case C: tenant rare 1% (index%100==0) else common 99%. Others: 50/50.
    price = (np.arange(rows, dtype=np.uint32) % 100)
    if mode == "case_c":
        tenant = np.where((np.arange(rows) % 100) == 0, 0, 1).astype(np.uint32)  # 0=rare 1%
    else:
        tenant = (np.arange(rows) % 2).astype(np.uint32)
    acl = (np.arange(rows) % 2).astype(np.uint32)
    return price, tenant, acl


def exact_topk(vecs, q, k, mask=None):
    scores = vecs @ q
    if mask is not None:
        scores = np.where(mask, scores, -np.inf)
    k = min(k, int(np.isfinite(scores).sum())) if mask is not None else min(k, len(scores))
    if k <= 0:
        return []
    top = np.argpartition(-scores, k - 1)[:k]
    top = top[np.argsort(-scores[top])]
    return top.astype(int).tolist()


def recall_at_k(got, ref, k):
    if not ref:
        return None
    return len(set(got[:k]) & set(ref[:k])) / float(k)


def try_load_vdbbench(case_rows, dim=DIM):
    """Lazy vectordb-bench loader. Returns dict or None."""
    try:
        # vectordb-bench dataset loaders (lazy import)
        from vectordb_bench.backend.cases import CaseType  # type: ignore
        from vectordb_bench.backend.data_source import DatasetSource  # type: ignore
        # API varies by version; probe common paths.
        try:
            from vectordb_bench.backend.dataset import DatasetManager  # type: ignore
            dm = DatasetManager()
        except Exception:
            dm = None
        return {"ok": False, "reason": "VDBBENCH_API_AMBIGUOUS", "note": "vectordb_bench installed but loader API not bound; use HF/S3 path"}
    except Exception as e:
        log(f"VDB_LOADER=vectordb_bench import failed: {e}")
        log("VDBBENCH_LOADER_MISSING_TRANSPARENT=1 (vectordb-bench not installed or incompatible)")
        return None


def try_load_hf_cohere(rows_target, dim=DIM):
    """Lazy HF streaming stub. Never fabricates ground truth."""
    try:
        from datasets import load_dataset  # type: ignore  # lazy
    except Exception as e:
        log(f"VDB_LOADER=hf_datasets import failed: {e}")
        return None
    # Documented official source: Cohere/wikipedia-22-12-en-embeddings (768D) or Cohere/beir-embed-...
    # Exact VectorDBBench Cohere 1M/10M packaging varies; we stream and cap to rows_target.
    # SHA/checksum: not pinned here (transparent) - user must verify against official VDB release manifest.
    log("VDB_HF_STREAMING=1 source=Cohere/wikipedia-22-12-en-embeddings NOTE=verify_sha_vs_vdb_manifest")
    try:
        ds = load_dataset("Cohere/wikipedia-22-12-en-embeddings", split="train", streaming=True)
        vecs = np.empty((rows_target, dim), dtype=np.float32)
        n = 0
        for row in ds:
            emb = row.get("emb") or row.get("embeddings") or row.get("embedding")
            if emb is None:
                continue
            vecs[n] = np.asarray(emb, dtype=np.float32)[:dim]
            n += 1
            if n >= rows_target:
                break
        if n < rows_target:
            log(f"VDB_HF_SHORT rows={n} target={rows_target}")
            vecs = vecs[:n]
        norms = np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-9)
        vecs = (vecs / norms).astype(np.float32)
        # No official query/GT bundled here; mark synthetic-truth required if used.
        return {"vecs": vecs, "queries": None, "gt": None, "source": "hf:Cohere/wikipedia-22-12-en-embeddings", "sha_note": "UNVERIFIED_vs_vdb_manifest"}
    except Exception as e:
        log(f"VDB_HF_LOAD_FAILED={e}")
        return None


def load_dataset_for_case(mode, case, rows_target):
    """Return dict with keys: vecs, queries, gt(list[list[int]]|None), source, truth_label."""
    if mode == "smoke":
        vecs = make_vectors(SMOKE_ROWS, DIM, SEED)
        queries = make_queries(SMOKE_NQ, DIM, SEED + 1)
        return {"vecs": vecs, "queries": queries, "gt": None, "source": "synthetic_seed7_norm", "truth_label": "SYNTHETIC_TRUTH_NUMPY_EXACT"}
    # full mode: try vdbbench then HF
    v = try_load_vdbbench(rows_target, DIM)
    if v and v.get("ok"):
        return v
    hf = try_load_hf_cohere(rows_target, DIM)
    if hf and hf.get("vecs") is not None:
        # queries/gt not from official VDB package -> cannot fabricate; generate synthetic queries but label truth.
        if hf.get("queries") is None:
            hf["queries"] = make_queries(FULL_NQ, DIM, SEED + 1)
            hf["gt"] = None
            hf["truth_label"] = "SYNTHETIC_TRUTH_NUMPY_EXACT_QUERIES_SYNTHETIC"
            hf["source"] = hf.get("source", "hf") + "+synthetic_queries"
        return hf
    # No loader available: for full mode be transparent and stop.
    raise RuntimeError("FULL_DATASET_UNAVAILABLE: install vectordb-bench or datasets; no fabricated ground truth")


def mdb_search(base, query, k, quant, tenant_filter=None):
    body = {"vec": "v", "query": [float(x) for x in query], "k": int(k), "quant": quant, "cosine": True}
    if tenant_filter is not None:
        body["filters"] = [{"col": "tenant", "kind": "eq", "value": tenant_filter}]
    req = urllib.request.Request(base + "/tables/t/vector_search", data=json.dumps(body).encode(), method="POST")
    req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=120) as resp:
        j = json.loads(resp.read().decode())
    if not j.get("ok"):
        raise RuntimeError(f"vector_search failed: {j}")
    return j


def percentile(vals, p):
    if not vals:
        return None
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return float(s[idx])


def run_serial_searches(base, queries, k, quant, tenant_filter=None):
    lats = []
    results = []
    for q in queries:
        t0 = time.perf_counter()
        j = mdb_search(base, q, k, quant, tenant_filter=tenant_filter)
        lats.append((time.perf_counter() - t0) * 1000.0)
        results.append([int(x) for x in j.get("ids", [])])
    return results, {"p50_ms": percentile(lats, 50), "p99_ms": percentile(lats, 99), "n": len(lats), "all_ms": [round(x, 4) for x in lats]}


def run_qps_burst(base, queries, k, quant, tenant_filter=None, threads=8, repeats=4):
    # 8-thread concurrent burst (time NQ*repeat/total)
    total = len(queries) * repeats
    lat_lock = threading.Lock()
    lats = []
    errs = []
    idx = 0
    idx_lock = threading.Lock()

    def worker():
        nonlocal idx
        while True:
            with idx_lock:
                if idx >= total:
                    return
                my = idx; idx += 1
            q = queries[my % len(queries)]
            t0 = time.perf_counter()
            try:
                mdb_search(base, q, k, quant, tenant_filter=tenant_filter)
                dt = (time.perf_counter() - t0) * 1000.0
                with lat_lock:
                    lats.append(dt)
            except Exception as e:
                with lat_lock:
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


def compute_recalls(results, queries, vecs, k, tenant_filter=None, gt=None):
    # gt: optional list of lists (official ground truth ids). If None, compute numpy exact (SYNTHETIC_TRUTH).
    recs10 = []
    recs100 = []
    mask = None
    if tenant_filter is not None:
        # tenant_filter is "rare" or "common"
        want = 0 if tenant_filter == "rare" else 1
        # we don't have tenant array here; caller passes mask
        pass
    for i, got in enumerate(results):
        if gt is not None:
            ref = list(gt[i])
        else:
            # numpy exact against vecs (and optional mask passed via closure not here) - handled by caller
            ref = None
        if ref is None:
            return None  # caller must use compute_recalls_with_mask
        r10 = recall_at_k(got, ref, min(10, k))
        r100 = recall_at_k(got, ref, min(100, k)) if k >= 100 else None
        if r10 is not None: recs10.append(r10)
        if r100 is not None: recs100.append(r100)
    return {"recall@10": (sum(recs10)/len(recs10)) if recs10 else None,
            "recall@100": (sum(recs100)/len(recs100)) if recs100 else None,
            "n": len(results)}


def compute_recalls_numpy(results, queries, vecs, k, mask=None, gt=None):
    recs10, recs100 = [], []
    for i, got in enumerate(results):
        ref = list(gt[i]) if gt is not None else exact_topk(vecs, queries[i], k, mask=mask)
        r10 = recall_at_k(got, ref, min(10, k))
        if r10 is not None: recs10.append(r10)
        if k >= 100:
            r100 = recall_at_k(got, ref, 100)
            if r100 is not None: recs100.append(r100)
    out = {"recall@10_mean": (sum(recs10)/len(recs10)) if recs10 else None,
           "recall@10_min": min(recs10) if recs10 else None,
           "n": len(results)}
    if recs100:
        out["recall@100_mean"] = sum(recs100)/len(recs100)
        out["recall@100_min"] = min(recs100)
    return out


def vram_note(rows, dim, dtype):
    bpp = 2 if dtype.upper() == "FP16" else 1
    est = rows * dim * bpp
    return {"estimated_vec_bytes": est, "estimated_vec_gib": round(est / (1024**3), 4), "note": "ESTIMATED (vec only, excludes overhead/index)"}


def run_one(bin_path, vecs, queries, gt, dtype, quant, k, case_name, mode, tenant_filter=None, truth_label="SYNTHETIC_TRUTH_NUMPY_EXACT"):
    rows, dim = vecs.shape
    vram_before = nvidia_smi_mb()
    est = vram_note(rows, dim, dtype)
    # L4-only guard for large cases
    total_mb = vram_before.get("total_mb")
    if rows >= 10_000_000 and isinstance(total_mb, int) and total_mb < 20000:
        return {"case": case_name, "dtype": dtype, "quant": quant, "k": k, "rows": rows,
                "status": "SKIP", "reason": "L4_ONLY_SKIP", "vram_total_mb": total_mb, "vram_est": est}
    port = pick_port()
    base = f"http://127.0.0.1:{port}"
    data_dir = f"/tmp/m17d_{case_name}_{dtype.lower()}_{quant}_{k}"
    wal_dir = f"/tmp/m17w_{case_name}_{dtype.lower()}_{quant}_{k}"
    p, logf = start_daemon(bin_path, base, data_dir, wal_dir, port)
    try:
        price, tenant, acl = make_labels(rows, mode="case_c" if case_name.startswith("C") else "case_a")
        env = envelope(vecs, price, tenant, acl, dtype=dtype, dim=dim)
        t0 = time.perf_counter()
        status, j = http_raw("POST", base + "/tables/t/load_raw", env, timeout=1200)
        load_s = time.perf_counter() - t0
        if status != 200 or not (isinstance(j, dict) and j.get("ok")):
            return {"case": case_name, "dtype": dtype, "quant": quant, "k": k, "rows": rows,
                    "status": "LOAD_FAIL", "http": status, "body": str(j)[:500]}
        cold_borrows = j.get("cold_borrows")
        vram_after_load = nvidia_smi_mb()

        # serial latency (concurrency=1)
        ser_results, ser_lat = run_serial_searches(base, queries, k, quant, tenant_filter=tenant_filter)
        # qps burst
        burst = run_qps_burst(base, queries, k, quant, tenant_filter=tenant_filter, threads=8, repeats=max(1, 32 // max(1, len(queries))))
        vram_peak = nvidia_smi_mb()

        # recall
        mask = None
        if tenant_filter is not None:
            want = 0 if tenant_filter == "rare" else 1
            mask = (tenant == want)
        recall = compute_recalls_numpy(ser_results, queries, vecs, k, mask=mask, gt=gt)

        return {
            "case": case_name, "dtype": dtype, "quant": quant, "k": k, "rows": rows, "dim": dim,
            "mode": mode, "status": "OK",
            "load_s": round(load_s, 4), "load_resp": j,
            "cold_borrows": cold_borrows,
            "serial": ser_lat,
            "qps_burst": burst,
            "recall": recall,
            "truth_label": truth_label if gt is None else "OFFICIAL_GROUND_TRUTH",
            "tenant_filter": tenant_filter,
            "vram_before_mb": vram_before, "vram_after_load_mb": vram_after_load, "vram_peak_mb": vram_peak,
            "vram_est": est,
        }
    finally:
        stop_daemon(p, logf)
        shutil.rmtree(data_dir, ignore_errors=True)
        shutil.rmtree(wal_dir, ignore_errors=True)


def plan_runs(args):
    cases = [c.strip().upper() for c in args.case.split(",") if c.strip()]
    quants = [q.strip().lower() for q in args.quant.split(",") if q.strip()]
    ks = [int(x) for x in args.k.split(",") if x.strip()]
    runs = []
    if "A" in cases:
        rows = 1_000_000 if args.mode == "full" else SMOKE_ROWS
        for dtype, quant in [("FP16", "fp16"), ("INT8", "int8")]:
            if quant not in quants:
                continue
            for k in ks:
                runs.append({"case": "A", "rows": rows, "dtype": dtype, "quant": quant, "k": k, "tenant_filter": None})
    if "B" in cases:
        rows = 10_000_000 if args.mode == "full" else SMOKE_ROWS
        for dtype, quant in [("INT8", "int8")]:
            if quant not in quants:
                continue
            for k in ks:
                runs.append({"case": "B", "rows": rows, "dtype": dtype, "quant": quant, "k": k, "tenant_filter": None,
                             "note": "10M INT8 ~7.68GB VRAM vec-only; L4-only"})
    if "C" in cases:
        for target_rows, label in [(1_000_000, "1M"), (10_000_000, "10M")]:
            rows = target_rows if args.mode == "full" else SMOKE_ROWS
            # Case C uses INT8 by default (practical); honor quant filter
            for dtype, quant in [("INT8", "int8")]:
                if quant not in quants:
                    continue
                for k in ks:
                    for tf in ["rare", "common"]:
                        runs.append({"case": f"C_{label}_{tf}", "rows": rows, "dtype": dtype, "quant": quant, "k": k,
                                     "tenant_filter": tf, "selectivity": "1%" if tf == "rare" else "99%"})
    return runs


def main():
    ap = argparse.ArgumentParser(description="M17 VectorDBBench-protocol L4 benchmark (MatrixDB)")
    ap.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    ap.add_argument("--case", default="A,B,C", help="Comma list: A,B,C")
    ap.add_argument("--quant", default="fp16,int8", help="Comma list: fp16,int8")
    ap.add_argument("--k", default="10,100", help="Comma list of k values")
    ap.add_argument("--bin", default=None, help="Path to matrixdbd binary")
    ap.add_argument("--out", default="benchmarks/results_m17_vdbbench_l4.json")
    args = ap.parse_args()

    bin_path = args.bin or find_bin()
    hw = nvidia_smi_mb()
    hw_label = "L4" if isinstance(hw.get("total_mb"), int) and hw["total_mb"] >= 20000 else ("P2200" if "P2200" in str(hw.get("name", "")) else "unknown")
    log(f"VDB_START mode={args.mode} case={args.case} quant={args.quant} k={args.k}")
    log(f"VDB_BIN={bin_path}")
    log(f"VDB_HW={json.dumps(hw)}")
    log(f"VDB_HW_LABEL={hw_label} (L4-or-P2200)")

    runs = plan_runs(args)
    if not runs:
        log("VDB_NO_RUNS=1")
        return 2

    # dataset cache by rows_target
    ds_cache = {}
    results = []
    for r in runs:
        rows_target = r["rows"]
        if rows_target not in ds_cache:
            log(f"VDB_DATASET_LOAD rows={rows_target} mode={args.mode}")
            ds_cache[rows_target] = load_dataset_for_case(args.mode, r["case"], rows_target)
        ds = ds_cache[rows_target]
        vecs = ds["vecs"]
        queries = ds["queries"]
        gt = ds.get("gt")
        truth_label = ds.get("truth_label", "SYNTHETIC_TRUTH_NUMPY_EXACT")
        source = ds.get("source", "unknown")

        # guard: if actual vec rows differ (HF short), use actual
        actual_rows = vecs.shape[0]
        if actual_rows != rows_target:
            log(f"VDB_ROWS_ACTUAL={actual_rows} (target {rows_target})")

        log(f"VDB_RUN case={r['case']} rows={actual_rows} dim={DIM} dtype={r['dtype']} quant={r['quant']} k={r['k']} filter={r.get('tenant_filter')} source={source} truth={truth_label}")
        try:
            res = run_one(bin_path, vecs, queries, gt, r["dtype"], r["quant"], r["k"], r["case"], args.mode,
                          tenant_filter=r.get("tenant_filter"), truth_label=truth_label)
            res["source"] = source
            res["selectivity"] = r.get("selectivity")
            res["target_rows"] = rows_target
            res["note"] = r.get("note")
        except Exception as e:
            res = {"case": r["case"], "dtype": r["dtype"], "quant": r["quant"], "k": r["k"], "rows": actual_rows,
                   "status": "ERROR", "error": str(e), "source": source, "truth_label": truth_label,
                   "tenant_filter": r.get("tenant_filter"), "selectivity": r.get("selectivity")}
        results.append(res)
        # compact VDB_ line
        if res.get("status") == "OK":
            rec = res.get("recall", {})
            ser = res.get("serial", {})
            qps = res.get("qps_burst", {})
            log(f"VDB_RESULT case={res['case']} quant={res['quant']} k={res['k']} rows={res['rows']} "
                f"load_s={res.get('load_s')} p50_ms={ser.get('p50_ms')} p99_ms={ser.get('p99_ms')} "
                f"qps={qps.get('qps')} recall10={rec.get('recall@10_mean')} recall100={rec.get('recall@100_mean')} "
                f"cold_borrows={res.get('cold_borrows')} truth={res.get('truth_label')} filter={res.get('tenant_filter')}")
        else:
            log(f"VDB_RESULT case={res.get('case')} status={res.get('status')} reason={res.get('reason') or res.get('error','')[:200]}")

    out = {
        "benchmark": "m17_vdbbench_l4",
        "mode": args.mode,
        "hw": hw,
        "hw_label": hw_label,
        "bin": bin_path,
        "seed": SEED,
        "dim": DIM,
        "cases_requested": args.case,
        "quant_requested": args.quant,
        "k_requested": args.k,
        "nq_smoke": SMOKE_NQ,
        "nq_full_default": FULL_NQ,
        "results": results,
        "notes": [
            "Measured values only; no fabrication.",
            "Recall computed vs official ground truth when loader provides it; otherwise SYNTHETIC_TRUTH_NUMPY_EXACT.",
            "Case B 10M INT8 ~7.68GB vec-only VRAM; L4-only; skip on <20GB.",
            "Case C label-filter uses tenant rare/common (1%/99% selectivity).",
        ],
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    log(f"VDB_SAVED={out_path}")
    # summary line
    ok = sum(1 for r in results if r.get("status") == "OK")
    log(f"VDB_SUMMARY ok={ok} total={len(results)} mode={args.mode} hw={hw_label}")
    return 0 if ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
