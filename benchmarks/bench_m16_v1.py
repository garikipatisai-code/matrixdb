#!/usr/bin/env python3
"""M16 v1.0 benchmark: MatrixDB vs Qdrant-Rust-HTTP vs DuckDB (1M×128D).

Compares: filtered vector top-10 (3-col AND) + filtered GROUP BY on same seed-5 data.
No qdrant-client dep; stdlib urllib + numpy + duckdb only. No fabrication.

Run:
  python3 benchmarks/bench_m16_v1.py
  MATRIXDBD_BIN=/tmp/m15f_gpu ROWS=1000000 python3 benchmarks/bench_m16_v1.py

Hardware labels (reported, not assumed): P2200/CC6.1, DuckDB-12T, Qdrant-HNSW-docker.
"""
import json, os, shutil, signal, socket, struct, subprocess, sys, tempfile, time, urllib.error, urllib.request
from pathlib import Path

import numpy as np
import duckdb

SEED = 5
ROWS = int(os.environ.get("ROWS", "1000000"))
DIM = 128
K = 10
NQ = int(os.environ.get("NQ", "5"))
INSERT_N = 200
DELETE_N = 100
MATRIXDBD_BIN = os.environ.get("MATRIXDBD_BIN", "/tmp/m15f_gpu")
QDRANT_URL = os.environ.get("QDRANT_URL", "http://127.0.0.1:6333")
QDRANT_IMAGE = os.environ.get("QDRANT_IMAGE", "qdrant/qdrant:latest")
QDRANT_NAME = "m16_qdrant_bench"
DATA_DIR = "/tmp/m16data"
WAL_DIR = "/tmp/m16wal"
QDRANT_STORAGE = "/tmp/m16_qdrant_storage"
TENANTS = ["acme", "globex"]
ACLS = ["public", "private"]
# 3-col AND filter: tenant==acme AND acl==public AND price between 10..60 (inclusive)
F_TENANT = "acme"
F_ACL = "public"
F_PRICE_LO = 10
F_PRICE_HI = 60
LABELS = {"hw": "P2200/CC6.1", "duckdb": "DuckDB-12T", "qdrant": "Qdrant-HNSW-docker"}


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


def http_raw(method, url, raw, timeout=300):
    req = urllib.request.Request(url, data=raw, method=method)
    req.add_header("Content-Type", "application/octet-stream")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read()
        try:
            return resp.status, json.loads(body.decode())
        except Exception:
            return resp.status, {"raw": body[:200]}


def pick_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


def wait_http(url, timeout_s=60):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            req = urllib.request.Request(url, method="GET")
            with urllib.request.urlopen(req, timeout=2) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.3)
    return False


def envelope_fp16_cosine(vecs_f32, price_u32, tenant_u32, acl_u32):
    rows, dim = vecs_f32.shape
    # column desc: vec FP16 cosine + price u32 + tenant dict + acl dict
    cols = [
        {"name": "v", "kind": "vec", "dim": int(dim), "dtype": "FP16", "metric": "cosine",
         "offset": 0, "bytes": rows * dim * 4},
        {"name": "price", "kind": "u32", "offset": rows * dim * 4, "bytes": rows * 4},
        {"name": "tenant", "kind": "dict", "offset": rows * dim * 4 + rows * 4, "bytes": rows * 4,
         "strings": TENANTS},
        {"name": "acl", "kind": "dict", "offset": rows * dim * 4 + rows * 8, "bytes": rows * 4,
         "strings": ACLS},
    ]
    desc = {"rows": int(rows), "columns": cols}
    jb = json.dumps(desc).encode()
    raw = (vecs_f32.astype(np.float32).tobytes()
           + price_u32.astype(np.uint32).tobytes()
           + tenant_u32.astype(np.uint32).tobytes()
           + acl_u32.astype(np.uint32).tobytes())
    return struct.pack("<I", len(jb)) + jb + raw


def gen_data(rows, seed=SEED):
    rng = np.random.default_rng(seed)
    # normalized-ish random vectors; cosine metric means direction matters
    vecs = rng.standard_normal((rows, DIM), dtype=np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    vecs = vecs / norms
    price = rng.integers(0, 100, size=rows, dtype=np.uint32)
    tenant = rng.integers(0, 2, size=rows, dtype=np.uint32)  # 0=acme,1=globex
    acl = rng.integers(0, 2, size=rows, dtype=np.uint32)     # 0=public,1=private
    return vecs, price, tenant, acl


def exact_cosine_topk(vecs, mask, query, k):
    # mask: boolean array True=eligible
    q = query.astype(np.float32)
    qn = np.linalg.norm(q)
    if qn == 0:
        qn = 1.0
    q = q / qn
    scores = (vecs @ q).astype(np.float32)  # cosine since vecs normalized
    scores = np.where(mask, scores, -np.inf)
    if k >= len(scores):
        idx = np.argsort(-scores)
    else:
        idx = np.argpartition(-scores, k)[:k]
        idx = idx[np.argsort(-scores[idx])]
    return [int(i) for i in idx[:k] if np.isfinite(scores[i])]


def recall_at_k(pred_ids, truth_ids, k=K):
    t = set(truth_ids[:k])
    if not t:
        return 1.0
    return len(set(pred_ids[:k]) & t) / float(len(t))


def docker_available():
    try:
        r = subprocess.run(["docker", "ps"], capture_output=True, text=True, timeout=10)
        return r.returncode == 0
    except Exception:
        return False


def qdrant_start():
    # fresh storage
    shutil.rmtree(QDRANT_STORAGE, ignore_errors=True)
    os.makedirs(QDRANT_STORAGE, exist_ok=True)
    # cleanup any old container
    subprocess.run(["docker", "rm", "-f", QDRANT_NAME], capture_output=True, text=True, timeout=30)
    # pull (explicit as requested)
    pr = subprocess.run(["docker", "pull", QDRANT_IMAGE], capture_output=True, text=True, timeout=600)
    if pr.returncode != 0:
        return False, f"pull_failed:{(pr.stderr or pr.stdout).strip()[-200:]}"
    rr = subprocess.run([
        "docker", "run", "-d", "--rm", "--name", QDRANT_NAME,
        "-p", "127.0.0.1:6333:6333",
        "-v", f"{QDRANT_STORAGE}:/qdrant/storage",
        QDRANT_IMAGE,
    ], capture_output=True, text=True, timeout=60)
    if rr.returncode != 0:
        return False, f"run_failed:{(rr.stderr or rr.stdout).strip()[-200:]}"
    if not wait_http(QDRANT_URL + "/collections", timeout_s=60):
        return False, "qdrant_not_ready"
    return True, "started"


def qdrant_stop():
    subprocess.run(["docker", "rm", "-f", QDRANT_NAME], capture_output=True, text=True, timeout=30)


def qdrant_create_collection():
    # create collection
    payload = {
        "vectors": {"size": DIM, "distance": "Cosine"},
        "hnsw_config": {"m": 16, "ef_construct": 100},
        "optimizers_config": {"default_segment_number": 2},
    }
    s, j = http_json("PUT", f"{QDRANT_URL}/collections/m16", payload, timeout=60)
    if s not in (200, 201):
        raise RuntimeError(f"create_collection failed: {s} {j}")
    # payload indexes
    for field, schema in [("tenant", "keyword"), ("acl", "keyword"), ("price", "integer")]:
        s, j = http_json("PUT", f"{QDRANT_URL}/collections/m16/index", {
            "field_name": field, "field_schema": schema
        }, timeout=60)
        if s not in (200, 202):
            raise RuntimeError(f"create_index {field} failed: {s} {j}")
    # wait for indexes (best-effort)
    time.sleep(1)


def qdrant_upsert_batch(points):
    s, j = http_json("PUT", f"{QDRANT_URL}/collections/m16/points?wait=true", {"points": points}, timeout=300)
    if s != 200:
        raise RuntimeError(f"upsert failed: {s} {j}")
    return j


def qdrant_search(query_vec, limit=K, price_lo=F_PRICE_LO, price_hi=F_PRICE_HI):
    payload = {
        "vector": [float(x) for x in query_vec],
        "limit": int(limit),
        "with_payload": False,
        "filter": {
            "must": [
                {"key": "tenant", "match": {"value": F_TENANT}},
                {"key": "acl", "match": {"value": F_ACL}},
                {"key": "price", "range": {"gte": int(price_lo), "lte": int(price_hi)}},
            ]
        },
    }
    s, j = http_json("POST", f"{QDRANT_URL}/collections/m16/points/search", payload, timeout=60)
    if s != 200:
        raise RuntimeError(f"search failed: {s} {j}")
    return j.get("result", [])


def qdrant_count_group(tenant_val, acl_val=F_ACL):
    # exact count for group analogue: WHERE acl=public AND tenant=tenant_val
    payload = {
        "filter": {
            "must": [
                {"key": "tenant", "match": {"value": tenant_val}},
                {"key": "acl", "match": {"value": acl_val}},
            ]
        },
        "exact": True,
    }
    s, j = http_json("POST", f"{QDRANT_URL}/collections/m16/points/count", payload, timeout=120)
    if s != 200:
        raise RuntimeError(f"count failed: {s} {j}")
    return int(j.get("result", {}).get("count", 0))


def mdb_start(data_dir, wal_dir, port):
    shutil.rmtree(data_dir, ignore_errors=True)
    shutil.rmtree(wal_dir, ignore_errors=True)
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(os.path.dirname(wal_dir), exist_ok=True)
    logf = open(os.path.join(data_dir, "daemon.log"), "ab")
    args = [MATRIXDBD_BIN, str(port), "--http", "--data-dir", data_dir, "--wal", wal_dir]
    p = subprocess.Popen(args, stdout=logf, stderr=logf)
    base = f"http://127.0.0.1:{port}"
    deadline = time.time() + 60
    while time.time() < deadline:
        try:
            req = urllib.request.Request(base + "/health", method="GET")
            with urllib.request.urlopen(req, timeout=2) as resp:
                if resp.status == 200:
                    return p, base, logf
        except Exception:
            time.sleep(0.1)
    raise RuntimeError("matrixdb start timeout")


def mdb_stop(p, logf=None):
    try:
        p.send_signal(signal.SIGKILL)
    except Exception:
        pass
    try:
        p.wait(timeout=5)
    except Exception:
        pass
    try:
        if logf:
            logf.close()
    except Exception:
        pass


def mdb_post_json(base, path, payload, timeout=120):
    return http_json("POST", base + path, payload, timeout=timeout)


def mdb_load_raw(base, table, envelope_bytes):
    s, j = http_raw("POST", f"{base}/tables/{table}/load_raw", envelope_bytes, timeout=600)
    if s != 200 or not (isinstance(j, dict) and j.get("ok")):
        raise RuntimeError(f"load_raw failed: {s} {j}")
    return j


def mdb_search(base, table, query, k=K, price_lo=F_PRICE_LO, price_hi=F_PRICE_HI):
    body = {
        "vec": "v",
        "query": [float(x) for x in query],
        "k": int(k),
        "quant": "fp16",
        "cosine": True,
        "filters": [
            {"col": "tenant", "kind": "eq", "value": F_TENANT},
            {"col": "acl", "kind": "eq", "value": F_ACL},
            {"col": "price", "kind": "between", "lo": int(price_lo), "hi": int(price_hi)},
        ],
    }
    s, j = mdb_post_json(base, f"/tables/{table}/vector_search", body, timeout=120)
    if s != 200 or not j.get("ok"):
        raise RuntimeError(f"vector_search failed: {s} {j}")
    return j


def mdb_group_by(base, table):
    # filtered GROUP BY WHERE acl=public GROUP BY tenant
    body = {
        "col": "price",
        "op": "sum",
        "where": {"col": "acl", "kind": "eq", "value": F_ACL},
        "group_by": "tenant",
    }
    s, j = mdb_post_json(base, f"/tables/{table}/aggregate", body, timeout=120)
    if s != 200 or not j.get("ok"):
        raise RuntimeError(f"aggregate failed: {s} {j}")
    return j


def mdb_insert(base, table, vec, price, tenant, acl):
    body = {
        "vec": [float(x) for x in vec],
        "price": int(price),
        "tenant": TENANTS[int(tenant)],
        "acl": ACLS[int(acl)],
    }
    s, j = mdb_post_json(base, f"/tables/{table}/insert", body, timeout=60)
    if s != 200 or not j.get("ok"):
        raise RuntimeError(f"insert failed: {s} {j}")
    return j


def mdb_delete(base, table, row):
    s, j = mdb_post_json(base, f"/tables/{table}/delete", {"row": int(row)}, timeout=60)
    if s != 200 or not j.get("ok"):
        raise RuntimeError(f"delete failed: {s} {j}")
    return j


def main():
    t0_all = time.perf_counter()
    summary = {
        "ok": False, "seed": SEED, "rows": ROWS, "dim": DIM, "k": K, "nq": NQ,
        "labels": LABELS, "filter": {"tenant": F_TENANT, "acl": F_ACL, "price_lo": F_PRICE_LO, "price_hi": F_PRICE_HI},
        "mutations": {"insert": INSERT_N, "delete": DELETE_N},
    }
    log(f"M16_START seed={SEED} rows={ROWS} dim={DIM} k={K} nq={NQ}")
    log(f"M16_LABELS hw={LABELS['hw']} duckdb={LABELS['duckdb']} qdrant={LABELS['qdrant']}")

    # Docker / Qdrant availability
    qdrant_ok = docker_available()
    if not qdrant_ok:
        log("QDRANT_SKIPPED_TRANSPARENT reason=docker_ps_unreachable")
    summary["qdrant_available"] = qdrant_ok

    # Data
    t0 = time.perf_counter()
    vecs, price, tenant, acl = gen_data(ROWS, SEED)
    gen_s = time.perf_counter() - t0
    summary["gen_s"] = gen_s
    log(f"M16_DATA_GEN_OK rows={ROWS} gen_s={gen_s:.3f}")

    # Queries (seed 6), pick from normalized vecs
    rq = np.random.default_rng(6)
    q_idx = rq.choice(ROWS, size=NQ, replace=False)
    queries = [vecs[int(i)].copy() for i in q_idx]
    summary["query_ids"] = [int(i) for i in q_idx]

    # Base filter mask for ground truth (post-mutation we will extend)
    tenant_id = 0 if F_TENANT == "acme" else 1
    acl_id = 0 if F_ACL == "public" else 1
    base_mask = (tenant == tenant_id) & (acl == acl_id) & (price >= F_PRICE_LO) & (price <= F_PRICE_HI)

    # --- MatrixDB ---
    mdb = {"ok": False}
    port = pick_port()
    base = f"http://127.0.0.1:{port}"
    p = logf = None
    try:
        p, base, logf = mdb_start(DATA_DIR, WAL_DIR, port)
        log(f"M16_MATRIXDB_START_OK port={port} bin={MATRIXDBD_BIN}")

        # load
        env = envelope_fp16_cosine(vecs, price, tenant, acl)
        t0 = time.perf_counter()
        lr = mdb_load_raw(base, "m16", env)
        load_s = time.perf_counter() - t0
        mdb["load_s"] = load_s
        mdb["load_resp"] = lr
        log(f"M16_MATRIXDB_LOAD_OK rows={ROWS} load_s={load_s:.3f}")

        # live insert 200 rows (q-aligned as instructed)
        inserted_ids = []
        inserted_vecs = []
        t0 = time.perf_counter()
        for i in range(INSERT_N):
            q = queries[i % len(queries)]
            base_v = vecs[i % ROWS]
            v = base_v + 0.1 * q
            n = float(np.linalg.norm(v)); v = v / (n if n > 0 else 1.0)
            ins_price = 1  # as instructed
            ins_tenant = 0  # acme
            ins_acl = 0     # public
            r = mdb_insert(base, "m16", v, ins_price, ins_tenant, ins_acl)
            # server may return row id; fallback to expected append position
            rid = r.get("row", r.get("id", ROWS + i))
            inserted_ids.append(int(rid))
            inserted_vecs.append((v.astype(np.float32), np.uint32(ins_price), np.uint32(ins_tenant), np.uint32(ins_acl)))
        insert_s = time.perf_counter() - t0
        mdb["insert_200_s"] = insert_s
        log(f"M16_MATRIXDB_INSERT_OK n={INSERT_N} insert_s={insert_s:.3f}")

        # delete 100 rows (first 100 inserted ids)
        delete_ids = inserted_ids[:DELETE_N]
        t0 = time.perf_counter()
        for rid in delete_ids:
            mdb_delete(base, "m16", rid)
        delete_s = time.perf_counter() - t0
        mdb["delete_100_s"] = delete_s
        log(f"M16_MATRIXDB_DELETE_OK n={DELETE_N} delete_s={delete_s:.3f}")

        # build live mask + full vectors for exact truth
        total_rows = ROWS + len(inserted_ids)
        live_mask = np.zeros(total_rows, dtype=bool)
        live_mask[:ROWS] = True
        for off, rid in enumerate(inserted_ids):
            if rid < total_rows:
                live_mask[rid] = True
        for rid in delete_ids:
            if rid < total_rows:
                live_mask[rid] = False
        # extend columns for truth
        all_vecs = np.vstack([vecs, np.stack([v for v, _, _, _ in inserted_vecs]).astype(np.float32)])
        all_price = np.concatenate([price, np.array([p_ for _, p_, _, _ in inserted_vecs], dtype=np.uint32)])
        all_tenant = np.concatenate([tenant, np.array([t_ for _, _, t_, _ in inserted_vecs], dtype=np.uint32)])
        all_acl = np.concatenate([acl, np.array([a_ for _, _, _, a_ in inserted_vecs], dtype=np.uint32)])
        truth_mask = live_mask & (all_tenant == tenant_id) & (all_acl == acl_id) & (all_price >= F_PRICE_LO) & (all_price <= F_PRICE_HI)
        summary["truth_match_count"] = int(truth_mask.sum())

        # 5x timed filtered top-10 searches + recall
        lats = []
        recalls = []
        last_ids = None
        for qi, q in enumerate(queries):
            t0 = time.perf_counter()
            res = mdb_search(base, "m16", q, k=K, price_lo=F_PRICE_LO, price_hi=F_PRICE_HI)
            lat_ms = (time.perf_counter() - t0) * 1000.0
            lats.append(lat_ms)
            pred_ids = [int(x) for x in res.get("ids", [])]
            truth_ids = exact_cosine_topk(all_vecs, truth_mask, q, K)
            rec = recall_at_k(pred_ids, truth_ids, K)
            recalls.append(rec)
            last_ids = pred_ids
            log(f"M16_MATRIXDB_QUERY_OK qi={qi} lat_ms={lat_ms:.3f} recall_at_10={rec:.3f} pred={pred_ids[:3]} truth={truth_ids[:3]}")
        mdb["search_lat_ms"] = lats
        mdb["search_lat_ms_p50"] = float(np.median(lats))
        mdb["search_lat_ms_mean"] = float(np.mean(lats))
        mdb["recall_at_10_mean"] = float(np.mean(recalls))
        mdb["recall_at_10_min"] = float(np.min(recalls))

        # filtered GROUP BY WHERE acl=public GROUP BY tenant
        t0 = time.perf_counter()
        gb = mdb_group_by(base, "m16")
        gb_ms = (time.perf_counter() - t0) * 1000.0
        mdb["groupby_ms"] = gb_ms
        mdb["groupby_resp"] = gb
        # parse groups -> {tenant_name: sum}
        mdb_groups = {}
        for g in gb.get("groups", []):
            gid = int(g.get("id", -1))
            name = TENANTS[gid] if 0 <= gid < len(TENANTS) else str(gid)
            mdb_groups[name] = int(g.get("value", 0))
        mdb["groupby_sums"] = mdb_groups
        log(f"M16_MATRIXDB_GROUPBY_OK ms={gb_ms:.3f} sums={mdb_groups}")
        mdb["ok"] = True
    except Exception as e:
        mdb["error"] = str(e)
        log(f"M16_MATRIXDB_FAIL_TRANSPARENT err={e}")
    finally:
        if p is not None:
            mdb_stop(p, logf)
    summary["matrixdb"] = mdb

    # --- Qdrant (docker) ---
    qdr = {"ok": False, "skipped": not qdrant_ok}
    if not qdrant_ok:
        qdr["reason"] = "docker_ps_unreachable"
    else:
        try:
            ok, msg = qdrant_start()
            if not ok:
                qdr["skipped"] = True
                qdr["reason"] = msg
                log(f"QDRANT_SKIPPED_TRANSPARENT reason={msg}")
            else:
                log(f"M16_QDRANT_START_OK msg={msg}")
                t0 = time.perf_counter()
                qdrant_create_collection()
                qdr["create_s"] = time.perf_counter() - t0
                log(f"M16_QDRANT_COLLECTION_OK create_s={qdr['create_s']:.3f}")

                # upsert 5000/batch
                batch = 5000
                t0 = time.perf_counter()
                sent = 0
                for start in range(0, ROWS, batch):
                    end = min(start + batch, ROWS)
                    points = []
                    for i in range(start, end):
                        points.append({
                            "id": int(i),
                            "vector": [float(x) for x in vecs[i]],
                            "payload": {
                                "tenant": TENANTS[int(tenant[i])],
                                "acl": ACLS[int(acl[i])],
                                "price": int(price[i]),
                            },
                        })
                    qdrant_upsert_batch(points)
                    sent += (end - start)
                    if sent % 100000 == 0 or end == ROWS:
                        log(f"M16_QDRANT_UPSERT_PROGRESS sent={sent}/{ROWS}")
                upsert_s = time.perf_counter() - t0
                qdr["upsert_s"] = upsert_s
                qdr["upsert_points"] = ROWS
                log(f"M16_QDRANT_UPSERT_OK points={ROWS} upsert_s={upsert_s:.3f}")

                # insert same 200 rows into qdrant for parity with MatrixDB mutations
                ins_points = []
                for off, (v, pr, tn, ac) in enumerate(inserted_vecs if mdb.get("ok") else []):
                    ins_points.append({
                        "id": int(ROWS + off),
                        "vector": [float(x) for x in v],
                        "payload": {"tenant": TENANTS[int(tn)], "acl": ACLS[int(ac)], "price": int(pr)},
                    })
                if ins_points:
                    qdrant_upsert_batch(ins_points)
                # delete same 100 ids
                if mdb.get("ok") and delete_ids:
                    try:
                        s, j = http_json("POST", f"{QDRANT_URL}/collections/m16/points/delete?wait=true",
                                         {"points": [int(x) for x in delete_ids]}, timeout=120)
                        qdr["delete_status"] = s
                    except Exception as de:
                        qdr["delete_error"] = str(de)
                qdr["mutations_applied"] = bool(mdb.get("ok"))

                # 5x timed filtered search + recall
                qlats = []
                qrecalls = []
                for qi, q in enumerate(queries):
                    t0 = time.perf_counter()
                    res = qdrant_search(q, limit=K, price_lo=F_PRICE_LO, price_hi=F_PRICE_HI)
                    lat_ms = (time.perf_counter() - t0) * 1000.0
                    qlats.append(lat_ms)
                    pred_ids = [int(r["id"]) for r in res]
                    if mdb.get("ok"):
                        truth_ids = exact_cosine_topk(all_vecs, truth_mask, q, K)
                        rec = recall_at_k(pred_ids, truth_ids, K)
                    else:
                        # fallback truth on base data only
                        truth_ids = exact_cosine_topk(vecs, base_mask, q, K)
                        rec = recall_at_k(pred_ids, truth_ids, K)
                    qrecalls.append(rec)
                    log(f"M16_QDRANT_QUERY_OK qi={qi} lat_ms={lat_ms:.3f} recall_at_10={rec:.3f} pred={pred_ids[:3]} truth={truth_ids[:3]}")
                qdr["search_lat_ms"] = qlats
                qdr["search_lat_ms_p50"] = float(np.median(qlats))
                qdr["search_lat_ms_mean"] = float(np.mean(qlats))
                qdr["recall_at_10_mean"] = float(np.mean(qrecalls))
                qdr["recall_at_10_min"] = float(np.min(qrecalls))

                # GROUP BY analogue: count-per-group (2 groups) for acl=public, timed
                # Note: this is an exact count analogue (not Qdrant facet aggregation of SUM(price));
                # Qdrant has no native SUM(price) GROUP BY in this API path. Transparent approximation.
                t0 = time.perf_counter()
                counts = {}
                for tn in TENANTS:
                    counts[tn] = qdrant_count_group(tn, acl_val=F_ACL)
                gb_ms = (time.perf_counter() - t0) * 1000.0
                qdr["groupby_analogue_ms"] = gb_ms
                qdr["groupby_analogue_counts"] = counts
                qdr["groupby_analogue_note"] = "count-per-group (exact count) via /points/count; Qdrant has no native SUM(price) GROUP BY here - analogue only, not SUM parity"
                log(f"M16_QDRANT_GROUPBY_ANALOGUE_OK ms={gb_ms:.3f} counts={counts} note=count-per-group-not-sum")
                qdr["ok"] = True
        except Exception as e:
            qdr["error"] = str(e)
            log(f"QDRANT_FAIL_TRANSPARENT err={e}")
        finally:
            try:
                qdrant_stop()
            except Exception:
                pass
    summary["qdrant"] = qdr


    # --- DuckDB (12T) ---
    ddb = {"ok": False}
    try:
        con = duckdb.connect()
        con.execute("PRAGMA threads=12")
        # load in-memory columns (prefer pyarrow if present; fallback to chunked insert)
        loaded = False
        try:
            import pyarrow as pa
            tbl = pa.table({
                "price": pa.array(price.astype(np.uint32), type=pa.uint32()),
                "tenant": pa.array(tenant.astype(np.uint32), type=pa.uint32()),
                "acl": pa.array(acl.astype(np.uint32), type=pa.uint32()),
            })
            con.register("src_tbl", tbl)
            con.execute("CREATE TABLE t AS SELECT * FROM src_tbl")
            loaded = True
            ddb["load_mode"] = "pyarrow"
        except Exception as e_pa:
            ddb["pyarrow_fallback"] = str(e_pa)
            con.execute("CREATE TABLE t(price UINTEGER, tenant UINTEGER, acl UINTEGER)")
            chunk = 100000
            for start in range(0, ROWS, chunk):
                end = min(start + chunk, ROWS)
                # use duckdb's numpy support via temporary view
                pch = price[start:end].astype(np.uint32)
                tch = tenant[start:end].astype(np.uint32)
                ach = acl[start:end].astype(np.uint32)
                con.execute("INSERT INTO t SELECT * FROM (SELECT unnest(?::UINTEGER[]) AS price, unnest(?::UINTEGER[]) AS tenant, unnest(?::UINTEGER[]) AS acl)",
                            [pch.tolist(), tch.tolist(), ach.tolist()])
            loaded = True
            ddb["load_mode"] = "chunked_unnest"
        if not loaded:
            raise RuntimeError("duckdb load failed")

        # timed filtered GROUP BY WHERE acl=public(0) GROUP BY tenant
        t0 = time.perf_counter()
        rows_res = con.execute("SELECT tenant, SUM(price) AS s FROM t WHERE acl=0 GROUP BY tenant ORDER BY tenant").fetchall()
        gb_ms = (time.perf_counter() - t0) * 1000.0
        duck_groups = {}
        for tn, s in rows_res:
            name = TENANTS[int(tn)] if 0 <= int(tn) < len(TENANTS) else str(int(tn))
            duck_groups[name] = int(s)
        ddb["groupby_ms"] = gb_ms
        ddb["groupby_sums"] = duck_groups
        log(f"M16_DUCKDB_GROUPBY_OK ms={gb_ms:.3f} sums={duck_groups} threads=12")

        # parity check vs MatrixDB sums
        mdb_groups = mdb.get("groupby_sums")
        if mdb_groups is None:
            ddb["parity"] = "SKIPPED_NO_MATRIXDB"
            log("M16_DUCK_PARITY_SKIPPED reason=no_matrixdb_sums")
        else:
            parity = (duck_groups == mdb_groups)
            ddb["parity"] = "OK" if parity else "FAIL"
            ddb["matrixdb_sums"] = mdb_groups
            if parity:
                log(f"M16_DUCK_PARITY_OK sums={duck_groups}")
            else:
                log(f"M16_DUCK_PARITY_FAIL duck={duck_groups} matrixdb={mdb_groups}")

        # vector top-10: DuckDB is not a vector engine - disclose ground truth via numpy
        ddb["vector_top10_note"] = "DuckDB not a vector engine; vector top-10 ground truth computed via brute-force numpy cosine (disclosed)."
        log("M16_DUCKDB_VECTOR_NOTE brute_force_numpy_ground_truth (DuckDB not a vector engine)")
        con.close()
        ddb["ok"] = True
    except Exception as e:
        ddb["error"] = str(e)
        log(f"M16_DUCKDB_FAIL_TRANSPARENT err={e}")
    summary["duckdb"] = ddb

    # --- Summary ---
    summary["total_s"] = time.perf_counter() - t0_all
    summary["ok"] = bool(mdb.get("ok"))  # MatrixDB is the primary system under test
    out_path = "/tmp/m16_summary.json"
    try:
        with open(out_path, "w") as f:
            json.dump(summary, f, indent=2)
        log(f"M16_SUMMARY_WRITTEN path={out_path}")
    except Exception as e:
        log(f"M16_SUMMARY_WRITE_FAIL err={e}")

    # M16_OK lines (measured)
    log(f"M16_OK matrixdb={mdb.get('ok')} qdrant={qdr.get('ok')} qdrant_skipped={qdr.get('skipped')} duckdb={ddb.get('ok')}")
    if mdb.get("ok"):
        log(f"M16_OK_MATRIXDB load_s={mdb['load_s']:.3f} search_p50_ms={mdb['search_lat_ms_p50']:.3f} recall10_mean={mdb['recall_at_10_mean']:.3f} groupby_ms={mdb['groupby_ms']:.3f}")
    if qdr.get("ok"):
        log(f"M16_OK_QDRANT upsert_s={qdr['upsert_s']:.3f} search_p50_ms={qdr['search_lat_ms_p50']:.3f} recall10_mean={qdr['recall_at_10_mean']:.3f} groupby_analogue_ms={qdr['groupby_analogue_ms']:.3f}")
    if ddb.get("ok"):
        log(f"M16_OK_DUCKDB groupby_ms={ddb['groupby_ms']:.3f} parity={ddb.get('parity')}")
    log("M16_DONE")


if __name__ == "__main__":
    main()
