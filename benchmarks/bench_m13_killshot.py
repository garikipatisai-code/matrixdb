#!/usr/bin/env python3
"""M13 killshot benchmark (no commit).

Single reproducible harness comparing three retrieval/analytics stacks on one
unified HTAP workload:
  - MatrixDB  : fp16-primary GPU vector search + dict-filtered top-K + GROUP BY
  - Qdrant    : :memory: with payload indexes, Dot distance, filtered search
  - DuckDB    : array_dot_product scoring over FLOAT[128] + SQL GROUP BY

Workload (N rows, dim=128):
  P1  mutations   : 1000 upserts (acl flip + new price), incl. revoke top-2
  P2  AND top-K   : tenant==acme AND acl==public AND price<=150, K=10
  P3  GROUP BY    : SUM(price) GROUP BY tenant
                    (MatrixDB filtered variant N/A: M12 where==agg-col only)
                    DuckDB: filtered + unfiltered (apples-to-apples)

Recall@10 = |top10 ∩ numpy_exact_top10| / 10 (numpy on post-mutation fp32 data).

Run:
  /tmp/opencode/m13/venv/bin/python benchmarks/bench_m13_killshot.py --smoke
  /tmp/opencode/m13/venv/bin/python benchmarks/bench_m13_killshot.py --rows 1000000

Free-only. No secrets. No production code touched.
"""
import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

# venv site-packages (system python is PEP-668 managed)
for _sp in ("/tmp/opencode/m13/venv/lib/python3.14/site-packages",):
    if _sp not in sys.path:
        sys.path.insert(0, _sp)

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import duckdb
import qdrant_client as _qdrant_client_mod
from qdrant_client import QdrantClient, models
from matrixdb import MatrixDBClient

PORT = 18085
BIN = os.environ.get("MATRIXDBD_BIN", "/tmp/opencode/m12/matrixdbd_cuda")
BASE = f"http://127.0.0.1:{PORT}"
# D1 hardening: unpredictable per-run output dir (0700 default); no auto-cleanup
# so results survive. All artifacts land under OUTDIR.
OUTDIR = tempfile.mkdtemp(prefix="m13_")
DLOG = os.path.join(OUTDIR, "d.log")
WAL = os.path.join(OUTDIR, "wal")
PQ_PATH = os.path.join(OUTDIR, "data.parquet")
RESULTS = os.path.join(OUTDIR, "results.json")
DIM = 128
K = 10
N_MUT = 1000
TABLE = "m13"
THREADS = 12
QUANT = "fp16"
WAL_ENABLED = True


def git_rev_short():
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True, timeout=5)
        if r.returncode == 0:
            return r.stdout.strip() or "unknown"
    except Exception:
        pass
    return "unknown"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- #
# stats helpers
# --------------------------------------------------------------------------- #
def pct(v, p):
    if not v:
        return 0.0
    s = sorted(v)
    k = (p / 100.0) * (len(s) - 1)
    lo = int(k)
    hi = min(len(s) - 1, lo + 1)
    f = k - lo
    return s[lo] * (1 - f) + s[hi] * f


def median(v):
    return pct(v, 50)


def bench(fn, warmup, runs):
    """Call fn() warmup+runs times; return timing stats + last return value."""
    for _ in range(warmup):
        fn()
    times = []
    ret = None
    for _ in range(runs):
        t0 = time.perf_counter()
        ret = fn()
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000.0)
    return {
        "median_ms": median(times),
        "p99_ms": pct(times, 99),
        "times": times,
        "ret": ret,
    }


# --------------------------------------------------------------------------- #
# dataset
# --------------------------------------------------------------------------- #
def build_dataset(N):
    """Deterministic dataset + top-1 row selection. Returns dict of arrays."""
    np.random.seed(42)
    vec = np.random.rand(N, DIM).astype(np.float32)

    tenant = np.array(["acme"] * N, dtype=object)
    tenant[::7] = "globex"                       # every 7th -> globex
    acl = np.array(["public"] * N, dtype=object)
    acl[::5] = "private"                         # every 5th -> private
    price = (np.arange(N) % 1000).astype(np.uint32)

    # top-1 row selection: rows 5..9 -> acme/public/price=i ; query = vec[5]
    for i in range(5, 10):
        tenant[i] = "acme"
        acl[i] = "public"
        price[i] = i
    query = vec[5].copy()

    return {
        "vec": vec,
        "tenant": tenant,
        "acl": acl,
        "price": price,
        "query": query,
    }


def filter_mask(tenant, acl, price):
    # ~10%: 6/7*4/5*0.15
    return (tenant == "acme") & (acl == "public") & (price <= 150)


def numpy_topk(vec, query, mask, k):
    """Exact fp32 dot top-k over masked rows; ties broken by row asc."""
    scores = vec @ query
    idx = np.nonzero(mask)[0]
    order = sorted(idx.tolist(), key=lambda i: (-float(scores[i]), i))
    return order[:k], scores


def build_mutations(ds, top2_pre):
    """1000 mutations (row, new_acl, new_price); force top-2 -> private."""
    N = len(ds["price"])
    rng = np.random.default_rng(11)
    rows = rng.integers(0, N, size=N_MUT)
    muts = []
    for r in rows:
        r = int(r)
        new_acl = "private" if ds["acl"][r] == "public" else "public"
        new_price = int(rng.integers(0, 1000))
        muts.append((r, new_acl, new_price))
    # CRITICAL: guarantee top-2 pre-mutation rows are revoked (acl -> private)
    forced = set()
    for j, r in enumerate(top2_pre[:2]):
        forced.add(r)
        muts[j] = (r, "private", muts[j][2])
    # if a top-2 row was not in the random set at all, it is now in muts[0/1]
    return muts


def apply_mutations(ds, muts):
    """Return post-mutation copies of tenant/acl/price (numpy truth)."""
    acl = ds["acl"].copy()
    price = ds["price"].copy()
    for r, new_acl, new_price in muts:
        acl[r] = new_acl
        price[r] = new_price
    return acl, price


# --------------------------------------------------------------------------- #
# dict code mapping (identical to SDK load_parquet first-appearance order)
# --------------------------------------------------------------------------- #
def dict_codes(values):
    index = {}
    strings = []
    codes = np.empty(len(values), dtype=np.uint32)
    for i, v in enumerate(values):
        c = index.get(v)
        if c is None:
            c = len(strings)
            index[v] = c
            strings.append(v)
        codes[i] = c
    return codes, strings


# --------------------------------------------------------------------------- #
# MatrixDB daemon
# --------------------------------------------------------------------------- #
def kill_stale():
    try:
        subprocess.run(["fuser", "-k", f"{PORT}/tcp"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       timeout=5)
    except Exception:
        pass
    time.sleep(0.3)


def start_daemon():
    os.makedirs(os.path.dirname(DLOG), exist_ok=True)
    logf = open(DLOG, "wb")
    p = subprocess.Popen([BIN, str(PORT), "--http", "--wal", WAL],
                         stdout=logf, stderr=logf)
    p._logf = logf
    return p


def wait_health():
    for _ in range(150):
        try:
            with urllib.request.urlopen(BASE + "/health", timeout=1) as r:
                if r.status == 200:
                    return json.loads(r.read().decode())
        except Exception:
            pass
        time.sleep(0.1)
    return None


# --------------------------------------------------------------------------- #
# parquet writer (for MatrixDB load_parquet)
# --------------------------------------------------------------------------- #
def write_parquet(ds, path):
    vec_list = [[float(x) for x in row] for row in ds["vec"]]
    table = pa.table({
        "vector": pa.array(vec_list, type=pa.list_(pa.float32())),
        "price": pa.array(ds["price"].tolist(), type=pa.uint32()),
        "tenant": pa.array(ds["tenant"].tolist(), type=pa.string()),
        "acl": pa.array(ds["acl"].tolist(), type=pa.string()),
    })
    pq.write_table(table, path)


# --------------------------------------------------------------------------- #
# engine drivers: each returns an object with .p1/.p2/.p3 bench dicts
# --------------------------------------------------------------------------- #
def run_matrixdb(ds, muts, post_acl, post_price, warmup, runs):
    # P1 transports differ: MDB 2×HTTP/row, Qdrant 1 in-process call/row,
    # DuckDB 1 txn; P1 = client API cost (not apples-to-apples transport).
    client = MatrixDBClient(BASE)
    client.load_parquet(TABLE, PQ_PATH, vector="vector", dim=DIM,
                        meta=["price"], dicts=["tenant", "acl"], quant=QUANT)
    _, tenant_strings = dict_codes(ds["tenant"])

    def p1():
        # 2 HTTP calls per mutation (acl + price) = 2×HTTP/row.
        for r, new_acl, new_price in muts:
            client.upsert(TABLE, "acl", r, new_acl)
            client.upsert(TABLE, "price", r, new_price)

    filters = [
        {"col": "tenant", "kind": "eq", "value": "acme"},
        {"col": "acl", "kind": "eq", "value": "public"},
        {"col": "price", "kind": "le", "value": 150},
    ]

    def p2():
        return client.vector_search(TABLE, ds["query"].tolist(), k=K,
                                    filters=filters, quant="fp16")["ids"]

    # P3: M12 where must equal aggregate column -> filtered GROUP BY N/A.
    # Honest fallback: unfiltered GROUP BY tenant SUM(price), exact parity.
    def p3():
        return client.aggregate(TABLE, "price", op="sum", group_by="tenant")["groups"]

    return {
        "p1": bench(p1, warmup, runs),
        "p2": bench(p2, warmup, runs),
        "p3": bench(p3, warmup, runs),
        "tenant_strings": tenant_strings,
    }


def run_qdrant(ds, muts, post_acl, post_price, warmup, runs):
    client = QdrantClient(":memory:")
    client.create_collection(
        TABLE,
        vectors_config=models.VectorParams(size=DIM, distance=models.Distance.DOT),
    )
    for field, schema in (("tenant", models.PayloadSchemaType.KEYWORD),
                          ("acl", models.PayloadSchemaType.KEYWORD),
                          ("price", models.PayloadSchemaType.INTEGER)):
        client.create_payload_index(TABLE, field_name=field, field_schema=schema)

    vec = ds["vec"]
    B = 1000
    for s in range(0, len(vec), B):
        pts = [
            models.PointStruct(
                id=i,
                vector=vec[i].tolist(),
                payload={"tenant": str(ds["tenant"][i]),
                         "acl": str(ds["acl"][i]),
                         "price": int(ds["price"][i])},
            )
            for i in range(s, min(s + B, len(vec)))
        ]
        client.upsert(TABLE, points=pts)

    def p1():
        # 1 in-process call/row.
        for r, new_acl, new_price in muts:
            client.set_payload(TABLE, payload={"acl": new_acl, "price": new_price},
                               points=[r])

    qfilter = models.Filter(must=[
        models.FieldCondition(key="tenant", match=models.MatchValue(value="acme")),
        models.FieldCondition(key="acl", match=models.MatchValue(value="public")),
        models.FieldCondition(key="price", range=models.Range(lte=150)),
    ])

    def p2():
        res = client.query_points(TABLE, query=ds["query"].tolist(),
                                  limit=K, query_filter=qfilter,
                                  with_payload=False)
        return [pt.id for pt in res.points]

    try:
        hnsw_config = str(client.get_collection(TABLE).config)
    except Exception:
        hnsw_config = "unknown"
    return {"p1": bench(p1, warmup, runs), "p2": bench(p2, warmup, runs),
            "p3": None, "hnsw_config": hnsw_config}


def run_duckdb(ds, muts, post_acl, post_price, warmup, runs):
    con = duckdb.connect(":memory:")
    con.execute(f"SET threads TO {THREADS}")
    con.execute("CREATE TABLE t(id INTEGER, v FLOAT[128], tenant VARCHAR, "
                "acl VARCHAR, price INTEGER)")
    rows = [
        (i, [float(x) for x in ds["vec"][i]], str(ds["tenant"][i]),
         str(ds["acl"][i]), int(ds["price"][i]))
        for i in range(len(ds["price"]))
    ]
    con.executemany("INSERT INTO t VALUES (?,?,?,?,?)", rows)

    def p1():
        # single txn (1 txn / P1 batch), not apples-to-apples with per-row HTTP/in-process
        con.execute("BEGIN")
        con.executemany("UPDATE t SET acl=?, price=? WHERE id=?",
                        [(a, p, r) for r, a, p in muts])
        con.execute("COMMIT")

    def p2():
        q = ("SELECT id, array_dot_product(v, ?::FLOAT[128]) AS s FROM t "
             "WHERE tenant='acme' AND acl='public' AND price<=150 "
             "ORDER BY s DESC, id ASC LIMIT 10")
        return [r[0] for r in con.execute(q, [ds["query"].tolist()]).fetchall()]

    def p3():
        q = ("SELECT tenant, SUM(price) FROM t "
             "WHERE tenant='acme' AND acl='public' AND price<=150 GROUP BY tenant")
        return con.execute(q).fetchall()

    def p3_unfiltered():
        q = "SELECT tenant, SUM(price) FROM t GROUP BY tenant"
        return con.execute(q).fetchall()

    return {"p1": bench(p1, warmup, runs), "p2": bench(p2, warmup, runs),
            "p3": bench(p3, warmup, runs),
            "p3_unfiltered": bench(p3_unfiltered, warmup, runs)}


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def fmt(x):
    return f"{x:.3f} ms"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--rows", type=int, default=100_000)
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=2)
    args = ap.parse_args()

    N = 100_000 if args.smoke else args.rows
    runs = 1 if args.smoke else args.runs
    warmup = 0 if args.smoke else args.warmup

    git_rev = git_rev_short()
    mdb_sha = sha256_file(BIN) if os.path.exists(BIN) else "MISSING"
    try:
        qdrant_ver = _qdrant_client_mod.__version__
    except Exception:
        try:
            from importlib.metadata import version as _pkg_version
            qdrant_ver = _pkg_version("qdrant-client")
        except Exception:
            qdrant_ver = "unknown"
    print(f"OUTDIR={OUTDIR}")
    print(f"MATRIXDBD_BIN={BIN}")
    print(f"matrixdb_binary_sha256={mdb_sha}")
    print(f"provenance git={git_rev} bin_sha256={mdb_sha[:16] if mdb_sha != 'MISSING' else 'MISSING'} "
          f"duckdb={duckdb.__version__} qdrant_client={qdrant_ver} "
          f"quant={QUANT} threads={THREADS} wal={WAL_ENABLED}")
    print(f"M13 killshot | duckdb={duckdb.__version__} | N={N} dim={DIM} "
          f"K={K} muts={N_MUT} runs={runs} warmup={warmup} smoke={args.smoke}")

    ds = build_dataset(N)
    pre_ids, _ = numpy_topk(ds["vec"], ds["query"],
                            filter_mask(ds["tenant"], ds["acl"], ds["price"]), K)
    top2_pre = pre_ids[:2]
    muts = build_mutations(ds, top2_pre)
    post_acl, post_price = apply_mutations(ds, muts)

    mask = filter_mask(ds["tenant"], post_acl, post_price)
    sel = float(mask.sum()) / N
    print(f"selectivity (post-mutation)={sel:.4f} ({int(mask.sum())}/{N})  "
          f"top2_pre={top2_pre}")

    numpy_ids, _ = numpy_topk(ds["vec"], ds["query"], mask, K)
    numpy_set = set(numpy_ids)
    print(f"numpy exact top{K}={numpy_ids}")

    # ---- MatrixDB ----
    kill_stale()
    subprocess.run(["rm", "-rf", WAL], check=False)
    write_parquet(ds, PQ_PATH)
    proc = start_daemon()
    mdb = None
    try:
        h = wait_health()
        if h is None:
            print("FATAL: matrixdb health never 200; see", DLOG)
            return 1
        print(f"matrixdb health={json.dumps(h)}")
        mdb = run_matrixdb(ds, muts, post_acl, post_price, warmup, runs)
    finally:
        try:
            proc.terminate()
            proc.wait(timeout=5)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        try:
            proc._logf.close()
        except Exception:
            pass

    qdr = run_qdrant(ds, muts, post_acl, post_price, warmup, runs)
    ddb = run_duckdb(ds, muts, post_acl, post_price, warmup, runs)

    # ---- recall ----
    def recall(ids):
        if not ids:
            return 0.0
        return len(set(ids) & numpy_set) / float(K)

    mdb_rec = recall(mdb["p2"]["ret"])
    qdr_rec = recall(qdr["p2"]["ret"])
    ddb_rec = recall(ddb["p2"]["ret"])

    # ---- P3 parity ----
    # MatrixDB: unfiltered GROUP BY tenant (filtered variant N/A in M12 API).
    # Explicit sorted (id,value) parity vs numpy codes first-seen order.
    _, tenant_strings = dict_codes(ds["tenant"])
    mdb_groups_sorted = sorted((int(g["id"]), int(g["value"])) for g in mdb["p3"]["ret"])
    code_of = {name: i for i, name in enumerate(tenant_strings)}  # first-seen order
    np_unfiltered_by_code = {}
    for t, p in zip(ds["tenant"], post_price):
        c = code_of[t]
        np_unfiltered_by_code[c] = np_unfiltered_by_code.get(c, 0) + int(p)
    np_unfiltered_sorted = sorted(np_unfiltered_by_code.items())
    mdb_p3_ok = mdb_groups_sorted == np_unfiltered_sorted
    # Name-keyed views for readability / DuckDB parity.
    mdb_groups = {tenant_strings[i]: v for i, v in mdb_groups_sorted}
    np_unfiltered = {tenant_strings[i]: v for i, v in np_unfiltered_sorted}

    # DuckDB: filtered GROUP BY tenant (only acme survives the filter).
    ddb_rows = {r[0]: int(r[1]) for r in ddb["p3"]["ret"]}
    np_filtered = {}
    for t, p in zip(ds["tenant"][mask], post_price[mask]):
        np_filtered[t] = np_filtered.get(t, 0) + int(p)
    ddb_p3_ok = ddb_rows == np_filtered

    # DuckDB unfiltered GROUP BY tenant (apples-to-apples vs MatrixDB unfiltered).
    ddbu_rows = {r[0]: int(r[1]) for r in ddb["p3_unfiltered"]["ret"]}
    ddbu_p3_ok = ddbu_rows == np_unfiltered

    # ---- report ----
    print()
    print("=== RESULTS (median / p99 over %d runs, %d warmup) ===" % (runs, warmup))
    hdr = (f"{'phase':<26} {'engine':<10} {'metric':<12} "
           f"{'median':>11} {'p99':>11} {'recall@10':>10}")
    print(hdr)
    print("-" * len(hdr))

    def row(phase, eng, metric, d, rec="  -  "):
        if d is None:
            print(f"{phase:<26} {eng:<10} {metric:<12} {'N/A':>11} {'N/A':>11} {rec:>10}")
            return
        rs = f"{rec:.2f}" if isinstance(rec, float) else rec
        print(f"{phase:<26} {eng:<10} {metric:<12} "
              f"{fmt(d['median_ms']):>11} {fmt(d['p99_ms']):>11} {rs:>10}")

    for eng, r in (("MatrixDB", mdb), ("Qdrant", qdr), ("DuckDB", ddb)):
        row("P1 mutations", eng, "write", r["p1"])
    for eng, r, rec in (("MatrixDB", mdb, mdb_rec), ("Qdrant", qdr, qdr_rec),
                        ("DuckDB", ddb, ddb_rec)):
        row("P2 AND top-K", eng, "search", r["p2"], rec)
    row("P3 GROUP BY (unfiltered)", "MatrixDB", "scan", mdb["p3"])  # unfiltered
    row("P3 GROUP BY (n/a)", "Qdrant", "scan", None)                 # N/A
    row("P3 GROUP BY (filtered)", "DuckDB", "scan", ddb["p3"])      # filtered
    row("P3 GROUP BY (unfiltered)", "DuckDB", "scan", ddb["p3_unfiltered"])  # unfiltered

    print()
    print(f"recall@10  MatrixDB={mdb_rec:.2f}  Qdrant={qdr_rec:.2f}  "
          f"DuckDB={ddb_rec:.2f}")
    print(f"P3 parity  MatrixDB(unfiltered)={mdb_p3_ok}  "
          f"DuckDB(filtered)={ddb_p3_ok}  DuckDB(unfiltered)={ddbu_p3_ok}")
    print("P3 note: MatrixDB filtered GROUP BY N/A (M12 where==agg-col only); "
          "reported value is unfiltered GROUP BY tenant SUM(price).")
    print(f"matrixdb tenant dict order={tenant_strings}")

    p1_note = ("P1 transports differ: MDB 2xHTTP/row, Qdrant 1 in-process call/row, "
               "DuckDB 1 txn; P1 = client API cost (not apples-to-apples transport).")
    results = {
        "N": N, "dim": DIM, "K": K, "runs": runs, "warmup": warmup,
        "smoke": args.smoke, "selectivity": sel,
        "git_rev": git_rev,
        "matrixdb_binary_sha256": mdb_sha,
        "duckdb_version": duckdb.__version__,
        "qdrant_client_version": qdrant_ver,
        "cpu_count": os.cpu_count(),
        "threads": THREADS,
        "quant": QUANT,
        "wal_enabled": WAL_ENABLED,
        "hnsw_config": qdr.get("hnsw_config", "unknown"),
        "tenant_strings": tenant_strings,
        "numpy_topk": numpy_ids,
        "recall": {"matrixdb": mdb_rec, "qdrant": qdr_rec, "duckdb": ddb_rec},
        "p3_parity": {"matrixdb_unfiltered": mdb_p3_ok,
                      "duckdb_filtered": ddb_p3_ok,
                      "duckdb_unfiltered": ddbu_p3_ok},
        "p3_note": "MatrixDB filtered GROUP BY N/A (M12 where==agg-col only)",
        "p1_note": p1_note,
        "engines": {
            "matrixdb": {"p1": mdb["p1"], "p2": mdb["p2"], "p3": mdb["p3"]},
            "qdrant": {"p1": qdr["p1"], "p2": qdr["p2"], "p3": None},
            "duckdb": {"p1": ddb["p1"], "p2": ddb["p2"], "p3": ddb["p3"],
                       "p3_unfiltered": ddb["p3_unfiltered"]},
        },
    }
    os.makedirs(os.path.dirname(RESULTS), exist_ok=True)
    with open(RESULTS, "w") as f:
        json.dump(results, f, indent=2)
    print(f"wrote {RESULTS}")

    # ---- smoke gate ----
    if args.smoke:
        ok = True
        if mdb_rec != 1.0:
            print(f"SMOKE FAIL: MatrixDB recall {mdb_rec} != 1.00")
            ok = False
        if qdr_rec != 1.0:
            print(f"SMOKE FAIL: Qdrant recall {qdr_rec} != 1.00")
            ok = False
        if ddb_rec != 1.0:
            print(f"SMOKE FAIL: DuckDB recall {ddb_rec} != 1.00")
            ok = False
        if not mdb_p3_ok:
            print("SMOKE FAIL: MatrixDB P3 parity")
            ok = False
        if not ddb_p3_ok:
            print("SMOKE FAIL: DuckDB P3 parity")
            ok = False
        if not ddbu_p3_ok:
            print("SMOKE FAIL: DuckDB unfiltered P3 parity")
            ok = False
        if not ok:
            return 1
        print("SMOKE_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())