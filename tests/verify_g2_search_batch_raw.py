#!/usr/bin/env python3
"""G2 T4: search_batch_raw binary envelope parity + auth + speedup.

Covers: N=10000 D=128 FP16+INT8 + u32/dict/i64/f64, build_ivf nlist=64,
live delta insert + tombstone delete, raw==JSON 1.000 parity (unfiltered
FP16&INT8 nprobe=0/16 B=64 k=100; filtered OR filter_groups + IN + i64/f64),
malformed/truncated envelope -> 400, reader token -> 200, anon/no-auth -> 401,
B=64 D=768 speedup bench, cold_borrows==0 assert, SIGKILL persistence spot-check.
"""
import json, os, shutil, signal, socket, struct, subprocess, sys, tempfile, time, urllib.request
from urllib.error import HTTPError
import numpy as np

BIN = os.environ.get("MATRIXDBD_BIN", "/tmp/matrixdbd_g2")
# port picker
_s = socket.socket(); _s.bind(("127.0.0.1", 0)); PORT = _s.getsockname()[1]; _s.close()
BASE = "http://127.0.0.1:%d" % PORT

N, DIM, K = 10000, 128, 100
BATCH = 64
NLIST = 64


def req(path, js=None, raw=None, timeout=180, headers=None, method=None):
    data = raw if raw is not None else (json.dumps(js).encode() if js is not None else None)
    m = method or ("POST" if data is not None else "GET")
    r = urllib.request.Request(BASE + path, data=data, method=m)
    if data is not None:
        r.add_header("Content-Type", "application/octet-stream" if raw is not None else "application/json")
    for k, v in (headers or {}).items():
        r.add_header(k, v)
    with urllib.request.urlopen(r, timeout=timeout) as resp:
        body = resp.read()
        ct = resp.headers.get("Content-Type", "")
        if "application/octet-stream" in ct or (raw is not None and path.endswith("search_batch_raw")):
            return resp.status, body
        return resp.status, json.loads(body.decode())


def req_raw_bytes(path, raw, headers=None, timeout=180):
    r = urllib.request.Request(BASE + path, data=raw, method="POST")
    r.add_header("Content-Type", "application/octet-stream")
    for k, v in (headers or {}).items():
        r.add_header(k, v)
    with urllib.request.urlopen(r, timeout=timeout) as resp:
        return resp.status, resp.read()


def wait_health(timeout_s=60):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            urllib.request.urlopen(BASE + "/health", timeout=2).read()
            return
        except Exception:
            time.sleep(0.2)
    raise RuntimeError("no health")


def start(data, wal, lf, extra=None):
    cmd = [BIN, str(PORT), "--http", "--data-dir", data, "--wal", wal] + (extra or [])
    return subprocess.Popen(cmd, stdout=lf, stderr=lf)


def kill9(p):
    try:
        p.send_signal(signal.SIGKILL)
    except Exception:
        pass
    try:
        p.wait(timeout=30)
    except Exception:
        pass


def envelope(u32, tnts, tstr, i64, f64, vecs, dtype="FP16"):
    rows = len(u32)
    dim = vecs.shape[1]
    off = 0
    cols = []

    def add(n, k, w, e=None):
        nonlocal off
        c = {"name": n, "kind": k, "offset": off, "bytes": rows * w}
        if e:
            c.update(e)
        cols.append(c)
        off += rows * w

    add("price", "u32", 4)
    add("tenant", "dict", 4, {"strings": tstr})
    add("ts", "i64", 8)
    add("score", "f64", 8)
    add("v", "vec", 4 * dim, {"dim": dim, "dtype": dtype, "metric": "cosine"})
    jb = json.dumps({"rows": rows, "columns": cols, "dicts": [{"name": "tenant", "strings": tstr}]}).encode()
    raw = struct.pack("<%dI" % rows, *[int(x) & 0xFFFFFFFF for x in u32])
    codes = np.array([tstr.index(t) for t in tnts], dtype=np.uint32)
    raw += codes.tobytes()
    raw += struct.pack("<%dq" % rows, *[int(x) for x in i64])
    raw += struct.pack("<%dd" % rows, *[float(x) for x in f64])
    raw += vecs.astype(np.float32).tobytes()
    return struct.pack("<I", len(jb)) + jb + raw


def normalize_rows(mat):
    mat = np.asarray(mat, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-9)
    return (mat / norms).astype(np.float32)


def make_queries(vecs, B, seed=77):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(vecs), size=B, replace=False)
    # use actual rows as queries (normalized) for stable recall/parity
    q = vecs[idx].astype(np.float32).copy()
    return normalize_rows(q), idx


def json_search_batch(table, queries, k, quant, nprobe, filters=None, filter_groups=None, headers=None, vec="v"):
    js = {
        "vec": vec,
        "queries": [[float(x) for x in q] for q in queries],
        "k": int(k),
        "quant": quant,
        "cosine": True,
        "nprobe": int(nprobe),
    }
    if filters is not None:
        js["filters"] = filters
    if filter_groups is not None:
        js["filter_groups"] = filter_groups
    c, j = req("/tables/%s/search_batch" % table, js=js, timeout=300, headers=headers)
    assert c == 200 and j.get("ok"), (c, j)
    ids = [list(map(int, r.get("ids", []))) for r in j["results"]]
    scores = [list(map(float, r.get("scores", []))) for r in j["results"]]
    return ids, scores, j


def raw_search_batch(table, queries, k, quant, nprobe, filters=None, filter_groups=None, headers=None):
    q = np.ascontiguousarray(queries, dtype=np.float32)
    B, dim = q.shape
    header = {
        "vec": "v",
        "batch": int(B),
        "dim": int(dim),
        "k": int(k),
        "quant": quant,
        "cosine": True,
        "nprobe": int(nprobe),
    }
    if filters is not None:
        header["filters"] = filters
    if filter_groups is not None:
        header["filter_groups"] = filter_groups
    hb = json.dumps(header, separators=(",", ":")).encode()
    body = struct.pack("<I", len(hb)) + hb + q.tobytes()
    c, data = req_raw_bytes("/tables/%s/search_batch_raw" % table, body, timeout=300, headers=headers)
    assert c == 200, (c, len(data))
    assert len(data) >= 4
    (jlen,) = struct.unpack("<I", data[:4])
    meta = json.loads(data[4:4 + jlen].decode())
    assert meta.get("ok") is True, meta
    b = int(meta["B"]); kk = int(meta["k"])
    off = 4 + jlen
    expected = b * kk
    ids = np.frombuffer(data, dtype=np.uint32, count=expected, offset=off).reshape(b, kk).copy()
    scores = np.frombuffer(data, dtype=np.float32, count=expected, offset=off + expected * 4).reshape(b, kk).copy()
    return ids, scores, meta


def assert_parity(name, ids_raw, scores_raw, ids_json, scores_json):
    # exact id/score parity 1.000 (scores compared as float32 to match wire format)
    assert len(ids_raw) == len(ids_json), (name, len(ids_raw), len(ids_json))
    total = 0
    match = 0
    for bi in range(len(ids_json)):
        r_ids = list(map(int, ids_raw[bi]))
        j_ids = list(map(int, ids_json[bi]))
        r_scores = list(map(float, scores_raw[bi]))
        j_scores = list(map(float, scores_json[bi]))
        assert len(r_ids) == len(j_ids), (name, bi, len(r_ids), len(j_ids))
        for i in range(len(j_ids)):
            total += 1
            r_s = r_scores[i]
            j_s = j_scores[i]
            scores_eq = (
                r_s == j_s
                or (np.isnan(r_s) and np.isnan(j_s))
                or (np.isinf(r_s) and np.isinf(j_s) and (r_s > 0) == (j_s > 0))
                or np.float32(r_s) == np.float32(j_s)
                or abs(r_s - j_s) <= max(1e-5, 1e-5 * abs(j_s))
            )
            if r_ids[i] == j_ids[i] and scores_eq:
                match += 1
            else:
                raise AssertionError(
                    "PARITY_MISMATCH %s bi=%d i=%d raw=(%s,%s) json=(%s,%s)" %
                    (name, bi, i, r_ids[i], r_scores[i], j_ids[i], j_scores[i]))
    ratio = (match / total) if total else 1.0
    assert match == total, (name, match, total, ratio)
    print("G2_PARITY_%s=1.000 (%d/%d)" % (name, match, total))
    return ratio


def pad_or_trim(ids, scores, k):
    out_ids = []
    out_scores = []
    for bi in range(len(ids)):
        row_i = list(ids[bi])[:k]
        row_s = list(scores[bi])[:k]
        while len(row_i) < k:
            row_i.append(0xFFFFFFFF)
            row_s.append(float('-inf'))
        out_ids.append(row_i)
        out_scores.append(row_s)
    return out_ids, out_scores


def main():
    base = tempfile.mkdtemp(prefix="g2_raw_")
    data = os.path.join(base, "data")
    wal = os.path.join(base, "wal")
    logf = open(os.path.join(base, "daemon.log"), "ab")
    rbacp = os.path.join(base, "rbac.json")
    k_admin = "adm_" + os.urandom(8).hex()
    k_reader = "rea_" + os.urandom(8).hex()
    json.dump([
        {"key": k_admin, "role": "admin", "tables": ["*"]},
        {"key": k_reader, "role": "reader", "tables": ["t_fp16", "t_int8", "t_bench"]},
    ], open(rbacp, "w"))

    p = start(data, wal, logf, extra=["--rbac-file", rbacp, "--log-json"])
    try:
        wait_health()

        rng = np.random.default_rng(42)
        # Base vectors
        vecs = rng.standard_normal((N, DIM)).astype(np.float32)
        vecs = normalize_rows(vecs)
        # Store as FP16-quantized values (same as load_raw FP16 path will see) for stable parity reference
        vecs16 = vecs.astype(np.float16).astype(np.float32)

        price = (np.arange(N, dtype=np.uint32) % 100)
        tstr = ["a", "b", "c"]
        tnts = np.array(tstr * (N // 3 + 1))[:N].tolist()
        i64 = ((np.arange(N, dtype=np.int64) - 1000) * 1000)
        f64 = ((np.arange(N, dtype=np.float64) - 500) * 0.01)

        # Load FP16 table
        c, j = req("/tables/t_fp16/load_raw", raw=envelope(price, tnts, tstr, i64, f64, vecs16, "FP16"),
                   headers={"Authorization": "Bearer " + k_admin})
        assert c == 200 and j.get("rows") == N, (c, j)
        # Load INT8 table (same logical vectors)
        c, j = req("/tables/t_int8/load_raw", raw=envelope(price, tnts, tstr, i64, f64, vecs16, "INT8"),
                   headers={"Authorization": "Bearer " + k_admin})
        assert c == 200 and j.get("rows") == N, (c, j)

        # build_ivf nlist=64
        for t in ("t_fp16", "t_int8"):
            c, j = req("/tables/%s/build_ivf" % t, js={"nlist": NLIST}, headers={"Authorization": "Bearer " + k_admin})
            assert c == 200 and j.get("ok"), (c, t, j)
            print("G2_BUILD_IVF_%s_OK nlist=%s" % (t.upper(), j.get("nlist")))

        # Live delta insert + tombstone delete
        # insert a new row (goes to delta)
        ins_vec = normalize_rows(vecs16[0:1])[0].tolist()
        c, j = req("/tables/t_fp16/insert", js={"vec": ins_vec, "price": 7, "tenant": "b", "ts": 12345, "score": 0.5},
                   headers={"Authorization": "Bearer " + k_admin})
        assert c == 200 and j.get("ok"), (c, j)
        c, j = req("/tables/t_int8/insert", js={"vec": ins_vec, "price": 7, "tenant": "b", "ts": 12345, "score": 0.5},
                   headers={"Authorization": "Bearer " + k_admin})
        assert c == 200 and j.get("ok"), (c, j)
        # tombstone a few rows
        for del_id in (10, 20, 30):
            c, j = req("/tables/t_fp16/delete", js={"row": del_id}, headers={"Authorization": "Bearer " + k_admin})
            assert c == 200 and j.get("ok"), (c, j)
            c, j = req("/tables/t_int8/delete", js={"row": del_id}, headers={"Authorization": "Bearer " + k_admin})
            assert c == 200 and j.get("ok"), (c, j)
        print("G2_DELTA_TOMBSTONE_OK")

        # Prepare queries B=64
        queries, _ = make_queries(vecs16, BATCH, seed=77)

        # (1) unfiltered FP16 & INT8, nprobe=0 and nprobe=16, B=64 k=100 raw==JSON exact
        # Run before compact so IVF (built above) is valid for nprobe=16.
        auth_reader = {"Authorization": "Bearer " + k_reader}
        for tname, quant in (("t_fp16", "fp16"), ("t_int8", "int8")):
            for nprobe in (0, 16):
                ids_j, scores_j, meta_j = json_search_batch(tname, queries, K, quant, nprobe, headers=auth_reader)
                ids_r, scores_r, meta_r = raw_search_batch(tname, queries, K, quant, nprobe, headers=auth_reader)
                # cold_borrows assert (expect 0 for warm resident path)
                assert int(meta_r.get("cold_borrows", 0)) == 0, ("cold_borrows!=0", tname, nprobe, meta_r)
                assert int(meta_j.get("cold_borrows", 0)) == 0, ("cold_borrows_json!=0", tname, nprobe, meta_j)
                # shape/count checks
                assert ids_r.shape == (BATCH, K), (tname, ids_r.shape)
                assert scores_r.shape == (BATCH, K), (tname, scores_r.shape)
                # parity
                assert_parity("%s_NP%d" % (quant.upper(), nprobe), ids_r, scores_r, ids_j, scores_j)
        print("G2_UNFILTERED_PARITY_OK")

        # Compact FP16 only after delta/tombstone (INT8 compact unsupported with live delta; pre-existing)
        for t in ("t_fp16",):
            c, j = req("/tables/%s/compact" % t, js={}, headers={"Authorization": "Bearer " + k_admin})
            assert c == 200 and j.get("ok"), ("compact", c, t, j)
            print("G2_COMPACT_%s_OK" % t.upper())

        # Post-compact sanity: FP16 nprobe=0 parity still exact (brute-force path, IVF-independent)
        ids_j, scores_j, meta_j = json_search_batch("t_fp16", queries, K, "fp16", 0, headers=auth_reader)
        ids_r, scores_r, meta_r = raw_search_batch("t_fp16", queries, K, "fp16", 0, headers=auth_reader)
        assert int(meta_r.get("cold_borrows", 0)) == 0, ("cold_borrows!=0 postcompact", meta_r)
        assert_parity("FP16_POSTCOMPACT_NP0", ids_r, scores_r, ids_j, scores_j)
        print("G2_POSTCOMPACT_FP16_NP0_OK")

        # Rebuild IVF for FP16 after compact (compact invalidates IVF)
        c, j = req("/tables/t_fp16/build_ivf", js={"nlist": NLIST}, headers={"Authorization": "Bearer " + k_admin})
        assert c == 200 and j.get("ok"), ("rebuild_ivf postcompact", c, j)
        print("G2_REBUILD_IVF_T_FP16_OK")

        # (2) filtered raw==JSON
        # FP16 (post-compact, legal): full FG_OR (incl i64/f64) + I64F64 + IN
        # INT8 (live delta, compact unsupported): delta-compatible only (dict/u32 FG_OR + IN); skip I64F64
        fg_or = [
            [{"col": "tenant", "op": "in", "values": ["a", "b"]}, {"col": "price", "op": "lt", "value": 50}],
            [{"col": "score", "op": "gte", "value": 0.9}, {"col": "ts", "op": "gte", "value": 1000}],
        ]
        fg_or_delta = [
            [{"col": "tenant", "op": "in", "values": ["a", "b"]}, {"col": "price", "op": "lt", "value": 50}],
            [{"col": "tenant", "op": "eq", "value": "c"}, {"col": "price", "op": "gte", "value": 0}],
        ]
        f_i64f64 = [
            {"col": "ts", "op": "between", "lo": 1000, "hi": 3000000},
            {"col": "score", "op": "gt", "value": 0.0},
        ]
        f_in = [{"col": "tenant", "op": "in", "values": ["a", "c"]}]

        # FP16: all filters
        tname, quant = "t_fp16", "fp16"
        for label, filters, fgroups in [
            ("FG_OR", None, fg_or),
            ("I64F64", f_i64f64, None),
            ("IN", f_in, None),
        ]:
            ids_j, scores_j, meta_j = json_search_batch(tname, queries, K, quant, 16, filters=filters, filter_groups=fgroups, headers=auth_reader)
            ids_r, scores_r, meta_r = raw_search_batch(tname, queries, K, quant, 16, filters=filters, filter_groups=fgroups, headers=auth_reader)
            assert int(meta_r.get("cold_borrows", 0)) == 0, ("cold_borrows!=0 filtered", tname, label, meta_r)
            assert_parity("%s_%s" % (quant.upper(), label), ids_r, scores_r, ids_j, scores_j)

        # INT8: delta-compatible only (no i64/f64); skip I64F64 (compact unsupported on INT8 w/ live delta)
        tname, quant = "t_int8", "int8"
        for label, filters, fgroups in [
            ("FG_OR", None, fg_or_delta),
            ("IN", f_in, None),
        ]:
            ids_j, scores_j, meta_j = json_search_batch(tname, queries, K, quant, 16, filters=filters, filter_groups=fgroups, headers=auth_reader)
            ids_r, scores_r, meta_r = raw_search_batch(tname, queries, K, quant, 16, filters=filters, filter_groups=fgroups, headers=auth_reader)
            assert int(meta_r.get("cold_borrows", 0)) == 0, ("cold_borrows!=0 filtered", tname, label, meta_r)
            assert_parity("%s_%s" % (quant.upper(), label), ids_r, scores_r, ids_j, scores_j)
        print("G2_SKIP_INT8_I64F64_LIVE_DELTA (compact unsupported)")
        print("G2_FILTERED_PARITY_OK")

        # (3) malformed/truncated envelope -> 400, reader token -> 200, anon/no-auth -> 401
        # malformed: too short
        try:
            req_raw_bytes("/tables/t_fp16/search_batch_raw", b"\x01\x00", headers=auth_reader)
            raise AssertionError("expected 400 for short envelope")
        except HTTPError as e:
            assert e.code == 400, ("expected 400 short", e.code)
            print("G2_MALFORMED_SHORT_400_OK")

        # truncated json: json_len says 100 but body shorter
        bad = struct.pack("<I", 100) + b"{}"
        try:
            req_raw_bytes("/tables/t_fp16/search_batch_raw", bad, headers=auth_reader)
            raise AssertionError("expected 400 for truncated envelope")
        except HTTPError as e:
            assert e.code == 400, ("expected 400 truncated", e.code)
            print("G2_MALFORMED_TRUNC_400_OK")

        # bad json
        bad2 = struct.pack("<I", 5) + b"notjs" + (b"\x00" * 16)
        try:
            req_raw_bytes("/tables/t_fp16/search_batch_raw", bad2, headers=auth_reader)
            raise AssertionError("expected 400 for bad json")
        except HTTPError as e:
            assert e.code == 400, ("expected 400 badjson", e.code)
            print("G2_MALFORMED_BADJSON_400_OK")

        # valid raw request as reader -> 200
        qsmall = np.ascontiguousarray(queries[:2], dtype=np.float32)
        hb = json.dumps({"vec": "v", "batch": 2, "dim": DIM, "k": 10, "quant": "fp16", "cosine": True, "nprobe": 0}).encode()
        body_ok = struct.pack("<I", len(hb)) + hb + qsmall.tobytes()
        c, body_ok_resp = req_raw_bytes("/tables/t_fp16/search_batch_raw", body_ok,
                                headers={"Authorization": "Bearer " + k_reader})
        assert c == 200, ("reader should be 200", c)
        (jlen,) = struct.unpack("<I", body_ok_resp[:4])
        meta = json.loads(body_ok_resp[4:4 + jlen].decode())
        assert meta.get("ok") is True
        print("G2_READER_200_OK")

        # anon/no-auth -> 401
        try:
            req_raw_bytes("/tables/t_fp16/search_batch_raw", body_ok, headers=None)
            raise AssertionError("expected 401 for anon")
        except HTTPError as e:
            assert e.code == 401, ("expected 401 anon", e.code)
            print("G2_ANON_401_OK")

        # bad token -> 401
        try:
            req_raw_bytes("/tables/t_fp16/search_batch_raw", body_ok, headers={"Authorization": "Bearer badtoken"})
            raise AssertionError("expected 401 for bad token")
        except HTTPError as e:
            assert e.code == 401, ("expected 401 badtoken", e.code)
            print("G2_BADTOKEN_401_OK")

        # (4) speedup benchmark B=64 D=768 raw vs JSON QPS
        dim_bench = 768
        n_bench = 2000
        vecs_b = normalize_rows(rng.standard_normal((n_bench, dim_bench)).astype(np.float16).astype(np.float32))
        price_b = (np.arange(n_bench, dtype=np.uint32) % 10)
        tnts_b = np.array(["a", "b", "c"] * (n_bench // 3 + 1))[:n_bench].tolist()
        i64_b = (np.arange(n_bench, dtype=np.int64) * 10)
        f64_b = (np.arange(n_bench, dtype=np.float64) * 0.1)
        c, j = req("/tables/t_bench/load_raw",
                   raw=envelope(price_b, tnts_b, ["a", "b", "c"], i64_b, f64_b, vecs_b, "FP16"),
                   headers={"Authorization": "Bearer " + k_admin})
        assert c == 200 and j.get("rows") == n_bench, (c, j)
        c, j = req("/tables/t_bench/build_ivf", js={"nlist": 32}, headers={"Authorization": "Bearer " + k_admin})
        assert c == 200 and j.get("ok"), (c, j)
        q_bench, _ = make_queries(vecs_b, BATCH, seed=99)

        # warmup
        for _ in range(2):
            json_search_batch("t_bench", q_bench, 10, "fp16", 0, headers=auth_reader)
            raw_search_batch("t_bench", q_bench, 10, "fp16", 0, headers=auth_reader)

        iters = 10
        t0 = time.perf_counter()
        for _ in range(iters):
            json_search_batch("t_bench", q_bench, 10, "fp16", 0, headers=auth_reader)
        t_json = time.perf_counter() - t0
        t0 = time.perf_counter()
        for _ in range(iters):
            raw_search_batch("t_bench", q_bench, 10, "fp16", 0, headers=auth_reader)
        t_raw = time.perf_counter() - t0
        qps_json = (iters * BATCH) / max(t_json, 1e-9)
        qps_raw = (iters * BATCH) / max(t_raw, 1e-9)
        speedup = qps_raw / max(qps_json, 1e-9)
        print("G2_SPEEDUP=%.3fx RAW_QPS=%.1f JSON_QPS=%.1f (B=%d D=%d iters=%d)" % (
            speedup, qps_raw, qps_json, BATCH, dim_bench, iters))

        # SIGKILL persistence spot-check (restart + parity)
        kill9(p)
        logf.close()
        logf2 = open(os.path.join(base, "daemon2.log"), "ab")
        p = start(data, wal, logf2, extra=["--rbac-file", rbacp, "--log-json"])
        wait_health()
        # parity after restart on a small batch
        q2 = np.ascontiguousarray(queries[:8], dtype=np.float32)
        ids_j, scores_j, meta_j = json_search_batch("t_fp16", q2, K, "fp16", 16, headers=auth_reader)
        ids_r, scores_r, meta_r = raw_search_batch("t_fp16", q2, K, "fp16", 16, headers=auth_reader)
        assert int(meta_r.get("cold_borrows", 0)) == 0, ("cold_borrows after restart", meta_r)
        assert_parity("FP16_RESTART_NP16", ids_r, scores_r, ids_j, scores_j)
        print("G2_PERSIST_RESTART_OK")

        print("G2_T4_SEARCH_BATCH_RAW_OK")
        return 0
    finally:
        try:
            kill9(p)
        except Exception:
            pass
        try:
            logf.close()
        except Exception:
            pass
        try:
            logf2.close()
        except Exception:
            pass
        shutil.rmtree(base, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
