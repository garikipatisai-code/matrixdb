#!/usr/bin/env python3
"""M15 production v1.0 E2E: data-dir restart, live insert/delete, filtered GROUP BY, cosine, auth."""
import json, os, shutil, signal, socket, struct, subprocess, sys, tempfile, time, urllib.request, urllib.error
import numpy as np

BIN = os.environ.get("MATRIXDBD_BIN", "/tmp/m15_gpu")
_s = socket.socket(); _s.bind(("127.0.0.1", 0)); PORT = _s.getsockname()[1]; _s.close()
BASE = f"http://127.0.0.1:{PORT}"

def req(method, path, raw=None, js=None, key=None):
    data = raw if raw is not None else (json.dumps(js).encode() if js is not None else None)
    r = urllib.request.Request(BASE + path, data=data, method=method)
    if data is not None: r.add_header("Content-Type", "application/octet-stream")
    if key: r.add_header("Authorization", "Bearer " + key)
    try:
        with urllib.request.urlopen(r, timeout=60) as resp:
            body = resp.read()
            try: return resp.status, json.loads(body.decode())
            except Exception: return resp.status, body
    except urllib.error.HTTPError as e:
        body = e.read()
        try: return e.code, json.loads(body.decode())
        except Exception: return e.code, body

def start(data, wal, key=None):
    log = open(os.path.join(data, "daemon.log"), "ab") if os.path.isdir(data) else open("/tmp/m15_daemon.log", "ab")
    args = [BIN, str(PORT), "--http", "--data-dir", data, "--wal", wal] + (["--api-key", key] if key else [])
    p = subprocess.Popen(args, stdout=log, stderr=log)
    for _ in range(200):
        try:
            c, _j = req("GET", "/health")
            if c == 200: return p
        except Exception: pass
        time.sleep(0.1)
    raise RuntimeError("daemon start timeout")

def stop(p):
    try: p.send_signal(signal.SIGKILL)
    except Exception: pass
    p.wait()

def envelope(vecs, price, tenant, acl, dtype="FP16", metric=None):
    rows, dim = vecs.shape
    cols = [{"name": "v", "kind": "vec", "dim": int(dim), "dtype": dtype, "offset": 0, "bytes": rows * dim * 4}]
    if metric: cols[0]["metric"] = metric
    cols.append({"name": "price", "kind": "u32", "offset": rows * dim * 4, "bytes": rows * 4})
    cols.append({"name": "tenant", "kind": "dict", "offset": rows * dim * 4 + rows * 4, "bytes": rows * 4, "strings": ["acme", "globex"]})
    cols.append({"name": "acl", "kind": "dict", "offset": rows * dim * 4 + rows * 8, "bytes": rows * 4, "strings": ["public", "private"]})
    desc = {"rows": int(rows), "columns": cols}
    jb = json.dumps(desc).encode()
    raw = vecs.astype(np.float32).tobytes() + price.astype(np.uint32).tobytes() + tenant.astype(np.uint32).tobytes() + acl.astype(np.uint32).tobytes()
    return struct.pack("<I", len(jb)) + jb + raw

def search(quant, filters=None, cosine=False, query=None):
    body = {"vec": "v", "query": list(map(float, query)), "k": 5, "quant": quant}
    if filters: body["filters"] = filters
    if cosine: body["cosine"] = True
    c, j = req("POST", "/tables/t/vector_search", js=body)
    assert c == 200, (c, j)
    return j["ids"]

def agg(group_by=None, where=None):
    body = {"col": "price", "op": "sum"}
    if group_by: body["group_by"] = group_by
    if where: body["where"] = where
    c, j = req("POST", "/tables/t/aggregate", js=body)
    assert c == 200, (c, j)
    return j

def _kill_stale():
    bn = os.path.basename(BIN)
    if "m15" not in bn:
        return
    me = os.getpid()
    for d in os.listdir("/proc"):
        if not d.isdigit() or int(d) == me:
            continue
        try:
            with open(f"/proc/{d}/cmdline", "rb") as f:
                argv = f.read().split(b"\0")
            if argv and os.path.basename(argv[0].decode(errors="ignore")) == bn:
                os.kill(int(d), signal.SIGKILL)
        except Exception:
            pass

def main():
    _kill_stale()
    base = tempfile.mkdtemp(prefix="m15v1_")
    data, wal = os.path.join(base, "data"), os.path.join(base, "wal")
    shutil.rmtree(data, ignore_errors=True); shutil.rmtree(wal, ignore_errors=True)

    rng = np.random.default_rng(5)
    rows, dim = 500, 16
    vecs = rng.standard_normal((rows, dim)).astype(np.float32)
    price = (np.arange(rows, dtype=np.uint32) % 100)
    tenant = (np.arange(rows) % 2).astype(np.uint32)
    acl = ((np.arange(rows) // 2) % 2).astype(np.uint32)
    q = rng.standard_normal(dim).astype(np.float32)

    p = start(data, wal)
    print("CASE1 live insert/delete/upsert")
    c, j = req("POST", "/tables/t/load_raw", raw=envelope(vecs, price, tenant, acl))
    assert c == 200 and j.get("rows") == rows, (c, j)
    ids = search("fp16", [{"col": "tenant", "kind": "eq", "value": "acme"}], query=q)
    A = ids[0]
    c, j = req("POST", "/tables/t/upsert_batch", js={"updates": [{"col": "price", "row": 3, "value": 777}]})
    assert c == 200 and j.get("count") == 1, (c, j)
    # default scoring is dot-product: nudge along +q so the near-duplicate strictly outranks A
    c, j = req("POST", "/tables/t/insert", js={"vec": list(map(float, vecs[A] + 0.1 * q / np.linalg.norm(q))), "price": 1, "tenant": "acme", "acl": "public"})
    assert c == 200 and j.get("row") == rows, (c, j)
    ids2 = search("fp16", [{"col": "tenant", "kind": "eq", "value": "acme"}], query=q)
    assert ids2[0] == rows, (ids2, A)
    c, j = req("POST", "/tables/t/delete", js={"row": rows})
    assert c == 200, (c, j)
    ids3 = search("fp16", [{"col": "tenant", "kind": "eq", "value": "acme"}], query=q)
    assert ids3[0] == A and rows not in ids3, (ids3, A)
    exp_price = price.copy(); exp_price[3] = 777
    S = int(exp_price.sum())
    assert agg()["value"] == S, (agg()["value"], S)
    print(f"CASE1_OK A={A} S={S}")

    print("CASE2 filtered GROUP BY")
    r = agg(group_by="tenant", where={"col": "acl", "kind": "eq", "value": "public"})
    got = {g["id"]: g["value"] for g in r["groups"]}
    g0 = int(exp_price[(tenant == 0) & (acl == 0)].sum())
    g1 = int(exp_price[(tenant == 1) & (acl == 0)].sum())
    assert got.get(0) == g0 and got.get(1) == g1, (got, g0, g1)
    print(f"CASE2_OK g0={g0} g1={g1}")
    stop(p)

    print("CASE3 cosine FP16/INT8")
    for dtype, quant in (("FP16", "fp16"), ("INT8", "int8")):
        shutil.rmtree(data + dtype, ignore_errors=True); shutil.rmtree(wal + dtype, ignore_errors=True)
        v2 = rng.standard_normal((400, dim)).astype(np.float32)
        pr2 = (np.arange(400, dtype=np.uint32) % 100); tn2 = (np.arange(400) % 2).astype(np.uint32); ac2 = ((np.arange(400) // 2) % 2).astype(np.uint32)
        p2 = start(data + dtype, wal + dtype)
        c, j = req("POST", "/tables/t/load_raw", raw=envelope(v2, pr2, tn2, ac2, dtype=dtype, metric="cosine"))
        assert c == 200, (c, j)
        q2 = rng.standard_normal(dim).astype(np.float32)
        ids = search(quant, cosine=True, query=q2)
        vn = v2 / np.maximum(np.linalg.norm(v2, axis=1, keepdims=True), 1e-9)
        qn = q2 / max(np.linalg.norm(q2), 1e-9)
        top = np.argsort(-(vn @ qn))[:5]
        rec = len(set(ids) & set(map(int, top))) / 5.0
        assert ids[0] == int(top[0]) and rec >= 0.8, (ids, top, rec)
        ids_s = search(quant, cosine=True, query=q2 * 10)
        assert ids_s == ids, (ids_s, ids)
        stop(p2)
        print(f"CASE3_OK {dtype} top1={ids[0]} recall={rec:.2f}")
    p = start(data, wal)

    print("CASE4 zero-reload restart")
    assert agg()["value"] == S
    ids4 = search("fp16", [{"col": "tenant", "kind": "eq", "value": "acme"}], query=q)
    assert ids4[0] == A and rows not in ids4, (ids4, A)
    print("CASE4_OK")
    stop(p)

    print("CASE5 auth/security")
    adir, awal = os.path.join(base, "adata"), os.path.join(base, "awal")
    shutil.rmtree(adir, ignore_errors=True); shutil.rmtree(awal, ignore_errors=True)
    iso = envelope(vecs[:64], price[:64], tenant[:64], acl[:64])
    pa = start(adir, awal, key="s3cret-test")
    assert req("GET", "/health")[0] == 200
    assert req("POST", "/tables/t/load_raw", raw=iso)[0] == 401
    assert req("POST", "/tables/t/load_raw", raw=iso, key="wrong")[0] == 401
    c, j = req("POST", "/tables/t/load_raw", raw=iso, key="s3cret-test")
    assert c == 200, (c, j)
    c, _j = req("POST", "/tables/t/load_raw", raw=b"{not json")
    assert c in (400, 401), c
    assert req("POST", "/tables/../evil/load_raw", raw=iso, key="s3cret-test")[0] in (400, 404)
    stop(pa)
    pb = start(adir, awal)  # no key -> loopback open
    c, j = req("POST", "/tables/t/load_raw", raw=iso)
    assert c == 200, (c, j)
    stop(pb)
    print("CASE5_OK")

    shutil.rmtree(base, ignore_errors=True)
    print("M15_PROD_OK")
    return 0

if __name__ == "__main__":
    sys.exit(main())
