#!/usr/bin/env python3
"""M19 prove-out: WAL replay preserves i64/f64 (and u32) exact parity across SIGKILL restart."""
import json, os, shutil, signal, socket, struct, subprocess, sys, tempfile, time, urllib.request
import numpy as np
BIN = os.environ.get("MATRIXDBD_BIN", "/tmp/matrixdbd")
_s = socket.socket(); _s.bind(("127.0.0.1", 0)); PORT = _s.getsockname()[1]; _s.close()
BASE = "http://127.0.0.1:%d" % PORT
N, DIM = 1000, 16
def req(path, raw=None, js=None, timeout=120):
    data = raw if raw is not None else (json.dumps(js).encode() if js is not None else None)
    r = urllib.request.Request(BASE + path, data=data, method="POST")
    if data is not None:
        r.add_header("Content-Type", "application/octet-stream" if raw is not None else "application/json")
    with urllib.request.urlopen(r, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode())
def wait_health():
    for _ in range(200):
        try:
            urllib.request.urlopen(BASE + "/health", timeout=2).read(); return
        except Exception:
            time.sleep(0.2)
    raise RuntimeError("daemon not healthy")
def envelope(u32, i64, f64, vecs):
    rows = len(u32)
    assert rows == len(i64) == len(f64) == vecs.shape[0]
    off = 0
    cols = []
    def add(name, kind, width, extra=None):
        nonlocal off
        c = {"name": name, "kind": kind, "offset": off, "bytes": rows * width}
        if extra: c.update(extra)
        cols.append(c); off += rows * width
    add("u", "u32", 4); add("i", "i64", 8); add("f", "f64", 8)
    add("v", "vec", 4 * DIM, {"dim": DIM, "dtype": "FP32", "metric": "cosine"})
    jb = json.dumps({"rows": rows, "columns": cols}).encode()
    raw = struct.pack("<%dI" % rows, *[int(x) & 0xFFFFFFFF for x in u32])
    raw += struct.pack("<%dq" % rows, *[int(x) for x in i64])
    raw += struct.pack("<%dd" % rows, *[float(x) for x in f64])
    raw += vecs.astype(np.float32).tobytes()
    return struct.pack("<I", len(jb)) + jb + raw
def start(binp, data, wal, logf):
    return subprocess.Popen([binp, str(PORT), "--http", "--data-dir", data, "--wal", wal], stdout=logf, stderr=logf)
def kill(p):
    try: p.send_signal(signal.SIGKILL)
    except Exception: pass
    p.wait(timeout=30)
def search_vec(table, q):
    c, j = req("/tables/%s/vector_search" % table, js={"vec": "v", "query": [float(x) for x in q], "k": 5})
    assert c == 200 and j.get("ok"), (c, j)
    return [int(x) for x in j["ids"]]
def agg_sum_u32(table):
    c, j = req("/tables/%s/aggregate" % table, js={"col": "u", "op": "sum"})
    assert c == 200 and j.get("ok"), (c, j)
    return int(j.get("value", j.get("sum", j.get("result", 0))))
def main():
    base = tempfile.mkdtemp(prefix="m19wal_")
    data, wal = os.path.join(base, "data"), os.path.join(base, "wal")
    logf = open(os.path.join(base, "daemon.log"), "ab")
    p = None
    try:
        rng = np.random.default_rng(42)
        vecs = rng.standard_normal((N, DIM)).astype(np.float32)
        vecs /= np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-9)
        u32_a = np.arange(N, dtype=np.uint32)
        i64_a = (np.arange(N, dtype=np.int64) - 500) * 1000000003
        f64_a = (np.arange(N, dtype=np.float64) - 333) * 0.125 + 1e-6
        env_a = envelope(u32_a, i64_a, f64_a, vecs)
        p = start(BIN, data, wal, logf); wait_health()
        c, j = req("/tables/t/load_raw", raw=env_a)
        assert c == 200 and j.get("rows") == N, (c, j)
        ids_before = search_vec("t", vecs[0])
        u_sum_before = agg_sum_u32("t")
        kill(p); p = None
        p = start(BIN, data, wal, logf); wait_health()
        ids_after = search_vec("t", vecs[0])
        u_sum_after = agg_sum_u32("t")
        assert ids_after == ids_before, ("vec parity mismatch", ids_before, ids_after)
        assert u_sum_after == u_sum_before == int(u32_a.astype(np.int64).sum()), ("u32 parity", u_sum_before, u_sum_after)
        c, j = req("/tables/t/load_raw", raw=env_a)
        assert c == 200 and j.get("rows") == N, (c, j)
        ids_reload = search_vec("t", vecs[0])
        assert ids_reload == ids_before, ("table diverged", ids_reload)
        vecs_b = rng.standard_normal((N, DIM)).astype(np.float32)
        vecs_b /= np.maximum(np.linalg.norm(vecs_b, axis=1, keepdims=True), 1e-9)
        u32_b = (np.arange(N, dtype=np.uint32) + 7).astype(np.uint32)
        i64_b = (np.arange(N, dtype=np.int64) + 9000) * 77
        f64_b = (np.arange(N, dtype=np.float64) + 1.5) * 3.25
        env_b = envelope(u32_b, i64_b, f64_b, vecs_b)
        c, j = req("/tables/t/load_raw", raw=env_b)
        assert c == 200 and j.get("rows") == N, (c, j)
        ids_b = search_vec("t", vecs_b[0])
        u_sum_b = agg_sum_u32("t")
        assert u_sum_b == int(u32_b.astype(np.int64).sum()), ("u32 b", u_sum_b)
        kill(p); p = None
        p = start(BIN, data, wal, logf); wait_health()
        ids_b_after = search_vec("t", vecs_b[0])
        u_sum_b_after = agg_sum_u32("t")
        assert ids_b_after == ids_b, ("old WAL replayed", ids_b, ids_b_after)
        assert u_sum_b_after == u_sum_b == int(u32_b.astype(np.int64).sum()), ("old WAL replayed", u_sum_b, u_sum_b_after)
        assert u_sum_b_after != u_sum_before, "old WAL replayed: sum equals phase A"
        print("M19_WAL_I64_F64_OK rows=%d u32_a=%d u32_b=%d" % (N, u_sum_after, u_sum_b_after))
        return 0
    finally:
        if p is not None: kill(p)
        import shutil as _sh; _sh.rmtree(base, ignore_errors=True)
if __name__ == "__main__":
    import sys as _sys; _sys.exit(main())
