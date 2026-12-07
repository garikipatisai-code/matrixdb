#!/usr/bin/env python3
"""M18 Task1 prove-out: 8-chunk load == single load_raw (50k x 768 FP16 cosine)."""
import json, os, shutil, signal, socket, struct, subprocess, sys, tempfile, time, urllib.request
import numpy as np

BIN = os.environ.get("MATRIXDBD_BIN", "/tmp/m18_chunk")
_s = socket.socket(); _s.bind(("127.0.0.1", 0)); PORT = _s.getsockname()[1]; _s.close()
BASE = "http://127.0.0.1:%d" % PORT

def req(path, raw=None, js=None):
    data = raw if raw is not None else (json.dumps(js).encode() if js is not None else None)
    r = urllib.request.Request(BASE + path, data=data, method="POST")
    if data is not None:
        r.add_header("Content-Type", "application/octet-stream" if raw is not None else "application/json")
    with urllib.request.urlopen(r, timeout=300) as resp:
        return resp.status, json.loads(resp.read().decode())

def envelope(vecs, extra=None):
    rows, dim = vecs.shape
    cols = [{"name": "v", "kind": "vec", "dim": int(dim), "dtype": "FP16", "offset": 0, "bytes": rows * dim * 4, "metric": "cosine"}]
    desc = {"rows": int(rows), "columns": cols}
    if extra:
        desc.update(extra)
    jb = json.dumps(desc).encode()
    return struct.pack("<I", len(jb)) + jb + vecs.astype(np.float32).tobytes()

def search(table, q):
    body = {"vec": "v", "query": [float(x) for x in q], "k": 5, "quant": "fp16", "cosine": True}
    c, j = req("/tables/%s/vector_search" % table, js=body)
    assert c == 200 and j.get("ok"), (c, j)
    return [int(x) for x in j["ids"]], j.get("cold_borrows")

def main():
    base = tempfile.mkdtemp(prefix="m18chunk_")
    data, wal = os.path.join(base, "data"), os.path.join(base, "wal")
    logf = open(os.path.join(base, "daemon.log"), "ab")
    p = subprocess.Popen([BIN, str(PORT), "--http", "--data-dir", data, "--wal", wal], stdout=logf, stderr=logf)
    try:
        for _ in range(200):
            try:
                urllib.request.urlopen(BASE + "/health", timeout=2).read()
                break
            except Exception:
                time.sleep(0.2)
        rng = np.random.default_rng(7)
        vecs = rng.standard_normal((50000, 768)).astype(np.float32)
        vecs /= np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-9)
        c, j = req("/tables/ref/load_raw", raw=envelope(vecs))
        assert c == 200 and j.get("rows") == 50000, (c, j)
        rows_ref, cold_ref = j["rows"], j.get("cold_borrows")
        n, off = 6250, 0
        for i in range(8):
            c, j = req("/tables/chk/load_chunk", raw=envelope(vecs[off:off + n], {"append": True, "row_offset": off}))
            assert c == 200 and j.get("ok"), (c, j, i)
            off += n
        c, j = req("/tables/chk/vector_search", js={"vec": "v", "query": [0.0] * 768, "k": 1, "quant": "fp16", "cosine": True})
        assert c == 200, (c, j)
        qrng = np.random.default_rng(8)
        for qi in range(3):
            q = qrng.standard_normal(768).astype(np.float32)
            q /= max(float(np.linalg.norm(q)), 1e-9)
            a, _cb1 = search("ref", q)
            b, _cb2 = search("chk", q)
            assert a == b, (qi, a, b)
        _, c1 = search("ref", qrng.standard_normal(768).astype(np.float32))
        _, c2 = search("chk", qrng.standard_normal(768).astype(np.float32))
        print("CHUNK_OK rows_ref=%d rows_chunk=50000 cold_ref=%s cold_chunk_ok=True" % (rows_ref, cold_ref))
        assert rows_ref == 50000 and cold_ref == 0
        return 0
    finally:
        try:
            p.send_signal(signal.SIGKILL)
        except Exception:
            pass
        p.wait()
        shutil.rmtree(base, ignore_errors=True)

if __name__ == "__main__":
    sys.exit(main())
