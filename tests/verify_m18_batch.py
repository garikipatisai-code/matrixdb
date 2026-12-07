#!/usr/bin/env python3
"""M18 Task4 prove-out: search_batch parity + QPS multiplier."""
import json, os, shutil, signal, socket, struct, subprocess, sys, tempfile, time, urllib.request
import numpy as np

BIN = os.environ.get("MATRIXDBD_BIN", "/tmp/m18_ivf")
_s = socket.socket(); _s.bind(("127.0.0.1", 0)); PORT = _s.getsockname()[1]; _s.close()
BASE = "http://127.0.0.1:%d" % PORT

def req(path, js):
    r = urllib.request.Request(BASE + path, data=json.dumps(js).encode(), method="POST")
    r.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(r, timeout=600) as resp:
        return resp.status, json.loads(resp.read().decode())

def envelope(vecs, dtype="FP16"):
    rows, dim = vecs.shape
    cols = [{"name": "v", "kind": "vec", "dim": int(dim), "dtype": dtype, "offset": 0, "bytes": rows * dim * 4, "metric": "cosine"}]
    jb = json.dumps({"rows": int(rows), "columns": cols}).encode()
    return struct.pack("<I", len(jb)) + jb + vecs.astype(np.float32).tobytes()

def raw(path, env):
    r = urllib.request.Request(BASE + path, data=env, method="POST")
    r.add_header("Content-Type", "application/octet-stream")
    with urllib.request.urlopen(r, timeout=600) as resp:
        return resp.status, json.loads(resp.read().decode())

def main():
    base = tempfile.mkdtemp(prefix="m18batch_")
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
        rng = np.random.default_rng(11)
        vecs = rng.standard_normal((20000, 768)).astype(np.float32)
        vecs /= np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-9)
        c, j = raw("/tables/t/load_raw", envelope(vecs))
        assert c == 200 and j.get("rows") == 20000, (c, j)
        c, j = req("/tables/t/build_ivf", {"nlist": 64})
        assert c == 200 and j.get("ok"), (c, j)
        qs = []
        for i in range(128):
            q = rng.standard_normal(768).astype(np.float32)
            qs.append((q / max(float(np.linalg.norm(q)), 1e-9)).tolist())
        for npb in (0, 8):
            t0 = time.perf_counter()
            serial = []
            for q in qs:
                c, j = req("/tables/t/vector_search", {"vec": "v", "query": q, "k": 10, "quant": "fp16", "cosine": True, "nprobe": npb})
                assert c == 200 and j.get("ok"), (c, j)
                serial.append(([int(x) for x in j["ids"]], [float(x) for x in j["scores"]]))
            t_ser = time.perf_counter() - t0
            t0 = time.perf_counter()
            c, j = req("/tables/t/search_batch", {"vec": "v", "queries": qs, "k": 10, "quant": "fp16", "cosine": True, "nprobe": npb})
            t_b = time.perf_counter() - t0
            assert c == 200 and j.get("ok") and len(j["results"]) == 128, (c, j)
            assert j.get("cold_borrows") == 0, j
            for i, r in enumerate(j["results"]):
                got_ids = [int(x) for x in r["ids"]]
                assert got_ids == serial[i][0], (npb, i, got_ids[:3], serial[i][0][:3])
                for a, b in zip([float(x) for x in r["scores"]], serial[i][1]):
                    assert abs(a - b) < 1e-3, (npb, i, a, b)
            mult = t_ser / max(t_b, 1e-9)
            print("BATCH_OK nprobe=%d ser_s=%.2f batch_s=%.2f mult=%.2fx qps_ser=%.1f qps_batch=%.1f" % (npb, t_ser, t_b, mult, 128 / t_ser, 128 / t_b))
        print("BATCH_PARITY_OK")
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
