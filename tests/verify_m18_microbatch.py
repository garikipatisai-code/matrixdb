#!/usr/bin/env python3
"""M18 Task4b prove-out: concurrent singles get micro-batched (parity + QPS)."""
import json, os, shutil, signal, socket, struct, subprocess, sys, tempfile, threading, time, urllib.request
import numpy as np

BIN = os.environ.get("MATRIXDBD_BIN", "/tmp/m18_ivf")
_s = socket.socket(); _s.bind(("127.0.0.1", 0)); PORT = _s.getsockname()[1]; _s.close()
BASE = "http://127.0.0.1:%d" % PORT

def req(path, js, timeout=300):
    r = urllib.request.Request(BASE + path, data=json.dumps(js).encode(), method="POST")
    r.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(r, timeout=timeout) as resp:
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
    base = tempfile.mkdtemp(prefix="m18mb_")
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
        NC, RPC, DIM = 256, 195, 768
        centers = rng.standard_normal((NC, DIM)).astype(np.float32)
        centers /= np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-9)
        vecs = np.empty((NC * RPC, DIM), dtype=np.float32)
        for i in range(NC):
            block = centers[i] + 0.03 * rng.standard_normal((RPC, DIM)).astype(np.float32)
            block /= np.maximum(np.linalg.norm(block, axis=1, keepdims=True), 1e-9)
            vecs[i * RPC:(i + 1) * RPC] = block
        assert vecs.shape[0] == 49920
        c, j = raw("/tables/t/load_raw", envelope(vecs))
        assert c == 200 and j.get("rows") == 49920, (c, j)
        c, j = req("/tables/t/build_ivf", {"nlist": 256})
        assert c == 200 and j.get("ok"), (c, j)
        qs = []
        for i in range(64):
            q = centers[(i * 37) % NC] + 0.01 * rng.standard_normal(DIM).astype(np.float32)
            qs.append((q / max(float(np.linalg.norm(q)), 1e-9)).tolist())
        body = lambda q: {"vec": "v", "query": q, "k": 10, "quant": "fp16", "cosine": True, "nprobe": 8}
        t0 = time.perf_counter()
        serial = [req("/tables/t/vector_search", body(q))[1] for q in qs]
        t_ser = time.perf_counter() - t0
        assert all(s.get("ok") for s in serial)
        for s in serial:
            assert s.get("cold_borrows") == 0, s
        res, lats, errs = [None] * 64, [0.0] * 64, []
        def worker(i):
            t1 = time.perf_counter()
            try:
                c, j = req("/tables/t/vector_search", body(qs[i]))
                lats[i] = (time.perf_counter() - t1) * 1000.0
                res[i] = j
            except Exception as e:
                errs.append(str(e))
        t0 = time.perf_counter()
        ts = [threading.Thread(target=worker, args=(i,)) for i in range(64)]
        for t in ts: t.start()
        for t in ts: t.join()
        t_conc = time.perf_counter() - t0
        assert not errs, errs
        assert all(r and r.get("ok") for r in res)
        for i, r in enumerate(res):
            assert [int(x) for x in r["ids"]] == [int(x) for x in serial[i]["ids"]], i
        qps_ser, qps_conc = 64 / t_ser, 64 / t_conc
        print("UBATCH_OK ser_s=%.2f conc_s=%.2f qps_ser=%.1f qps_conc=%.1f boost=%.2fx p50_conc_ms=%.1f" % (t_ser, t_conc, qps_ser, qps_conc, qps_conc / max(qps_ser, 1e-9), sorted(lats)[32]))
        assert qps_conc >= qps_ser, "micro-batch must not regress concurrent throughput"
        print("UBATCH_PARITY_OK")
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
