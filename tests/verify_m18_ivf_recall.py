#!/usr/bin/env python3
"""M18 Task3 prove-out: IVF-Flat on 256-cluster mixture (50k x 768): recall@100 >= 0.98."""
import json, os, shutil, signal, socket, struct, subprocess, sys, tempfile, time, urllib.request
import numpy as np

BIN = os.environ.get("MATRIXDBD_BIN", "/tmp/m18_ivf")
_s = socket.socket(); _s.bind(("127.0.0.1", 0)); PORT = _s.getsockname()[1]; _s.close()
BASE = "http://127.0.0.1:%d" % PORT

def req(path, js=None, raw=None):
    data = raw if raw is not None else (json.dumps(js).encode() if js is not None else None)
    r = urllib.request.Request(BASE + path, data=data, method="POST")
    if data is not None:
        r.add_header("Content-Type", "application/octet-stream" if raw is not None else "application/json")
    with urllib.request.urlopen(r, timeout=300) as resp:
        return resp.status, json.loads(resp.read().decode())

def envelope(vecs, dtype):
    rows, dim = vecs.shape
    cols = [{"name": "v", "kind": "vec", "dim": int(dim), "dtype": dtype, "offset": 0, "bytes": rows * dim * 4, "metric": "cosine"}]
    jb = json.dumps({"rows": int(rows), "columns": cols}).encode()
    return struct.pack("<I", len(jb)) + jb + vecs.astype(np.float32).tobytes()

def search(table, q, quant, nprobe=0):
    body = {"vec": "v", "query": [float(x) for x in q], "k": 100, "quant": quant, "cosine": True, "nprobe": nprobe}
    t0 = time.perf_counter()
    c, j = req("/tables/%s/vector_search" % table, js=body)
    dt = (time.perf_counter() - t0) * 1000.0
    assert c == 200 and j.get("ok"), (c, j)
    return [int(x) for x in j["ids"]], dt

def recall(got, ref, k=100):
    return len(set(got[:k]) & set(ref[:k])) / float(k)

def main():
    base = tempfile.mkdtemp(prefix="m18ivf_")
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
        queries = []
        for i in range(10):
            q = centers[(i * 37) % NC] + 0.01 * rng.standard_normal(DIM).astype(np.float32)
            queries.append(q / max(float(np.linalg.norm(q)), 1e-9))
        truth = []
        for q in queries:
            s = vecs @ q
            truth.append(np.argsort(-s, kind="stable")[:100].tolist())
        for dtype, quant in (("FP16", "fp16"), ("INT8", "int8")):
            t = "t_%s" % quant
            c, j = req("/tables/%s/load_raw" % t, raw=envelope(vecs, dtype))
            assert c == 200 and j.get("rows") == 49920, (c, j)
            pre = [search(t, q, quant, 0)[0] for q in queries]
            c, j = req("/tables/%s/build_ivf" % t, js={"nlist": 256})
            assert c == 200 and j.get("ok") and j.get("nlist") == 256, (c, j)
            post0 = [search(t, q, quant, 0)[0] for q in queries]
            assert pre == post0, "nprobe=0 must equal pre-IVF exact"
            for npb in (16, 32):
                recs, lats_e, lats_i = [], [], []
                for qi, q in enumerate(queries):
                    got, dt = search(t, q, quant, npb)
                    recs.append(recall(got, truth[qi]))
                    lats_i.append(dt)
                    _, dte = search(t, q, quant, 0)
                    lats_e.append(dte)
                rmin, rmean = min(recs), sum(recs) / len(recs)
                speed = (sum(lats_e) / len(lats_e)) / max(sum(lats_i) / len(lats_i), 1e-9)
                print("IVF_OK %s nprobe=%d recall_min=%.4f recall_mean=%.4f speedup=%.2fx" % (quant, npb, rmin, rmean, speed))
                assert rmin >= 0.98, (quant, npb, recs)
        print("IVF_RECALL_OK")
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
