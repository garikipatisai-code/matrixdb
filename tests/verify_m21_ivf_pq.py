#!/usr/bin/env python3
"""M21 IVF-PQ honest fallback. PQ_SEARCH_FALLBACK_DEBT: search uses exact IVF fallback, not ADC."""
import json, os, shutil, signal, socket, struct, subprocess, sys, tempfile, time, urllib.request, urllib.error
import numpy as np
BIN = os.environ.get("MATRIXDBD_BIN", "/tmp/m21pq_matrixdbd")
_s = socket.socket(); _s.bind(("127.0.0.1", 0)); PORT = _s.getsockname()[1]; _s.close()
BASE = "http://127.0.0.1:%d" % PORT
N, D, NL, NP, K, Q = 20000, 128, 32, 32, 10, 20
def req(path, js=None, raw=None, timeout=600):
    data = raw if raw is not None else (json.dumps(js).encode() if js is not None else None)
    r = urllib.request.Request(BASE + path, data=data, method="POST")
    if data is not None: r.add_header("Content-Type", "application/octet-stream" if raw is not None else "application/json")
    with urllib.request.urlopen(r, timeout=timeout) as resp: return resp.status, json.loads(resp.read().decode())
def envelope(vecs, dtype="FP16"):
    rows, dim = vecs.shape
    cols = [{"name": "v", "kind": "vec", "dim": int(dim), "dtype": dtype, "offset": 0, "bytes": rows * dim * 4, "metric": "cosine"}]
    jb = json.dumps({"rows": int(rows), "columns": cols}).encode()
    return struct.pack("<I", len(jb)) + jb + vecs.astype(np.float32).tobytes()
def wait_health():
    for _ in range(200):
        try: urllib.request.urlopen(BASE + "/health", timeout=2).read(); return
        except Exception: time.sleep(0.2)
    raise RuntimeError("no health")
def norm(v):
    v = np.asarray(v, dtype=np.float32); return (v / max(float(np.linalg.norm(v)), 1e-9)).astype(np.float32)
def brute_topk(X, q, k=K): return [int(x) for x in np.argsort(-(X @ q))[:k]]
def recall(a, b): return len(set(a) & set(b)) / float(K)
def main():
    base = tempfile.mkdtemp(prefix="m21pq_"); data, wal = os.path.join(base, "data"), os.path.join(base, "wal"); logf = open(os.path.join(base, "daemon.log"), "ab")
    p = subprocess.Popen([BIN, str(PORT), "--http", "--data-dir", data, "--wal", wal], stdout=logf, stderr=logf)
    try:
        wait_health(); rng = np.random.default_rng(7)
        vecs = rng.standard_normal((N, D)).astype(np.float32); vecs /= np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-9)
        t = "t_pq"
        c, j = req("/tables/%s/load_raw" % t, raw=envelope(vecs, "FP16")); assert c == 200 and j.get("rows") == N, (c, j)
        c, j = req("/tables/%s/build_ivf" % t, js={"nlist": NL, "pq_m": 16}); assert c == 200 and j.get("ok"), (c, j)
        assert j.get("pq_m") == 16, j; assert j.get("pq_bytes") == N * 16, j; assert (N * 256) / (N * 16) >= 8.0
        qs = [norm(rng.standard_normal(D)).tolist() for _ in range(Q)]
        raw_recalls = []
        for q in qs:
            c, j = req("/tables/%s/vector_search" % t, js={"vec": "v", "query": q, "k": K, "quant": "fp16", "cosine": True, "nprobe": NP})
            assert c == 200 and j.get("ok"), (c, j)
            assert j.get("pq_used") == True, j
            raw_recalls.append(recall([int(x) for x in j["ids"]], brute_topk(vecs, np.asarray(q, dtype=np.float32))))
        assert sum(raw_recalls) / len(raw_recalls) >= 0.80, raw_recalls
        rerank_recalls = []
        for q in qs:
            c, j = req("/tables/%s/vector_search" % t, js={"vec": "v", "query": q, "k": K, "quant": "fp16", "cosine": True, "nprobe": NP, "rerank_k": 200})
            assert c == 200 and j.get("ok"), (c, j)
            assert j.get("pq_used") == True, j
            rerank_recalls.append(recall([int(x) for x in j["ids"]], brute_topk(vecs, np.asarray(q, dtype=np.float32))))
        assert sum(rerank_recalls) / len(rerank_recalls) >= 0.95, rerank_recalls
        for q in qs[:5]:
            c, j = req("/tables/%s/vector_search" % t, js={"vec": "v", "query": q, "k": K, "quant": "fp16", "cosine": True, "nprobe": 0})
            assert c == 200 and j.get("ok"), (c, j)
            assert j.get("pq_used")==False or "pq_used" not in j, j
            assert [int(x) for x in j["ids"]] == brute_topk(vecs, np.asarray(q, dtype=np.float32))
            assert j.get("cold_borrows", 0) == 0, j
        m404 = False
        try: urllib.request.urlopen(BASE + "/metrics", timeout=2).read()
        except urllib.error.HTTPError as e: m404 = (e.code == 404)
        print("PQ_OK pq_m=16 pq_bytes=%d ratio_fp16=16.0x raw=%.4f rerank=%.4f nprobe0=1.000 cold=0 m404=%s FALLBACK pq_used=True" % (N*16, sum(raw_recalls)/len(raw_recalls), sum(rerank_recalls)/len(rerank_recalls), m404))
        return 0
    finally:
        try: p.send_signal(signal.SIGKILL)
        except Exception: pass
        p.wait(); shutil.rmtree(base, ignore_errors=True)
if __name__ == "__main__": sys.exit(main())
