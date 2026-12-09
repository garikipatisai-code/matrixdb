#!/usr/bin/env python3
"""M21 Task3 TensorCore parity: 5000x32 FP16+INT8, B=32/64, search_batch vs single, QPS."""
import json, os, shutil, signal, socket, struct, subprocess, sys, tempfile, time, urllib.request
import numpy as np

BIN = os.environ.get("MATRIXDBD_BIN", "/tmp/m21t3_matrixdbd")
_s = socket.socket(); _s.bind(("127.0.0.1", 0)); PORT = _s.getsockname()[1]; _s.close()
BASE = "http://127.0.0.1:%d" % PORT

N, DIM, NL, NP = 5000, 32, 32, 8
K = 10


def req(path, js=None, raw=None, timeout=600):
    data = raw if raw is not None else (json.dumps(js).encode() if js is not None else None)
    r = urllib.request.Request(BASE + path, data=data, method="POST")
    if data is not None:
        r.add_header("Content-Type", "application/octet-stream" if raw is not None else "application/json")
    with urllib.request.urlopen(r, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode())


def envelope(vecs, dtype="FP16"):
    rows, dim = vecs.shape
    cols = [{"name": "v", "kind": "vec", "dim": int(dim), "dtype": dtype, "offset": 0,
             "bytes": rows * dim * 4, "metric": "cosine"}]
    jb = json.dumps({"rows": int(rows), "columns": cols}).encode()
    return struct.pack("<I", len(jb)) + jb + vecs.astype(np.float32).tobytes()


def wait_health():
    for _ in range(200):
        try:
            urllib.request.urlopen(BASE + "/health", timeout=2).read()
            return
        except Exception:
            time.sleep(0.2)
    raise RuntimeError("no health")


def norm(v):
    v = np.asarray(v, dtype=np.float32)
    n = np.linalg.norm(v)
    return (v / max(float(n), 1e-9)).astype(np.float32)


def main():
    base = tempfile.mkdtemp(prefix="m21t3_")
    data, wal = os.path.join(base, "data"), os.path.join(base, "wal")
    logf = open(os.path.join(base, "daemon.log"), "ab")
    p = subprocess.Popen([BIN, str(PORT), "--http", "--data-dir", data, "--wal", wal],
                         stdout=logf, stderr=logf)
    try:
        wait_health()
        rng = np.random.default_rng(123)
        vecs = rng.standard_normal((N, DIM)).astype(np.float32)
        vecs /= np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-9)

        for dtype, quant in (("FP16", "fp16"), ("INT8", "int8")):
            t = "t_%s" % quant
            c, j = req("/tables/%s/load_raw" % t, raw=envelope(vecs, dtype))
            assert c == 200 and j.get("rows") == N, (c, j)
            c, j = req("/tables/%s/build_ivf" % t, js={"nlist": NL})
            assert c == 200 and j.get("ok"), (c, j)

            for B in (32, 64):
                qs = []
                for _ in range(B):
                    q = rng.standard_normal(DIM).astype(np.float32)
                    qs.append(norm(q).tolist())

                # single
                t0 = time.perf_counter()
                serial_ids = []
                serial_scores = []
                for q in qs:
                    c, j = req("/tables/%s/vector_search" % t, js={
                        "vec": "v", "query": q, "k": K, "quant": quant,
                        "cosine": True, "nprobe": NP})
                    assert c == 200 and j.get("ok"), (c, j)
                    serial_ids.append([int(x) for x in j["ids"]])
                    serial_scores.append([float(x) for x in j["scores"]])
                t_ser = time.perf_counter() - t0

                # batch
                t0 = time.perf_counter()
                c, j = req("/tables/%s/search_batch" % t, js={
                    "vec": "v", "queries": qs, "k": K, "quant": quant,
                    "cosine": True, "nprobe": NP})
                t_b = time.perf_counter() - t0
                assert c == 200 and j.get("ok") and len(j["results"]) == B, (c, j)
                assert j.get("cold_borrows", 0) == 0, j

                overlaps = []
                for i, r in enumerate(j["results"]):
                    got_ids = [int(x) for x in r["ids"]]
                    ov = len(set(got_ids) & set(serial_ids[i])) / float(K)
                    overlaps.append(ov)
                    assert ov >= 0.9, (quant, B, i, ov, got_ids[:5], serial_ids[i][:5])
                    got_scores = [float(x) for x in r["scores"]]
                    for a, b in zip(got_scores, serial_scores[i]):
                        assert abs(a - b) < 1e-3, (quant, B, i, a, b)
                assert sum(overlaps) / len(overlaps) >= 0.99, (quant, B, overlaps)

                mult = t_ser / max(t_b, 1e-9)
                qps_ser = B / max(t_ser, 1e-9)
                qps_batch = B / max(t_b, 1e-9)
                print("TENSOR_OK dtype=%s B=%d nprobe=%d ser_s=%.4f batch_s=%.4f mult=%.2fx qps_ser=%.1f qps_batch=%.1f"
                      % (quant, B, NP, t_ser, t_b, mult, qps_ser, qps_batch))

        print("M21_TENSOR_IVF_OK N=%d D=%d" % (N, DIM))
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
