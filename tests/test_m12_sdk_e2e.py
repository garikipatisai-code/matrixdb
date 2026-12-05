"""M12 T3 end-to-end: real daemon subprocess driven through the Python SDK.

Path: load parquet -> filtered fp16 search -> durable upsert -> aggregate ->
restart replay. Asserts real subprocess behavior (no mocks). Run via pytest or
directly (`python tests/test_m12_sdk_e2e.py`); prints T3_E2E_OK and exits 0 on
success, prints FAIL details and exits 1 otherwise. Skips (exit 0) with a clear
message when the daemon binary is absent (set MATRIXDBD_BIN to override).

Spec: user M12 brief 2026-12-05 (Step 3, 5 checks); docs/plans/m12-http.md (T3).
"""

import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import traceback

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from matrixdb import MatrixDBClient

# --- fixed fixture (seed 42; oracle derives from these same arrays) ----------
N = 100_000
D = 128
K = 10
BIN = os.environ.get("MATRIXDBD_BIN", "/tmp/opencode/m12/matrixdbd_cuda")

# Per-run values, assigned in main() (tempdir + free port keep runs repeatable).
PORT = None
BASE_URL = None
WAL_DIR = None
PARQUET = None
LOG = None


def _build_fixture():
    rng = np.random.default_rng(42)
    vecs = rng.standard_normal((N, D)).astype(np.float32)
    price = rng.integers(0, 1000, N).astype(np.uint32)
    tenant = np.array(["globex" if (i % 7 == 0) else "acme" for i in range(N)])
    acl = np.array(["private" if (i % 5 == 0) else "public" for i in range(N)])
    # pin rows 5..9 so the filtered top-1 is deterministic and survives restart
    for i in range(5, 10):
        price[i] = 100 + (i - 5)
        acl[i] = "public"
        tenant[i] = "acme"
    query = vecs[5].copy()
    return vecs, price, tenant, acl, query


def _write_parquet(vecs, price, tenant, acl):
    tbl = pa.table(
        {
            "vector": pa.array(vecs.tolist(), type=pa.list_(pa.float32())),
            "price": pa.array(price, type=pa.uint32()),
            "tenant": pa.array(tenant.tolist()),
            "acl": pa.array(acl.tolist()),
        }
    )
    pq.write_table(tbl, PARQUET)


def _dict_codes(values):
    """Replicate the SDK dict encoding: first-seen order -> code, plus strings."""
    index = {}
    strings = []
    codes = np.empty(len(values), dtype=np.uint32)
    for i, v in enumerate(values):
        code = index.get(v)
        if code is None:
            code = len(strings)
            index[v] = code
            strings.append(v)
        codes[i] = code
    return strings, codes


def _free_port():
    """Bind port 0, read the assigned port, release it for the daemon to reuse."""
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]
    finally:
        s.close()


def _raw_status(raw_request):
    """Send a raw HTTP request (bypasses client path normalization); return status."""
    s = socket.create_connection(("127.0.0.1", PORT), timeout=10)
    try:
        s.sendall(raw_request)
        data = s.recv(4096)
    finally:
        s.close()
    return int(data.split(b" ", 2)[1])


def _start_daemon(logf):
    return subprocess.Popen(
        [BIN, str(PORT), "--http", "--wal", WAL_DIR],
        stderr=logf,
        stdout=subprocess.DEVNULL,
    )


def _wait_health(client, tries=50, delay=0.1):
    for _ in range(tries):
        try:
            if client.health().get("ok"):
                return True
        except Exception:
            pass
        time.sleep(delay)
    return False


def _stop_daemon(proc):
    if proc is None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def _fail(msg):
    print(f"FAIL: {msg}")
    return 1


def _expect_400(fn, label):
    """Return 0 if fn() raises HTTP 400, else a _fail() code."""
    try:
        fn()
    except RuntimeError as e:
        if "HTTP 400" in str(e):
            return 0
        return _fail(f"{label}: expected HTTP 400, got {e}")
    return _fail(f"{label}: expected HTTP 400, no error raised")


def main():
    global PORT, BASE_URL, WAL_DIR, PARQUET, LOG
    if not os.path.exists(BIN):
        print(f"SKIP: daemon binary not found at {BIN} (set MATRIXDBD_BIN)")
        return 0

    tmp = tempfile.mkdtemp(prefix="m12e2e_")
    WAL_DIR = os.path.join(tmp, "wal")
    PARQUET = os.path.join(tmp, "e2e.parquet")
    LOG = os.path.join(tmp, "d_e2e.log")
    PORT = _free_port()
    BASE_URL = f"http://127.0.0.1:{PORT}"

    vecs, price, tenant, acl, query = _build_fixture()
    _write_parquet(vecs, price, tenant, acl)
    os.makedirs(WAL_DIR, exist_ok=True)

    # fp16 load path: oracle scores use the same fp16 round-trip the engine sees.
    # (INT8 quant is not exercised in E2E; the load/search path here is fp16.)
    vecs_q = vecs.astype(np.float16).astype(np.float32)
    query_q = query.astype(np.float16).astype(np.float32)

    proc = None
    logf = open(LOG, "w")
    try:
        # --- boot daemon + poll health --------------------------------------
        proc = _start_daemon(logf)
        client = MatrixDBClient(BASE_URL)
        if not _wait_health(client):
            return _fail("daemon health never came up")
        if client.health().get("cold_borrows") != 0:
            return _fail(f"health cold_borrows={client.health().get('cold_borrows')} != 0")

        # --- CHECK1: parquet ingest -----------------------------------------
        t0 = time.perf_counter()
        r = client.load_parquet(
            "t1",
            PARQUET,
            vector="vector",
            dim=D,
            meta=["price"],
            dicts=["tenant", "acl"],
            quant="fp16",
        )
        t1 = time.perf_counter()
        if not r.get("ok") or r.get("rows") != N:
            return _fail(f"load rows mismatch: {r}")
        mb = (N * D * 4) / 1e6
        print(f"LOAD rows={r['rows']} time={t1 - t0:.3f}s {mb / (t1 - t0):.1f} MB/s")

        # --- CHECK2: filtered fp16 search vs numpy oracle -------------------
        filters = [
            {"col": "tenant", "kind": "eq", "value": "acme"},
            {"col": "acl", "kind": "eq", "value": "public"},
            {"col": "price", "kind": "le", "value": 500},
        ]
        resp = client.vector_search("t1", query, k=K, quant="fp16", filters=filters)
        mask = (tenant == "acme") & (acl == "public") & (price <= 500)
        scores = vecs_q @ query_q
        expected_top1 = int(np.argmax(np.where(mask, scores, -np.inf)))
        ids = resp.get("ids", [])
        if not ids or ids[0] != expected_top1:
            return _fail(f"top1 {ids[:1]} != oracle {expected_top1}")
        if len(ids) != K:
            return _fail(f"expected {K} ids, got {len(ids)}: {ids}")
        if "cold_borrows" not in resp:
            return _fail("response missing cold_borrows field")
        if resp.get("cold_borrows") != 0:
            return _fail(f"cold_borrows={resp.get('cold_borrows')} != 0")
        print(f"SEARCH gpu_ms={resp.get('gpu_ms')} top1={ids[0]} oracle={expected_top1}")

        # --- CHECK3: durable upsert revokes row 5 ---------------------------
        client.upsert("t1", "acl", 5, "private")
        top1_before = ids[0]
        mask3 = mask.copy()
        mask3[5] = False
        oracle3 = int(np.argmax(np.where(mask3, scores, -np.inf)))
        resp3 = client.vector_search("t1", query, k=K, quant="fp16", filters=filters)
        ids3 = resp3.get("ids", [])
        if not ids3:
            return _fail("empty ids3 after revoke")
        if len(ids3) != K:
            return _fail(f"expected {K} ids3, got {len(ids3)}: {ids3}")
        if 5 in ids3:
            return _fail(f"row 5 still present after revoke: {ids3}")
        if ids3[0] != oracle3:
            return _fail(f"top1 {ids3[0]} != oracle3 {oracle3}")
        print(f"UPSERT revoked row5 top1 {top1_before} -> {ids3[0]} oracle3={oracle3}")

        # --- CHECK4: grouped + scalar aggregate vs numpy oracle -------------
        strings, _ = _dict_codes(tenant)
        agg = client.aggregate("t1", "price", op="sum", group_by="tenant")
        expected = {s: int(price[tenant == s].sum()) for s in strings}
        got = {strings[g["id"]]: int(g["value"]) for g in agg.get("groups", [])}
        if got != expected:
            return _fail(f"group agg {got} != oracle {expected}")
        scalar = client.aggregate("t1", "price", op="sum")
        if int(scalar.get("value", -1)) != int(price.sum()):
            return _fail(f"scalar sum {scalar.get('value')} != {int(price.sum())}")
        print(f"AGG groups={got} scalar={scalar.get('value')}")

        # --- CHECK5: restart same WAL, reload, revoke persists --------------
        _stop_daemon(proc)
        proc = None
        proc = _start_daemon(logf)
        client = MatrixDBClient(BASE_URL)
        if not _wait_health(client):
            return _fail("daemon restart health never came up")
        rl = client.load_parquet(
            "t1",
            PARQUET,
            vector="vector",
            dim=D,
            meta=["price"],
            dicts=["tenant", "acl"],
            quant="fp16",
        )
        if not rl.get("ok") or rl.get("rows") != N:
            return _fail(f"reload rows mismatch: {rl}")
        resp5 = client.vector_search("t1", query, k=K, quant="fp16", filters=filters)
        ids5 = resp5.get("ids", [])
        if not ids5:
            return _fail("empty ids5 after restart")
        if len(ids5) != K:
            return _fail(f"expected {K} ids5, got {len(ids5)}: {ids5}")
        if 5 in ids5:
            return _fail(f"row 5 resurrected after restart: {ids5}")
        if ids5[0] != oracle3:
            return _fail(f"top1 {ids5[0]} != oracle3 {oracle3} after restart")
        print("RESTART_OK")

        # --- CHECK6: malformed input rejected with HTTP 400 -----------------
        rc = _expect_400(
            lambda: client.vector_search(
                "t1", query, k=K, quant="fp16", filters={"col": "acl"}
            ),
            "filters-as-object",
        )
        if rc:
            return rc
        rc = _expect_400(
            lambda: client.vector_search("t1", query, k=100, quant="fp16", filters=filters),
            "k=100",
        )
        if rc:
            return rc
        trav = _raw_status(
            b"GET /tables/../x/vector_search HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\nConnection: close\r\n\r\n"
        )
        if trav != 400:
            return _fail(f"path traversal status {trav} != 400")
        print("MALFORMED_OK")

        print("T3_E2E_OK")
        return 0
    except Exception:  # noqa: BLE001 - report any failure verbatim
        print(traceback.format_exc())
        return _fail("exception (full traceback above)")
    finally:
        _stop_daemon(proc)
        logf.close()
        shutil.rmtree(tmp, ignore_errors=True)


def test_t3_e2e():
    assert main() == 0


if __name__ == "__main__":
    sys.exit(main())