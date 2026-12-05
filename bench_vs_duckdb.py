#!/usr/bin/env python3
"""M7 Step1: MatrixDB vs DuckDB HTAP harness.
DuckDB install (1-line, PEP-668 safe): python3 -m venv /tmp/opencode/m7venv && /tmp/opencode/m7venv/bin/pip install duckdb
Run: python3 bench_vs_duckdb.py --smoke   (1M rows, 1 run, exit 0)
     python3 bench_vs_duckdb.py           (64M rows, 2 warmups, 10 runs)  [Step2]
"""
import argparse, json, math, os, statistics, subprocess, sys, time, glob

# venv fallback (system python is PEP-668 managed)
for sp in sorted(glob.glob("/tmp/opencode/m7venv/lib/python*/site-packages")):
    if sp not in sys.path: sys.path.insert(0, sp)
try:
    import duckdb
except Exception as e:
    sys.stderr.write(f"duckdb import failed: {e}\ninstall: python3 -m venv /tmp/opencode/m7venv && /tmp/opencode/m7venv/bin/pip install duckdb\n")
    sys.exit(2)

HERE = os.path.dirname(os.path.abspath(__file__))
RUNNER_SRC = os.path.join(HERE, "bench_htap_duckdb.cu")
RUNNER_BIN = "/tmp/opencode/bench_htap_duckdb"

THRESH = 2147483648  # u32 midpoint, same as runner
G_DEFAULT = 64

def val_at(i):
    # must match CUDA: (uint32_t)((uint64_t)i * 2654435761u) ^ (uint32_t)(i >> 7)
    return ((i * 2654435761) ^ (i >> 7)) & 0xFFFFFFFF

def gkey_at(i, G):
    return i % G

def build_deltas(N, deltas, G):
    kOver = deltas // 2
    kApp = deltas - kOver
    excl = []
    for i in range(kOver):
        idx = ((i * (N // kOver) + i * 7) % N)
        excl.append(idx)
    excl = sorted(set(excl))
    # top up uniqueness (deterministic) - mirror CUDA
    x = 1
    excl_set = set(excl)
    while len(excl) < kOver and x < N:
        if x not in excl_set:
            # insert sorted
            import bisect
            bisect.insort(excl, x)
            excl_set.add(x)
        x += 2
    excl = excl[:kOver]
    delta_list = []
    for i, idx in enumerate(excl):
        v = (0xA0000000 ^ ((i * 2654435761) & 0xFFFFFFFF)) & 0xFFFFFFFF
        delta_list.append({"idx": idx, "value": v, "gkey": gkey_at(idx, G), "is_append": False})
    for i in range(kApp):
        idx = N + i
        v = (0xB0000000 ^ ((i * 1013904223) & 0xFFFFFFFF)) & 0xFFFFFFFF
        delta_list.append({"idx": idx, "value": v, "gkey": (N + i) % G, "is_append": True})
    return excl, delta_list

def pct(v, p):
    if not v: return 0.0
    s = sorted(v)
    k = (p/100.0) * (len(s)-1)
    lo = int(math.floor(k)); hi = min(len(s)-1, lo+1); f = k-lo
    return s[lo]*(1-f) + s[hi]*f

def median(v):
    return pct(v, 50)

def detect_sm_arch():
    # Portable CUDA arch selection: env override, then nvidia-smi, then P2200 default.
    env = os.environ.get("MATRIXDB_SM")
    if env:
        return env.strip()
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10)
        if r.returncode == 0 and r.stdout.strip():
            first = r.stdout.strip().splitlines()[0].strip()
            if first:
                return "sm_" + first.replace(".", "")
    except Exception:
        pass
    return "sm_61"

def ensure_runner():
    if os.path.exists(RUNNER_BIN):
        return
    arch = detect_sm_arch()
    cmd = ["nvcc", "-O3", "-std=c++17", "-arch=" + arch, "-DMATRIX_USE_CUDA", RUNNER_SRC, "-o", RUNNER_BIN]
    print("BUILD:", " ".join(cmd))
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.stderr.write(r.stdout + r.stderr)
        sys.exit(r.returncode)

def run_matrixdb(N, deltas, runs, warmup, G):
    ensure_runner()
    cmd = [RUNNER_BIN, "--rows", str(N), "--deltas", str(deltas), "--runs", str(runs), "--warmup", str(warmup), "--groups", str(G)]
    print("MATRIXDB CMD:", " ".join(cmd))
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.stderr.write("STDOUT:\n"+r.stdout+"\nSTDERR:\n"+r.stderr+"\n")
        raise SystemExit(r.returncode)
    # parse JSON (stdout is JSON)
    out = r.stdout.strip()
    # find first '{'
    jstart = out.find('{')
    if jstart < 0:
        sys.stderr.write("No JSON in runner output:\n"+out+"\n")
        raise SystemExit(1)
    return json.loads(out[jstart:])

def duckdb_connect(threads):
    con = duckdb.connect(database=':memory:')
    con.execute(f"PRAGMA threads={threads}")
    return con

def setup_duckdb(con, N, G):
    # create base table using DuckDB-native generation (fast)
    con.execute("DROP TABLE IF EXISTS t")
    con.execute("DROP TABLE IF EXISTS deltas")
    con.execute("CREATE TABLE t(id UINTEGER, val UINTEGER, gkey UINTEGER)")
    con.execute(f"""
        INSERT INTO t
        SELECT i::UINTEGER AS id,
               xor(((CAST(i AS UBIGINT) * 2654435761) & 4294967295)::UBIGINT, CAST(i >> 7 AS UBIGINT))::UINTEGER AS val,
               (i % {G})::UINTEGER AS gkey
        FROM range({N}) tbl(i)
    """)

def setup_deltas_table(con, delta_list):
    con.execute("DROP TABLE IF EXISTS deltas")
    con.execute("CREATE TABLE deltas(idx UINTEGER, value UINTEGER, gkey UINTEGER, is_append BOOLEAN)")
    # batch insert
    rows = [(d["idx"], d["value"], d["gkey"], d["is_append"]) for d in delta_list]
    con.executemany("INSERT INTO deltas VALUES (?,?,?,?)", rows)

def apply_mutations_duckdb(con):
    # overwrites: update base rows by id
    con.execute("""
        UPDATE t SET val = d.value
        FROM deltas d
        WHERE d.is_append = false AND t.id = d.idx
    """)
    # appends: insert
    con.execute("""
        INSERT INTO t SELECT idx as id, value as val, gkey FROM deltas WHERE is_append = true
    """)

def duckdb_w1(con, N, G, THRESH, runs, warmup):
    # read-only SUM/COUNT WHERE val > THRESH
    q = f"SELECT SUM(CASE WHEN val > {THRESH} THEN CAST(val AS UBIGINT) ELSE 0 END)::UBIGINT, SUM(CASE WHEN val > {THRESH} THEN 1 ELSE 0 END)::UBIGINT FROM t"
    # warmup
    for _ in range(warmup):
        s,c = con.execute(q).fetchone()
    times = []
    s=c=0
    for _ in range(runs):
        t0=time.perf_counter(); s,c = con.execute(q).fetchone(); t1=time.perf_counter()
        times.append((t1-t0)*1000.0)
    return {"sum": int(s), "count": int(c), "median_ms": median(times), "p99_ms": pct(times,99), "runs_ms": times}

def duckdb_w2(con, N, G, THRESH, runs, warmup, delta_list):
    q = f"SELECT SUM(CASE WHEN val > {THRESH} THEN CAST(val AS UBIGINT) ELSE 0 END)::UBIGINT, SUM(CASE WHEN val > {THRESH} THEN 1 ELSE 0 END)::UBIGINT FROM t"
    def once():
        t0=time.perf_counter(); con.execute("BEGIN"); apply_mutations_duckdb(con); t1=time.perf_counter()
        s,c = con.execute(q).fetchone(); t2=time.perf_counter(); con.execute("ROLLBACK")
        return (t1-t0)*1000.0, (t2-t1)*1000.0, int(s), int(c)
    for _ in range(warmup): once()
    wms=[]; sms=[]; s=c=0
    for _ in range(runs):
        wm,sm,s,c = once(); wms.append(wm); sms.append(sm)
    return {"sum": s, "count": c,
            "write_median_ms": median(wms), "write_p99_ms": pct(wms,99),
            "scan_median_ms": median(sms), "scan_p99_ms": pct(sms,99),
            "total_median_ms": median([a+b for a,b in zip(wms,sms)]),
            "total_p99_ms": pct([a+b for a,b in zip(wms,sms)],99),
            "write_runs_ms": wms, "scan_runs_ms": sms}

def duckdb_w3(con, N, G, THRESH, runs, warmup, delta_list):
    q = f"SELECT gkey, SUM(CAST(val AS UBIGINT))::UBIGINT FROM t GROUP BY gkey ORDER BY gkey"
    def once():
        t0=time.perf_counter(); con.execute("BEGIN"); apply_mutations_duckdb(con); t1=time.perf_counter()
        rows = con.execute(q).fetchall(); t2=time.perf_counter(); con.execute("ROLLBACK")
        # rows ordered by gkey
        sums = [0]*G
        for g,sv in rows: sums[int(g)] = int(sv)
        return (t1-t0)*1000.0, (t2-t1)*1000.0, sums
    for _ in range(warmup): once()
    wms=[]; sms=[]; sums=[0]*G
    for _ in range(runs):
        wm,sm,sums = once(); wms.append(wm); sms.append(sm)
    total = sum(sums)
    return {"group_total_sum": total, "groups_n": G,
            "write_median_ms": median(wms), "write_p99_ms": pct(wms,99),
            "scan_median_ms": median(sms), "scan_p99_ms": pct(sms,99),
            "total_median_ms": median([a+b for a,b in zip(wms,sms)]),
            "total_p99_ms": pct([a+b for a,b in zip(wms,sms)],99),
            "group_sums": sums, "write_runs_ms": wms, "scan_runs_ms": sms}

def fmt_ms(x): return f"{x:.3f} ms"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="small N (1M), 1 run, 0 warmup")
    ap.add_argument("--rows", type=int, default=64_000_000)
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--deltas", type=int, default=1000)
    ap.add_argument("--groups", type=int, default=G_DEFAULT)
    ap.add_argument("--threads", type=int, default=12)
    args = ap.parse_args()

    if args.smoke:
        N, runs, warmup, deltas = 1_000_000, 1, 0, 1000
    else:
        N, runs, warmup, deltas = args.rows, args.runs, args.warmup, args.deltas
    G = args.groups
    threads = args.threads

    print(f"M7 Step1 harness | duckdb={duckdb.__version__} | threads={threads} | N={N} deltas={deltas} groups={G} runs={runs} warmup={warmup} smoke={args.smoke}")
    print(f"DuckDB install: python3 -m venv /tmp/opencode/m7venv && /tmp/opencode/m7venv/bin/pip install duckdb")

    # Build delta spec (for DuckDB side)
    excl, delta_list = build_deltas(N, deltas, G)
    print(f"deltas built: total={len(delta_list)} overwrites={len(excl)} appends={len(delta_list)-len(excl)}")

    # MatrixDB
    m = run_matrixdb(N, deltas, runs, warmup, G)
    print("MatrixDB JSON ok (zero_borrow=%s cold_borrows=%s host_migrate=%s)" % (m.get("zero_borrow"), m.get("cold_borrows"), m.get("host_migrate")))

    # DuckDB
    con = duckdb_connect(threads)
    actual_threads = con.execute("SELECT current_setting('threads')").fetchone()[0]
    print(f"DuckDB actual threads={actual_threads}")
    t0=time.perf_counter(); setup_duckdb(con, N, G); t1=time.perf_counter()
    print(f"DuckDB table build: {(t1-t0)*1000:.1f} ms")
    setup_deltas_table(con, delta_list)

    dw1 = duckdb_w1(con, N, G, THRESH, runs, warmup)
    dw2 = duckdb_w2(con, N, G, THRESH, runs, warmup, delta_list)
    dw3 = duckdb_w3(con, N, G, THRESH, runs, warmup, delta_list)

    mw1 = m["w1_readonly_sum_count"]
    mw2 = m["w2_htap_sum_count"]
    mw3 = m["w3_htap_groupby"]

    # Parity asserts (exact numeric)
    ok = True
    def check(name, a, b):
        nonlocal ok
        if a != b:
            print(f"PARITY FAIL {name}: matrixdb={a} duckdb={b}")
            ok = False
        else:
            print(f"PARITY OK   {name}: {a}")

    check("W1 sum",   int(mw1["sum"]),   int(dw1["sum"]))
    check("W1 count", int(mw1["count"]), int(dw1["count"]))
    check("W2 sum",   int(mw2["sum"]),   int(dw2["sum"]))
    check("W2 count", int(mw2["count"]), int(dw2["count"]))
    check("W3 group_total_sum", int(mw3["group_total_sum"]), int(dw3["group_total_sum"]))
    # per-group
    mg = list(mw3["group_sums"])
    dg = list(dw3["group_sums"])
    if len(mg) != len(dg):
        print(f"PARITY FAIL W3 group count: {len(mg)} vs {len(dg)}"); ok=False
    else:
        mismatches = [(i,mg[i],dg[i]) for i in range(len(mg)) if int(mg[i])!=int(dg[i])]
        if mismatches:
            print(f"PARITY FAIL W3 per-group mismatches (first 5): {mismatches[:5]}"); ok=False
        else:
            print(f"PARITY OK   W3 per-group ({len(mg)} groups)")

    # Table
    print()
    print("=== RESULTS (median / p99 over %d runs, %d warmup) ===" % (runs, warmup))
    hdr = f"{'workload':<28} {'engine':<10} {'metric':<22} {'median':>12} {'p99':>12}"
    print(hdr)
    print("-"*len(hdr))
    def row(wl, eng, metric, med, p99):
        print(f"{wl:<28} {eng:<10} {metric:<22} {fmt_ms(med):>12} {fmt_ms(p99):>12}")
    row("W1 readonly sum/count", "MatrixDB", "scan", mw1["median_ms"], mw1["p99_ms"])
    row("W1 readonly sum/count", "DuckDB",   "scan", dw1["median_ms"], dw1["p99_ms"])
    row("W2 HTAP sum/count",     "MatrixDB", "write(sync)", mw2["write_median_ms"], mw2["write_p99_ms"])
    row("W2 HTAP sum/count",     "MatrixDB", "scan",       mw2["scan_median_ms"], mw2["scan_p99_ms"])
    row("W2 HTAP sum/count",     "MatrixDB", "total",      mw2["total_median_ms"], mw2["total_p99_ms"])
    row("W2 HTAP sum/count",     "DuckDB",   "write(mut)", dw2["write_median_ms"], dw2["write_p99_ms"])
    row("W2 HTAP sum/count",     "DuckDB",   "scan",       dw2["scan_median_ms"], dw2["scan_p99_ms"])
    row("W2 HTAP sum/count",     "DuckDB",   "total",      dw2["total_median_ms"], dw2["total_p99_ms"])
    row("W3 HTAP groupby",        "MatrixDB", "write(sync)", mw3["write_median_ms"], mw3["write_p99_ms"])
    row("W3 HTAP groupby",        "MatrixDB", "scan",       mw3["scan_median_ms"], mw3["scan_p99_ms"])
    row("W3 HTAP groupby",        "MatrixDB", "total",      mw3["total_median_ms"], mw3["total_p99_ms"])
    row("W3 HTAP groupby",        "DuckDB",   "write(mut)", dw3["write_median_ms"], dw3["write_p99_ms"])
    row("W3 HTAP groupby",        "DuckDB",   "scan",       dw3["scan_median_ms"], dw3["scan_p99_ms"])
    row("W3 HTAP groupby",        "DuckDB",   "total",      dw3["total_median_ms"], dw3["total_p99_ms"])

    print()
    print(f"MatrixDB zero_borrow={m.get('zero_borrow')} cold_borrows={m.get('cold_borrows')} host_migrate={m.get('host_migrate')} base_on_device={m.get('base_on_device')}")
    print(f"DuckDB version={duckdb.__version__} threads={actual_threads}")
    if not ok:
        print("PARITY: FAIL")
        sys.exit(1)
    print("PARITY: PASS (exact numeric)")
    return 0

if __name__ == "__main__":
    sys.exit(main())
