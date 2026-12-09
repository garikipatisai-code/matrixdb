#!/usr/bin/env python3
"""
Standalone MatrixDB GPU Benchmark Runner for Lightning AI / Any Linux CUDA VM (A100 / L4 / T4 / H100).

Runs:
  Part 1: Official VectorDBBench Cohere 1M & 10M (FP16 + INT8 + 1% & 99% filters),
          measuring BOTH qps_conc_single (64 concurrent single-query via micro-batcher)
          AND qps_batch (B=128).
  Part 2: Same-VM HTAP GROUP BY (64M rows + 1,000 live mutations) vs DuckDB (exact numeric parity).

Usage:
  python3 run_gpu_benchmark.py
  python3 run_gpu_benchmark.py --mode smoke --skip-htap
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO_URL = "https://github.com/garikipatisai-code/matrixdb.git"


def run(cmd, cwd=None, env=None, capture=False):
    shown = " ".join(str(c) for c in cmd) if isinstance(cmd, list) else cmd
    print(f"\n$ {shown}", flush=True)
    res = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        shell=isinstance(cmd, str),
        text=True,
        capture_output=capture,
    )
    if res.returncode != 0:
        if capture:
            if res.stdout:
                print(res.stdout)
            if res.stderr:
                print(res.stderr, file=sys.stderr)
        sys.exit(f"ERROR: command failed with exit {res.returncode}: {shown}")
    return res.stdout.strip() if capture else ""


def detect_gpu():
    if not shutil.which("nvidia-smi") or not shutil.which("nvcc"):
        sys.exit("ERROR: both nvidia-smi and nvcc are required on PATH.")
    name = run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture=True).splitlines()[0].strip()
    vram_mb = int(run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"], capture=True).splitlines()[0].strip())
    cc = run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"], capture=True).splitlines()[0].strip()
    sm = cc.replace(".", "")
    upper = name.upper()
    if "H100" in upper:
        tag = "H100"
    elif "A100" in upper:
        tag = "A100"
    elif "L4" in upper:
        tag = "L4"
    elif "T4" in upper:
        tag = "T4"
    else:
        tag = "".join(c if c.isalnum() else "_" for c in name).strip("_")[:24] or "GPU"
    return name, tag, sm, vram_mb, os.cpu_count() or 1


def ensure_deps():
    pkgs = ["numpy", "vectordb-bench", "datasets", "huggingface_hub", "duckdb"]
    run([sys.executable, "-m", "pip", "install", "-q", "--upgrade"] + pkgs)


def resolve_repo(repo_dir_arg, work_dir):
    if repo_dir_arg:
        repo_dir = Path(repo_dir_arg).resolve()
    elif (Path.cwd() / "src" / "matrixdbd.cpp").is_file() and (Path.cwd() / ".git").exists():
        repo_dir = Path.cwd().resolve()
    else:
        repo_dir = (work_dir / "matrixdb").resolve()

    work_dir.mkdir(parents=True, exist_ok=True)
    if not (repo_dir / ".git").exists():
        run(["git", "clone", REPO_URL, str(repo_dir)])
    else:
        run(["git", "fetch", "origin", "--tags"], cwd=repo_dir)
        run(["git", "pull", "--ff-only", "origin", "main"], cwd=repo_dir)
    commit = run(["git", "rev-parse", "--short", "HEAD"], cwd=repo_dir, capture=True)
    return repo_dir, commit


def build_binaries(repo_dir, work_dir, sm):
    daemon_bin = work_dir / "matrixdbd_bench"
    htap_bin = work_dir / "bench_htap_duckdb"
    run(
        [
            "nvcc", "-std=c++17", "-O3", "-x", "cu", f"-arch=sm_{sm}",
            "-DMATRIX_USE_CUDA", "-Isrc", "-Iinclude", "-Xcompiler", "-pthread",
            "src/matrixdbd.cpp", "-o", str(daemon_bin), "-lcublas",
        ],
        cwd=repo_dir,
    )
    run(
        [
            "nvcc", "-O3", "-std=c++17", f"-arch=sm_{sm}", "-DMATRIX_USE_CUDA",
            "benchmarks/bench_htap_duckdb.cu", "-o", str(htap_bin),
        ],
        cwd=repo_dir,
    )
    return daemon_bin, htap_bin


def run_vdbbench(repo_dir, work_dir, daemon_bin, gpu_tag, mode, case, quant):
    vdb_json = work_dir / f"vdbbench_{gpu_tag}.json"
    env = os.environ.copy()
    env["MATRIXDBD_BIN"] = str(daemon_bin)
    run(
        [
            sys.executable, "benchmarks/bench_m18_vdbbench_l4.py",
            "--mode", mode, "--case", case, "--quant", quant,
            "--out", str(vdb_json),
        ],
        cwd=repo_dir,
        env=env,
    )
    return vdb_json, json.loads(vdb_json.read_text())


def run_htap(repo_dir, htap_bin, cpu_threads):
    htap_out = run(
        [str(htap_bin), "--rows", "64000000", "--deltas", "1000", "--runs", "10", "--warmup", "2", "--groups", "64"],
        cwd=repo_dir,
        capture=True,
    )
    htap = json.loads(htap_out)
    bench_dir = str(repo_dir / "benchmarks")
    if bench_dir not in sys.path:
        sys.path.insert(0, bench_dir)
    import bench_vs_duckdb as m

    n_rows, deltas, runs, warmup, groups = 64_000_000, 1000, 10, 2, 64
    duck_threads = min(cpu_threads, 12)
    _, delta_list = m.build_deltas(n_rows, deltas, groups)
    con = m.duckdb_connect(duck_threads)
    actual_threads = int(con.execute("SELECT current_setting('threads')").fetchone()[0])
    m.setup_duckdb(con, n_rows, groups)
    m.setup_deltas_table(con, delta_list)
    dw1 = m.duckdb_w1(con, n_rows, groups, m.THRESH, runs, warmup)
    dw2 = m.duckdb_w2(con, n_rows, groups, m.THRESH, runs, warmup, delta_list)
    dw3 = m.duckdb_w3(con, n_rows, groups, m.THRESH, runs, warmup, delta_list)

    mw1 = htap["w1_readonly_sum_count"]
    mw2 = htap["w2_htap_sum_count"]
    mw3 = htap["w3_htap_groupby"]
    checks = [
        ("W1 sum", int(mw1["sum"]) == int(dw1["sum"])),
        ("W1 count", int(mw1["count"]) == int(dw1["count"])),
        ("W2 sum", int(mw2["sum"]) == int(dw2["sum"])),
        ("W2 count", int(mw2["count"]) == int(dw2["count"])),
        ("W3 group_total_sum", int(mw3["group_total_sum"]) == int(dw3["group_total_sum"])),
        ("W3 per-group", list(mw3["group_sums"]) == list(dw3["group_sums"])),
    ]
    if not all(ok for _, ok in checks):
        sys.exit(f"ERROR: HTAP DuckDB parity FAILED: {checks}")
    return {
        "parity": "PASS",
        "duckdb_threads": actual_threads,
        "matrixdb": htap,
        "duckdb": {
            "w1_median_ms": dw1.get("median_ms"),
            "w2_median_ms": dw2.get("total_median_ms"),
            "w3_median_ms": dw3.get("total_median_ms"),
        },
    }


def fmt(v, d=2):
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.{d}f}"
    return str(v)


def extract_vdb_rows(vdb):
    rows = []
    for r in vdb.get("results") or []:
        ser = r.get("serial") or {}
        qps = r.get("qps_burst") or {}
        qcs = r.get("qps_conc_single")
        if isinstance(qcs, dict):
            qcs = qcs.get("qps_conc_single")
        if qcs is None:
            qcs = qps.get("qps_conc_single")

        rec10 = r.get("recall10")
        r10 = rec10.get("mean") if isinstance(rec10, dict) else rec10
        rec100 = r.get("recall100")
        r100 = rec100.get("mean") if isinstance(rec100, dict) else rec100

        vram = r.get("vram_peak_mb")
        if isinstance(vram, dict):
            vram_mb = vram.get("used_mb")
            if vram_mb is None:
                vram_mb = vram.get("vram_mb")
            if vram_mb is None:
                vram_mb = vram.get("total_mb")
        else:
            vram_mb = r.get("vram_mb")

        nprobe = r.get("nprobe")
        if nprobe is None:
            nprobe = r.get("nprobe_primary")

        rows.append({
            "case": r.get("case") or r.get("case_name") or "?",
            "quant": r.get("quant") or "",
            "nprobe": nprobe if nprobe is not None else "—",
            "qps_conc": qcs,
            "qps_batch": qps.get("qps_batch", r.get("qps_batch")),
            "p50": ser.get("p50_ms", r.get("p50_ms")),
            "p99": ser.get("p99_ms", r.get("p99_ms")),
            "r10": r10,
            "r100": r100,
            "load_s": r.get("load_s"),
            "build_s": r.get("build_ivf_s"),
            "vram": vram_mb,
            "cold": r.get("cold_borrows"),
            "status": r.get("status", "OK"),
        })
    return rows


def format_markdown_report(gpu_name, gpu_tag, sm, vram_mb, cpu_threads, commit, elapsed_s, vdb, htap_res, out_json):
    md = [
        f"# MatrixDB Verified Report — {gpu_tag} (`{commit}`)",
        f"- **GPU:** {gpu_name} (`sm_{sm}`, {vram_mb} MB VRAM) | **CPUs:** {cpu_threads} | **Total time:** {elapsed_s}s",
        "",
        "## Part 1: VectorDBBench (Cohere 768D)",
        "| Case | Quant | nprobe | QPS (Conc Single) | QPS (Batch B=128) | p50 (ms) | p99 (ms) | R@10 | R@100 | Load (s) | Build (s) | VRAM (MB) | Cold Borrows | Status |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in extract_vdb_rows(vdb):
        md.append(
            f"| {r['case']} | {r['quant']} | {r['nprobe']} | {fmt(r['qps_conc'])} | {fmt(r['qps_batch'])} | "
            f"{fmt(r['p50'])} | {fmt(r['p99'])} | {fmt(r['r10'], 4)} | {fmt(r['r100'], 4)} | "
            f"{fmt(r['load_s'])} | {fmt(r['build_s'])} | {fmt(r['vram'], 0)} | {fmt(r['cold'])} | {r['status']} |"
        )

    if htap_res is not None:
        m_htap = htap_res["matrixdb"]
        d_htap = htap_res["duckdb"]
        w1_m = m_htap["w1_readonly_sum_count"]["median_ms"]
        w2_m = m_htap["w2_htap_sum_count"]["total_median_ms"]
        w3_m = m_htap["w3_htap_groupby"]["total_median_ms"]
        w1_d, w2_d, w3_d = d_htap["w1_median_ms"], d_htap["w2_median_ms"], d_htap["w3_median_ms"]

        def speedup(d_val, m_val):
            if d_val is None or m_val is None or m_val <= 0:
                return "—"
            return f"{d_val / m_val:.1f}x"

        md += [
            "",
            f"## Part 2: HTAP 64M Rows + 1,000 Live Mutations (Parity: **{htap_res['parity']}**, DuckDB {htap_res['duckdb_threads']} threads)",
            "| Workload | MatrixDB (ms) | DuckDB (ms) | Speedup |",
            "|---|---:|---:|---:|",
            f"| W1 Read-Only Scan | {fmt(w1_m)} | {fmt(w1_d)} | {speedup(w1_d, w1_m)} |",
            f"| W2 Live HTAP (Write+Scan) | {fmt(w2_m)} | {fmt(w2_d)} | {speedup(w2_d, w2_m)} |",
            f"| W3 Live HTAP GROUP BY (64 groups) | {fmt(w3_m)} | {fmt(w3_d)} | {speedup(w3_d, w3_m)} |",
        ]

    md += ["", f"Saved JSON: `{out_json}`"]
    return "\n".join(md) + "\n"


def parse_args():
    ap = argparse.ArgumentParser(description="Standalone MatrixDB GPU benchmark runner.")
    ap.add_argument("--mode", choices=["full", "smoke"], default="full")
    ap.add_argument("--case", default="A,B,C")
    ap.add_argument("--quant", default="fp16,int8")
    ap.add_argument("--skip-htap", action="store_true")
    ap.add_argument("--skip-pip", action="store_true")
    ap.add_argument("--repo-dir", default="")
    return ap.parse_args()


def main():
    args = parse_args()
    t_start = time.perf_counter()
    gpu_name, gpu_tag, sm, vram_mb, cpu_threads = detect_gpu()
    print(f"=== MatrixDB Benchmark Suite: {gpu_name} ({gpu_tag}, sm_{sm}, {vram_mb} MB VRAM, {cpu_threads} CPUs) ===")

    if not args.skip_pip:
        ensure_deps()

    work_dir = Path.cwd() / "matrixdb_bench_work"
    repo_dir, commit = resolve_repo(args.repo_dir, work_dir)
    daemon_bin, htap_bin = build_binaries(repo_dir, work_dir, sm)

    print(f"\n=== Part 1: VectorDBBench (mode={args.mode}, case={args.case}, quant={args.quant}) ===")
    _, vdb = run_vdbbench(repo_dir, work_dir, daemon_bin, gpu_tag, args.mode, args.case, args.quant)

    htap_res = None
    if not args.skip_htap:
        print("\n=== Part 2: HTAP GROUP BY (64M rows + 1,000 live mutations) vs DuckDB ===")
        htap_res = run_htap(repo_dir, htap_bin, cpu_threads)

    elapsed_s = round(time.perf_counter() - t_start, 1)
    combined = {
        "gpu": {"name": gpu_name, "tag": gpu_tag, "sm": f"sm_{sm}", "vram_mb": vram_mb},
        "cpu_threads": cpu_threads,
        "commit": commit,
        "elapsed_s": elapsed_s,
        "vdbbench": vdb,
        "htap": htap_res,
    }
    out_json = Path.cwd() / f"results_matrixdb_{gpu_tag}.json"
    out_md = Path.cwd() / f"report_matrixdb_{gpu_tag}.md"
    out_json.write_text(json.dumps(combined, indent=2))

    report = format_markdown_report(
        gpu_name, gpu_tag, sm, vram_mb, cpu_threads, commit, elapsed_s, vdb, htap_res, out_json
    )
    out_md.write_text(report)
    print("\n" + "=" * 72)
    print(report)
    print("=" * 72)


if __name__ == "__main__":
    main()
