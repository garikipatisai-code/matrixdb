#!/usr/bin/env bash
# MatrixDB 1-command benchmark suite (Colab GPU). No secrets, no sudo.
# Parts: (1) VectorDBBench (M18) (2) HTAP same-VM DuckDB parity.
# Auto-skips cases that exceed VRAM (e.g. 10M FP16 on T4 16GB); see VRAM notes below.
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage: colab_benchmark_suite.sh [--help]
1-command MatrixDB benchmark suite for Colab (T4/L4/A100).
  --help  show this help and exit 0
Outputs:
  /tmp/matrixdb_bench/results_matrixdb_<GPU_TAG>.json  (combined JSON)
  Markdown report printed to stdout (copy-paste ready).
Notes:
  - Auto-detects GPU (T4/L4/A100), sm arch, VRAM, CPU threads.
  - Clones/updates https://github.com/garikipatisai-code/matrixdb.git to /content/matrixdb.
  - VRAM auto-skip (bench-enforced): 10M FP16 skipped on T4 (<24GB); 10M INT8 + filters run on T4/L4/A100; 10M FP16 runs on A100.
  - Fail-loud: any command failure aborts the suite.
USAGE
}
[[ "${1:-}" == "--help" || "${1:-}" == "-h" ]] && { usage; exit 0; }
[[ $# -eq 0 ]] || { echo "ERROR: unknown args: $*" >&2; usage >&2; exit 2; }

echo "== MatrixDB benchmark suite =="
command -v nvidia-smi >/dev/null 2>&1 || { echo "ERROR: nvidia-smi not found (need NVIDIA GPU)." >&2; exit 1; }
command -v nvcc >/dev/null 2>&1 || { echo "ERROR: nvcc not found (need CUDA toolkit)." >&2; exit 1; }

GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1 | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')
GPU_VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1 | tr -d '[:space:]')
GPU_CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '[:space:]')
SM_ARCH=$(echo "${GPU_CC}" | tr -d '.')
CPU_THREADS=$(nproc)

# Map GPU name -> tag + expected sm (fallback to detected sm)
GPU_TAG="UNKNOWN"
case "${GPU_NAME^^}" in
  *A100*) GPU_TAG="A100"; SM_ARCH="${SM_ARCH:-80}" ;;
  *L4*)   GPU_TAG="L4";   SM_ARCH="${SM_ARCH:-89}" ;;
  *T4*)   GPU_TAG="T4";   SM_ARCH="${SM_ARCH:-75}" ;;
  *)      GPU_TAG=$(echo "${GPU_NAME}" | tr -cs 'A-Za-z0-9' '_' | sed 's/^_//;s/_$//' | cut -c1-24) ;;
esac
if [[ "${GPU_TAG}" == "A100" ]]; then SM_ARCH="80"; fi
if [[ "${GPU_TAG}" == "L4" ]]; then SM_ARCH="89"; fi
if [[ "${GPU_TAG}" == "T4" ]]; then SM_ARCH="75"; fi
[[ -n "${SM_ARCH}" ]] || { echo "ERROR: could not detect GPU compute capability." >&2; exit 1; }

echo "GPU: ${GPU_NAME}"
echo "GPU_TAG=${GPU_TAG} SM=sm_${SM_ARCH} VRAM_MB=${GPU_VRAM_MB} CPU_THREADS=${CPU_THREADS}"
echo "VRAM policy: auto-skip >VRAM (e.g. 10M FP16 on T4); 1M FP16/INT8 + 10M INT8 + filters on T4/L4/A100; 10M FP16 on A100."

REPO_URL="https://github.com/garikipatisai-code/matrixdb.git"
REPO_DIR="/content/matrixdb"
if [[ ! -d "${REPO_DIR}/.git" ]]; then
  echo "Cloning ${REPO_URL} -> ${REPO_DIR}"
  git clone "${REPO_URL}" "${REPO_DIR}"
else
  echo "Repo exists at ${REPO_DIR}; updating"
  git -C "${REPO_DIR}" pull --ff-only || true
fi
cd "${REPO_DIR}"
git fetch origin --tags || true
git pull --ff-only origin main 2>/dev/null || true
COMMIT=$(git rev-parse --short HEAD)
echo "repo=$(pwd) commit=${COMMIT}"

BENCH_DIR="/tmp/matrixdb_bench"
mkdir -p "${BENCH_DIR}"

echo "== Build matrixdbd (sm_${SM_ARCH}) =="
nvcc -std=c++17 -O3 -x cu -arch="sm_${SM_ARCH}" -DMATRIX_USE_CUDA -Isrc -Iinclude -Xcompiler -pthread \
  src/matrixdbd.cpp -o /tmp/matrixdbd_bench -lcublas
test -x /tmp/matrixdbd_bench || { echo "ERROR: build failed, /tmp/matrixdbd_bench missing" >&2; exit 1; }
echo "built /tmp/matrixdbd_bench"

echo "== Python venv =="
VDIR="${BENCH_DIR}/venv"
if [[ -x "${VDIR}/bin/python3" ]] && "${VDIR}/bin/python3" -m pip --version >/dev/null 2>&1; then
  echo "Reusing venv ${VDIR}"
else
  rm -rf "${VDIR}"
  python3 -m venv "${VDIR}" || python3 -m venv --without-pip "${VDIR}" || { echo "ERROR: venv creation failed" >&2; exit 1; }
  if ! "${VDIR}/bin/python3" -m pip --version >/dev/null 2>&1; then
    curl -fsSL https://bootstrap.pypa.io/get-pip.py -o /tmp/get-pip.py
    "${VDIR}/bin/python3" /tmp/get-pip.py -q
  fi
fi
PYBIN="${VDIR}/bin/python3"
"${PYBIN}" -m pip install -q --upgrade pip
"${PYBIN}" -m pip install -q numpy vectordb-bench datasets huggingface_hub duckdb
echo "venv ready: $(${PYBIN} --version)"

echo "== Part 1: VectorDBBench (mode=full case=A,B,C quant=fp16,int8/both) =="
# Case A: 1M FP16+INT8 k=10/100. Case B: 10M INT8 k=10/100 (FP16 auto-skip on <24GB VRAM). Case C: filters.
VDB_JSON="${BENCH_DIR}/vdbbench_${GPU_TAG}.json"
MATRIXDBD_BIN=/tmp/matrixdbd_bench "${PYBIN}" benchmarks/bench_m18_vdbbench_l4.py \
  --mode full --case A,B,C --quant fp16,int8 --out "${VDB_JSON}"
test -f "${VDB_JSON}" || { echo "ERROR: vdbbench JSON not produced: ${VDB_JSON}" >&2; exit 1; }
echo "vdbbench JSON: ${VDB_JSON}"

echo "== Part 2: HTAP compile+run bench_htap_duckdb.cu (64M, 1000 mutations) + same-VM DuckDB parity =="
nvcc -O3 -std=c++17 -arch="sm_${SM_ARCH}" -DMATRIX_USE_CUDA \
  benchmarks/bench_htap_duckdb.cu -o "${BENCH_DIR}/bench_htap_duckdb"
test -x "${BENCH_DIR}/bench_htap_duckdb" || { echo "ERROR: HTAP build failed" >&2; exit 1; }
# Run MatrixDB HTAP binary (64M rows, 1000 mutations = 500 overwrites + 500 appends)
"${BENCH_DIR}/bench_htap_duckdb" --rows 64000000 --deltas 1000 --runs 10 --warmup 2 --groups 64 \
  | tee "${BENCH_DIR}/htap_matrixdb.json"
test -s "${BENCH_DIR}/htap_matrixdb.json" || { echo "ERROR: HTAP JSON missing" >&2; exit 1; }
# Same-VM DuckDB parity (exact numeric) using bench_vs_duckdb helpers (single cu run above)
HTAP_LOG="${BENCH_DIR}/htap_parity_${GPU_TAG}.log"
"${PYBIN}" - "${BENCH_DIR}/htap_matrixdb.json" "${HTAP_LOG}" <<'PY'
import sys, json, time
htap_path, log_path = sys.argv[1], sys.argv[2]
sys.path.insert(0, 'benchmarks')
import bench_vs_duckdb as m
N,deltas,runs,warmup,G,threads = 64000000,1000,10,2,64,12
htap = json.load(open(htap_path))
excl, delta_list = m.build_deltas(N,deltas,G)
lines = [f"deltas built: total={len(delta_list)} overwrites={len(excl)} appends={len(delta_list)-len(excl)}"]
con = m.duckdb_connect(threads)
actual_threads = con.execute("SELECT current_setting('threads')").fetchone()[0]
lines.append(f"DuckDB actual threads={actual_threads}")
t0=time.perf_counter(); m.setup_duckdb(con,N,G); t1=time.perf_counter()
lines.append(f"DuckDB table build: {(t1-t0)*1000:.1f} ms")
m.setup_deltas_table(con, delta_list)
dw1=m.duckdb_w1(con,N,G,m.THRESH,runs,warmup); dw2=m.duckdb_w2(con,N,G,m.THRESH,runs,warmup,delta_list); dw3=m.duckdb_w3(con,N,G,m.THRESH,runs,warmup,delta_list)
mw1,mw2,mw3 = htap['w1_readonly_sum_count'], htap['w2_htap_sum_count'], htap['w3_htap_groupby']
ok=True
def check(name,a,b):
    global ok
    if a!=b: lines.append(f"PARITY FAIL {name}: matrixdb={a} duckdb={b}"); ok=False
    else: lines.append(f"PARITY OK   {name}: {a}")
check("W1 sum", int(mw1["sum"]), int(dw1["sum"])); check("W1 count", int(mw1["count"]), int(dw1["count"]))
check("W2 sum", int(mw2["sum"]), int(dw2["sum"])); check("W2 count", int(mw2["count"]), int(dw2["count"]))
check("W3 group_total_sum", int(mw3["group_total_sum"]), int(dw3["group_total_sum"]))
mg,dg=list(mw3["group_sums"]),list(dw3["group_sums"])
if mg!=dg: lines.append("PARITY FAIL W3 per-group mismatches"); ok=False
else: lines.append(f"PARITY OK   W3 per-group ({len(mg)} groups)")
lines.append("PARITY: PASS (exact numeric)" if ok else "PARITY: FAIL")
out="\n".join(lines); print(out); open(log_path,"w").write(out+"\n")
sys.exit(0 if ok else 1)
PY
grep -q "PARITY: PASS" "${HTAP_LOG}" || { echo "ERROR: DuckDB parity did not PASS (see ${HTAP_LOG})" >&2; exit 1; }
echo "htap parity PASS"

echo "== Build combined report + JSON =="
COMBINED_JSON="${BENCH_DIR}/results_matrixdb_${GPU_TAG}.json"
REPORT_MD="${BENCH_DIR}/report_matrixdb_${GPU_TAG}.md"
"${PYBIN}" - "${VDB_JSON}" "${BENCH_DIR}/htap_matrixdb.json" "${HTAP_LOG}" "${COMBINED_JSON}" "${REPORT_MD}" \
  "${GPU_NAME}" "${GPU_TAG}" "${SM_ARCH}" "${GPU_VRAM_MB}" "${CPU_THREADS}" "${COMMIT}" <<'PY'
import json, os, sys
vdb_path, htap_json_path, htap_log_path, out_json, out_md = sys.argv[1:6]
gpu_name, gpu_tag, sm, vram_mb, cpu_threads, commit = sys.argv[6:12]
def load_json(p):
    with open(p) as f: return json.load(f)
vdb = load_json(vdb_path); htap = load_json(htap_json_path)
htap_log = open(htap_log_path).read() if os.path.exists(htap_log_path) else ""
parity = "PASS" if "PARITY: PASS" in htap_log else ("FAIL" if "PARITY: FAIL" in htap_log else "UNKNOWN")
combined = {
    "suite": "matrixdb_benchmark_suite",
    "gpu": {"name": gpu_name, "tag": gpu_tag, "sm": f"sm_{sm}", "vram_mb": int(vram_mb)},
    "cpu_threads": int(cpu_threads), "commit": commit,
    "vdbbench": vdb, "htap_matrixdb": htap, "htap_parity": parity,
    "htap_parity_log_tail": htap_log.splitlines()[-40:],
}
with open(out_json, "w") as f: json.dump(combined, f, indent=2)
lines = []
lines.append(f"# MatrixDB Benchmark Report ({gpu_tag})")
lines.append("")
lines.append("## GPU / Host")
lines.append(f"- GPU: {gpu_name} ({gpu_tag}, sm_{sm}, {vram_mb} MB VRAM)")
lines.append(f"- CPU threads: {cpu_threads}")
lines.append(f"- Commit: {commit}")
lines.append("- Notes: VectorDBBench auto-skips >VRAM cases (e.g. 10M FP16 on T4). HTAP = 64M rows, 1000 mutations, same-VM DuckDB parity.")
lines.append("")
lines.append("## Part 1: VectorDBBench (M18, mode=full, case=A,B,C, quant=fp16+int8)")
lines.append("")
lines.append("| case | quant | rows | nprobe | R@10 | R@100 | p50_ms | p99_ms | qps_conc | qps_batch | status |")
lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
for r in vdb.get("results", []):
    def fmt(x, d=2):
        if isinstance(x, float): return f"{x:.{d}f}"
        return "" if x is None else str(x)
    ser = r.get("serial") or {}
    qps = r.get("qps_burst") or {}
    qcs = r.get("qps_conc_single")
    if isinstance(qcs, dict): qcs = qcs.get("qps_conc_single")
    if qcs is None: qcs = qps.get("qps_conc_single")
    rec10 = r.get("recall10"); r10 = rec10.get("mean") if isinstance(rec10, dict) else rec10
    rec100 = r.get("recall100"); r100 = rec100.get("mean") if isinstance(rec100, dict) else rec100
    nprobe = r.get("nprobe") if r.get("nprobe") is not None else r.get("nprobe_primary", "")
    case = r.get("case", "?"); quant = r.get("quant", r.get("dtype", ""))
    rows = r.get("rows", r.get("n_rows", ""))
    p50 = ser.get("p50_ms", r.get("p50_ms"))
    p99 = ser.get("p99_ms", r.get("p99_ms", r.get("latency_p99_ms")))
    qb = qps.get("qps_batch", r.get("qps_batch", r.get("qps")))
    status = r.get("status", "OK" if "error" not in r else "ERROR")
    lines.append(f"| {case} | {fmt(quant)} | {fmt(rows, 0)} | {fmt(nprobe, 0)} | {fmt(r10, 4)} | {fmt(r100, 4)} | {fmt(p50)} | {fmt(p99)} | {fmt(qcs)} | {fmt(qb)} | {status} |")
if not vdb.get("results"):
    lines.append("| (no results) | | | | | | | | | | |")
lines.append("")
lines.append("## Part 2: HTAP (bench_htap_duckdb.cu, 64M rows, 1000 mutations, same-VM DuckDB parity)")
lines.append("")
lines.append(f"- Parity: **{parity}**")
lines.append("")
lines.append("| workload | metric | median_ms | p99_ms |")
lines.append("|---|---|---:|---:|")
def row(name, obj, metric, med_key, p99_key):
    if isinstance(obj, dict):
        med, p99 = obj.get(med_key, ""), obj.get(p99_key, "")
        ms = f"{med:.4f}" if isinstance(med,(int,float)) else str(med)
        ps = f"{p99:.4f}" if isinstance(p99,(int,float)) else str(p99)
        lines.append(f"| {name} | {metric} | {ms} | {ps} |")
w1 = htap.get("w1_readonly_sum_count", {}); w2 = htap.get("w2_htap_sum_count", {}); w3 = htap.get("w3_htap_groupby", {})
row("W1 readonly sum/count", w1, "scan", "median_ms", "p99_ms")
row("W2 HTAP sum/count", w2, "write(sync)", "write_median_ms", "write_p99_ms")
row("W2 HTAP sum/count", w2, "scan", "scan_median_ms", "scan_p99_ms")
row("W2 HTAP sum/count", w2, "total", "total_median_ms", "total_p99_ms")
row("W3 HTAP groupby", w3, "write(sync)", "write_median_ms", "write_p99_ms")
row("W3 HTAP groupby", w3, "scan", "scan_median_ms", "scan_p99_ms")
row("W3 HTAP groupby", w3, "total", "total_median_ms", "total_p99_ms")
lines.append("")
lines.append("## Artifacts")
lines.append(f"- Combined JSON: `{out_json}`")
lines.append(f"- VectorDBBench JSON: `{vdb_path}`")
lines.append(f"- HTAP MatrixDB JSON: `{htap_json_path}`")
lines.append(f"- HTAP parity log: `{htap_log_path}`")
report = "\n".join(lines) + "\n"
open(out_md, "w").write(report); print(report)
PY

echo "== FINAL COPY-PASTE REPORT =="
cat "${REPORT_MD}"
echo "== ARTIFACTS =="
echo "combined_json=${COMBINED_JSON}"
echo "report_md=${REPORT_MD}"
echo "vdbbench_json=${VDB_JSON}"
echo "htap_json=${BENCH_DIR}/htap_matrixdb.json"
echo "htap_parity_log=${HTAP_LOG}"
echo "== DONE (GPU_TAG=${GPU_TAG} COMMIT=${COMMIT}) =="
