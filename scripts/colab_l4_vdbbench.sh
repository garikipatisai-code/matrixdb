#!/usr/bin/env bash
# M18 VectorDBBench L4 runner (free-only, no secrets, no sudo).
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage: colab_l4_vdbbench.sh [--case A|B|C|ALL] [--quant fp16|int8|both] [--rev REV] [--nprobe LIST] [--batch-size N] [--threads N] [--help]
Run M18 VectorDBBench-protocol benchmark on a Colab L4 GPU.
  --case       A|B|C|ALL   (default: ALL)
  --quant      fp16|int8|both (default: both)
  --rev        git rev to checkout (default: origin/main HEAD)
  --nprobe     comma-separated nprobe list (forwarded to bench; default: bench decides)
  --batch-size search_batch batch size (forwarded; default: bench decides)
  --threads    QPS burst threads (forwarded; default: bench decides)
  --help       show this help and exit 0
Notes: requires nvidia-smi+nvcc. Clones to /content/matrixdb if missing.
  Results: /tmp/opencode/m18/results_m18_vdbbench_l4.json
USAGE
}

CASE="ALL"
QUANT="both"
REV=""
NPROBE=""
BATCH_SIZE=""
THREADS=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --help|-h) usage; exit 0 ;;
    --case)  CASE="${2:?--case requires a value}"; shift 2 ;;
    --quant) QUANT="${2:?--quant requires a value}"; shift 2 ;;
    --rev)   REV="${2:?--rev requires a value}"; shift 2 ;;
    --nprobe) NPROBE="${2:?--nprobe requires a value}"; shift 2 ;;
    --batch-size) BATCH_SIZE="${2:?--batch-size requires a value}"; shift 2 ;;
    --threads) THREADS="${2:?--threads requires a value}"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; usage >&2; exit 2 ;;
  esac
done

case "$CASE" in A|B|C|ALL) ;; *) echo "ERROR: --case must be A|B|C|ALL" >&2; exit 2 ;; esac
case "$QUANT" in fp16|int8|both) ;; *) echo "ERROR: --quant must be fp16|int8|both" >&2; exit 2 ;; esac
CASE_ARG="$CASE"; [[ "$CASE" == "ALL" ]] && CASE_ARG="A,B,C"
QUANT_ARG="$QUANT"; [[ "$QUANT" == "both" ]] && QUANT_ARG="fp16,int8"

echo "== M18 VectorDBBench L4 runner =="
echo "case=${CASE} quant=${QUANT} rev=${REV:-<origin/main HEAD>} nprobe=${NPROBE:-<default>} batch_size=${BATCH_SIZE:-<default>} threads=${THREADS:-<default>}"

command -v nvidia-smi >/dev/null 2>&1 || { echo "ERROR: nvidia-smi not found (need NVIDIA GPU)." >&2; exit 1; }
command -v nvcc >/dev/null 2>&1 || { echo "ERROR: nvcc not found (need CUDA toolkit)." >&2; exit 1; }
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader | head -n1
SM=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '.')
[[ -n "${SM}" ]] || { echo "ERROR: could not detect GPU compute capability." >&2; exit 1; }
echo "detected sm=${SM}"

REPO_URL="https://github.com/garikipatisai-code/matrixdb.git"
REPO_DIR="/content/matrixdb"
if [[ ! -d "${REPO_DIR}/.git" ]]; then
  echo "Cloning ${REPO_URL} -> ${REPO_DIR}"
  git clone "${REPO_URL}" "${REPO_DIR}"
else
  echo "Repo exists at ${REPO_DIR}; pulling latest"
  git -C "${REPO_DIR}" pull --ff-only || true
fi
cd "${REPO_DIR}"
git fetch origin
if [[ -n "${REV}" ]]; then git checkout "${REV}"; else git checkout origin/main; fi
echo "repo=$(pwd) commit=$(git rev-parse --short HEAD)"

mkdir -p /tmp/opencode/m18
echo "Building matrixdbd (sm_${SM})..."
nvcc -std=c++17 -O3 -x cu -arch="sm_${SM}" -DMATRIX_USE_CUDA -Xcompiler -pthread \
  -Isrc -Iinclude src/matrixdbd.cpp -o /tmp/m18_matrixdbd -lcublas
echo "built /tmp/m18_matrixdbd"

VDIR="/tmp/opencode/m18/venv"
if [[ -x "${VDIR}/bin/python3" ]] && "${VDIR}/bin/python3" -m pip --version >/dev/null 2>&1; then
  if [ -x "${VDIR}/bin/python3" ]; then PYBIN="${VDIR}/bin/python3"; else ln -sf "$(command -v python3)" "${VDIR}/bin/python3" 2>/dev/null; PYBIN="${VDIR}/bin/python3"; fi
  echo "Reusing venv ${VDIR}"
else
  echo "Creating venv ${VDIR}"
  rm -rf "${VDIR}"
  python3 -m venv "${VDIR}" || python3 -m venv --without-pip "${VDIR}" || { echo "ERROR: venv creation failed" >&2; exit 1; }
  if ! "${VDIR}/bin/python3" -m pip --version >/dev/null 2>&1; then
    curl -sSL https://bootstrap.pypa.io/get-pip.py -o /tmp/get-pip.py
    "${VDIR}/bin/python3" /tmp/get-pip.py -q
  fi
  if [ -x "${VDIR}/bin/python3" ]; then PYBIN="${VDIR}/bin/python3"; else ln -sf "$(command -v python3)" "${VDIR}/bin/python3" 2>/dev/null; PYBIN="${VDIR}/bin/python3"; fi
fi
"${PYBIN}" -m pip install -q --upgrade pip
"${PYBIN}" -m pip install -q numpy vectordb-bench datasets huggingface_hub

echo "Running M18 VectorDBBench (mode=full case=${CASE_ARG} quant=${QUANT_ARG} nprobe=${NPROBE:-<default>} batch_size=${BATCH_SIZE:-<default>} threads=${THREADS:-<default>})..."
EXTRA_ARGS=()
if [[ -n "${NPROBE}" ]]; then EXTRA_ARGS+=(--nprobe "${NPROBE}"); fi
if [[ -n "${BATCH_SIZE}" ]]; then EXTRA_ARGS+=(--batch-size "${BATCH_SIZE}"); fi
if [[ -n "${THREADS}" ]]; then EXTRA_ARGS+=(--threads "${THREADS}"); fi
MATRIXDBD_BIN=/tmp/m18_matrixdbd "${PYBIN}" benchmarks/bench_m18_vdbbench_l4.py \
  --mode full --case "${CASE_ARG}" --quant "${QUANT_ARG}" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}

cp -f benchmarks/results_m18_vdbbench_l4.json /tmp/opencode/m18/results_m18_vdbbench_l4.json
echo "== RESULT (tail) =="
tail -n 40 /tmp/opencode/m18/results_m18_vdbbench_l4.json
echo "== DONE =="
