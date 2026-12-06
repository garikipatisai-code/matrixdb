#!/usr/bin/env bash
# M13 killshot Colab L4 runner (free-only, no secrets).
# Baseline provenance: b36e52b (also f2c9ff2, 89e7567). See docs/plans/m13-killshot.md (T3).
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage: run_m13_colab_l4.sh [--rows N] [--skip-10m] [--rev REV] [--help]

Run the M13 killshot benchmark (MatrixDB + Qdrant + DuckDB) on a Colab L4 GPU.

Options:
  --rows N      Row count for the primary run (default: 1000000).
  --skip-10m    Skip the optional 10M-row MatrixDB-only pass.
  --rev REV     Git rev to checkout (default: origin/main HEAD). Docs pin exact verified commit.
  --help        Show this help and exit 0.

Notes:
  - Free-only. No secrets. No sudo.
  - Requires: nvidia-smi, nvcc (CUDA toolkit).
  - Clones https://github.com/garikipatisai-code/matrixdb.git to /content/matrixdb if missing.
  - Builds matrixdbd_cuda (sm auto-detect) and runs benchmarks/bench_m13_killshot.py.
  - Python: tries /tmp/opencode/m13/venv; falls back to system python3 with --break-system-packages if venv creation fails (e.g. broken ensurepip).
  - Results: /tmp/opencode/m13/results.json
USAGE
}

ROWS=1000000
SKIP_10M=0
REV=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --help|-h)
      usage
      exit 0
      ;;
    --rows)
      ROWS="${2:?--rows requires a value}"
      shift 2
      ;;
    --skip-10m)
      SKIP_10M=1
      shift
      ;;
    --rev)
      REV="${2:?--rev requires a value}"
      shift 2
      ;;
    *)
      echo "Unknown arg: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

echo "== M13 killshot Colab L4 runner =="
echo "rows=${ROWS} skip_10m=${SKIP_10M} rev=${REV:-<origin/main HEAD>}"

# Detect GPU + CUDA toolchain (fail fast).
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi not found. Run on a machine with an NVIDIA GPU (e.g. Colab L4)." >&2
  exit 1
fi
if ! command -v nvcc >/dev/null 2>&1; then
  echo "ERROR: nvcc not found. Install CUDA toolkit (Colab: usually preinstalled)." >&2
  exit 1
fi

nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader | head -n1
SM=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '.')
if [[ -z "${SM}" ]]; then
  echo "ERROR: could not detect GPU compute capability." >&2
  exit 1
fi
echo "detected sm=${SM}"

# Clone/pull repo (Colab has no repo checkout guarantee).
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
# Default: origin/main HEAD (auditable). Pass --rev to pin an exact verified commit (docs pin).
if [[ -n "${REV}" ]]; then
  git checkout "${REV}"
else
  git checkout origin/main
fi
echo "repo=$(pwd) rev=${REV:-origin/main} commit=$(git rev-parse HEAD) short=$(git rev-parse --short HEAD)"

# Build matrixdbd_cuda (sm auto-detect, M7-style).
mkdir -p /tmp/opencode/m12 /tmp/opencode/m13
echo "Building matrixdbd_cuda (sm_${SM})..."
nvcc -x cu -O3 -std=c++17 -arch="sm_${SM}" -DMATRIX_USE_CUDA -Xcompiler -pthread \
  matrixdbd.cpp -o /tmp/opencode/m12/matrixdbd_cuda
echo "built /tmp/opencode/m12/matrixdbd_cuda"

# Build embedded lib (in-process, used by bench when MATRIXDB_LIB is set).
echo "Building libmatrixdb_embedded.so (sm_${SM})..."
nvcc -O3 -std=c++17 -arch="sm_${SM}" -DMATRIX_USE_CUDA -Xcompiler -fPIC,-pthread --shared \
  src/c_api.cu -o libmatrixdb_embedded.so
export MATRIXDB_LIB="$PWD/libmatrixdb_embedded.so"
echo "built ${MATRIXDB_LIB}"

# Python venv (reuse if present+working pip); fallback to system python3 if ensurepip is broken.
VDIR="/tmp/opencode/m13/venv"
VENV_OK=1
PIPFLAGS=""
if [[ -x "${VDIR}/bin/python" ]] && "${VDIR}/bin/python" -m pip --version >/dev/null 2>&1; then
  echo "Reusing venv ${VDIR}"
  PYBIN="${VDIR}/bin/python"
else
  # Stale/broken venv (e.g. missing pip/broken ensurepip) — remove and recreate. Fixed path only.
  rm -rf "${VDIR}"
  echo "Creating venv ${VDIR}"
  if python3 -m venv "${VDIR}" 2>/dev/null && "${VDIR}/bin/python" -m pip --version >/dev/null 2>&1; then
    PYBIN="${VDIR}/bin/python"
  else
    rm -rf "${VDIR}"
    VENV_OK=0
    PYBIN="python3"
    PIPFLAGS="--break-system-packages -q"
    echo "WARN: python3 -m venv failed (ensurepip broken?). Falling back to system python3 with --break-system-packages." >&2
  fi
fi

if [[ "${VENV_OK}" -eq 1 ]]; then
  "${PYBIN}" -m pip install --upgrade pip >/dev/null
fi
# Pinned deps (venv-verified versions) for reproducible Colab runs.
# Pin: reproduce published numbers; remove/bump to test newer.
"${PYBIN}" -m pip install ${PIPFLAGS} duckdb==2.0.1 qdrant-client==1.20.0 pyarrow==26.0.1 numpy==2.5.5
"${PYBIN}" -m pip install ${PIPFLAGS} ./python

# Primary run.
echo "== Running M13 killshot: rows=${ROWS} =="
MATRIXDBD_BIN=/tmp/opencode/m12/matrixdbd_cuda \
  "${PYBIN}" benchmarks/bench_m13_killshot.py --rows "${ROWS}"

echo "results: see OUTDIR printed by bench (results.json)"

# Optional 10M pass (MatrixDB-only note: bench runs all engines; pass is optional).
if [[ "${SKIP_10M}" -eq 0 ]]; then
  echo "== Optional 10M pass (MatrixDB-only optional; running full harness at 10M rows) =="
  echo "NOTE: bench_m13_killshot.py runs MatrixDB+Qdrant+DuckDB; 10M is heavy. Use --skip-10m to skip."
  MATRIXDBD_BIN=/tmp/opencode/m12/matrixdbd_cuda \
    "${PYBIN}" benchmarks/bench_m13_killshot.py --rows 10000000
  echo "results (10M): see OUTDIR printed by bench (results.json)"
else
  echo "Skipping optional 10M pass (--skip-10m)."
fi

echo "DONE. results: see OUTDIR printed by bench (results.json)"
