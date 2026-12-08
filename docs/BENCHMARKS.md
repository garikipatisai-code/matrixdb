# Benchmarks

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/garikipatisai-code/matrixdb/blob/main/examples/colab/benchmark_matrixdb.ipynb)

Verified performance snapshots for MatrixDB. Raw run logs and full per-run notes live in [`docs/METRICS_LEDGER.md`](METRICS_LEDGER.md).

## Methodology

- **What is measured:** end-to-end query latency (p50/p99 where captured), batched throughput (QPS), and recall at 10/100 against official ground truth.
- **Vector workload:** VectorDBBench profile, Cohere 768-dimension embeddings, single-table chunked load. Official S3 ground truth.
- **HTAP workload:** 64M rows + 1000 live mutations, GROUP BY over 64 groups. Exact parity checked on sum/count/group totals.
- **Hybrid workload:** vector top-K with live metadata filter (3-predicate AND) and a resident delta-insert path (no full rebuild).
- **Reporting rule:** numbers below are verified runs recorded in the raw ledger; rounded presentation values are marked in caveats. No hidden regressions.

## Metric definitions

- **QPS (B=128):** queries per second with batch size 128; not single-query throughput.
- **p50 (ms):** median per-batch latency in milliseconds.
- **R@10 / R@100:** recall at 10 / 100 versus official ground truth.
- **cold_borrows=0:** query path performs no host migrate/borrow; data stays resident in VRAM.
- **Exact / parity:** aggregate outputs match the reference engine on sum/count/group totals for the stated workload.
- **Speedup:** baseline median divided by MatrixDB median (same machine class); directional, not portable.

## Hardware

| Role | GPU | VRAM | Compute capability | Notes |
|---|---|---:|---:|---|
| Primary vector / HTAP runs | NVIDIA L4 | 24 GB | sm_89 | Batched QPS at B=128 |
| Hybrid / delta runs | NVIDIA Quadro P2200 | 5 GB | sm_61 | Resident delta-path timing |

Common settings: `cold_borrows=0` (no host migrate on the query path), single GPU, single table.

## Vector search (VectorDBBench, Cohere 768D, single NVIDIA L4, `cold_borrows=0`)

| Case | Config | QPS (B=128) | p50 (ms) | R@10 | R@100 | Notes |
|---|---|---:|---:|---:|---:|---|
| 1M | FP16 | 1004.3 | 5.15 | 0.977 | 0.959 | 30.1 s load+build |
| 1M | INT8, nprobe=96 | 760.5 | 6.40 | 0.959 | 0.951 | 1.04 GB resident |
| 10M | INT8, nprobe=96 | 330.6 | 10.62 | 0.952 | 0.945 | 7.82 GB resident, streaming IVF |
| 1M (1% filter) | INT8, nprobe=0 | 493.5 | 3.67 | 0.958 | 0.971 | filtered top-K |
| 10M (1% filter) | INT8, nprobe=0 | 187.0 | 6.66 | 0.949 | 0.965 | filtered top-K |

## HTAP analytics (GROUP BY, 64M rows + 1000 live mutations, single L4)

| Workload | MatrixDB (med) | 12-vCPU DuckDB (med) | Speedup | Parity |
|---|---:|---:|---:|---|
| Read-only scan | 1.65 ms (155.6 GB/s) | 155.8 ms | 95x | exact |
| Live HTAP (write+scan) | 1.65 ms | 208.8 ms | 127x | exact |
| Live HTAP GROUP BY (64 groups) | 2.03 ms (255.1 GB/s) | 303.9 ms | 150x | exact |

## Hybrid vector + live metadata (vs Qdrant / DuckDB)

| Comparison | MatrixDB | Baseline | Outcome |
|---|---:|---:|---|
| 1M ingest (P2200) | — | Qdrant Rust Docker Server (qdrant/qdrant:latest HTTP) | 37x faster ingest |
| 1M filtered Top-10 (P2200) | recall 1.000 | Qdrant recall 0.900 | 5x faster, higher recall |
| 10M SIFT filtered search (L4) | 4.79 ms | DuckDB 207 ms | 42.8x faster |
| Delta insert (P2200) | 189–779 ms | rebuild baseline | sub-second O(1) delta path |

## Reproduce

Commands assume a built binary (`make cuda`) and a matching Python environment.

```sh
# VectorDBBench (Cohere 768D, L4) — smoke / full modes
python3 bench_m18_vdbbench_l4.py --mode smoke

# HTAP parity + latency (Python)
python3 benchmarks/bench_vs_duckdb.py

# HTAP parity (CUDA harness)
# build/run: benchmarks/bench_htap_duckdb.cu

# Full Colab benchmark suite
bash scripts/colab_benchmark_suite.sh

# Hybrid vector + live metadata
python3 bench_vector_htap.py

# Verification suite (project-root)
python3 verify_*.py

# Run the HTTP server for end-to-end checks
MATRIXDBD_BIN=build/matrixdbd ./build/matrixdbd 8080 --http --data-dir ./data --api-key SECRET
```

Notes:
- `bench_m18_vdbbench_l4.py` expects the VectorDBBench dataset/ground-truth layout used by the project; see script header for paths.
- `verify_*.py` is a shell glob over the repository verification scripts; run from the project root.

### Command-to-table mapping

| Table | Command | What to check |
|---|---|---|
| Vector search | `python3 bench_m18_vdbbench_l4.py --mode smoke` | QPS/p50/recall fields in the run JSON; confirm `cold_borrows=0` |
| HTAP analytics | `python3 benchmarks/bench_vs_duckdb.py` / `benchmarks/bench_htap_duckdb.cu` | median latency, speedup, and exact parity lines |
| Full Colab suite | `bash scripts/colab_benchmark_suite.sh` | end-to-end GPU suite on Colab hardware |
| Hybrid vector + live metadata | `python3 bench_vector_htap.py` | ingest/search timing, recall, and delta-path timing |
| Server smoke | `MATRIXDBD_BIN=build/matrixdbd ./build/matrixdbd ...` + `verify_*.py` | health/ready/metrics endpoints and end-to-end checks |

## Caveats (read before citing)

- **Rounded / derived:** table values are rounded for readability (e.g., ms and QPS). Raw per-run numbers, load/build times, and VRAM are in the ledger.
- **Single-table:** all reported runs are single-table, single-GPU. No distributed or multi-table join workload is claimed.
- **INT8 recall:** INT8 10M R@100 = 0.945 (below a 0.95 target) is disclosed, not hidden. FP16 1M R@100 = 0.959. Filtered exhaustive (`nprobe=0`) cases score quantized vectors (recall < 1.0).
- **Host-dependent baselines:** DuckDB 2.x in-memory (12 threads, same machine class) and Qdrant Rust Docker Server (qdrant/qdrant:latest HTTP) are host- and config-dependent. Speedups are directional, not portable constants.
- **Delta context (N=20000):** the 189–779 ms delta-insert timing is the resident O(1) delta path measured at N=20000 (no full rebuild). It is not a steady-state insert throughput claim.
- **Batched serving:** QPS is reported at batch size B=128 (`cold_borrows=0`), not single-query latency.
- **Single-run snapshots:** numbers are verified snapshots, not a statistical benchmark suite across many hosts.

## T4 (15 GB)

Apples-to-apples (same dataset, metric, nprobe/top-k, and baseline config as above).

| Workload | MatrixDB | Baseline | Speedup | Notes |
|---|---:|---:|---:|---|
| TBD | TBD | TBD | TBD | TBD — fill from verified Colab runs |

## L4 (24 GB)

Apples-to-apples (same dataset, metric, nprobe/top-k, and baseline config as above).

| Workload | MatrixDB | Baseline | Speedup | Notes |
|---|---:|---:|---:|---|
| TBD | TBD | TBD | TBD | TBD — fill from verified Colab runs |

## A100 (40/80 GB)

Apples-to-apples (same dataset, metric, nprobe/top-k, and baseline config as above).

| Workload | MatrixDB | Baseline | Speedup | Notes |
|---|---:|---:|---:|---|
| TBD | TBD | TBD | TBD | TBD — fill from verified Colab runs |

## Raw ledger

Full run context, commit ids, per-case JSON, and regression notes: [`docs/METRICS_LEDGER.md`](METRICS_LEDGER.md).
