# Benchmarks

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/garikipatisai-code/matrixdb/blob/main/examples/colab/benchmark_matrixdb.ipynb)

Verified performance snapshots for MatrixDB. Raw run logs and full per-run notes live in [`docs/METRICS_LEDGER.md`](METRICS_LEDGER.md).

![MatrixDB v0.1.0 Verified Benchmarks](assets/benchmarks.jpg)

## Methodology

- **What is measured:** end-to-end query latency (`p50` / `p99`), single-query concurrent throughput (`conc_single`, 64 threads), batched throughput (`B=128`), and `Recall@10` / `Recall@100` against official S3 ground truth.
- **Vector workload:** VectorDBBench Cohere 768D (1M & 10M), single-table chunked load (`chunk_rows=250000`), `search_batch_raw` (`B=128`, `threads=4`) with coalesced IVF (`clist` / `clist_batched`) + `cold_borrows=0`.
- **HTAP workload:** 64M rows + 1,000 live mutations, `GROUP BY` over 64 groups (`benchmarks/bench_htap_duckdb.cu`) vs. same-VM 12-thread DuckDB with exact numeric parity on sums, counts, and per-group totals.
- **Hybrid workload:** filtered vector top-K (`3-predicate AND`) and resident $O(1)$ delta-insert path without full index rebuilds.
- **Reporting rule:** every value below is recorded in [`docs/METRICS_LEDGER.md`](METRICS_LEDGER.md) with zero hidden failures.

## Metric definitions

- **QPS (B=128):** queries per second via binary `search_batch_raw` at batch size 128 (`threads=4`).
- **Conc Single QPS:** 64 concurrent single-query threads served by the server's micro-batcher.
- **p50 / p99 (ms):** single-query latency percentiles in milliseconds.
- **R@10 / R@100:** recall at 10 / 100 against official VectorDBBench ground truth.
- **cold_borrows=0:** query path performs zero host borrows; hot columns and indexes stay resident in VRAM.

## Hardware

| Tier | GPU | VRAM | Compute capability | Verified commit |
|---|---|---:|---:|---|
| Cloud High-End | NVIDIA A100-SXM4 | 80 GB | sm_80 | `d0b13d0` |
| Cloud Mid-Range | NVIDIA L4 | 24 GB | sm_89 | `d0b13d0` |
| Cloud Entry | NVIDIA Tesla T4 | 15 GB | sm_75 | `626a6fc` (pre-`d0b13d0` 1M run) |
| Local Workstation | NVIDIA Quadro P2200 | 5 GB | sm_61 | `0175d0b` / `d0b13d0` |

## Vector search (VectorDBBench Cohere 768D, single GPU, `cold_borrows=0`)

| Case | Quant / Config | A100 QPS (B=128 / Conc) | A100 p50 / R@100 | L4 QPS (B=128 / Conc) | L4 p50 / R@100 |
|---|---|---:|---:|---:|---:|
| **A — 1M Unfiltered** | FP16 (`nprobe=64`) | **2,833.7** / 301.3 | 7.03 ms / **0.959** | **1,422.3** / 422.8 | 5.14 ms / **0.959** |
| **A — 1M Unfiltered** | INT8 (`nprobe=96`) | **1,422.8** / 212.6 | 8.60 ms / **0.951** | **946.2** / 320.3 | 6.33 ms / **0.951** |
| **B — 10M Unfiltered** | INT8 (`nprobe=96`) | **570.8** / 113.2 | 13.51 ms / **0.945** | **359.2** / 161.1 | 10.29 ms / **0.945** |
| **C — 1M 1% Label** | INT8 (`nprobe=0`) | **918.2** / 641.6 | 3.56 ms / **0.971** | **521.1** / 491.1 | 3.92 ms / **0.971** |
| **C — 1M 99% Int** | INT8 (`nprobe=96`) | **1,378.7** / 201.7 | 8.58 ms / **0.951** | **851.5** / 289.0 | 6.65 ms / **0.951** |
| **C — 10M 1% Label** | INT8 (`nprobe=0`) | **219.3** / 215.5 | 7.27 ms / **0.965** | **180.0** / 179.3 | 6.97 ms / **0.965** |
| **C — 10M 99% Int** | INT8 (`nprobe=96`) | **555.3** / 102.2 | 15.19 ms / **0.945** | **319.7** / 139.4 | 11.20 ms / **0.945** |

`R@10` is **0.977** on A/FP16 (`1M`), **0.959** on A/INT8 (`1M`), and **0.952** on B/INT8 (`10M`) on both L4 and A100.

## HTAP analytics (64M rows + 1,000 live mutations, `GROUP BY` 64 groups, exact parity)

| Workload | A100 (`d0b13d0`) | DuckDB 12-thread (A100 VM) | A100 Speedup | L4 (`d0b13d0`) | Parity |
|---|---:|---:|---:|---:|---|
| W1 Read-only scan | 2.50 ms | 127.16 ms | **50.8x** | 1.65 ms | exact |
| W2 Live HTAP (write+scan) | 2.49 ms | 163.07 ms | **65.6x** | 1.65 ms | exact |
| W3 Live HTAP `GROUP BY` | **0.59 ms** | 163.26 ms | **274.9x** | **2.02 ms** | exact |

## Hybrid vector + live metadata (vs Qdrant / DuckDB)

| Comparison | MatrixDB | Baseline | Outcome |
|---|---:|---:|---|
| 1M ingest (P2200) | 4.35 s | Qdrant Rust Docker (`qdrant/qdrant:latest` HTTP, 162.55 s) | **37x faster ingest** |
| 1M filtered Top-10 (P2200) | 10.16 ms (recall **1.000**) | Qdrant 51.12 ms (recall 0.900) | **5x faster, higher recall** |
| 10M SIFT filtered search (L4) | 4.79 ms | DuckDB 207 ms | **42.8x faster** |
| Live delta insert + delete (P2200, N=20K) | 189–779 ms | Full rebuild baseline (860.8 s) | sub-second $O(1)$ delta path |

## Per-tier summaries

### T4 (15 GB, pre-`d0b13d0` snapshot `626a6fc`)

| Workload | MatrixDB | Notes |
|---|---|---|
| Cohere 1M FP16 (`B=128`) | 179.07 QPS / 6.60 ms p50 (`0.896 R@10`) | 10M skipped on 15 GB T4 |
| Cohere 1M INT8 (`B=128`) | 200.38 QPS / 6.59 ms p50 (`0.882 R@10`) | `cold_borrows=0` |
| Cohere 1M 1% label INT8 | 440.27 QPS / 3.99 ms p50 | Single-GPU, `cold_borrows=0` |

### L4 (24 GB, commit `d0b13d0`)

| Workload | MatrixDB | Comparison / Notes |
|---|---|---|
| Cohere 1M FP16 (`n64`) | **1,422.3 QPS** / 5.14 ms p50 (`0.977 R@10`, `0.959 R@100`) | **1.2x** Pinecone (`1,147`), **3.0x** QdrantCloud (`471`) |
| Cohere 10M INT8 (`n96`) | **359.2 QPS** / 10.29 ms p50 (`0.952 R@10`, `0.945 R@100`) | **2.5x** QdrantCloud (`146`), single table in VRAM |
| HTAP `GROUP BY` 64M+1K | **2.02 ms** (`PARITY: PASS`) | Exact parity vs 12-thread DuckDB |

### A100 (80 GB, commit `d0b13d0`)

| Workload | MatrixDB | Comparison / Notes |
|---|---|---|
| Cohere 1M FP16 (`n64`) | **2,833.7 QPS** / 7.03 ms p50 (`0.977 R@10`, `0.959 R@100`) | **1.4x** Milvus (`2,085`), **2.5x** Pinecone (`1,147`), **6.0x** QdrantCloud (`471`) |
| Cohere 10M INT8 (`n96`) | **570.8 QPS** / 13.51 ms p50 (`0.952 R@10`, `0.945 R@100`) | **3.9x** QdrantCloud (`146`), single table in VRAM |
| HTAP `GROUP BY` 64M+1K | **0.59 ms** (`PARITY: PASS`) | **274.9x** faster than same-VM 12-thread DuckDB (`163.26 ms`) |

## Reproduce

```sh
# Standalone Linux GPU suite (A100 / L4 / T4)
python3 scripts/run_gpu_benchmark.py

# Google Colab one-command suite
bash scripts/colab_benchmark_suite.sh

# VectorDBBench directly against a built binary
MATRIXDBD_BIN=build/matrixdbd python3 benchmarks/bench_m18_vdbbench_l4.py --mode smoke

# HTAP same-VM DuckDB parity (Python / CUDA)
python3 benchmarks/bench_vs_duckdb.py
nvcc -O3 -std=c++17 -DMATRIX_USE_CUDA benchmarks/bench_htap_duckdb.cu -o build/bench_htap_duckdb
```

## Caveats (read before citing)

- **Rounded / derived:** table values are rounded for readability; unrounded values are recorded in [`docs/METRICS_LEDGER.md`](METRICS_LEDGER.md).
- **Single-table & single-GPU:** all Cohere and HTAP runs above use a single table on a single GPU (`cold_borrows=0`).
- **INT8 10M recall:** `R@100 = 0.945` (`R@10 = 0.952`) at `nprobe=96` is disclosed openly; FP16 1M reaches `0.959` `R@100` (`0.977` `R@10`).
- **Concurrent vs batched QPS:** `B=128` uses binary `search_batch_raw`; `Conc Single` uses 64 concurrent single-query threads via the server's micro-batcher. Both are reported separately.
- **Baseline figures:** leaderboard QPS references (Milvus `2,085`, Pinecone `1,147`, QdrantCloud `471` on 1M; QdrantCloud `146` on 10M) come from public VectorDBBench Cohere results; DuckDB and Qdrant Docker runs were executed on the same hosts.

## Raw ledger

Full run context, commit IDs, and regression notes: [`docs/METRICS_LEDGER.md`](METRICS_LEDGER.md).
