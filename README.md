# MatrixDB

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/garikipatisai-code/matrixdb/blob/main/examples/colab/benchmark_matrixdb.ipynb)

**GPU-Resident HTAP + Hybrid Vector Database in C++/CUDA**

[![Version](https://img.shields.io/badge/version-0.1.0-blue.svg)](https://github.com/garikipatisai-code/matrixdb/releases)
[![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-green.svg)](LICENSE)
[![SDK: Apache-2.0](https://img.shields.io/badge/SDK-Apache--2.0-lightgrey.svg)](python/LICENSE)
[![CUDA](https://img.shields.io/badge/CUDA-12%2B-76B900.svg)](https://developer.nvidia.com/cuda-toolkit)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](python/)

![MatrixDB v0.1.0 — GPU-Resident HTAP + Hybrid Vector Database](docs/assets/hero.jpg)

MatrixDB is a single-binary GPU-resident engine for real-time analytics and hybrid vector search: data stays in VRAM with `cold_borrows=0` (no host migrate on the query path).
It runs GROUP BY, filtered vector search, and crash-safe mutations in one process with zero ETL between systems.

## Why MatrixDB

- **One binary, zero ETL.** Vectors, metadata, filters, and aggregates live in the same GPU-resident engine.
- **VRAM-resident hot path.** `cold_borrows=0` keeps scans and vector queries on GPU memory bandwidth.
- **Built for live workloads.** Crash-safe mutations (WAL/snapshots/tombstones) alongside real-time search and analytics.

![MatrixDB Single-Binary Architecture vs Traditional AI Stack](docs/assets/architecture.jpg)

## Verified benchmarks

![MatrixDB v0.1.0 Verified Benchmarks](docs/assets/benchmarks.jpg)

| Workload (hardware, shape) | MatrixDB | Baseline | Notes |
|---|---:|---:|---|
| Cohere 1M FP16 (A100, B=128) | 2,833.7 QPS / 7.03 ms (0.977 R@10, 0.959 R@100) | 1.4x Milvus, 2.5x Pinecone, 6.0x QdrantCloud | VectorDBBench, single A100 |
| Cohere 1M FP16 (L4, B=128) | 1,422.3 QPS / 5.14 ms (0.977 R@10, 0.959 R@100) | 1.2x Pinecone, 3.0x QdrantCloud | VectorDBBench, single L4 |
| Cohere 10M INT8 (A100 / L4, B=128) | 570.8 / 359.2 QPS (0.952 R@10, 0.945 R@100) | 3.9x / 2.5x QdrantCloud | 7.82 GB resident, streaming IVF |
| 1M 1% label filter INT8 (A100 / L4) | 918.2 QPS (3.56 ms) / 521.1 QPS (3.92 ms) | 0.971 R@100 | Exhaustive filtered top-K (`nprobe=0`) |
| HTAP GROUP BY 64M+1K (A100 / L4) | 0.59 ms (A100) / 2.02 ms (L4) | 275x DuckDB (A100, 12 threads) | Exact parity, `cold_borrows=0` |
| 1M filtered Top-10 & ingest (P2200) | 37x ingest, 5x Top-10 (1.000 vs 0.900) | Qdrant Docker | Same-machine local comparison |

Full T4/L4/A100 runs, methodology, and caveats: [docs/BENCHMARKS.md](docs/BENCHMARKS.md). Numbers are rounded point-in-time measurements on named hardware.

## 30-second quickstart

```bash
# Docker (CUDA host required)
docker run --gpus all -p 8080:8080 -v $(pwd)/data:/data \
  ghcr.io/garikipatisai-code/matrixdb:0.1.0 --data-dir /data
```

```python
from matrixdb import MatrixDB

db = MatrixDB("http://localhost:8080")

# Load vectors, build index, then query
db.load_chunk(table="docs", col="embedding", data=vectors, ids=ids)  # FP16/INT8 column
db.build_ivf(table="docs", col="embedding", nlist=1024)

# Filtered search + batch search + analytics
hits = db.vector_search(table="docs", col="embedding", q=query, k=10, nprobe=64,
                        filter_groups=allowed_groups)
batch = db.search_batch(table="docs", col="embedding", queries=queries, k=10)
rows = db.aggregate(table="docs", group_by="category", metric="count")
```

## Core capabilities

- **GPU-resident HTAP:** analytical columns and vector indexes stay in VRAM; live scans keep GPU memory bandwidth.
- **Hybrid vector search:** IVF-Flat (Tensor GEMM, FP16/INT8) composes with relational filters and top-K in one engine.
- **Filtered search:** metadata/group filters applied in-kernel (`filter_groups`) without an external sidecar.
- **Batched & streaming queries:** `search_batch` for throughput; streaming IVF supports 10M-scale resident indexes.
- **Crash-safe mutations:** fsync'd WAL, atomic snapshots, tombstone deletes, and SIGKILL recovery from `--data-dir`.
- **Secure serving:** TLS, bearer RBAC, and audit logging built into the single binary.

## Docs

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — engine layout, storage, index, concurrency
- [docs/API.md](docs/API.md) — HTTP endpoints, request/response shapes, auth
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md) — reproducible methodology and raw runs
- [docs/USAGE.md](docs/USAGE.md) — CLI, server flags, SDK examples, runbook
- [ROADMAP.md](ROADMAP.md) — planned work and non-goals

## License

- **Core engine (except `python/`):** [AGPL-3.0](LICENSE) or [commercial license](COMMERCIAL_LICENSE.md).
- **Python SDK (`python/`):** [Apache-2.0](python/LICENSE) — permissive, no copyleft on applications using the SDK.

*Point-in-time measurements on named hardware. Reproduce with [docs/BENCHMARKS.md](docs/BENCHMARKS.md).*