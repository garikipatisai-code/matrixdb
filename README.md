# MatrixDB

**GPU-Resident HTAP + Hybrid Vector Database in C++/CUDA**

[![Version](https://img.shields.io/badge/version-0.1.0-blue.svg)](https://github.com/garikipatisai-code/matrixdb/releases)
[![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-green.svg)](LICENSE)
[![SDK: Apache-2.0](https://img.shields.io/badge/SDK-Apache--2.0-lightgrey.svg)](python/LICENSE)
[![CUDA](https://img.shields.io/badge/CUDA-12%2B-76B900.svg)](https://developer.nvidia.com/cuda-toolkit)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](python/)

MatrixDB is a single-binary GPU-resident engine for real-time analytics and hybrid vector search. Data stays in VRAM; mutations, filters, and aggregations run where the data lives.

---

## Why MatrixDB

- **Zero-borrow GPU-resident HTAP.** Analytical columns and vector indexes stay resident in VRAM. Live mutations merge with `cold_borrows=0` (no host migrate on the query path), so scans and aggregates keep GPU memory bandwidth.
- **Hybrid vector + relational filters in one binary.** IVF-Flat vector search (Tensor GEMM, FP16/INT8) composes with relational predicates, GROUP BY, and top-K in the same engine — no sidecar, no ETL hop.
- **Crash-safe by default.** fsync'd WAL, atomic snapshots, tombstone deletes, and SIGKILL recovery. Restart from `--data-dir` alone; TLS, bearer RBAC, and audit logging are built in.

---

## Verified Benchmarks

Numbers are rounded from the project metrics ledger (`docs/METRICS_LEDGER.md`). Each row states hardware, shape, and caveats; no fabricated metrics.

Full methodology, repro commands, and per-run notes: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

```sh
# Reproduce (examples; see docs/BENCHMARKS.md for full matrix)
python3 bench_vs_duckdb.py            # HTAP parity + latency
python3 bench_vector_htap.py           # hybrid vector + live metadata
# VectorDBBench runner: see docs/BENCHMARKS.md (Cohere 768D, L4)
```

### Vector search (VectorDBBench, Cohere 768D, single NVIDIA L4, `cold_borrows=0`)

| Case | Config | QPS (B=128) | p50 (ms) | R@10 | R@100 | Notes |
|---|---|---:|---:|---:|---:|---|
| 1M | FP16 | 1004.3 | 5.15 | 0.977 | 0.959 | 30.1 s load+build |
| 1M | INT8, nprobe=96 | 760.5 | 6.40 | 0.959 | 0.951 | 1.04 GB resident |
| 10M | INT8, nprobe=96 | 330.6 | 10.62 | 0.952 | 0.945 | 7.82 GB resident, streaming IVF |
| 1M (1% filter) | INT8, nprobe=0 | 493.5 | 3.67 | 0.958 | 0.971 | filtered top-K |
| 10M (1% filter) | INT8, nprobe=0 | 187.0 | 6.66 | 0.949 | 0.965 | filtered top-K |

**Caveats:** single L4, B=128 batched (not single-query). INT8 10M R@100 = 0.945 (below 0.95 target, disclosed). Exhaustive `nprobe=0` filter cases run over quantized INT8 vectors (recall < 1.0). Official Cohere S3 ground truth.

### HTAP analytics (GROUP BY, 64M rows + 1000 live mutations, single L4)

| Workload | MatrixDB (med) | 12-vCPU DuckDB (med) | Speedup | Parity |
|---|---:|---:|---:|---|
| Read-only scan | 1.65 ms (155.6 GB/s) | 155.8 ms | 95x | exact |
| Live HTAP (write+scan) | 1.65 ms | 208.8 ms | 127x | exact |
| Live HTAP GROUP BY (64 groups) | 2.03 ms (255.1 GB/s) | 303.9 ms | 150x | exact |

**Caveats:** `cold_borrows=0`, zero host migrate. DuckDB 2.x in-memory, 12 threads, same machine class; baselines are host-dependent. Exact parity on sum/count/group totals.

### Hybrid vector + live metadata (vs Qdrant / DuckDB)

| Comparison | MatrixDB | Baseline | Outcome |
|---|---:|---:|---|
| 1M ingest (P2200) | — | Qdrant (local) | 37x faster ingest |
| 1M filtered Top-10 (P2200) | recall 1.000 | Qdrant recall 0.900 | 5x faster, higher recall |
| 10M SIFT filtered search (L4) | 6.2 ms | DuckDB 207 ms | 42.8x faster |
| Delta insert (P2200) | 189–779 ms | rebuild baseline | sub-second O(1) delta path |

**Caveats:** Qdrant local-mode (in-process) for an honest local cost; DuckDB is brute-force (no vector index). Filtered recall measured at Top-10 with 3-predicate AND. Delta timing is the resident O(1) delta path (no full rebuild).

---

## 60-Second Quickstart

### Build and run the server

```sh
# Native (CUDA 12+, sm_61+)
make cuda
./build/matrixdbd 8080 --http --data-dir ./data --api-key SECRET

# Or Docker
docker build -f Dockerfile.cuda -t matrixdb:0.1.0 .
docker run --gpus all -p 8080:8080 -v $(pwd)/data:/data \
  matrixdb:0.1.0 8080 --http --data-dir /data --api-key SECRET
```

### Python SDK (load → search → aggregate)

```python
from matrixdb import MatrixDBClient

c = MatrixDBClient("http://127.0.0.1:8080", api_key="SECRET")

# Load vectors + metadata columns
c.load_chunk("docs", vectors, {"tenant": tenants, "price": prices}, dim=768)
c.build_ivf("docs")

# Hybrid filtered vector search
hits = c.vector_search(
    "docs", query_vec, k=10,
    filter_groups=[[{"col": "tenant", "kind": "eq", "value": "acme"}]],
)

# Batch search + GROUP BY aggregate
batch = c.search_batch("docs", queries, k=10)
agg = c.aggregate("docs", "price", op="sum", group_by="tenant")
```

### LangChain / LlamaIndex (6 lines)

```python
from matrixdb.integrations.langchain import MatrixDBVectorStore
from matrixdb import MatrixDBClient

client = MatrixDBClient("http://127.0.0.1:8080", api_key="SECRET")
store = MatrixDBVectorStore(client=client, table="docs", dim=768)
store.add_texts(["hello world", "gpu resident htap"], metadatas=[{"tenant": "acme"}, {"tenant": "acme"}])
docs = store.similarity_search("hello", k=5, filter={"tenant": "acme"})
```

### Ops check

```sh
curl -s http://127.0.0.1:8080/health
curl -s -H "Authorization: Bearer SECRET" http://127.0.0.1:8080/metrics
curl -s -H "Authorization: Bearer SECRET" http://127.0.0.1:8080/ready
```

Expected: `/health` returns OK (no auth required), `/metrics` exposes engine counters, `/ready` reports readiness for traffic.

---

## Feature Overview

| Area | What ships in 0.1.0 |
|---|---|
| **Vector search** | IVF-Flat, Tensor GEMM scoring, FP16/INT8, `nprobe` tuning (incl. `nprobe=0` exhaustive), batch search |
| **Hybrid filters** | Up to 16 predicates / 8 OR groups, `eq/ne/lt/le/gt/ge/in`, i64/f64 columns, cross-column AND/OR |
| **Analytics** | `GROUP BY`, `ORDER BY` + `LIMIT`, scalar aggregates, filtered aggregates, LEFT JOIN (multi-key) |
| **Mutations** | O(1) delta inserts, tombstone deletes, live merge into search/aggregate path |
| **Durability** | fsync'd WAL, atomic snapshots (`ivf.bin` / `delta.bin`), SIGKILL recovery, bounded WAL replay |
| **Operations** | HTTP API, TLS, bearer RBAC, audit log, `/metrics`, `/ready`, `--gpus` device selection |
| **SDKs** | Python client, LangChain / LlamaIndex connectors (Apache-2.0) |

---

## Architecture

```mermaid
flowchart LR
    subgraph Clients
        PY[Python SDK]
        LC[LangChain / LlamaIndex]
        HTTP[HTTP + Bearer/TLS]
    end

    subgraph Engine["MatrixDB (single binary)"]
        API[HTTP API + RBAC + Audit]
        ROUTE[Query Router]
        subgraph GPU["GPU-Resident (VRAM)"]
            VEC[IVF-Flat Vector Index\nFP16 / INT8 Tensor GEMM]
            COL[Column Store\nU32/I64/F64/Dict]
            DELTA[O(1) Delta + Tombstones]
        end
        WAL[WAL + Snapshots\nivf.bin / delta.bin]
    end

    PY --> API
    LC --> PY
    HTTP --> API
    API --> ROUTE
    ROUTE --> VEC
    ROUTE --> COL
    VEC <--> DELTA
    COL <--> DELTA
    DELTA <--> WAL
    COL <--> WAL
```

**Read path:** predicates and vector scoring execute on resident VRAM; delta/tombstone state is merged at query time with `cold_borrows=0`. **Write path:** mutations append to the delta and WAL, then compact into snapshots.

### Documentation

| Document | Contents |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Engine layout, storage tiers, vector index, concurrency model |
| [docs/API.md](docs/API.md) | HTTP endpoints, request/response shapes, auth |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | Reproducible benchmark methodology and raw runs |
| [docs/USAGE.md](docs/USAGE.md) | CLI, server flags, SDK examples, operational runbook |
| [ROADMAP.md](ROADMAP.md) | Planned work and non-goals |

---

## Limitations (v0.1.0)

- **Single-node, VRAM-bound.** The working set must fit in GPU memory (or be tiered explicitly). No distributed execution in 0.1.0; multi-GPU sharding is available but serial at the leaf.
- **Quantized recall is disclosed, not hidden.** INT8 10M R@100 = 0.945 on the single-L4 VectorDBBench run (below 0.95). FP16 1M reaches 0.959 R@100. PQ ADC is pending; current filtered exhaustive path scores quantized vectors.
- **Sharded execution is serial per leaf.** Multi-GPU fanout merges results globally but does not yet run fully concurrent leaf kernels.
- **SQL subset.** Supported: filters (AND/OR/IN), GROUP BY, ORDER BY/LIMIT, LEFT JOIN (multi-key), scalar aggregates. Not a full ANSI SQL planner.

---

## License

MatrixDB is dual-licensed:

- **Core engine (this repository, except `python/`):** [GNU AGPL-3.0](LICENSE) for open-source use, or a [commercial license](COMMERCIAL_LICENSE.md) for embedding, modifying, or hosting without AGPL obligations.
- **Python SDK (`python/`):** [Apache-2.0](python/LICENSE) — permissive, no AGPL copyleft on applications that use the SDK.

For commercial licensing, contact the maintainer via [GitHub](https://github.com/garikipatisai-code/matrixdb) or the LinkedIn profile linked there. See [COMMERCIAL_LICENSE.md](COMMERCIAL_LICENSE.md).

---

*Benchmarks are point-in-time measurements on named hardware. Reproduce with the commands in [docs/BENCHMARKS.md](docs/BENCHMARKS.md) and compare against the raw ledger in [docs/METRICS_LEDGER.md](docs/METRICS_LEDGER.md).*
