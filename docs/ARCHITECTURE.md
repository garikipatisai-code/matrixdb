# MatrixDB Architecture

MatrixDB is a single-binary GPU-resident HTAP + hybrid vector engine. Analytical columns and vector indexes stay in VRAM; mutations, filters, aggregates, and vector search execute on device. The design target is zero host migration on the query path (`cold_borrows=0`).

![MatrixDB Single-Binary Architecture vs Traditional AI Stack](assets/architecture.jpg)

## System Overview

```mermaid
flowchart LR
    C[Client / SDK] -->|HTTP/1.1 JSON| GW[API Gateway]
    GW --> AUTH[Auth + RBAC + Audit]
    AUTH --> ENG[Query Engine]
    ENG --> SCAN[Column Scan / Filter]
    ENG --> AGG[Aggregate Kernels]
    ENG --> VEC[Vector Search]
    SCAN --> VRAM[(VRAM-Resident Store)]
    AGG --> VRAM
    VEC --> VRAM
    VRAM --> COL[Column Segments]
    VRAM --> IDX[IVF Index + Vectors]
    VRAM --> DEL[Delta + Tombstones]
    ENG --> WAL[WAL fsync]
    WAL --> SNAP[Atomic Snapshots]
    SNAP --> DISK[(data-dir)]
    DISK --> IVF[ivf.bin]
    DISK --> DLT[delta.bin]
    DISK --> WLG[wal.log]
    ENG --> SHARD[Multi-GPU Shard Router]
    SHARD --> G0[GPU 0]
    SHARD --> G1[GPU N]
```

## VRAM-Resident Data Layout

- **Column segments**: typed, contiguous device buffers (int/float/bool/string ids) loaded via `load_raw` or streamed via `load_chunk`. Segments remain resident after load; scans read device memory directly.
- **Vector storage**: row-major embedding matrix resident in VRAM. Two storage modes:
  - **FP16**: half-precision vectors for higher fidelity; default for accuracy-sensitive workloads.
  - **INT8**: quantized vectors with scale factors for higher throughput and lower footprint.
- **Residency contract**: steady-state queries do not borrow host pages. The runtime tracks `cold_borrows`; production target is `0`.
- **Memory ownership**: each buffer has a single owner (table/shard). Compaction produces a new buffer and swaps ownership atomically.

## Zero-Borrow Dirty-Tile Architecture

- The store is partitioned into fixed tiles. A tile is `clean` (resident, immutable during a query) or `dirty` (has pending delta/tombstone).
- Queries read clean tiles directly from VRAM. Dirty tiles are resolved by merging a compact in-VRAM delta view at read time; no full column rewrite and no host round-trip.
- Tile state transitions are atomic at the scheduler boundary, so concurrent readers observe a consistent snapshot of cold + delta state.
- This keeps scan/aggregate throughput stable under live mutation without a staging copy on the host.
- Dirty-tile metadata is small (bitmaps + offsets) and stays resident alongside column buffers.

## Query Path

1. **Parse/validate**: HTTP gateway validates JSON, auth, and schema references.
2. **Plan**: the engine selects scan, aggregate, or vector path; hybrid requests compose filter + vector stages.
3. **Execute on device**: kernels run over resident tiles; delta/tombstone masks are applied in the same pass.
4. **Reduce/return**: partials are reduced (per-shard then global) and serialized as JSON.

The coordinator never materializes full columns on the host for filtering; only result rows and metrics cross the device boundary.

## GPU IVF-Flat Vector Index

- **Structure**: inverted-file flat (IVF-Flat). Vectors are assigned to `nlist` coarse clusters; each cluster stores member ids and resident vectors.
- **Training/build**: `build_ivf` trains/assigns centroids and materializes cluster lists in VRAM. Index artifacts persist as `ivf.bin`.
- **Query**: `vector_search` / `search_batch` probe `nprobe` clusters, compute distances on device, and return top-k ids + scores.
- **Tensor Core cluster GEMM**: centroid and candidate distance math is batched as GEMM-shaped workloads to use Tensor Cores (FP16 accumulation path), maximizing throughput on modern NVIDIA GPUs.
- **Hybrid filters**: vector candidates can be composed with relational predicates and aggregates in the same engine, avoiding an external vector sidecar.
- **Batching**: `search_batch` amortizes kernel launch and centroid scoring across many queries.

## Mutations: O(1) Delta + Tombstones

- **Inserts/updates**: appended to an in-VRAM delta buffer in O(1) amortized time per row; no immediate global rebuild.
- **Deletes**: recorded as tombstone ids in a resident bitmap/set. Readers mask tombstones during scan and vector candidate emission.
- **Visibility**: queries merge base segments + delta - tombstones. Correctness favors deterministic merge over in-place mutation.
- **Compaction**: `compact` folds delta and tombstones into base segments, rebuilds affected index state, and reclaims VRAM. Compaction is explicit and observable.
- **Concurrency**: mutations serialize on the delta log; readers take a consistent tile snapshot and do not block on host I/O.

## Durability: WAL + Atomic Snapshots

- **WAL**: every mutating operation is appended and `fsync`'d before acknowledgment. WAL records are replayed on startup to restore delta/tombstone state.
- **Atomic snapshots**: durable state is written as atomic files in `--data-dir`:
  - `ivf.bin` — serialized IVF cluster structure and vector metadata.
  - `delta.bin` — serialized delta rows and tombstone state.
  - `wal.log` — write-ahead log.
- **Crash safety**: snapshot writes use temp-file + fsync + atomic rename. A process kill at any point leaves either the previous or the new complete snapshot; recovery replays WAL from the last snapshot.
- **Restart**: `matrixdb --data-dir <path>` restores resident state without a separate rebuild step.
- **Recovery order**: load latest atomic snapshot, then replay WAL tail, then mark tiles clean.

## Multi-GPU Sharding

- **Shard key**: data is partitioned across GPUs (by row range / vector-id range) with a router that fans out work per device.
- **Execution**: each GPU runs local scan/filter/vector kernels on its resident shard; partial results are merged on the coordinator path.
- **Configuration**: `--gpus` selects device ids. Single-node multi-GPU is first-class; shard counts map to available devices.
- **Merge semantics**: top-k merges keep global order by score; aggregates merge partials by group key.
- **Failure model**: shard loss is surfaced as an error; recovery reloads the shard from durable `--data-dir` artifacts.

## Observability and Raw Ledger

- The engine exposes Prometheus metrics and structured JSON logs for load, query, compaction, and error paths.
- Health/readiness endpoints separate liveness from "data loaded and serving".
- Raw benchmark evidence, hardware shapes, and caveats are recorded in the project ledger: [METRICS_LEDGER.md](METRICS_LEDGER.md). Architecture claims in this document defer to that ledger for measured numbers.

## Operational Notes

- **Backpressure**: when delta grows large, compaction should be scheduled to bound merge cost and VRAM use.
- **Schema evolution**: new columns/vectors are loaded as new segments; existing resident segments remain readable.
- **Observability surface**: metrics and JSON logs expose load/build/query/compact latency and error counts for operators.
