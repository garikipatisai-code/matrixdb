# MatrixDB

MatrixDB is a GPU-accelerated HTAP + exact hybrid vector engine: resident-VRAM analytics and filtered vector search with live metadata mutations, verified against CPU/DuckDB/Qdrant baselines.

**M16 v1.0 Final (P2200, 1M×128D, 3-filter AND, 200 inserts + 100 deletes, 5 queries):**

| System | Result |
|---|---:|
| MatrixDB | 10.156 ms p50, recall@10 1.00 (5/5 exact vs numpy) |
| Qdrant (local docker, HNSW Cosine) | 51.117 ms p50, recall@10 0.90 |
| DuckDB 2.0.1 (12-thread, in-mem) | GROUP BY 4.527 ms (sum parity FAIL: +100 net live-mutation delta; not a correctness bug) |

```python
from matrixdb import MatrixDBClient
c = MatrixDBClient("http://127.0.0.1:8080")
c.load_raw("t", vecs, {"tenant": tenants, "acl": acls, "price": prices}, dim=128)
print(c.vector_search("t", q, k=10, filters=[{"col":"tenant","kind":"eq","value":"acme"}]))
print(c.aggregate("t", "price", op="sum", group_by="tenant"))
```

Prod: `matrixdbd 8080 --http --data-dir ./data --wal ./wal --api-key SECRET`

Full repro + caveats: [docs/METRICS_LEDGER.md](docs/METRICS_LEDGER.md) (§M16-V1-FINAL). Caveats: O(N) insert/delete rebuild (v1, slow — 710.919s/200 inserts, 149.939s/100 deletes); Qdrant GROUP BY is count-per-group analogue (not SUM parity); DuckDB baseline loaded pre-mutation (net +100 delta = 200 inserts − 100 deletes); DuckDB is not a vector engine (ground truth = brute-force numpy cosine).

## v1.1 — M18 VectorDBBench (L4 24GB, 2026-12-07)

M18.7 (single L4 24GB, official Cohere S3 ground truth):

| Case | Config | QPS (B=128) | p50 (ms) | R@10 | R@100 | Notes |
|---|---|---:|---:|---:|---:|---|
| A 1M | fp16 | 1004.3 | 5.15 | 0.977 | 0.959 | |
| A 1M | int8, nprobe=96 | 760.5 | 6.40 | 0.959 | 0.95085 | |
| B 10M | int8, nprobe=96 | 330.6 | 10.62 | 0.952 | 0.945 | streaming IVF |
| C 1M | int8, nprobe=0 | 493.5 | 3.67 | 0.9584 | 0.97113 | 1% filter |
| C 10M | int8, nprobe=0 | 187.0 | 6.66 | 0.9492 | 0.96476 | 1% filter |

- Endpoints: `load_chunk`, `build_ivf`, `search_batch`, `nprobe`, micro-batch.
- Cold start: 0 (resident).
- Caveats: single L4; QPS is B=128 batched (not single-query). INT8 10M R@100 0.945. Official Cohere S3 ground truth. Exhaustive (nprobe=0) over int8 vectors — still quantized, R@<1 per ledger on 1% filter cases (C_1M/C_10M).

One ingestion pipeline (lock-free SPSC ring → dual-trigger batching) feeds two
interchangeable compute backends, selected at compile time:

| Backend | When | Build |
|---|---|---|
| `CPUMockEngine` | default, no GPU | `clang++`/`g++` |
| `CUDAGPUEngine` | real GPU (Colab, etc.) | `nvcc -DMATRIX_USE_CUDA` |

Both honor the same `ComputeInterface` and the **same correctness asserts** in `main.cpp`,
so "passes" means the same thing on CPU and GPU: every query dispatched on its opcode,
every mutation committed, every scan result matching a known oracle, zero drops. A store
checksum is asserted equal across backends — the page-ownership model produces
byte-identical state on CPU and GPU.

## The one-line thesis (measured, not claimed)

**A GPU cannot beat a CPU at key-value point ops, but wins big at scans/aggregations over resident data.**
The bus to the GPU (PCIe ~12 GB/s) is slower than the CPU's own cache, so tiny point ops
lose. But data living *resident* in VRAM, scanned in place, runs at the GPU's memory
bandwidth — far past what the CPU can stream. MatrixDB routes each workload to where it wins.

| Workload | CPU | GPU (Tesla T4) | Winner |
|---|---|---|---|
| Point ops (KV get/put) | ~19M ops/sec | ~20M ops/sec (plateaus) | **CPU** (GPU PCIe-bound) |
| Scan, standalone kernel | ~10 GB/s | **~240 GB/s** (75% of peak) | **GPU ~24×** |
| Scan/aggregate, end-to-end through engine | ~8–20 ms/scan | **~0.5 ms/scan (~135 GB/s)** | **GPU ~16–25×** |

(64 MB resident `uint32` column, filter-count. Standalone vs end-to-end differ because each
integrated scan still pays per-scan launch/copy/sync overhead — see *Known limits*.)

## Benchmark vs DuckDB (Real-Time HTAP)

Head-to-head on a ThinkStation P330 (12-thread CPU, Quadro P2200 CC6.1, nvcc 12.4) vs DuckDB 2.0.1 in-memory (`threads=12`), N=64M `U32` (256 MB value + 256 MB group key), 1000 live deltas (500 overwrites + 500 appends), 2 warmups, median/p99 x10, **exact parity PASS**, **zero-borrow** delta merge (`cold_borrows=0`, no HOST migrate).

| Workload | DuckDB total (med/p99) | MatrixDB total (med/p99) | Speedup |
|---|---:|---:|---:|
| W1 read-only scan | 81.203 / 82.523 ms (3.15 GB/s) | 3.090 / 3.114 ms (82.85 GB/s) | **26.28x** |
| W2 live HTAP (write+scan) | 95.985 / 103.115 ms | 3.014 / 3.022 ms | **31.85x** |
| W3 live HTAP GROUP BY (64) | 103.247 / 106.458 ms | 5.338 / 7.219 ms | **19.34x** |

Parity (exact): W1 `sum=103079217135330829 cnt=32000000`; W2 `sum=103080032118792597 cnt=32000253`; W3 `group_total=137440040407833434`. Repro: `python3 -m venv .venv && .venv/bin/pip install duckdb && mkdir -p build && nvcc -O3 -std=c++17 -arch=sm_61 -DMATRIX_USE_CUDA bench_htap_duckdb.cu -o ./build/bench_htap_duckdb && python3 bench_vs_duckdb.py` (`--smoke` for 1M quick). Caveats: resident VRAM, U32 scope (I64/F64 scalar done, typed grouped ERR-open), DuckDB in-mem warm fair, P0 clocks, single-card P2200.

## Hybrid GPU Vector + Live Metadata

GPU top-K over a resident float32 vector column joined with a live (delta-mutated) U32 metadata
column — dot-product scoring, K=10, metadata predicate (none / LE49 / EQ5). Vectors + metadata
pinned in VRAM; live deltas merged with **zero borrow** (`cold_borrows` unchanged per path);
GPU results **exact match** vs CPU oracle. P2200 CC6.1, nvcc 12.4, 1M x 128 f32 (512 MB) +
1M U32 (4 MB), 1000 in-range overwrites (rows 0..999), 2 warmups, median/p99 x10.

| Selectivity | CPU med/p99 (ms) | CPU GB/s | GPU med/p99 (ms) | GPU GB/s | Speedup |
|---|---:|---:|---:|---:|---:|
| 100% (no filter) | 638.086 / 655.078 | 0.80 | 39.815 / 42.194 | 12.86 | 16.03x |
| 50% (LE49) | 627.857 / 643.269 | 0.82 | 16.401 / 18.354 | 31.22 | 38.28x |
| 10% (EQ5) | 620.340 / 627.627 | 0.83 | 2.864 / 3.546 | 178.77 | 216.59x |

Repro: `nvcc -O3 -std=c++17 -arch=sm_61 -DMATRIX_USE_CUDA bench_vector_htap.cu -o /tmp/bvht && /tmp/bvht`
(`nvcc ... test_gpu_vector_htap.cu -o /tmp/tvht && /tmp/tvht` for the GPU cross-check gate).
Caveats: resident VRAM (pre-pinned, not end-to-end ingest); U32 metadata filter + float32 vector only;
1000-overwrite deviation (no vector append API; scalar append/OOB proven M5); CPU borrow counted
separately from the GPU zero-borrow check.

## M10 enterprise (P2200 1M, 2026-12-05)

P2200 1M x128 (512 MB vector + 4 MB U32 meta, 1000 deltas, K=10, 2 warmups, median/p99 x10): FP32 speedup 16.84x / 40.60x / 232.45x (100/50/10%); FP16 48.5 ms (p99 50.1) recall 1.00; INT8 49.1 ms (p99 50.0); multi-col AND 0.61 ms (cpu 0.559). Zero-borrow borrows unchanged; gates exit 0 (tm10/tght/tvht, sm_61). L4 10M pending tooling (colab-mcp removed) — sub-5 ms claim UNVERIFIED. Commits 6912ccb, e17bc5d, a6d1f69. Canonical numbers: docs/METRICS_LEDGER.md §M10-P2200-1M.

## M10.1 debt-clear (P2200 1M, 2026-12-05)

P2200 1M x128 (512 MB vector + 4 MB U32 meta, 1000 live mutations, K=10, 2 warmups, median/p99 x10): all M10 critic debts cleared — 1-pass fused FP16/INT8/M-AND (no temp buffer, mask+AND before load), DictString wired, non-vacuous borrows, MATCH+recall on every branch. Legacy FP32 speedup **15.84x / 39.71x / 222.39x** (100/50/10%); FP16 **23.52 / 8.12 / 2.56 ms**; INT8 **21.29 / 7.78 / 2.52 ms**; multi-col AND **3.34 / 3.09 / 3.06 ms** recall 1.00. Gates exit 0 (tm10/tght/tvht, sm_61). L4 10M queued (needs Colab) — sub-5 ms claim UNVERIFIED. Commit fcbe84c; prior fef401a. Canonical numbers: docs/METRICS_LEDGER.md §M10.1-P2200-1M.

## M11 WAL + compactor (P2200 64M, 2026-12-05)

Durable HTAP — fsync'd WAL (LSN replay, torn-tail truncate) + freeze-swap compactor (CUDA scatter fold, zero base borrow). P2200 CC6.1 sm_61 nvcc 12.4, 64M U32 (256 MB), 1M×128 FP16 (512 MB), 50k live mutations, 10 windows, bench pre-util 8%, 20 MATCH=YES. WAL SYNC **581k ops/s** (86.0 ms), GROUP **2.37M ops/s** (21.1 ms), REPLAY **22.5 ms** (/tmp tmpfs caveat). Compactor **ON** keeps scan flat **~2.66 ms** and deltas bounded **0** (checkpoint=50000, borrows=0) vs **OFF** scan ramp **19.8–24.4 ms** and 50000 un-folded deltas. Gates exit 0 (tm11 ALL M11 WAL COMPACTION PASS / tght +8 / tvht / tm10). Commits 89e7567, b196c56, 2f42d01, 9b4f737. Debt: engine fallback clear_deltas (compute_mock.cpp:3115, F2); window-paced not free-run; no TSan; L4 10M queued. Canonical numbers: docs/METRICS_LEDGER.md §M11-WAL-P2200-64M.

## M12 HTTP + Python SDK E2E (P2200 100k, 2026-12-05)

End-to-end over HTTP driven by the Python SDK — load → vector search → aggregate → upsert → WAL restart.
P2200 CC6.1 sm_61, 100k×128 fp16 vectors, 3-column AND filter (tenant eq acme + acl eq public + price le
500), WAL restart. E2E PASS (final hardened run; earlier run in range): LOAD rows=100000 time=0.437–0.440s 116.3–117.2 MB/s; SEARCH gpu_ms=2.40–2.41 top1=5
oracle=5; UPSERT revoked row5 top1 5->47434 (oracle3=47434); AGG groups={globex:7120738, acme:42875375} scalar=49996113;
RESTART_OK; MALFORMED_OK; T3_E2E_OK; SEC_OK {F1:400,F2:400,F6_load:200,F6_search:200,health_final:200}. Earlier probes (same tree): HEALTH_OK (6/6 incl 400/404/405/413), LOAD_OK rows=512
cold=0, SEARCH_OK fp32/fp16/int8 top1=101 overlap 5/5 cold=0, AGG_OK/UPSERT_OK/RESTART_OK (sum
130816→131588 le500=125250 groups [43605,43776,43435]). API latency is server-side GPU kernel latency
(gpu_ms=2.40–2.41 ms); client wall not separately instrumented — HTTP round-trip measured as load throughput +
E2E total. C++/CUDA suites re-run in M12 gate. Commit d15dbbc (Step1); SDK/E2E fixes in this commit.
Canonical numbers: docs/METRICS_LEDGER.md §M12-HTTP-E2E.

### Python Quickstart

```python
from matrixdb import MatrixDBClient
c = MatrixDBClient("http://127.0.0.1:8080")
c.load_parquet("docs", "vectors.parquet", vector="vector", dim=128, meta=["price"], dicts=["tenant","acl"], quant="fp16")
print(c.vector_search("docs", q, k=10, quant="fp16", filters=[{"col":"tenant","kind":"eq","value":"acme"}]))
print(c.aggregate("docs", "price", op="sum", group_by="tenant"))
```

Embedded (in-process, no daemon):

```python
from matrixdb import embedded
db = embedded.open("docs", dim=128, quant="fp16")
print(db.search(q, k=10))
```

Run: `pip install -e ./python` then `matrixdbd 8080 --http --wal ./wal`.

## M13 final 1M head-to-head (P2200, 2026-12-05)

Final 1M (N=1,000,000 dim=128 K=10 muts=1000, fp16, threads=12, WAL=True, sel 0.1028, 2 warmups, median/p99 x10; P2200 CC6.1, git=b36e52b, duckdb=2.0.1, qdrant_client=1.20.0, bin sha b6c8174ca094c25c). Post-M12 E2E (§17).

| Workload | MatrixDB med/p99 (ms) | Qdrant med/p99 (ms) | DuckDB med/p99 (ms) | Recall / Parity |
|---|---:|---:|---:|---:|
| P1 mutations (1k, client API) | 506.368 / 521.078 | 12.053 / 13.440 | 595.220 / 623.400 | — |
| P2 AND top-K (sel 0.1028) | 5.971 / 7.669 | 20795.321 / 21710.505 | 60.501 / 67.961 | recall 1.00 / 1.00 / 1.00 |
| P3 GROUP BY (unfiltered) | 1.411 / 2.224 | N/A | 4.732 / 5.688 (filt 4.861 / 5.829) | parity True |

Repro: `bash scripts/run_m13_colab_l4.sh`
Caveat: Qdrant in-process `:memory:` (+payload indexes/DOT/default HNSW, 17-21s filtered scan) = honest local-mode cost; P1 is client-API cost (MDB 2xHTTP/row, Qdrant in-process, DuckDB 1 txn) — not an engine win; DuckDB brute-force (no vector index); MDB wall reported (handicaps MDB); P3 MDB unfiltered only (M12 limit) vs DuckDB filt+unfilt, Qdrant N/A; fp16, recall 1.00 exact.

## M13.1 even-ground 1M (P2200, hardened, 2026-12-05)

Even-ground 1M (1M×128, K=10, sel 0.1028, 2 warmups, median/p99 ×10, recall@10 1.00 ×4; P2200 sm_61, git=ba99b06 bin ad9a7060, lib rebuilt from ba99b06+tree hardened, duckdb 2.0.1, qdrant 1.20.0, fp16, threads=12, WAL on, nproc=12). Exit 0, no cherry-pick.

| Workload | MDB-embedded | MDB-http | Qdrant | DuckDB |
|---|---:|---:|---:|---:|
| P1 mutations 1k (med/p99 ms) | 18.040 / 18.823 | 6.264 / 6.574 | 9.933 / 10.435 | 544.102 / 550.694 |
| P2 AND top-K (med/p99 ms) | 5.164 / 6.235 | 5.723 / 7.548 | 17038.456 / 17535.282 | 48.001 / 48.164 |
| P3 GROUP BY unfilt (med/p99 ms) | 2.191 / 2.586 | 1.281 / 1.293 | N/A | filt 4.499/4.546 · unfilt 4.357/4.449 |

Parity all True (recall@10 1.00 ×4). P1 is client-API cost (transports differ: emb per-mutation loop vs HTTP single GROUP_COMMIT batch vs Qdrant in-process vs DuckDB 1 txn) — not an engine race. HTTP wall includes JSON (handicaps MDB-http). DuckDB brute-force (no index). Qdrant `:memory:` local. P3 MDB unfiltered-only (M12 where==agg-col). fp16 disclosed.

```python
from matrixdb import embedded
db = embedded.open("docs", dim=128, quant="fp16")
print(db.search(q, k=10))
```
Keep-alive: HTTP `Connection: keep-alive` (KA_OK). Batch: `upsert_batch` 1000 rows / 3.585ms atomic. Colab note: L4 rerun queued (`scripts/run_m13_colab_l4.sh`; Colab L4, free).

## M14 L4 kill-shot + SIFT monster (NVIDIA L4, 2026-12-06)

NVIDIA L4, 23034 MiB, compute 8.9; nvcc 13.0 (V13.0.88); nproc 12; 52 GiB RAM. Real SIFT1M from ann-benchmarks (525 MB), tiled to N with per-tile jitter; 3-column filter `tenant='acme' AND acl='public' AND price<=800` (sel 0.1005 at 10M/20M); 10k live mutations; monster at git 793c010, 1M kill-shot at git aaf1af5 (bin sha 26c5a4dd); all exit 0.

**Kill-shot 1M (fp16, sel 0.1028, med/p99 ×10 ms):**

| Workload | MDB-embedded | MDB-http | Qdrant | DuckDB |
|---|---:|---:|---:|---:|
| P1 mutations 1k | 4965.944 / 5080.620 | 15.281 / 16.080 | 14.706 / 14.776 | 845.057 / 866.402 |
| P2 AND top-K r1.00 ×4 | 1.447 / 1.462 | 1.894 / 1.929 | 19380.670 / 19568.023 | 54.685 / 58.579 |
| P3 GROUP BY | 2.177 / 2.211 (unfilt exact) | 2.617 / 2.656 (unfilt exact) | N/A | filt 7.030/7.643 · unfilt 6.500/6.674 |

**Monster (MatrixDB embedded, med/p99 wall ms, gpu_ms; GB/s resident-equivalent / read-effective):**

| N | quant | search wall | gpu_ms | post-live | upsert 10k | GB/s res / read | GROUP BY | recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 10M | fp16 | 6.197 / 6.229 | 5.196 | 5.910 / 21.095 | 16.566 ms | 413 / 41.5 | 37.352 / 37.587 | 1.00 |
| 10M | int8 | 4.791 / 4.820 | 3.842 | 4.61 / 18.64 | 15.7 ms | 267 / 26.9 | 37.820 / 38.073 | 1.00 |
| 20M | fp16 | 10.525 / 10.610 | 9.603 | 10.48 / 24.93 | 15.3 ms | 486 / 48.9 | 75.960 / 76.504 | 1.00 |
| 20M | int8 | 7.934 / 8.400 | 7.285 | 7.74 / 22.68 | 15.9 ms | 323 / 32.5 | 77.070 / 77.972 | 1.00 |

**Headline:** 20M int8 filtered top-10 = **7.9 ms**, 20M fp16 = **10.5 ms**, GROUP BY **76–77 ms**, all recall@10 **1.00**, cold_borrows 0. DuckDB same L4 at 10M: search **207 ms** vs MatrixDB **6.2 ms**; 10k UPDATE batch 338 ms; GROUP BY ~48–52 ms. DuckDB 20M skipped by rows>10M guard (no OOM/timeout).

Caveats: L4 HBM peak ≈300 GB/s — resident-equivalent >peak comes from ~90% predicate rejection before vector load (both numbers shown). P1 is client-API cost (embedded per-mutation loop vs HTTP single GROUP_COMMIT batch vs Qdrant in-process vs DuckDB 1 txn) — not an engine race. Qdrant local `:memory:` (+payload-index no-op and >20k-point warnings; 19.4 s scan = honest local cost). DuckDB brute-force `array_dot_product`, no index. P3 MDB unfiltered-only (M12 where==agg-col). Jittered tiles are distribution-faithful, not identical. No L4 10M Qdrant (out of scope).

## v1.0 — Production Core (M15, 2026-12-06)

Durable, restartable server core: state survives `SIGKILL` and reloads from snapshots with `--data-dir` alone; WAL is bounded; live insert/delete persist across restart; filtered `GROUP BY` and quantized cosine search are exact and scaled-parity checked; bearer-token auth gates HTTP.

```sh
matrixdbd 8080 --http --data-dir ./data --wal ./wal --api-key SECRET
```

**Features**
- **Durable snapshots + reload** — atomic `meta.json` / `vec_v.f32` / `dict_tenant.u32` / `meta_price.bin`; auto-reload on restart (`--data-dir` only).
- **Bounded WAL** — checkpoint/truncate; 0 B observed at all probe boundaries.
- **Insert / delete** — tombstone-based; deletions and inserted rows survive `SIGKILL` (`ids_after_restart=[12,46,86,0,62]`).
- **Filtered `GROUP BY` + scalar exact** — e.g. `g0=3600 g1=3675`.
- **Cosine search** — FP16/INT8 quantized with scaled-dot parity (`scaled_same=True`); exact recall verified (FP16 recall 1.00, INT8 recall 1.00).
- **Bearer auth** — `Authorization: Bearer SECRET`; wrong/missing token → 401, `/health` exempt, open when no key set.

Verified: `tests/test_m15_v1_prod.py` PASS (`M15_PROD_OK` exit 0; CASE1–CASE5 incl zero-reload SIGKILL restart and auth). Commits 2ec249c (Step1), e5df18e (Step2); Step3 test pending commit. Canonical numbers: `docs/METRICS_LEDGER.md` §M15-PROD-V1.

Caveats: persistence serialization uses `migrate_to(HOST)` (snapshot path only; query-path `cold_borrows` stays 0); insert is O(N) column rebuild (v1); tombstone mask device buffer allocated per query when deletions exist; WAL bound probe truncates immediately after snapshot (proves bound + crash parity, not WAL-only durability); i64/f64 column WAL replay limitation noted.

## 3-GPU scaling (T4 + L4 verified)

Cross-GPU reproduction of the M7 DuckDB head-to-head and the M8 hybrid vector top-K, via the
portable-arch harness (`MATRIXDB_SM` / nvidia-smi auto-detect). Exact parity/PASS and zero-borrow
(`cold_borrows=0`) on all three. GPU medians are the portable row; DuckDB baselines are host-dependent
(see nproc note).

Hardware: P2200 (CC6.1, nvcc 12.4, nproc 12, DuckDB 2.0.1 t=12); T4 (15360 MiB, CC7.5, nvcc 13.0,
nproc 2, DuckDB 1.3.2 t=12 oversubscribed); L4 (23034 MiB, CC8.9, nvcc 13.0, nproc 12, DuckDB 1.3.2 t=12).

M7 (64M U32, 1000 deltas, exact parity, zero-borrow) — MatrixDB scan ms (GB/s) vs DuckDB total ms, speedup:

| GPU | W1 RO scan | W2 HTAP (write / scan / total) | W3 HTAP GROUP BY (write / scan / total) | Speedup (W1 / W2 / W3) |
|---|---|---|---|---|
| P2200 | 3.090 (82.85) vs 81.203 | 0.020 / 2.994 (85.50) / 3.014 vs 95.985 | 0.019 / 5.319 (96.26) / 5.338 vs 103.247 | 26.28 / 31.85 / 19.34x |
| T4 | 3.172 (80.71) vs 862.477 | 0.019 / 3.054 (83.82) / 3.076 vs 1126.910 | 0.019 / 2.669 (191.83) / 2.689 vs 1517.341 | 271.87 / 366.35 / 564.22x |
| L4 | 1.645 (155.62) vs 155.796 | 0.019 / 1.630 (157.06) / 1.649 vs 208.804 | 0.019 / 2.007 (255.11) / 2.025 vs 303.909 | 94.69 / 126.62 / 150.08x |

M8 (1M x 128 f32 + 1M U32, 1000 overwrites, K=10) — GPU ms (GB/s) and speedup vs CPU:

| GPU | 100% | 50% | 10% |
|---|---|---|---|
| P2200 | 39.815 (12.86) / 16.03x | 16.401 (31.22) / 38.28x | 2.864 (178.77) / 216.59x |
| T4 | 25.454 (20.11) / 36.70x | 18.422 (27.79) / 48.26x | 2.630 (194.71) / 317.38x |
| L4 | 13.706 (37.36) / 62.11x | 7.805 (65.60) / 108.05x | 1.640 (312.17) / 506.58x |

**nproc note:** host nproc differs (P2200 12, T4 2, L4 12) and the T4 harness oversubscribes DuckDB to 12 threads on 2 cores, so DuckDB baselines are not cross-comparable across GPUs. GPU medians (scan ms / effective GB/s) are the portable row; cross-GPU speedup deltas reflect host baseline quality, not device quality.

Repro (Colab): `SM=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '.')`; `git clone https://github.com/garikipatisai-code/matrixdb.git`; `pip install -q duckdb`; `mkdir -p build && nvcc -O3 -std=c++17 -arch=sm_${SM} -DMATRIX_USE_CUDA bench_htap_duckdb.cu -o ./build/bench_htap_duckdb`; `python3 bench_vs_duckdb.py`; `nvcc -O3 -std=c++17 -arch=sm_${SM} -DMATRIX_USE_CUDA bench_vector_htap.cu -o /tmp/bvht`; `/tmp/bvht`.

## What it does now

A real analytical engine, not just a count-scan demo — the CPU surface is feature-complete and the
**entire analytical surface is also verified on the GPU**:

- **Analytical queries** over `uint32` / `int64` / `double` columns: COUNT / SUM / MIN / MAX / AVG,
  COUNT(DISTINCT), scalar **and** `GROUP BY`, filters (GT/GE/LT/LE/EQ/NE/BETWEEN), NULL-aware
  (SQL semantics), top-N (`ORDER BY agg DESC LIMIT`), HAVING — via a struct API *and* a SQL-ish
  text parser. **Cross-column WHERE** (filter one column, aggregate another).
- **Dictionary-encoded strings** as a first-class type: `GROUP BY` a string dimension, `WHERE s = 'x'`
  and ordered/`BETWEEN` (sorted dictionary), COUNT(DISTINCT), durable — encoded to `u32` codes so they
  ride the whole engine (tiering, snapshot, GPU) for free.
- **Three-tier storage** DEVICE (VRAM) / HOST (RAM) / COLD (SSD) with heat-driven auto-tiering: hot
  analytical columns auto-promote to VRAM and are scanned there in place; cold columns spill to SSD and
  are pulled back on demand.
- **GPU analytical surface — complete & T4-verified.** Scalar + grouped reductions, all three types,
  filtered + unfiltered, run in VRAM. Each kernel is gated by a **cross-backend invariant**: its result
  must equal the CPU reducer over the *same bytes* (the merge gate for every GPU piece — see the `4b`–`4h`
  cells in the notebook).
- **Durability & transactions:** write-ahead log + checkpoint/compaction + backup/restore + selectable
  fsync policy + corrupt-WAL recovery (torn tail dropped, CRC-stopped replay); atomic group-commit
  transactions; catalog snapshot/restore (incl. string dictionaries).
- **Serving:** a serializable GET/PUT/QUERY/HEALTH/STATS request protocol + length-prefixed TCP transport
  + a client driver, with token authentication, per-principal column-level access control, and an audit log.
- **Ops:** health/readiness probe, query-latency + tiering metrics, structured leveled logging, admission
  control (group-count cap), graceful shutdown, semver build version.

Verified by **the CPU test suite + the pipeline oracle** (`./run_tests.sh` prints the current count —
66 as of this writing, growing every increment so this doc doesn't hardcode a number that goes stale),
clean under ASan/UBSan (`SAN=1 ./run_tests.sh`); the GPU cross-checks run on a Colab T4 via the notebook.

## Files

**Pipeline & contract** — `types.hpp` (`DatabaseQuery` POD, opcodes, page/store layout), `ring_buffer.hpp`
(lock-free SPSC ring), `compute.hpp` (`ComputeInterface`, `MatrixQuery`, the CPU reducers that are the
semantics-of-record + the scan codec).

**Routing & tiering** — `memory_model.hpp` / `cost_model.hpp` / `router.hpp` (cost-based hardware router),
`tiered_column.hpp` (one column's bytes resident in exactly one of HOST/DEVICE/COLD), `tier_manager.hpp`
(the heat-driven promote/demote brain), `migration_executor.hpp` (applies its decisions).

**Engines** — `compute_mock.cpp` (the CPU analytical engine: catalog, `execute_query`, WAL, strings, server
hooks), `compute_cuda.cuh` (the CUDA engine: page-ownership point ops, the `u32x4` resident scan, and the
analytical reduction kernels — scalar/grouped × u32/i64/f64 × filtered/unfiltered).

**Storage & I/O** — `kv_store.hpp` (point-op hash store), `cold_store.hpp` (SSD WAL), `column_io.hpp`
(binary column persistence), `csv_ingest.hpp` (CSV ingest).

**Serving & ops** — `server.hpp` (request protocol + auth/authz/audit), `server_tcp.hpp` (TCP adapter +
auth accept loop), `client.hpp` (client driver), `matrixdbd.cpp` (the network server daemon — preview,
host-only to run), `version.hpp`, `logging.hpp`.

**CLI** — `matrix_cli.hpp` (the testable `matrix_repl` shell: dot-commands + SQL router + decoded output),
`matrixdb_cli.cpp` (the thin `matrixdb` main).

**Harness** — `main.cpp` (orchestration + benchmarks + oracle asserts), `run_tests.sh` (CI gate),
`test_*.cpp` (CPU tests, run by `run_tests.sh` — see its printed count), `test_gpu_*.cu` (GPU cross-check gates), `make_notebook.py` (regenerates
`matrixdb_colab.ipynb` from the real source — run after edits).

**Docs** — `FINDINGS.md` (engineering journal), `PRODUCTION_READINESS.md` (per-increment gap register),
`docs/superpowers/` (specs + plans).

## Architecture

**Page ownership (single-owner per page, shared-nothing across pages).** The key space is split into
pages; exactly one owner (one CUDA block) reads/writes a page's slots. The same key always routes to the
same owner, so writes serialize by ownership — **no store atomics, no OCC, no delta log**. Point ops bin
to their pages (a counting sort) and the GPU runs one block per page.

**Tiered analytical catalog.** Columns register into a catalog whose `TierManager` keeps the hot working
set in the fastest tier under a budget: hot columns promote HOST→DEVICE (VRAM), cold ones demote
HOST→COLD (SSD), and a scan of a non-resident column borrows it back. `execute_query` runs scalar/grouped
aggregation with predicates and NULL semantics over these columns; when a column is DEVICE-resident the
reduction runs on the GPU in place, otherwise on the CPU — same result either way.

**Cross-backend invariant.** The CPU reducers (`matrix_cpu_reduce*`) are the semantics-of-record. Every
GPU kernel is correct *iff*, over the same bytes, its result equals the CPU reducer's — the same checksum
discipline that anchors the page-ownership store. This is the merge gate for each GPU increment.

**Routing.** Both engines live in one process behind a `Router`. A `CostModel` (parameterized by measured
hardware constants) decides each dataset's single home and queries execute where their data lives. No data
is duplicated, so there is no coherence protocol. A `MemorySpace`/`MemoryModel` seam keeps the design open
to unified-memory hardware (e.g. Grace-Hopper); only the discrete-memory path is implemented today.

## Build & run locally (CPU)

For the actual products (the `matrixdb` CLI and the `matrixdbd` daemon — what CI and the Docker image
build), use `./build_all.sh` (or `./build.sh` for the CLI alone); see `docs/USAGE.md` for the full
walkthrough. The commands below build `main.cpp` directly into the pipeline/benchmark harness binary
(`matrixdb_proto`), a separate target `build_all.sh` does not build:

```sh
clang++ -std=c++20 -O3 -mcpu=apple-m1 main.cpp -o matrixdb_proto   # Apple Silicon
# g++ -std=c++20 -O3 -march=native main.cpp -o matrixdb_proto      # Linux x86_64
./matrixdb_proto

./run_tests.sh   # CI gate: compile + run every CPU test + the pipeline oracle (exit non-zero on any failure)
SAN=1 ./run_tests.sh   # same, under AddressSanitizer + UBSan (catches UB/OOB; slower)
```

## Use it (CLI / REPL)

`matrixdb` is an interactive shell over the engine — load CSV columns, run SQL at a prompt, see decoded
results. **Full user guide: [`docs/USAGE.md`](docs/USAGE.md).** Build it and pipe it a session (diagnostics go
to stderr, so stdout stays clean for piping):

```sh
clang++ -std=c++20 -O2 matrixdb_cli.cpp -o matrixdb     # g++ works too
printf 'amount,region\n10,books\n900,games\n20,books\n950,music\n' > demo.csv

./matrixdb                          # interactive REPL on stdin
./matrixdb -c "SELECT AVG(amount)"  # run one line, exit
./matrixdb -f session.sql           # run a file of commands/queries, exit
```

**Try the bundled tour** (from the repo root): `./matrixdb -f examples/tour.sql` — loads two CSVs and walks
every form (aggregates, `WHERE`, multi-aggregate, top-N, `HAVING`, `COUNT(DISTINCT)`, a join, `.save`).
`.timing on` prints per-query wall-time.

```text
matrixdb> .load demo.csv amount u32 col0 header
loaded 4 rows into "amount" (u32, col 0)
matrixdb> .load demo.csv region str col1 header     # strings are dictionary-encoded
loaded 4 rows into "region" (str, col 1)
matrixdb> SELECT SUM(amount) GROUP BY region        # grouped, decoded string labels
books │ 30
games │ 900
music │ 950
matrixdb> SELECT region WHERE amount > 100           # projection, decoded
games
music
```

Commands: `.load <csv> <name> <u32|i64|f64|str> [colN] [header|noheader]`, `.save <file>` / `.open <file>`
(catalog snapshot, string dictionaries included), `.timing on|off`, `.mode list|csv|table` (human ` │ ` /
machine-readable CSV / aligned columns), `.tables`, `.columns`, `.stats`, `.help`, `.quit`.
Queries: `SELECT COUNT|SUM|MIN|MAX|AVG(col) [WHERE col <op> v] [GROUP BY key] [HAVING agg <op> v | ORDER BY agg DESC LIMIT n]`,
multi-aggregate `SELECT agg(a), agg(b) …`, `SELECT COUNT(DISTINCT col)`, and projection
`SELECT col [WHERE col <op> v] [LIMIT n]`. Joins: `SELECT lcol, rcol JOIN lkey = rkey [LIMIT n]` (inner
equi-join, one column per side — left before the comma, right after; u32/i64 keys), `SELECT COUNT(*) JOIN
lkey = rkey`, and aggregate-over-join `SELECT agg(lcol) JOIN lkey = rkey [GROUP BY rcol [HAVING agg <op> v |
ORDER BY agg DESC LIMIT n]]` (sum/count/min/max a left measure by a right dimension, then filter or rank —
the star query). Malformed input prints a friendly `Error:` line — never crashes.
(`matrixdb>` is shown for clarity; the REPL reads plain lines.) Readline history is the remaining
CLI-side deferral — a network/server mode already exists (`matrixdbd`, preview status; see "Known
limits" below and `docs/USAGE.md`'s Networked server / Docker sections).

## Test on Google Colab (GPU)

**Easiest:** open `matrixdb_colab.ipynb` in Colab (Runtime → T4 GPU → Run all). It writes its own source,
runs the CPU tests, then builds with `nvcc` and runs the GPU cross-check cells (`4b`–`4h`): migration,
aggregation, predicates, grouped, typed int64/double, and the VRAM-resident `execute_query` (scalar +
grouped) — each asserting `GPU == matrix_cpu_*`. No uploads.

**Manual** — Runtime → T4 GPU, then:
```sh
nvcc -std=c++17 -O3 -x cu -D_GNU_SOURCE -Xcompiler -pthread -DMATRIX_USE_CUDA main.cpp -o matrixdb_proto
./matrixdb_proto
```
Output ends with `Scan result sum: 83886070 (oracle 83886070)` and
`Engine execution loop completed successfully.` — asserts fire on any mismatch.

> `nvcc -x cu` compiles `main.cpp` as CUDA so the `.cuh` kernels link in.
> `-std=c++17` because some nvcc versions lag on C++20.
> `-D_GNU_SOURCE -Xcompiler -pthread` expose Linux thread-affinity + std::thread.

## How it was built: measure, then cut

Each step was decided by a benchmark or a cross-check, not a guess. Notable findings:
- **Sub-microsecond ingestion confirmed:** raw SPSC handoff ~64 ns p50 on the T4.
- **GPU point-ops lose by physics:** PCIe < CPU cache; no amount of tuning changes it.
- **Scan bandwidth lever:** narrowest column type + vectorized (`uint4`) loads won; register
  blocking (CUB's `ITEMS_PER_THREAD`) was tested and came second — hardware decided, not theory.
- **A GPU-only kernel bug** (wrong index striding) was caught *before* a Colab run by
  `test_scan_coverage.cpp`, which simulates the kernel's integer math on the CPU.
- **The cross-check gate earned its keep:** the Colab runs caught a C++17/`std::bit_cast` regression and
  two `nvcc` `atomicAdd(double*)` arch-guard bugs that local CPU builds had masked — each fixed before merge.

## Known limits / deferred (marked `// ponytail:` at each site)
- **Cross-column WHERE is scalar-only** for now; grouped cross-column (`GROUP BY dim WHERE other …`) and a
  non-`u32` filter column are the next SQL increments (see `docs/superpowers/specs/…-richer-sql-grammar-design.md`).
- **SQL grammar is the analytical subset people type, not full ANSI** — scalar + grouped aggregates,
  predicates (incl. **cross-column WHERE**), **multi-aggregate `SELECT`**, **projections**, and a REPL
  **inner equi-join** (`SELECT a, b JOIN lk = rk` + `COUNT(*)`, u32/i64 keys) are implemented; a cost-based
  planner, outer/multi-key joins are roadmap items.
- **Concurrent serving is reads-parallel, writes-serialized** (single-writer / many-readers via a
  `std::shared_mutex` — `ConcurrentServer`): analytical reads over HOST-resident columns run in parallel
  (verified race-free under ThreadSanitizer), writes serialize, and a read needing a tier borrow escalates
  to the exclusive lock. The lock-free single-owner *write* model (zero store atomics) is preserved.
  **This is in-process concurrency** (verified via threads calling `ConcurrentServer::serve()` directly);
  the separate question of whether the TCP daemon (`matrixdbd`) can serve multiple *network* clients at
  once is answered below — today it cannot, `ConcurrentServer` is not yet wired into its accept loop.
  v1 limits (deferred): a COLD/DEVICE read escalates rather than running concurrently (wants epoch/snapshot
  reclamation); pure concurrent reads don't accrue tiering heat; the global lock can starve writers under
  sustained reads; GPU-engine concurrency and MVCC isolation are future.
- **Transport is plaintext** (TLS wants a vetted library — see the networked-serving design doc for the
  `IoChannel`/TLS seam and a reverse-proxy interim); **no encryption-at-rest** (won't hand-roll crypto). A
  network daemon (`matrixdbd`) exists as a **preview**: it compiles in CI and the auth+serve path is
  socketpair-tested, but `bind`/`accept` are host-only (blocked in the sandbox) and **it serves one TCP
  connection at a time** — a second client cannot even connect until the first disconnects, regardless of
  the in-process `ConcurrentServer` capability described above. Wiring `ConcurrentServer` into the accept
  loop (one thread per connection, shared `ConcurrentServer` instance) plus TLS are designed, not yet
  built (`docs/superpowers/specs/2026-06-30-matrixdb-networked-serving-design.md`).
- **Per-batch GPU sync (point-op path):** each `execute_batch` blocks on a `cudaStreamSynchronize`;
  double-buffering / async batches would hide it. HTAP head-of-line blocking between scans and point ops is
  already fixed (separate queues/threads, GPU separate streams).
- **Page binning on host** — folding it into the dual-trigger batcher is a future step. Hyper-Q multi-stream
  and `cudaHostRegister` pinned-DMA remain open.

## License

MatrixDB is dual-licensed:

- **Core (this repo, except `python/`):** [AGPL-3.0](LICENSE) for open-source use, or a [commercial license](COMMERCIAL_LICENSE.md) for embedding/modifying/hosting without AGPL obligations.
- **Python SDK (`python/`):** [Apache-2.0](python/LICENSE) — no AGPL copyleft on applications that use the SDK.

For commercial licensing, contact the maintainer via [GitHub](https://github.com/garikipatisai-code/matrixdb) or the LinkedIn profile linked there. See [COMMERCIAL_LICENSE.md](COMMERCIAL_LICENSE.md) for details.

## v2.0.0 — Production GPU HTAP + Hybrid Vector Database

Milestones M14–M24b (numbers sourced from `docs/METRICS_LEDGER.md`):

- **M14–M16 (v1.0, P2200 sm_61):** 1M×128D 3-filter AND, 200 inserts + 100 deletes, 5 queries — 10.156 ms p50, recall@10 1.00 (5/5 exact vs numpy); Qdrant 51.117 ms p50 recall@10 0.90; DuckDB 2.0.1 GROUP BY 4.527 ms (sum parity FAIL: +100 net live-mutation delta, not a correctness bug).
- **M17–M18.7 (L4 sm_89, verified):** 1M fp16 n64 1004 QPS (p50 5.146 ms, R@100 0.959) / 10M int8 n96 331 QPS (p50 10.619 ms, R@100 0.945, B=128, batch128/t4). Single-L4 bench; R@100 0.94508 (B) / 0.94515 (C_10M 99pass) below 0.95 target (disclosed). Official S3 gt, 7/7 OK.
- **M15/M8 HTAP:** 150.1x GROUP BY vs 12-vCPU DuckDB (L4, W3 2.03 ms, 255.1 GB/s ~85% peak; see METRICS_LEDGER M8 L4 highlights). P2200 M15 GROUP BY 1.411 ms med vs DuckDB 4.732 ms (unfiltered; MDB filtered GROUP BY N/A where==agg-col).
- **M20 delta/IVF:** O(1) delta + incremental IVF + ivf.bin — 779ms/189ms N=20000, FP16 sum204003950, COMPACT_OK (P2200).
- **M21 Tensor GEMM:** FP16+INT8 parity, B32/64 mult 11-18x; batch ~10874-14778 QPS vs serial ~772-839 (P2200 sm_61). CPU-merge (GPU merge kernel dead).
- **M22/M22a/M23 query+hardening:** DNF/OR/IN/i64/f64 (16 preds/8 groups, GPU DNF + canonical key); SQL LEFT JOIN (unmatched rows preserved) + multi-key + ORDER; TLS 1.2 (`--tls-cert`/`--tls-key`); RBAC 3 roles (admin/writer/reader) + table ACL 200/401/403; `/ready` + `/metrics` (9 names); cold_borrows 0.
- **M24a multi-GPU:** `--gpus 0|auto|list` (S default 1); shard layout base+rows; parallel build_ivf/search/aggregate + global merge; 2-shard parity exact/filter/IVF/GROUP BY/cold0 N=10000 D=64 (sm_61).
- **M24b packaging (this release):** Dockerfile.cuda multi-arch (sm_61/75/80/86/89/90); release workflow trigger/tags; SDK 2.0.0 wheel + LangChain/LlamaIndex connectors (M24B_* OK); VER 2.0.0.

**Caveats (honest):** single-GPU benches unless noted (L4 1M/10M verified; P2200 for M15/M16/M20/M21/M24a). PQ fallback exact (ADC fallback carried); raw/rerank 1.0. delta.bin persists (not memory-only). T21 shared-GPU flake: rerun-green evidence + diff-untouched note required. Serial fanout (leaf mutex); upsert_batch 400; S>rows clamp; INSERT_SKEW; PER_SHARD_PQ; CPU-merge carried. L4 10M full M10 claim not run/verified beyond M18.7 grid. No fabricated numbers.

