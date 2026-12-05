# MatrixDB — Production Readiness Gap Register

Status: **research prototype → production** roadmap. This is the inventory of everything
between what we have (a measured, correct GPU/CPU engine core) and a database someone
trusts with real data. Each gap is something we will run through brainstorm → spec →
plan → implement, the same loop that built the cost-based router.

**Honest scope note:** "implement all of this" is quarters-to-years, not a session. Several
items (networking with real clients, HA across nodes, multi-platform CI) can't even be
meaningfully built or verified in the current dev environment (single box, no nvcc locally,
sandboxed network). This register exists so we sequence deliberately and never confuse
"prototype works" with "production ready."

**A note on the test counts below:** every "N-test suite + oracle green" mention is a snapshot of
the total *at the time that increment landed*, not a live count — this file is an append-only
journal, so later entries have higher numbers than earlier ones by construction. For the current
count, run `./run_tests.sh` (it prints the number it just ran); don't trust any number frozen in
an old paragraph as "the current state."

---

## Prioritization lens: who we're building for

From the client analysis, the wedge is the **single-box, unified-memory, HTAP developer/
small team** (DGX-Spark-class workstation, 50–300 GB working set, mixed point lookups +
analytical scans). That reorders priorities:

- **Up-weighted:** durability, a real data model + query API, multi-client access, single-
  node reliability, observability. These are what that buyer needs day one.
- **Down-weighted (for the wedge):** distributed consensus, cross-node sharding, multi-
  region. A single box doesn't need them. Build only when we move up-market to the
  datacenter/HBM tier — explicitly deferred, not forgotten.

---

## Severity

- **P0** — blocks any real use / silent data loss / correctness. Must fix to call it a DB.
- **P1** — required for production trust (durability, security, ops) but not a correctness bug.
- **P2** — robustness, performance, scale; matters as adoption grows.
- **P3** — up-market / future-tier; out of scope for the wedge.

Effort: S (days) · M (1–2 wk) · L (weeks) · XL (months). "Local?" = buildable + verifiable
in the current env (CPU, no network) vs needs real infra.

---

## 1. Data model & query layer

| ID | Gap | Why it matters | Sev | Effort | Local? |
|----|-----|----------------|-----|--------|--------|
| DM-1 | **Store is 4096 slots, `key & MASK` → silent overwrite on collision** **[FIXED — Inc 1: KVStore]** | Real keys collide → **silent data loss**. This is a correctness bug, not a size limit. | P0 | M | yes |
| DM-1b | **GPU point-op kernel doesn't mirror KVStore's collision handling** — `matrix_page_kernel` still uses the pre-DM-1-fix flat array indexed by `key & MASK`, silently overwriting colliding keys; CPU keeps both. Also nondeterministic on a duplicate key *within one batch* (thread scheduling decides which write wins; CPU is deterministic, in-index order) **[FIXED for the demonstrated case — DM-1b: MATRIX_STORE_SLOTS matches BATCH_MAX/KVStore's capacity; hardware-verified on a Colab T4]** | `compute.hpp`'s own header comment claims "the two backends produce byte-identical store contents" — false the moment two keys collide or a batch repeats a key. The demonstrated case (the standard sequential-key benchmark) is now collision-free by construction; a genuinely over-capacity key range (across separate batches) still collides, documented and hardware-confirmed as a real, unfixed residual | P2 | M | partial — fix verified on Colab; general-case GPU hash table not built |
| DM-2 | No schema/catalog (tables, columns, types) | Can't model real data; everything is one fixed record shape | P0 | L | yes — DM-2 named columns + introspection, DM-2c named tables, DM-3 types |
| DM-3 | Fixed 64-byte record / 32-byte payload; no variable-length or real types | No strings, no nullable, no real columns | P0 | L | partial — DM-3a-j: u32/int64/double + minimal strings + nullable (scalar all types + grouped) landed; full var-length/typed-null + catalog integration deferred |
| DM-4 | No query language — opcodes only (`OP_READ/WRITE/SCAN`) | No way for a client to express a query; the "router" routes opcodes, there's no parser/planner | P0 | XL | partial — QRY-1 (`MatrixQuery`) + DM-4 (text parser, scalar) landed; full SQL/planner deferred |
| DM-5 | No data loading path — scan column is synthetic `value[i]=i` | Can't get real data in; no INSERT/bulk-load/import | P0 | M | yes — DM-5 (binary) + DM-5b (CSV) landed |
| DM-6 | Scans return a count only — no GROUP BY / SUM / MIN / MAX / projection / rows | Not real analytical queries | P1 | L | yes |
| DM-7 | No secondary indexes; point access is a single masked slot | Only one access path; no range scans on keys **[FIXED — DM-7 kv_range + DM-7b ordered index (kv_range_sorted, O(log n))]** | P2 | L | yes |
| DM-8 | No joins | Multi-table analytics impossible **[equi-join primitive landed — DM-8: hash_join]** | P2 | XL | partial |
| DM-9 | Dynamic data growth — store/column are fixed pre-allocations | Can't grow past boot-time size; no realloc/spill **[FIXED for catalog columns — DM-9: append_to_column]** | P1 | L | partial |

*Inc 1 of the three-tier engine landed: `tier_model.hpp`, tier-aware `cost_model.hpp`, and `kv_store.hpp` (DM-1 fixed — open-addressing hash table, no silent overwrite). See spec 2026-06-25-three-tier-storage-engine-design.md.*

*Inc 2 landed: `tier_manager.hpp` — the auto-tiering brain (per-column heat EWMA, capacity-gated cost-benefit promotion, cost-benefit eviction, anti-thrash; decisions-only, returns a feasible migration plan). Pure logic, fully CPU-tested. See spec 2026-06-25-increment-2-tier-manager-design.md. Remaining three-tier increments: Inc 3 = SSD cold-store/WAL (delivers durability DU-1/2/3), Inc 4 = GPU migration executor, Inc 5 = unified-memory collapse.*

## 2. Durability & persistence (the "D" in ACID)

| ID | Gap | Why | Sev | Effort | Local? |
|----|-----|-----|-----|--------|--------|
| DU-1 | **Everything in-memory — total loss on restart/crash** | A database that loses all data on exit is not a database **[FIXED — Inc 3: ColdStore WAL]** | P0 | L | yes |
| DU-2 | No write-ahead log (WAL) | No way to recover committed writes after crash **[FIXED — Inc 3: ColdStore WAL]** | P0 | L | yes |
| DU-3 | No crash recovery / replay | Can't reconstruct state from log **[FIXED — Inc 3: ColdStore WAL]** | P0 | L | yes |
| DU-4 | No checkpoint/snapshot | Recovery would replay the entire log forever **[FIXED — DU-4: WAL checkpoint/compaction]** | P1 | M | yes |
| DU-5 | No `fsync` discipline / durability guarantee levels | Can't promise "committed = survives power loss" **[FIXED — DU-5: selectable SYNC_EACH/SYNC_OFF]** | P1 | M | yes |
| DU-6 | No backup / restore | Ops can't protect data **[FIXED — DU-6: backup/restore]** | P1 | M | yes |

*Inc 3 landed: `cold_store.hpp` — synchronous CRC-framed append-only WAL, wired into CPUMockEngine (append-before-commit + replay-on-construct). Committed point-op writes survive restart (DU-1/2/3 fixed). Checkpoint/compaction (DU-4) and cold-column spill (Inc 4) still pending. See spec 2026-06-25-increment-3-cold-store-wal-design.md.*

*DU-4 landed (WAL checkpoint/compaction, CPU): the point-op WAL no longer grows without bound. `CPUMockEngine::checkpoint()` snapshots `kv_` to a `<wal>.ckpt` file (atomic temp→fsync→`rename`) then `ColdStore::truncate()`s the log; recovery now `load_checkpoint` THEN replays only post-checkpoint records — bounding both restart time and disk. **Crash-safe by construction:** `kv_.put` is idempotent (last-writer-wins), the snapshot is durable before the truncate, and new writes append only after `checkpoint()` returns, so a crash at any point recovers checkpoint + surviving-WAL to the same state (no loss, no double-apply). A reviewer empirically attacked every crash window (post-rename/pre-truncate, mid-truncate, stale `.tmp`, malicious `count=2^60`→aborts in 0s, ENOSPC→atomic) and proved non-vacuity (a no-op `save_checkpoint` fails the checkpoint-alone test). Added `KVStore::for_each`, `ColdStore::truncate`, `checkpoints()`/`wal_records()` observability. 21-test suite + oracle green; the 3 recovery-path tests (engine_restart/transactions/cold_store) still pass. See spec/plan 2026-06-27-wal-checkpoint. Deferred: directory-fsync for rename durability (pre-existing layer-wide gap), auto-checkpoint triggers, WAL segment rotation.*

*DU-6 landed (backup/restore, CPU): one-call `backup(prefix)` / `restore(prefix)` for the whole durable state — composes the existing fail-loud writers. `backup` = `save_catalog(prefix+".catalog")` (tiered analytical store, all column types) + `save_checkpoint(prefix+".kv")` (point-op store); `restore` = `load_catalog` + `load_checkpoint` into a fresh engine. A point-in-time snapshot that works with OR without an attached WAL (`save_checkpoint` snapshots the in-memory `kv_`, which reflects all committed writes). Verified by a full round-trip (u32 + int64 columns with negatives/>UINT32_MAX + committed point-op writes → fresh engine restore → all values + types intact, incl. a no-WAL source) + empty round-trip. 31-test suite + oracle green; the underlying writers (`test_catalog_snapshot`/`test_checkpoint`/`test_typed_snapshot`) pass. See spec/plan 2026-06-27-backup-restore. Deferred: incremental/differential backup, compression, remote targets.*

*DU-5 landed (durability levels, CPU): the WAL fsync discipline is now a **selectable guarantee level** at the engine constructor. `ColdStore` already fsync'd on every append (`SyncPolicy::SYNC_EACH`, the default) — committed writes always survived power loss — but the policy was hardcoded and unexposed. The 4th `CPUMockEngine` ctor param `sync` (default `SYNC_EACH`, so every existing call site is byte-identical) threads it to `ColdStore`, and `durability_level()` reports it (`SYNC_OFF` when no WAL — nothing to sync). An operator can now opt into `SYNC_OFF` (buffered, faster, a crash may lose the unflushed tail) when throughput matters more than per-commit durability. test_durability_levels.cpp pins the plumbing (default == SYNC_EACH; no-WAL == SYNC_OFF; SYNC_OFF selectable) + recovery (committed writes recover under either policy on a clean restart). The power-loss *difference* is inherent to fsync — a clean process exit flushes either way — so it's documented, not unit-tested (would need a real crash/`SIGKILL`-between-write-and-fsync harness). 55-test suite + oracle green. Deferred: a group-commit / SYNC_INTERVAL middle tier, directory-fsync for rename durability (the pre-existing layer-wide gap noted in DU-4).*

*Inc 4 landed: `tiered_column.hpp` + `migration_executor.hpp` — cross-tier byte movement (HOST/RAM ↔ DEVICE/VRAM ↔ COLD/SSD via HOST), checksum-invariant, driven by TierManager decisions. A VRAM-promoted column is proven GPU-scannable in place. The heat→decision→migration loop is closed on the TieredColumn primitive. Live-engine integration (the OP_SCAN column becoming a managed TieredColumn) is the next step. See spec 2026-06-26-increment-4-migration-executor-design.md.*

*INT-1 landed (integration debt closed): the previously tested-but-dormant TierManager + MigrationExecutor + TieredColumn are now WIRED INTO the live `CPUMockEngine`. OP_SCAN carries a column id (id 0 = legacy fixed column, oracle unchanged); id>0 targets a tiered catalog the engine auto-tiers by access heat — demoting the coldest columns to SSD under a RAM budget so the engine holds a working set larger than RAM, and borrowing a cold column back to RAM for a scan (results correct regardless of tier). Proven non-vacuous (the test fails if rebalancing is disabled). CPU/HOST↔COLD only; DEVICE inert on the CPU build via device_cap=1. See spec/plan 2026-06-26-live-tiering-integration. **Honest scope:** delivers borrow-on-access, NOT heat-driven resident re-promotion under a full budget (TierManager promotion only fills free HOST space — no swap-on-promote yet). That + per-column COLD-file uniqueness + a release-safe unregistered-id guard = INT-1b, the immediate next increment.*

*INT-1b landed (auto-tiering loop COMPLETE): `tier_manager.hpp` gained swap-on-promote — when a re-hot lower-tier column wants a full faster tier, it displaces the lowest-keep_score resident if it's >1.5x more valuable (SWAP_MARGIN) and the victim is past MIN_RESIDENCY_TICKS. So a column scanned heavily again climbs back to RESIDENT RAM (not just borrowed per-scan); proven end-to-end (test_repromotion_under_pressure, non-vacuous via disabling the mechanism). The full RAM↔SSD auto-tiering loop (demote cold + re-promote hot) now runs live in the CPU engine. Hardening: per-process/instance-unique TieredColumn COLD path (kills silent same-id cross-corruption); release-safe guard for scanning an unregistered column id (was a null-deref under NDEBUG). See spec/plan 2026-06-26-repromotion-swap-on-promote. Remaining tiering: DEVICE/VRAM catalog promotion in the CUDA engine (the 24x perf win — migration mechanics proven by Inc 4, needs Colab to run); swap-on-promote multi-victim + COLD-write skip-if-unchanged are deferred perf niceties.*

*AGG-1 landed (DM-6 analytical aggregations, CPU): OP_SCAN generalized from `count(value>threshold)` to a filtered reduction — COUNT/SUM/MIN/MAX (`MatrixAggOp` @payload[16], default AGG_COUNT) via `matrix_cpu_reduce`, over both the legacy fixed column and the tiered catalog (correct even over a COLD-demoted-then-borrowed column). COUNT is byte-identical arithmetic to the old loop, so the oracle (83886070) and the benchmark hot loop are unchanged (measured: no regression). Empty-set sentinels: MIN=UINT64_MAX, MAX=0. Backward compatible (existing scans read op 0=COUNT). See spec/plan 2026-06-26-aggregations. **AGG-2 next:** the GPU reduction kernel — the CUDA `execute_scan` currently honors only AGG_COUNT (flagged loudly in-code); SUM/MIN/MAX on the GPU need a parallel-reduction kernel (Colab). Also deferred: GROUP BY / multi-column / richer predicates (the query layer DM-4); AVG is caller-derivable (SUM/COUNT).*

*GBY-1 landed (GROUP BY, CPU): `matrix_cpu_group_reduce` (dense `[0,num_groups)` key reduction, COUNT/SUM/MIN/MAX, out-of-range keys ignored, empty-group sentinels matching the scalar reducer) + `CPUMockEngine::grouped_aggregate(key_id, value_id, num_groups, op, out)` — per-group aggregate over two aligned tiered columns, double borrow-and-return (both columns pulled to RAM for the reduction, returned to home tier; correct even when both are COLD-demoted). Records heat on both; migration stays scan-driven. Not on ComputeInterface (CPU-engine method, GPU unaffected). Oracle + 10-test suite green. See spec/plan 2026-06-26-group-by.*

*GBY-2 landed (filtered GROUP BY, CPU): `WHERE value > threshold` added to grouped aggregation via a templated `matrix_group_reduce_impl<bool Filtered>` (`if constexpr` compiles the filter out → unfiltered path byte-identical, zero churn to GBY-1) + `matrix_cpu_group_reduce_where` + `CPUMockEngine::grouped_aggregate_where`. Completes the canonical `SELECT key, AGG(value) WHERE value>T GROUP BY key`. Oracle + 10-test suite green. See spec/plan 2026-06-26-filtered-group-by. The 4 analytical entry points (scalar scan/agg, grouped, filtered-grouped) are candidates to unify behind one `MatrixQuery` (DM-4 query layer) next.*

*QRY-1 landed (DM-4 lite, unified query API, CPU): `struct MatrixQuery {value_col, agg, has_filter, threshold, grouped, key_col, num_groups}` + `CPUMockEngine::execute_query(q, out)` — one entry point routing the 4 cases (scalar/grouped × filtered/unfiltered) to the existing primitives. Added `matrix_cpu_reduce_all` (the missing unfiltered scalar reduce) + a defaulted `has_filter=true` param on `scan_tiered_column` (oracle-safe: execute_scan's call + matrix_cpu_reduce unchanged; the 83886070 oracle is the legacy id-0 path, untouched). Catalog columns only (id>0; legacy id-0 is the benchmark fixture). Designated-initializer ergonomics read like SQL. 11-test suite + oracle green. See spec/plan 2026-06-26-query-api. **QRY-2 next:** demonstrate the stack live in `main` (load → auto-tier → execute_query → print) — the capabilities currently run only in tests; the live pipeline still only does point-ops + the legacy scan.*

*QRY-2 landed (live analytical demo in `main`): `analytical_query_demo()` runs in the binary after the existing pipeline — loads 3 catalog columns (12 MB) into an 8 MB RAM budget, runs `SELECT key, SUM(va) WHERE va>500 GROUP BY key` + scalar queries via `execute_query`, drives a hot workload so the idle 3rd column auto-demotes to SSD (prints `col3=COLD` — a 3-column working set in a 2-column RAM budget), then queries the demoted column (pulled back, correct). **Self-verifying:** every result is asserted against an in-function brute-force oracle (a reviewer proved the asserts are real guards by forcing a SIGABRT). Oracle-safe: separate engine + catalog ids>0, runs after the 83886070 assert. The analytical stack (tiering + aggregation + group-by + query API) is now visible AND verified in the running product, not just in tests. See spec/plan 2026-06-26-live-query-demo. The CPU analytical engine arc is complete; remaining axes: GPU batch (Colab), DM-5 data loading from file, OB observability, NW/TX/SE.*

*OB-1 landed (observability, CPU): `struct EngineStats` + `CPUMockEngine::stats()` expose tiering activity (cold_borrows, rebalances, migrations) + resident-bytes gauges (HOST/COLD) + catalog size. Counters incremented additively at all 5 COLD→HOST borrow sites + the rebalance trigger (`migrations_ += executor.apply(...)`), verified by a reviewer to cover every borrow path with no miss/double-count — oracle-safe. The live demo prints them (`cold_borrows=1 rebalances=8 migrations=1 … resident HOST=8MB COLD=4MB`), so the auto-tiering is now observable in the running binary. 12-test suite + oracle green. See spec/plan 2026-06-26-observability. OB-2 (latency histograms / metrics export / leveled logging) deferred.*

*OB-2 landed (per-query latency metrics, CPU): `EngineStats` gains `query_count` / `total_query_ns` / `max_query_ns` — the #1 DB ops metric. `execute_query` is now a thin timing wrapper (`steady_clock`) around a renamed private `execute_query_impl`, so EVERY call (OK and every ERR path) is timed at one point with zero caller churn. `stats()` exposes them (count → mean via total/count, + max); the live `analytical_query_demo()` prints `query latency: count=… mean=…us max=…us`. Oracle-safe — `execute_query` is the catalog query API, NOT the id-0 benchmark/oracle scan, so no measured/hot path is touched (83886070 unchanged). Verified: 5 OK + 2 ERR queries → `query_count == 7`, `total_query_ns > 0`, `max_query_ns ∈ (0, total]` (non-vacuous on the exact count; ERR queries counted too). 30-test suite + oracle green; `test_observability` (OB-1, named-field access) survives the appended fields. See spec/plan 2026-06-27-query-latency-metrics. Deferred: latency histogram / p50-p99 (OB-2b), per-op-kind breakdown, metrics export.*

*OB-2b landed (latency histogram + percentiles, CPU): the `execute_query` timing wrapper now also buckets each query's latency into a log2 histogram (40 buckets, `floor(log2(ns+1))`); `query_latency_histogram()` exposes it and `query_latency_percentile_ns(p)` estimates the p-th percentile (bucket-granular). p50/p99 are the real ops latency metrics (vs OB-2's mean/max) — meaningful under the QA-5 stress load. test_query_latency.cpp asserts the histogram sums to `query_count` and percentiles are monotone (p99 ≥ p50). 44-test suite + oracle green. Deferred: per-op-kind breakdown, metrics export, leveled logging.*

*DM-5 landed (binary column persistence, CPU): `column_io.hpp` (`matrix_write_column`/`matrix_read_column` — `[u32 magic][u64 count][count×u32]`, fail-loud abort on open/short/bad-magic, host-endian/same-machine documented) + `CPUMockEngine::save_column` (borrows to HOST, reuses the OB cold-borrow counter) / `load_column_from_file` (→ `load_scan_column`). Closes the data in/out + durability gap: the engine can now ingest a column from disk and persist one (incl. a COLD-tier column). End-to-end lifecycle complete: load → auto-tier → query → observe → save. 13-test suite + oracle green. See spec/plan 2026-06-26-column-persistence. CSV ingest landed as DM-5b (below); typed/float/signed ingest rides DM-3.*

*CKPT-1 landed (catalog snapshot durability, CPU): `CPUMockEngine::save_catalog(path)` / `load_catalog(path)` — single-file snapshot `[u32 magic 'MCAT'][u64 num_cols]{[u64 id][u64 count][count×u32]}` of the whole tiered catalog (borrows COLD columns to HOST to read, returns them), restored into a fresh engine via `load_scan_column` (columns land in HOST; the TierManager re-tiers under load — tiers are a heat cache, not data, so placement need not be persisted). The analytical store now survives a restart, complementing the point-op WAL. Fail-loud, host-endian. 14-test suite + oracle green. See spec/plan 2026-06-26-catalog-snapshot. Crash-atomic (.tmp+rename) snapshot deferred.*

*DM-5b landed (CSV ingest, CPU): `csv_ingest.hpp` (`matrix_read_csv_column(path, col_index, has_header, delim, out)` — line-at-a-time `std::getline` + `std::from_chars`, parses one uint32 column out of a simple unquoted CSV; CRLF-tolerant) + `CPUMockEngine::load_column_from_csv(id, path, col_index, has_header=false, delim=',')` (→ `load_scan_column`). Closes the "can't get REAL data in" half of DM-5 P0: an external integer dataset now ingests straight into the tiered catalog and is queryable. **CSV is untrusted input**, so — unlike the binary reader's `abort()` on corruption of our OWN format — malformed CSV (open fail / short row / non-integer / overflow / trailing junk) returns `false` gracefully with no catalog entry created, never a crash (the VAL-1 lesson). A reviewer proved non-vacuity by building a mutant parser that ignores bad fields — it aborts on the test's failure asserts. 20-test suite + oracle green. See spec/plan 2026-06-27-csv-ingest. Deferred: RFC-4180 quoting, typed/float/signed columns (DM-3), multi-column single-pass, CSV export.*

*VAL-1 landed (query input validation, CPU): `execute_query` now returns `MatrixQueryStatus` (OK / ERR_UNKNOWN_COLUMN / ERR_INVALID_GROUP / ERR_TOO_MANY_GROUPS) and validates at the boundary — unknown/zero column id, self-group (key==value), key/value length mismatch, num_groups==0, and num_groups>MAX_QUERY_GROUPS (1<<28) are all rejected gracefully (out cleared) with NO assert/throw/crash. The `||` short-circuit (catalog_has before `.at()`) makes the error paths release-safe — proven under `-DNDEBUG` (a reviewer wrapped a bad query in try/catch: no throw). The query trust boundary no longer crashes on malformed input. Existing callers (demo, test_query) ignore the new return and still compile. 15-test suite + oracle green. See spec/plan 2026-06-26-query-validation. Validating the admin/persistence entry points is the follow-up.*

*QRY-3 landed (richer scan predicates, CPU): the analytical WHERE clause was `value > threshold` only; it now supports GT/GE/LT/LE/EQ/NE/BETWEEN over catalog columns. `compute.hpp`: `enum class MatrixCmp`, `struct MatrixPredicate{cmp,a,b}`, `matrix_pred_match`, `matrix_cpu_reduce_pred` (the predicate-aware sibling of `matrix_cpu_reduce`); `matrix_group_reduce_impl<Filtered>` generalized to take a predicate (unfiltered path byte-identical via `if constexpr`); `MatrixQuery` gained `cmp` (default GT) + `upper` (BETWEEN's inclusive upper). Threaded only through `execute_query`/`scan_tiered_column`/`grouped_aggregate_pred` — **oracle-safe**: the id-0 benchmark scan still uses the untouched `matrix_cpu_reduce`, and every existing query (cmp defaults to GT) is byte-identical. A reviewer proved the GT-equivalence of the rerouted id>0 path by 96k randomized+boundary checks AND an assembly diff of the unfiltered group loop, and proved non-vacuity by two separate mutations (scalar + grouped dispatch each independently load-bearing). MAX empty-sentinel stays 0 — now ambiguous only for 0-matching predicates (read COUNT to disambiguate; documented). 22-test suite + oracle green; the 5 catalog-path tests pass unmodified. See spec/plan 2026-06-27-richer-predicates. Deferred: key-side predicates, IN-lists, multi-predicate AND/OR, GPU pushdown, float/signed (DM-3).*

*DM-3a landed (int64 typed columns — first slice of the DM-3 typed-columns epic, CPU): columns were all uint32 (values ≤ ~4.29 B, no negatives). Added a per-column element-type tag + signed `int64` columns with scalar (unfiltered) COUNT/SUM/MIN/MAX. `compute.hpp`: `enum class MatrixType{U32=0,I64}`, `matrix_cpu_reduce_all_i64` (signed; empty sentinels MIN=INT64_MAX/MAX=INT64_MIN), `MatrixQueryStatus::ERR_UNSUPPORTED_TYPE`. `compute_mock.cpp`: `col_types_` side-map (absent⇒U32, so `TieredColumn` — already byte-oriented — is untouched), `load_scan_column_i64`, `column_type`, `scan_tiered_column_i64` (same borrow-and-return), `execute_query` int64 dispatch. **Additive + oracle-safe**: every existing column is U32 so the new branch is dormant; the id-0 oracle path + `matrix_cpu_reduce*` are untouched (83886070 byte-identical). Result delivered as the int64 two's-complement bit pattern in the `uint64` out vector (caller `static_cast<int64_t>`). A reviewer found + I fixed two real corruption paths before merge: (1) an int64 GROUP-BY **key** (8N bytes == a 2N-row u32 value, so it passed the length guard) was reinterpreted as u32 → now rejected (`ERR_UNSUPPORTED_TYPE`, pinned by `test_typed_key_rejected`); (2) the persistence guard was assert-only → silently corrupted in release → now unconditional fail-loud (verified: release `save_column` on an int64 column aborts, writes nothing). 23-test suite + oracle green; 8 catalog/query tests + `-DNDEBUG` pass. See spec/plan 2026-06-27-typed-columns-int64 (incl. the DM-3 epic decomposition: 3b int64 predicates→filtered/grouped, 3c typed persistence+CSV, 3d double, 3e GPU). KNOWN follow-up: `scan_tiered_column_i64` omits the rebalance trigger — heat is still recorded so int64 columns tier under mixed workloads, but a pure-int64 workload under a bounded `host_cap` won't auto-demote (fold into a shared helper in 3b).*

*DM-3b landed (int64 filtered aggregation — second slice, CPU): int64 columns now support `WHERE value <cmp> bound` for GT/GE/LT/LE/EQ/NE/BETWEEN (DM-3a was unfiltered-only). `compute.hpp`: `struct MatrixPredicateI64{cmp,a,b}` (signed bounds), `matrix_pred_match_i64`, `matrix_cpu_reduce_pred_i64` (empty sentinels MIN=INT64_MAX/MAX=INT64_MIN). The int64 filter bounds ride NEW parallel `MatrixQuery` fields `lo_i64`/`hi_i64` — NOT a widening of `threshold`, which would break `server.hpp`'s field-by-field wire format (server int64-query support stays future). `execute_query` now rejects only grouped int64 (DM-3c); scalar filtered/unfiltered routes through the generalized `scan_tiered_column_i64`. **Also closed the DM-3a follow-up**: extracted the rebalance trigger into a shared `maybe_rebalance()` (verified byte-identical to the inline block — `test_live_tiering` green) now called by BOTH the u32 and int64 scan paths, so int64 scans drive the heat-rebalance cadence (`test_typed_predicates` asserts `stats().rebalances >= 1` after int64 scans). Updated DM-3a's now-stale "filtered int64 unsupported" assertion. The DM-3a type-confusion fixes (int64 GROUP-BY-key rejection, fail-loud save guards) remain intact. 24-test suite + oracle green; the 10 affected catalog/query/server tests pass. See spec/plan 2026-06-27-typed-columns-int64-filter. Deferred: grouped int64 (DM-3c — row-count guard + u32-key/int64-value reducer), typed persistence+CSV, double (DM-3d), over-the-wire int64 filtering, GPU.*

*DM-3c landed (grouped int64 aggregation — third slice, CPU): completes int64 query parity (scalar + filtered + **grouped**). `SELECT key, AGG(int64_value) [WHERE ...] GROUP BY key` over a **uint32 key** + **int64 value**. `compute.hpp`: `matrix_group_reduce_i64_impl<Filtered>` + `matrix_cpu_group_reduce_i64`/`_pred` (signed values/accumulators). `compute_mock.cpp`: `column_rows` (type-aware row count), `grouped_aggregate_i64` (double borrow-and-return, out = int64 bit-patterns), `execute_query` int64-grouped dispatch. Two correctness points the uint32 path lacks, both non-vacuously tested: (1) int64 MAX inits **INT64_MIN** (a negative-only group yields the right negative max, not 0 — `mx[1]==-1` asserts it); (2) the length guard compares **ROW COUNTS** not byte lengths (an int64 value is 8N bytes vs a uint32 key's 4N — the working grouped test, 56-byte value + 28-byte key, passes only with the row-count guard). All key/value type combos safe: u32val+u32key works (u32 path), i64val+u32key works (new), i64 KEY rejected `ERR_UNSUPPORTED_TYPE` (key-type check runs first, guarded by catalog_has so an unknown key still → `ERR_INVALID_GROUP`), row-count mismatch → `ERR_INVALID_GROUP`. The uint32 grouped path + byte-length guard untouched. 25-test suite + oracle green. See spec/plan 2026-06-27-typed-columns-int64-grouped. Deferred: int64/typed GROUP-BY **key** (DM-3d), typed persistence+CSV (int64 still RAM-only — save_* fail-loud-aborts on it), double, GPU.*

*DM-3d landed (typed catalog snapshot — fourth slice, CPU): int64 columns are no longer RAM-only — an int64 (or mixed u32+int64) analytical store now survives a restart. `save_catalog`/`load_catalog` are type-aware: per-column record is `[u64 id][u32 type][u64 count][count×width]` (width 4=U32, 8=I64), the snapshot magic bumped to v1 (`'MCA1'`, so a v0 snapshot fails loud rather than misparsing), and `load_catalog` dispatches by type to `load_scan_column`/`load_scan_column_i64` (restoring the type tag); the `save_catalog` int64-abort guard is removed. Scoped to the catalog snapshot — single-column `column_io.hpp`/`save_column` stay u32-only (their int64 guard remains; single-column typed file I/O is a later slice). Verified by a mixed round-trip (an int64 column with negatives + a >UINT32_MAX value survives save→fresh-engine→load with type and SUM/MIN/MAX intact — non-vacuous, a u32 round-trip would corrupt it). 26-test suite + oracle green; `test_catalog_snapshot` (u32) round-trips through the new format. See spec/plan 2026-06-27-typed-catalog-snapshot. Deferred: single-column typed file I/O + typed CSV, double (DM-3e), GPU, typed GROUP-BY key.*

*DM-3e landed (double/float64 columns — fifth slice, CPU): real floating-point data now has a column type. `compute.hpp`: `MatrixType::F64` (=2), `matrix_cpu_reduce_all_f64`/`matrix_cpu_reduce_pred_f64` + `MatrixPredicateF64` + `matrix_pred_match_f64` (empty sentinels MIN +inf / MAX -inf; IEEE NaN — ordered preds false, NE true, skipped by MIN/MAX, poisons SUM — documented not special-cased). `MatrixQuery` += `lo_f64`/`hi_f64` (double filter bounds, parallel to the int64 ones, not wire-serialized). `compute_mock.cpp`: `load_scan_column_f64`, `scan_tiered_column_f64`, `column_rows` width 8 for I64 **and** F64, `execute_query` F64 scalar dispatch (grouped → ERR_UNSUPPORTED_TYPE, DM-3f), `load_catalog` F64 branch (`save_catalog` unchanged — type-generic since DM-3d, so double columns are durable too). Result delivered as the double's bit pattern via `std::bit_cast<uint64_t>` (caller `std::bit_cast<double>`). Scalar (unfiltered + filtered) + durable in this slice. Verified with exactly-representable doubles (`==` exact) incl. fractional 0.5 surviving (non-vacuity — a uint32/int64 path would truncate) + a NaN-predicate case + a save→restart round-trip. 27-test suite + oracle green. See spec/plan 2026-06-27-typed-columns-double. Deferred: grouped double (DM-3f), single-column typed file I/O + typed CSV, GPU.*

*DM-3f landed (grouped double — sixth slice, CPU): **double query parity complete** (scalar + filtered + grouped, + durable). `GROUP BY uint32_key, AGG(double_value)`, filtered + unfiltered — a direct mirror of DM-3c (grouped int64). `compute.hpp`: `matrix_group_reduce_f64_impl<Filtered>` + `matrix_cpu_group_reduce_f64`/`_pred` (double accumulators; MAX inits `-inf` so a negative-only group yields the right max, non-vacuously tested via `mx[1]==-0.25`). `compute_mock.cpp`: `grouped_aggregate_f64` (double borrow-and-return, `std::bit_cast<uint64_t>` per group), `execute_query` F64-grouped dispatch (row-count guard via the F64-aware `column_rows`; double key rejected `ERR_UNSUPPORTED_TYPE`, key-type check first guarded by `catalog_has`). 28-test suite + oracle green. See spec/plan 2026-06-27-typed-columns-double-grouped. **All three column types (uint32, int64, double) now have full query parity (scalar/filtered/grouped) + catalog-snapshot durability.** Deferred: single-column typed file I/O + typed CSV (int64/double), GPU typed kernels, typed GROUP-BY key.*

*DM-3g landed (typed CSV ingest — seventh slice, CPU): real signed/floating data can now be ingested from CSV (was uint32-only). `csv_ingest.hpp`: `matrix_read_csv_column_i64` (parses via `std::from_chars`<int64> — negatives + >UINT32_MAX, rejects junk/overflow) + `matrix_read_csv_column_f64` (parses via `std::strtod` — `from_chars`<double> is absent on Apple libc++; requires full-field consumption `endptr==field_end` + `errno!=ERANGE` + empty-field guard). `compute_mock.cpp`: `load_column_from_csv_i64`/`_f64` → `load_scan_column_i64`/`_f64`. Same VAL-1 graceful contract: malformed → `false`, no catalog entry, never abort. Additive — the u32 CSV path untouched. test_typed_csv.cpp (i64 negatives/large + f64 fractional/exponent + graceful failures + engine + non-vacuity). 29-test suite + oracle green. See spec/plan 2026-06-27-typed-csv-ingest. **DM-3 typed-columns epic substantially complete: uint32/int64/double load (in-mem + CSV) + query (scalar/filtered/grouped) + durable (catalog snapshot).** Deferred-low-value: single-column typed BINARY file I/O (the catalog snapshot already gives typed durability — `save_column` keeps its u32 guard); GPU typed kernels; typed GROUP-BY key.*

*DM-2 landed (named columns + catalog introspection, CPU): the catalog was numeric-id-only with no way to enumerate it. Added optional names — `name_column(id, name)` / `column_id(name)` (→ 0 if absent) / `column_name(id)` (→ "" if unnamed) — and `catalog_columns()` returning `ColumnInfo{id, name, type, rows, tier}` per column (a "SHOW COLUMNS"), assembled from the existing `column_type`/`column_rows`/`column_tier` accessors + a name↔id map. A client/operator can now reference columns by name (resolve → id → the existing query path) and discover the whole store with its types and tiers. Thin + additive — naming optional, load/query/oracle unchanged. With DM-3 (types) this closes the bulk of the DM-2 schema/catalog gap (named, typed, introspectable columns; named TABLES — grouping columns — deferred). test_schema.cpp. 32-test suite + oracle green. See spec/plan 2026-06-27-named-columns-catalog.*

*DM-2c landed (named tables, CPU): `create_table(name, {col_ids})` groups equal-length columns into a named, validated, introspectable unit — `table_columns(name)` returns the columns' `ColumnInfo` (in declared order, mixed types), `tables()` lists the names. Enforces the table invariant (all columns same row count; unknown column or mismatch → graceful `false`, no table created). Organizational schema over the named columns (DM-2); per-column queries still run individually (a table-scoped query planner is the upgrade). ponytail: stores column ids — a dropped column would dangle (no drop exists). test_tables.cpp. 41-test suite + oracle green. Closes the "tables" of DM-2 (tables + columns + types all now present).*

*DM-3i landed (minimal string columns, CPU): the engine had ZERO string support; `load_string_column(id, vector<string>)` + `string_column_rows` + `string_count_where_eq(id, value)` (the `WHERE col = 'literal'` count) + `string_column_at` give it variable-length string data. ponytail: a SELF-CONTAINED `id→vector<string>` store, separate from the fixed-width byte `catalog_` — NOT tiered, and NOT in `catalog_columns()`/`execute_query` (those stay fixed-width-typed); full integration (string columns as first-class catalog entries + string predicates in the query layer) needs the catalog generalized beyond `TieredColumn`, which is the XL upgrade path. test_string_columns.cpp. 42-test suite + oracle green.*

*DM-3j landed (nullable columns, CPU): `set_column_nulls(id, mask)` marks NULL rows of a U32 column; an unfiltered scalar aggregate then SKIPS them (SQL NULL semantics — COUNT counts non-null, SUM/MIN/MAX ignore nulls, all-null → empty sentinels) via `matrix_cpu_reduce_all_nullable` + the engine's `scalar_aggregate_nullable`. Oracle-safe: a column without a mask takes the unchanged path (byte-identical; the id-0 oracle is maskless). ponytail: U32 unfiltered scalar only this slice — int64/double, filtered, and grouped null-awareness are the follow-up. test_nullable.cpp (count/sum/min/max skip nulls; maskless==full; all-null sentinels; non-vacuity). 46-test suite + oracle green.*

*DM-3j extended to all column types: `set_column_nulls` now accepts U32/I64/F64 columns, and `scalar_aggregate_nullable` dispatches on type (`matrix_cpu_reduce_all_{,_i64,_f64}_nullable`) so unfiltered scalar aggregates skip NULLs uniformly for uint32, int64, and double (the `execute_query` I64/F64 scalar branches route to it when a mask is present). test_nullable.cpp gained int64 + double null-skip cases. Filtered + grouped null-awareness remain the follow-up. 46-test suite + oracle green.*

*DM-4 top-N landed (top-N groups by aggregate, CPU): `top_groups(q, k)` runs a grouped query then `std::partial_sort`s the `(group_id, value)` pairs by value descending and returns the top k — the "top 10 regions by revenue" staple the engine previously couldn't express. Pure composition over `execute_query` (no new scan path; oracle untouched). ponytail: sorts the RAW uint64 aggregate, exact for U32-valued groups and COUNT (non-negative) — int64/double SUM/MIN/MAX bit-patterns aren't value-order, so it's scoped to U32/COUNT grouping for now. test_top_groups.cpp (top-2/top-1 by SUM desc; k>num_groups → all sorted; k=0 and non-grouped → empty). 47-test suite + oracle green.*

*DM-4 ORDER BY/LIMIT landed (top-N from a query string): the parser now accepts an optional trailing `ORDER BY <agg|valuecol> DESC LIMIT <n>` after GROUP BY (DESC-only, since `top_groups` sorts descending; requires GROUP BY; `n>0`), stored in the new parse-side `MatrixQuery::limit` (0 = no limit, not wire-serialized — same as the typed filter bounds). `top_query(sql)` parses + applies it, returning the ranked `(group,value)` pairs. So `SELECT SUM(amount) GROUP BY region ORDER BY SUM DESC LIMIT 10` now runs end-to-end from a string. `execute_query` ignores `limit`, so every existing query is byte-identical (oracle untouched, test_query_parser unchanged). test_top_groups.cpp gained the string-path cases (agg-name and value-col sort keys; no-LIMIT/non-grouped/ASC/LIMIT-0 → empty). 47-test suite + oracle green.*

*DM-4 AVG landed (the missing 5th aggregate, CPU): `average(q)` derives `AVG = SUM/COUNT` as `double`(s) from the two existing aggregates rather than threading a new `AGG_AVG` op through every typed/grouped/filtered/nullable reducer — so it inherits per-type handling (U32 → integer, I64 → signed, F64 → bit_cast double; COUNT decoded with the same per-type encoding the F64 path bit-casts into) and scalar NULL-skipping for free. Scalar query → one element; grouped → one per group; zero-count set/group → NaN (average of nothing). ponytail: grouped AVG reuses grouped SUM/COUNT, which don't yet skip NULLs (the documented grouped null-awareness follow-up) — scalar AVG is null-aware today. test_average.cpp (U32/I64/F64 scalar; null-skip + non-vacuity + all-null→NaN; grouped per-group). 48-test suite + oracle green.*

*DM-4 AVG string form landed: `avg_query(sql)` accepts `SELECT AVG(col) [WHERE …] [GROUP BY k]` for surface parity with `top_query`. Since AVG isn't a reducer op, it rewrites the `AVG` token to `SUM` and re-parses (the tokenizer round-trips — space-join re-tokenizes identically — so this needs zero parser change and adds no `execute_query` footgun), then calls `average()` on the parsed query. WHERE and GROUP BY ride through the full parser unchanged. test_average.cpp gained the string cases (scalar/filtered/grouped from a string; non-AVG and junk → empty). 48-test suite + oracle green.*

*DM-3j grouped null-awareness landed (closes the scalar-vs-grouped asymmetry): the three grouped reducers (`matrix_group_reduce_impl` + the i64/f64 variants) took a trailing `const uint8_t* nulls = nullptr` param — when present, a NULL row contributes to no group, for every op and both the filtered and unfiltered paths. The engine's `grouped_aggregate{,_pred,_i64,_f64}` pass the value column's mask via a new `value_nulls(id, n)` helper (returns the pointer only if the mask covers all n rows — a length mismatch fail-safes to "no nulls" rather than risk an OOB read). The `nullptr` default makes every existing maskless call byte-identical (oracle untouched; test_group_by/test_typed_grouped unchanged). So a GROUP BY over a column with NULLs now matches scalar SQL semantics. test_nullable.cpp gained grouped cases (U32 SUM/COUNT/MAX null-skip + maskless baseline for non-vacuity; int64 + double grouped null-skip). 48-test suite + oracle green. (Follow-on: `average()` derives from the grouped SUM/COUNT, so grouped AVG became NULL-aware for free — verified by a grouped-null AVG assertion in test_average.cpp, and the stale AVG caveat was removed.)*

*DM-3j filtered null-awareness landed (closes the last scalar nullable follow-up): the scalar predicate reducers (`matrix_cpu_reduce_pred{,_i64,_f64}`) took the same trailing `const uint8_t* nulls = nullptr` param (the `!nulls ||` short-circuit keeps the default byte-identical), and `scalar_aggregate_nullable` now takes the whole `MatrixQuery` — when `has_filter`, it routes to the predicate reducer with the mask, so a NULL row is excluded whether or not it matches WHERE. The three `execute_query` scalar branches dropped their `!q.has_filter` guard, so a masked column always takes the null-aware path. Non-masked filtered queries are unchanged (test_query_predicates/test_typed_predicates green). test_nullable.cpp gained filtered cases (U32 SUM/COUNT with maskless baseline for non-vacuity; int64 + double filtered+nullable SUM). With this, NULL-skipping is uniform across scalar/grouped × filtered/unfiltered × U32/I64/F64. 48-test suite + oracle green.*

*DM-4 COUNT(DISTINCT) landed: `count_distinct(col_id)` returns the number of distinct non-NULL values in a column — exact (an `std::unordered_set` over the values), typed (U32/I64/F64), null-aware (reuses the `value_nulls` length-checked mask). Borrow-and-return + heat accounting like the scalar aggregates. ponytail: O(distinct) memory — a HyperLogLog sketch is the upgrade path for a huge column when an estimate is acceptable; the F64 NaN edge (each NaN distinct) is documented, not special-cased. test_count_distinct.cpp (U32/I64/F64; null-skip removes a unique value; all-distinct and single-value extremes). 49-test suite + oracle green.*

*DM-4 COUNT(DISTINCT) string form landed: `distinct_query(sql, out)` parses `SELECT COUNT(DISTINCT col)` and runs `count_distinct` — returns false (out untouched) on a malformed / non-distinct / unknown-column query, true + the count otherwise. Completes the aggregate-string surface: every supported aggregate (COUNT/SUM/MIN/MAX/AVG/COUNT-DISTINCT) is now expressible as a SQL string. test_count_distinct.cpp gained the string cases (distinct from a string; plain COUNT / unknown column / junk → false with out preserved). 54-test suite + oracle green.*

*DM-4 HAVING landed: `having(q, cmp, threshold, upper=0)` runs a grouped query then returns the (group, value) pairs whose aggregate satisfies the comparison (GT/GE/LT/LE/EQ/NE/BETWEEN) — the SQL HAVING clause, the complement to the GROUP BY + ORDER BY/LIMIT surface. Group-id order is preserved (ascending scan). Uses a new `cmp_u64` wide comparator (a grouped SUM can exceed u32, so matrix_pred_match's u32 bounds don't suffice). Pure composition over `execute_query` (no new scan path; oracle untouched). ponytail: compares the RAW uint64 aggregate — exact for U32-valued groups and COUNT, I64/F64 bit-patterns aren't value-order (scoped to U32/COUNT, matching top_groups). test_having.cpp (SUM >/</=/BETWEEN, COUNT >=, no-match and non-grouped → empty). 50-test suite + oracle green.*

*DM-4 HAVING string form landed: `having_query(sql)` accepts `SELECT SUM(x) GROUP BY k HAVING SUM <cmp> v` for surface parity with `top_query`/`avg_query`. It splits the `HAVING` tail off the token stream, parses the head (the grouped query) through the full parser — the tokenizer round-trips, so the space-joined head re-parses identically (no parser-grammar change, no `MatrixQuery` growth) — then runs `having()`. The sort key must name the SELECT aggregate or the value column (same rule as ORDER BY). ponytail: the string form takes a single comparison (GT/GE/LT/LE/EQ/NE); BETWEEN-in-HAVING stays reachable via the `having()` method (rare in practice). test_having.cpp gained the string cases (SUM>/amount</COUNT>= ; no-HAVING/non-grouped/bad-value/bad-key → empty). The SQL-string surface now covers SELECT agg(col) [WHERE] [GROUP BY] [HAVING] [ORDER BY DESC LIMIT] + AVG. 54-test suite + oracle green.*

*DM-2b landed (persist column names, CPU): closes a finding the QA-2 integration test surfaced — DM-2 names were RAM-only, lost on backup/restore. The catalog-snapshot per-column record now carries the name (`[id][type][count][u32 namelen][name][data]`; magic bumped to v2 `'MCA2'` so a v1 snapshot fails loud; `namelen ≤ 4096` guard); `load_catalog` restores it via `name_column`. So `backup`/`restore` now round-trip names — the integration test asserts `column_id("revenue") == 7` post-restore and queries by the restored name. Unnamed columns (namelen 0) round-trip exactly as before. 37-test suite + oracle green. See spec 2026-06-27-persist-column-names.*

*DM-9 landed (append / dynamic column growth, CPU): catalog columns are no longer load-once — `append_to_column` / `append_to_column_i64` / `append_to_column_f64` grow an existing column with new rows. `TieredColumn::append_bytes` grows the HOST buffer (fail-loud if not HOST); a private `append_raw` borrows a COLD column to HOST, appends, returns the borrow (rewriting the grown buffer to its home tier), and updates the brain's per-column byte accounting via a new `TierManager::update_bytes` (preserves tier/heat). Appended rows are immediately queryable (`column_rows` grows; aggregates include them). Verified across the COLD tier (a demoted column grows and stays queryable — 100003 rows, the borrow-append-return path) + u32/int64/double + non-vacuity (SUM before ≠ after). Append doesn't itself rebalance (next scan does). 33-test suite + oracle green. See spec/plan 2026-06-27-append-column-growth. Deferred: row delete/shrink, streaming append, growing the id-0 fixed column.*

*DM-7 landed (key range scan, CPU): the point-op store had only exact-key `kv_get`; `kv_range(lo, hi)` now returns every `(key, value)` with `lo ≤ key ≤ hi` (inclusive), reusing `KVStore::for_each` (DU-4). Adds a range access path the engine lacked. ponytail: O(capacity) full scan (the store is an unordered open-addressing hash) — a sorted secondary index for log-time selective ranges is the deferred "index" half of DM-7. test_kv_range.cpp (inclusive bounds, empty/full ranges, non-vacuity — out-of-range excluded, both boundaries included). 34-test suite + oracle green. See spec 2026-06-27-kv-range-scan. Deferred: sorted secondary index, range over catalog columns.*

*DM-7b landed (sorted secondary index, CPU): `kv_range_sorted(lo, hi)` returns a key range in ASCENDING order via an ordered `std::map` index that mirrors `kv_` — O(log n) to locate `lo` + O(result) to walk, vs `kv_range`'s O(n) full scan (and the result is sorted, which `kv_range`'s isn't). The index is maintained on commit (`apply_committed_write`) and rebuilt from `kv_` on recovery, so it survives restart (verified). ponytail: a `std::map` mirror — doubles point-op key memory + a map insert per commit; a packed B-tree/ART would be denser, and the index isn't separately persisted (rebuilt from `kv_`). test_kv_index.cpp (ascending+inclusive ranges, cross-check vs `sorted(kv_range)`, survives-restart). 39-test suite + oracle green. Closes the "secondary index" half of DM-7.*

*DM-4 landed (text query parser, scalar subset, CPU): the engine now has a query LANGUAGE, not just opcodes/structs. `CPUMockEngine::parse_query(sql, out)` parses `SELECT <agg>(<col>) [WHERE <col> <op> <val> [AND <val>]]` (agg COUNT/SUM/MIN/MAX; op > >= < <= = != BETWEEN; case-insensitive) into a `MatrixQuery` ready for `execute_query` — resolving the column NAME via DM-2 `column_id` and placing the bound in the field matching the column TYPE (DM-3: u32→threshold/upper, int64→lo_i64/hi_i64, double→lo_f64/hi_f64, parsed via from_chars/strtod with overflow rejected). A small char tokenizer + recursive parse; `MatrixQueryStatus::ERR_PARSE` added. **Untrusted input → graceful ERR_PARSE/ERR_UNKNOWN_COLUMN, never a crash** (the public wrapper resets `out` on any error so no partial state leaks). An adversarial reviewer threw 90 pathological inputs under ASan/UBSan — zero findings; overflow rejected for all 3 types; type-aware placement proven non-vacuous (a mutant set_bound aborts the test). test_query_parser.cpp. 35-test suite + oracle green; release-safe (-DNDEBUG). See spec/plan 2026-06-27-query-parser. Completes the DM-4 P0 for scalar queries (with QRY-1's struct); GROUP BY parsing (num_groups), projections, multi-predicate, joins, full SQL = deferred.*

*DM-4b landed (GROUP BY in the query parser, CPU): `parse_query` now accepts `SELECT <agg>(<col>) [WHERE <col> <op> <val> [AND <val>]] [GROUP BY <keycol>]` — the parse tail was restructured to handle an optional WHERE then an optional GROUP BY (uint32 key resolved via `column_id`). `num_groups` is derived as `max(key)+1` from the key column. ponytail (the documented wart that had deferred this): deriving num_groups READS/borrows the key column's DATA at parse time (a max-scan) — unlike pure-metadata parsing; an explicit `INTO n` or planner stats would avoid it (a sparse/huge key → large num_groups → `execute_query` rejects `ERR_TOO_MANY_GROUPS`; empty → 0 → `ERR_INVALID_GROUP`). test_query_parser.cpp gained grouped + filtered-grouped cases (parse → execute vs oracle) and grouped error cases (`GROUP` without `BY`, unknown key). 39-test suite + oracle green. The text query language now covers scalar + filtered + grouped.*

*DM-8 landed (equi-join primitive, CPU): the engine had no join (multi-table correlation impossible). `CPUMockEngine::hash_join(left_key_id, right_key_id)` does an inner hash equi-join over two uint32 key columns — builds a `value→[left rows]` hash on the left, probes with the right, returns every `(left_row, right_row)` pair whose keys match (cardinality = `.size()`). Borrow-and-return both columns across tiers like `grouped_aggregate`. Fits the column model (a "table" = equal-length columns indexed by row); the matched index pairs let a caller correlate any other columns. Verified against a brute O(n·m) oracle incl. duplicate-key Cartesian, no-match, and a COLD-tier borrow (idle column demoted under a 16-byte host_cap, asserted COLD, joined correctly). test_join.cpp. 36-test suite + oracle green. See spec/plan 2026-06-27-equi-join. ponytail: builds on the left unconditionally + materializes all pairs in RAM. Deferred: typed/string join keys, join-then-project, outer/non-equi/range joins, build-side selection + planner, spill.*

*DM-8b (§6 resource-safe join, CPU): `hash_join_count(left, right)` returns an equi-join's cardinality WITHOUT materializing the pairs — builds a value→count map (O(distinct) memory, not O(left rows)) and sums match counts on probe, so a huge join's count is computable without the O(pairs) RAM blow-up (addresses DM-8's materialize-all ceiling). Cross-checked in test_join.cpp against `hash_join(...).size()`. 37-test suite + oracle green.*

*DM-8c landed (int64-key equi-join, CPU): `hash_join_i64(left, right)` — the typed sibling of `hash_join` for int64 key columns (same build-left/probe-right, matching `(left_row, right_row)` pairs). Verified against a brute O(n·m) oracle with `> UINT32_MAX` and negative keys (a u32 join would mismatch them). double-key joins stay unsupported — exact float equality is semantically fraught. 39-test suite + oracle green.*

*DM-8d landed (gather / join-then-project, CPU): `gather(col_id, rows)` returns a column's values at the given row indices (in index order; typed — U32 value zero-extended, I64/F64 as the bit pattern, same convention as `execute_query`), borrowing COLD→HOST. Composes with `hash_join`: take the matched `(left_row,…)` indices and `gather` a payload column → a join now yields joined DATA, not just index pairs (the deferred "join-then-project"). test_gather.cpp (typed gather + a region⋈valid join projecting amount). 40-test suite + oracle green.*

*DM-3h landed (typed single-column binary file I/O, CPU): `save_column`/`load_column_from_file` now round-trip int64 and double columns (not just uint32) — the int64-abort guard is gone. `column_io.hpp` gained `matrix_write_column_typed`/`matrix_read_column_typed` (a v1 format `[u32 magic 'MCO1'][u32 type][u64 byte_count][bytes]`, carrying the element type); the v0 `matrix_write/read_column` stay for the u32-only path (`test_column_io` unchanged). `save_column` writes the column's type; `load_column_from_file` dispatches by type to `load_scan_column`/`_i64`/`_f64`. test_typed_column_io.cpp (int64/double/u32 round-trips + direct typed I/O). 38-test suite + oracle green. Closes the last typed-persistence gap (catalog snapshot was DM-3d/2b; single-file is now DM-3h).*

**GPU batch (verify-on-Colab; each carries the cross-backend invariant GPU==`matrix_cpu_*` as its correctness anchor):** **GPU-1 (AGG-2) LANDED + HARDWARE-VERIFIED** — `matrix_{sum,min,max}_kernel_u32` (atomicAdd/atomicMin/atomicMax, grid-stride block-local one-atomic-per-block) + `execute_scan` dispatch on the agg op (COUNT keeps the byte-identical u32x4 path → oracle safe). `test_gpu_agg.cu` ran GREEN on a Colab T4: GPU COUNT/SUM/MIN/MAX == `matrix_cpu_reduce` exactly over the same bytes, incl. a >2^32 SUM (549755289600) and the empty sentinels (MIN UINT64_MAX, SUM/MAX 0). **That run also exposed + fixed a latent regression:** the pipeline cells build at `-std=c++17` but the engine had grown a `std::bit_cast` (C++20) dependency — replaced with a memcpy-based `matrix_bit_cast` so `nvcc`/`g++ -std=c++17` compile `main.cpp` again (run_tests.sh builds at c++20, which masked it). **GPU-4 (predicates) + GPU-2 (grouped) LANDED + HARDWARE-VERIFIED** (additive — the GPU-1 kernels untouched): `matrix_pred_match_dev` + `matrix_{count,sum,min,max}_kernel_pred_u32` (GPU WHERE over GE/LT/LE/EQ/NE/BETWEEN) and `matrix_group_{count,sum,min,max}_kernel` (one atomic per row into a dense group slot, out-of-range keys ignored). On the T4: `test_gpu_pred.cu` GREEN (every op × {COUNT,SUM,MIN,MAX} + empty-match == `matrix_cpu_reduce_pred`) and `test_gpu_grouped.cu` GREEN (== `matrix_cpu_group_reduce`). **GPU-5 (typed int64+double) LANDED + HARDWARE-VERIFIED** (additive): `matrix_{count,sum,min,max}_kernel_pred_{i64,f64}` — int64 via native signed atomics + a two's-complement `atomicAdd` reinterpret for SUM; `double` MIN/MAX via a CAS loop on the bit pattern (no native double atomicMin/Max), SUM via a CAS-fallback `atomicAdd(double*)` scoped to the device pass when `nvcc` defaults below `sm_60`. `test_gpu_typed.cu` GREEN on the T4: GPU == `matrix_cpu_reduce_pred_i64`/`_f64` over the same bytes for every op incl. negatives, >2^32, fractions, half-integer exact SUM, and inf/INT64 sentinels. The same full run booted the live `CUDAGPUEngine` on the T4 (64 MB column auto-routed → DEVICE), resident filter-scan **112.7 GB/s vs 4.47 GB/s CPU (~25×)**, oracle 83886070 intact. **GPU-3 (DEVICE/VRAM *catalog* promotion) LANDED + HARDWARE-VERIFIED** — `matrix_gpu_reduce_dev_{u32,i64,f64}` (thin wrappers over the verified pred kernels) + a real device budget/`pin_device` in `CPUMockEngine` (all behind `#if MATRIX_USE_CUDA`); `scan_tiered_column*` reduces a DEVICE-resident column in VRAM instead of borrowing it down. `test_gpu_catalog.cu` (cell 4g) GREEN on the T4: `execute_query` over a VRAM-pinned column == `matrix_cpu_reduce_*` for u32/i64/f64 × {COUNT,SUM,MIN,MAX} × {filtered,unfiltered}. cell 4 live engine: hot analytical cols auto-promote to VRAM (`col1=DEVICE col2=DEVICE col3=HOST`, migrations=2, cold_borrows=0), all sums correct, oracle 83886070. **GPU PHASE COMPLETE** — GPU-1/2/3/4/5 all merged + hardware-verified; point-ops on CPU (thesis), the full scalar analytical surface runs in VRAM end-to-end. Deferred (YAGNI): grouped-on-device — **now also LANDED + HARDWARE-VERIFIED**: `test_gpu_catalog_grouped.cu` (cell 4h) GREEN on the T4 — GPU `GROUP BY` over DEVICE-resident key+value == `matrix_cpu_group_reduce[_i64/_f64](_pred)` for u32/i64/f64 × {COUNT,SUM,MIN,MAX} × {filtered,unfiltered} (24 per-group cross-checks; predicate-gated grouped kernels reusing the GPU-5 atomics). **The GPU analytical surface is complete in VRAM: scalar + grouped, all value types, filtered + unfiltered, every result cross-checked against the CPU oracle.** **→ Turnkey plan with exact kernels: `docs/superpowers/plans/2026-06-26-gpu-batch-colab-ready.md`.**

*DM-1b OPEN, severity corrected after verification (2026-07-01, found by an adversarial audit):
`compute_cuda.cuh`'s point-op kernel (`matrix_page_kernel`) never received DM-1's collision fix.
`kv_store.hpp`'s own header comment documents the CPU fix in detail ("SILENTLY OVERWROTE colliding
keys... fixed"); the GPU kernel still writes `store[q.query_id & MATRIX_STORE_MASK] = q.query_id`,
the exact pre-fix behavior, so two colliding keys on GPU silently lose one. Separately, the same
kernel has no ordering guarantee among the `blockDim.x` threads striding one page — a batch with a
duplicate key resolves last-writer-wins *nondeterministically* on GPU (whichever thread's write
lands last that run) vs. deterministically in-order on CPU. This directly falsifies `compute.hpp`'s
own header comment ("the two backends produce byte-identical store contents") for any workload with
more than `MATRIX_STORE_SLOTS` (4096) distinct keys or a repeated key in one batch — and confirms
that `store_checksum()`'s printed comment in `main.cpp` ("must match across CPU and GPU backends")
was never actually true for the default 65536-key benchmark workload against a 4096-slot GPU store;
it's only ever printed, never `assert()`-ed, unlike the scan-sum oracle right next to it.

**Severity corrected from an initial P0 to P2 after verifying reachability**:
`main.cpp` hardcodes point-op dispatch to the CPU engine unconditionally (`point_op_engine =
cpu_engine.get()`, unconditional, not gated on `MATRIX_USE_CUDA`), and grepping every `test_gpu_*.cu`
file confirmed none of them called `execute_batch` either — `matrix_page_kernel` was unreachable
from anything exercised anywhere in this repo. So this was a real bug in dead code, not an active
data-loss risk (the initial P0 write-up overclaimed active risk without having checked reachability
first).

**FIXED for the demonstrated case, hardware-verified (2026-07-01, same day — the user offered a real
Colab GPU to close the verification loop this note originally said the sandbox couldn't provide):**
`MATRIX_STORE_SLOTS` (the GPU store's capacity) was 4096 while `KVStore`'s own capacity was
independently hardcoded to 65536 — two different capacities for what's supposed to be one point-op
store, guaranteeing a collision for the standard benchmark workload (65536 unique keys into 4096
slots). Fixed by matching `MATRIX_STORE_SLOTS` to `MATRIX_BATCH_MAX`/`KVStore`'s capacity (both now
65536, and `KVStore`'s constructor reads the shared symbol instead of its own literal, so the two
capacities can't silently drift apart again). `test_gpu_pointop_collision.cu` (wired into
`make_notebook.py`/`matrixdb_colab.ipynb`) proved this on a real Tesla T4: Check 1 (a full-capacity
unique-key batch) produced `store_checksum=2147450880`, an **exact** match to the analytically-known
sum — zero collisions, confirmed on hardware, not just reasoned about. Check 2 (two batches with
aliasing key ranges — a genuinely over-capacity key range spread across separate calls, since
`execute_batch`'s own count clamp now equals the store's capacity, making a single-call overflow
impossible) confirmed the documented residual limitation is real and deterministic
(`store_checksum=6442418176`, exactly the second batch's values) — the fix isn't overclaimed as
solving more than it does. A general-purpose GPU hash table for the residual case remains
deliberately not built (this kernel's only reachable caller is now this dedicated test — see above).

**A second, unrelated bug surfaced by that same Colab run**: `concurrent_server.hpp` and
`test_transactions.cpp` (both from NW-2/TX-2's fixes earlier this session) used `std::unique_lock`
with only `<shared_mutex>` included, not `<mutex>` — clang++/libc++ (this sandbox's only local
toolchain) transitively compiles it anyway; g++/libstdc++ (Colab's toolchain, used there because
clang++ wasn't found) does not, and failed hard on 4 tests plus `matrixdbd.cpp` itself. Fixed (added
the direct include to both files, swept every other file touched this session for the same pattern —
clean). This is the second instance of the exact "include what you use" mistake this session already
fixed once in `server.hpp`; couldn't be reproduced locally (no real GNU g++ in this sandbox, only a
clang++ alias), so it's verified by construction plus a clean local build, not by reproducing the
failure — a real g++/libstdc++ re-run would close that loop, same as this whole DM-1b fix needed a
real GPU to close its own.*

*DM-3j FIXED (2026-07-01, critical): `null_masks_` (DM-3j's nullable-column mask) was pure in-RAM
state — `save_catalog`/`load_catalog` never read or wrote it. Every `backup()`/`restore()` round-trip
or engine restart from a saved catalog silently turned NULL rows into ordinary 0/0.0 values: the same
query gave a different, wrong answer before vs. after a restart, with no error anywhere. Fixed by
adding NULL masks as a new trailing, EOF-tolerant section in the catalog snapshot format — the same
additive convention already used for string dictionaries, so old snapshots (no masks section) load
exactly as before (no mask = no NULLs, the correct default) and no magic-version bump was needed.
`test_nullable_persistence` (test_nullable.cpp) proves the round-trip for a masked column, an
all-null column, and a maskless column; confirmed non-vacuous by reverting the fix and observing the
new test fail before re-applying it. 67-test suite + oracle green.*

## 3. Transactions & concurrency correctness

| ID | Gap | Why | Sev | Effort | Local? |
|----|-----|-----|-----|--------|--------|
| TX-1 | No multi-key/multi-statement transactions (no atomicity, no rollback) | Page-ownership serializes one key; real txns span many | P0 | L | yes |
| TX-2 | No isolation levels / MVCC | Concurrent readers/writers have no defined semantics | P1 | XL | yes |
| TX-3 | Full OCC (TEV lock-bit + read-set validation) never built (spec'd, deferred) | The conflict path the spec designed is absent | P1 | L | yes |
| TX-4 | Commit/visibility semantics undefined | When is a write visible to a reader? No answer today | P1 | M | yes |

*TX-1 landed (atomic transactions, CPU — fully local, no infra): `CPUMockEngine::begin/txn_put/commit/rollback` over a WAL-backed group commit. A transaction buffers writes; `commit()` durably appends them as one group (`append_txn_put × N` + a CRC'd commit marker, fsync) then applies; `rollback()` discards (writes nothing). **Crash-atomic:** a transaction is all-or-nothing across a crash — replay buffers `OP_TXN_WRITE` records and applies them only on a commit marker, discarding an uncommitted (trailing) group. Additive to the WAL: the `OP_WRITE` auto-commit path is byte-identical, so `test_cold_store`/`test_engine_restart` pass unchanged (a reviewer proved crash-atomicity with a 6-case adversarial harness; the OP_WRITE refactor is byte-for-byte behavior-preserving). Delivers ACID **A**(tomicity) on top of the existing **D**(urability). 16-test suite + oracle green. See spec/plan 2026-06-26-transactions. **Remaining TX (all local): TX-2 isolation/MVCC, TX-4 reader-visibility/snapshot semantics — bigger, deferred.***

*TX-2 testing gap CLOSED (2026-07-01, found and fixed same session): no test anywhere in the suite
ran two threads concurrently calling `begin()`/`txn_put()`/`commit()` against the same engine — what
a reader sees mid-commit was never exercised. `test_transactions.cpp` genuinely proves atomicity and
durability (destroy/reconstruct-engine WAL-replay), and `test_concurrent_serving.cpp`/the new
`test_server_tcp.cpp` concurrency test cover concurrent single-op reads/writes — but multi-statement
transaction interleaving under real concurrency had zero coverage. Fixed:
`test_concurrent_multi_key_transactions` (test_transactions.cpp) — `begin()`/`txn_put()`/`commit()`
are not internally synchronized by design (matching the single-owner thesis: a caller serializes
access, the same way `ConcurrentServer` does for single-key PUT under an exclusive lock), so this
proves that documented pattern, generalized to a real multi-key transaction, delivers actual
cross-key atomicity under real concurrent threads: two keys with an enforced `B == A+1` invariant,
3 writer threads racing to advance the pair under an external `shared_mutex`, 4 reader threads
concurrently checking the invariant never tears. Confirmed non-vacuous: removed the locking and the
misuse was caught immediately and reliably (the engine's own internal "transaction already open"
assertion fired before a reader even had to catch a torn value), then restored. Clean under
ASan+UBSan and TSan. **TX-2/MVCC itself remains the bigger, already-tracked, deferred item** — this
closes the testing gap under it, not TX-2 itself.*

## 4. Networking, API & multi-client

| ID | Gap | Why | Sev | Effort | Local? |
|----|-----|-----|-----|--------|--------|
| NW-1 | **No network layer — in-process hardcoded producer loop** | Nobody can connect to it | P0 | L | partial |
| NW-2 | **SPSC ring is single-producer** — one client by construction | Real DB needs many concurrent clients → MPSC or per-connection queues feeding the consumer | P0 | L | yes |
| NW-3 | No wire protocol | No defined client/server contract | P1 | L | partial |
| NW-4 | No client driver/libraries | Nothing for an app to import **[FIXED — NW-4: MatrixClient]** | P1 | L | partial |
| NW-5 | No connection management (pooling, limits, timeouts, backpressure) | Can't handle real connection churn **[partial — NW-5: per-connection recv timeout (slowloris resistance)]** | P1 | M | partial |

*NW-1/NW-3 substantially landed (server core, CPU — the logic, not the socket): `server.hpp` defines a serializable request/response wire protocol (`MatrixRequest` GET/PUT/QUERY + `MatrixResponse` status+results, host-endian, fail-loud, OOB/huge-alloc-guarded — fuzzed clean under ASan/UBSan) + a stateless `matrix_serve(engine, bytes) → bytes` dispatcher (GET→kv_get, PUT→durable txn commit, QUERY→execute_query; bad request → ERR_BADREQUEST, never crashes). The engine is now request-serveable; serialize→serve→deserialize round-trips equal direct engine calls, and a PUT through the wire is durable (replays into a fresh engine). 17-test suite + oracle green. See spec/plan 2026-06-26-server-core. **Only the literal transport remains (NW-1 socket layer):** the TCP/Unix-socket `accept`/`recv`/`send` loop is a thin adapter that shuttles these byte buffers — sandbox-blocked here (proven: loopback `bind` denied), runs on a non-sandboxed machine. NW-2 (multi-producer/concurrent serving) + NW-4 (client driver) + NW-5 still open.*

*NW transport adapter landed (CPU, as far as the sandbox allows): `server_tcp.hpp` — `matrix_serve_conn(eng, policy, principal, fd)` implements the length-prefixed wire framing (`[u32 len][request bytes]` → `matrix_serve` → `[u32 len][response bytes]`) over a connected socket, and `matrix_serve_tcp(eng, policy, port)` is the bind/listen/accept loop. The wire protocol is **runtime-verified over a `socketpair`** (`socketpair` needs no `bind`, so it runs in the sandbox): a GET/PUT/QUERY/DENIED/malformed request served over a real socket yields exactly the same bytes as a direct `matrix_serve` (test_server_tcp.cpp). `matrix_serve_tcp`'s accept loop is **compile-verified** (clang `-fsyntax-only` clean) and host-runnable — only its `bind`/`accept` runtime is sandbox-blocked (proven), so NW-1's "deferred transport" is now written + maximally verified, not just specced. 45-test suite + oracle green. Remaining: NW-2 concurrent serving (contra the lock-free single-owner thesis), SE-1 authn + SE-3 TLS (ride this transport), NW-4 client driver.*

*NW-4 landed (client driver, CPU): `client.hpp` — `MatrixClient` wraps a connected socket fd with typed app-facing calls `get`/`put`/`query`/`health`/`stats`, each framing a request (`[u32 len][bytes]`), sending, reading the framed response, and deserializing — the exact inverse of `matrix_serve_conn`, reusing the same `recv_all`/`send_all` framing so it interoperates with `matrix_serve_tcp` on a real host. Transport failure (peer closed / short frame) → false; a query-level error rides through as a `MatrixQueryStatus` (distinct from a wire failure); GET-miss → false. So "an app" now has something to import to talk to the DB. test_client.cpp drives every op end-to-end over a `socketpair` (server in a thread; the client thread touches only the socket — no engine race) and asserts client results == direct engine calls (QUERY SUM, HEALTH gauges, STATS query_count). **Clean under TSan AND ASan+UBSan** (the threaded client/server is race-free + memory-safe). Added `-pthread` to `run_tests.sh` for portability (Linux/Colab `std::thread`). 56-test suite + oracle green. Remaining NW: NW-2 concurrent serving (contra the single-owner thesis), NW-5 pooling/timeouts, SE-1 authn + SE-3 TLS (ride the transport).*

*NW-2 landed (concurrent serving — reads, CPU): `concurrent_server.hpp` `ConcurrentServer` is a `std::shared_mutex` dispatch over `matrix_serve` (reads shared, writes exclusive) — single-request serve loop → **single-writer / many-readers**. It honors the thesis rather than contradicting it: under a shared lock no writer runs, so the catalog/tiers/store are immutable and concurrent analytical reads can't race. `execute_query_shared` is a **side-effect-free** read fast path (no borrow/heat/rebalance) that reduces HOST-resident columns directly via the verified `matrix_cpu_*` reducers; a read needing a COLD/DEVICE borrow returns `NEEDS_EXCLUSIVE` and the dispatcher re-runs the full `matrix_serve` under the exclusive lock. The read-path stat counters became `std::atomic`; the lock-free single-owner *write* model (zero store atomics) is preserved. **Verified under ThreadSanitizer:** 8 concurrent readers + a 6-reader/2-writer mix through `ConcurrentServer` are race-free + oracle-correct; escalation returns the proper status; informational throughput ~7.5× (10 threads vs 1) on a multicore dev box. 64-test suite + oracle green, clean under ASan/UBSan + TSan. Deferred: epoch/snapshot reclamation for concurrent COLD reads (v1 escalates), read-path tiering heat, per-column/striped locks, GPU-engine concurrency, MVCC isolation, concurrent wire txns. Spec/plan: `docs/superpowers/specs/2026-06-29-concurrent-serving-design.md` + `docs/superpowers/plans/2026-06-29-concurrent-serving.md`.*

*NW-3 FIXED (2026-07-01, critical): `matrix_serialize_request`/`matrix_deserialize_request`
(`server.hpp`) only ever encoded 6 of `MatrixQuery`'s 14 fields (`value_col`, `agg`, `has_filter`,
`threshold`, `grouped`, `key_col`, `num_groups`). `cmp`, `upper`, `lo_i64`, `hi_i64`, `lo_f64`,
`hi_f64`, `limit`, and `filter_col` were silently dropped — a networked client using BETWEEN, a
non-default comparison, typed int64/double filter bounds, or cross-column WHERE got a completely
different, wrong query executed server-side with no error. Worse than a crash: a plausible-looking
wrong answer, for features the engine (QRY-3, DM-3j, DM-4) had supported over the CPU-direct path
for a while. Fixed by extending both wire functions to carry the full struct (int64/double via the
existing `matrix_bit_cast` helper; a bounds check on the deserialized `cmp` matching the existing
`kind` check's discipline). `limit` now round-trips on the wire byte-for-byte but still has **no
effect** via the network QUERY dispatch — `serve_core`/`ConcurrentServer::serve()` both call
`execute_query()`, which never reads `q.limit` (top-N only exists via `top_query(sql)`, a separate
CPU-direct helper) — documented plainly in `MatrixQuery::limit`'s own comment as a distinct,
still-open missing-feature gap, not silently implied fixed alongside the correctness bug.
`test_serve_query_previously_dropped_fields` (test_server.cpp) proves a cross-column WHERE and a
BETWEEN query served over the wire match direct `execute_query`, and are asserted to differ from
what the old wire format would have silently run instead. 67-test suite + oracle green.*

*NW-2/NW-5 FIXED — matrixdbd now actually serves multiple clients (2026-07-01, high): `ConcurrentServer`
above was real and tested but **never called by matrixdbd's TCP accept loop** — `matrix_serve_tcp`/
`matrix_serve_tcp_auth` served one connection fully before `accept()`-ing the next, so a second
client couldn't even connect until the first disconnected. This means every "NW-2 landed" note above
was accurate about the *library component* and silently misleading about the *shipped daemon* — a
validated-in-isolation piece with zero integration into the thing anyone would actually run. Fixed:
both accept loops now construct one `ConcurrentServer` and spawn a detached thread per accepted
connection, all dispatching through that same shared instance, so the mutex serializes writes across
every connection, not just within one. `matrixdbd.cpp` itself needed zero changes (signatures
unchanged). `ConcurrentServer`'s constructor moved `principal` from a fixed constructor argument to
a per-`serve()` parameter (a single daemon-wide principal doesn't work once each connection
authenticates independently). This surfaced a second, genuine bug: `ConcurrentServer` stored
`AccessPolicy` as `const AccessPolicy&`, so `ConcurrentServer srv(eng, AccessPolicy::permissive())` —
a completely reasonable-looking call, and the exact shape this fix's own new test first tried — was
a dangling reference the instant the constructor call's full expression ended, silently degrading
every authorization check to FORBIDDEN. Fixed by storing `AccessPolicy` by value (small, cheap to
copy). New coverage in `test_server_tcp.cpp`: a single-connection round-trip against
`ConcurrentServer::serve()` directly, and a genuine 8-connection/50-ops-each concurrency test (real
threads over real socketpairs — bind() is sandbox-blocked, so socketpairs stand in for what the real
accept loop would hand to threads) proving both correctness under load and that a PUT on one
connection is visible to a GET on a different connection. Clean under ASan+UBSan and TSan.
**Residual, deliberately not fixed here:** no cap on concurrent connections/threads (NW-5's own
documented remainder — thread-per-connection changes "one client blocks everyone" into "N clients
accumulate N threads," a partial mitigation, not a fix for unbounded resource growth) and no
graceful shutdown/connection draining (detached threads, matching matrixdbd's pre-existing
run-forever model — this was previously deferred under RM-4 pending NW-2; NW-2 is now wired in, so
this is unblocked but still not built).*

## 5. Security

| ID | Gap | Why | Sev | Effort | Local? |
|----|-----|-----|-----|--------|--------|
| SE-1 | No authentication | Anyone who reaches it owns it **[FIXED — SE-1: Authenticator + authenticating matrix_serve]** | P1 | M | partial |
| SE-2 | No authorization / access control | No per-user/role permissions | P1 | L | yes |
| SE-3 | No TLS / encryption in transit | Wire sniffable | P1 | M | partial |
| SE-4 | No encryption at rest | Disk/backup readable if stolen | P2 | M | yes |
| SE-5 | No input validation at trust boundaries | The payload `reinterpret_cast` etc. is safe in-process but not from a wire boundary that doesn't exist yet | P1 | M | yes |
| SE-6 | No audit logging | No record of who did what | P2 | S | yes |

*SE-2 landed (authorization / access control, CPU): `AccessPolicy` (per-principal grants — `allow_column` for QUERY column-level access, `allow_read`/`allow_write` for point GET/PUT, `permissive()` default) + an authorizing `matrix_serve(eng, policy, principal, bytes)` that checks the principal BEFORE any engine call — a denied request returns `ERR_FORBIDDEN` with zero side effects (a reviewer's runtime probe confirmed a denied PUT leaves the WAL at 0 bytes) and no existence leak (authz precedes existence). Principal is supplied by the authenticated caller, never the payload (no spoofing). The 2-arg `matrix_serve` delegates to a permissive policy (NW-1 unchanged). 18-test suite + oracle green. See spec/plan 2026-06-27-access-control. Remaining SE (local): SE-6 audit log, SE-4 encryption-at-rest; SE-1 authn + SE-3 TLS ride the deferred transport.*

*SE-6 landed (audit logging, CPU): `AuditLog` (append-only) + `AuditEntry{principal, kind, status, key, column}` + a `matrix_serve(…, AuditLog&)` overload recording EVERY served request — allowed, **denied** (the forbidden attempt + its principal — the forensic point), and malformed (kind 0). Refactored the serve pipeline into a shared `serve_core` so the existing overloads stay byte-identical (verified by source diff + green regression). 19-test suite + oracle green. See spec/plan 2026-06-27-audit-logging. Remaining SE (local): SE-4 encryption-at-rest; SE-1 authn + SE-3 TLS need the transport.*

*SE-1 landed (authentication — completes the authn/authz/audit triad, CPU): `Authenticator` validates a bearer credential (token) → principal, distinct from `AccessPolicy` (authn = WHO you are; authz = what you may do). A new `matrix_serve(eng, policy, authenticator, token, req)` overload authenticates FIRST — an unknown/empty token is rejected with the new `ERR_UNAUTHENTICATED` (=1002) and **no engine work** — then serves as the resolved principal (so `AccessPolicy` still gates it). The token is supplied by the transport from the connection, never read from the request payload (no spoofing — same discipline as SE-2's principal). test_security.cpp `test_authentication` proves the ordering: valid token → OK; bad/empty token → ERR_UNAUTHENTICATED with no data; a valid token for an un-granted principal → ERR_FORBIDDEN (authn precedes authz). ponytail: tokens are opaque strings in a map — a real deployment stores salted hashes + ties the token to the connection (a handshake on `matrix_serve_conn`); this is the mechanism, not a credential store. All 6 server-dependent tests green. 56-test suite + oracle green. Remaining SE: SE-3 TLS (needs a vetted library + the transport), SE-4 encryption-at-rest (won't hand-roll crypto).*

*SE-1 over the transport + a SIGPIPE fix (the honest-review verification paid off): `matrix_serve_conn_auth(eng, policy, auth, fd)` authenticates a connection ONCE via a leading `[u32 len][token]` frame → principal (reject + close on failure), then runs the normal serve loop as that principal — the realistic per-connection model. `MatrixClient::authenticate(token)` sends the inverse frame. Verified over a socketpair (good token → authenticated query OK; bad token → server rejects + closes → client ops return false). **Bug caught by TSan:** the auth test's concurrent close-during-send exposed a latent SIGPIPE in `send_all` (`flags=0`) — a write to a peer that already closed killed the whole process (a real client/server crash vector, not test-only). Fixed: `send_all` now passes `MSG_NOSIGNAL` where defined (Linux/Colab → EPIPE, not the signal) and the test ignores SIGPIPE (macOS dev). Re-verified clean under both ASan+UBSan and **TSan** (exit 0, no race, no signal). 56-test suite + oracle green.*

*SE-1 FIXED — constant-time token comparison (2026-07-01, high, CWE-208): `Authenticator::authenticate`
looked up the token in a `std::unordered_map`: `find()` hashes the input then compares it against one
bucket with `std::string::operator==`, which returns as soon as it hits a differing byte — a textbook
timing side-channel on a bearer credential (whether a guess lands in the same hash bucket as a real
token, and for a same-length guess, how many leading bytes matched before diverging), with no rate
limiting anywhere in the accept loop to make probing it expensive. Fixed: `Authenticator` now scans
every registered credential, every time, with no early exit on a match — total work is the same
regardless of which (if any) token is closest to a guess — and the byte comparison itself accumulates
an XOR across the full length rather than short-circuiting. O(n) in the number of registered
credentials, but `authenticate()` runs once per new connection, not per query, so n being small makes
this free in practice. `test_authentication_constant_time_correctness` (test_security.cpp) locks in
that the rewrite didn't trade correctness for the timing fix (a same-length guess differing only in
the last byte, a proper prefix of a real token, and a real token plus a trailing byte must all still
be rejected). 67-test suite + oracle green. Note: `matrixdbd`'s STATS/HEALTH ops are still
unconditionally readable by any connected-but-unauthenticated-in-dev-mode client (by design, for
orchestrator probes) — this leaks operational topology (column count, resident bytes, query
latencies, exact version) to anyone who can complete a TCP handshake in the zero-config no-token
default; not changed here, flagged as a known trade-off, not a regression.*

*NW-5 partial (connection read timeout, CPU): `matrix_set_recv_timeout(fd, ms)` sets `SO_RCVTIMEO`, and `matrix_serve_tcp` now applies it (default 30s) to every accepted connection. A client that connects but never sends (slowloris) used to block `matrix_serve_conn`'s `recv` forever — stalling the single-owner serve loop so NO other client could be served (a trivial DoS). Now `recv` times out → `recv_all` returns false → `serve_conn` returns false → the loop drops the stuck connection and moves on. test_recv_timeout.cpp proves it over a socketpair: a no-data client → `serve_conn` returns false within the 200ms timeout (the test completes — it would hang forever without the fix); a request that arrives in time still serves. A symmetric `matrix_set_send_timeout` (SO_SNDTIMEO) closes the other direction (a slow-reader that never drains the response), and `matrix_serve_tcp` sets both on each accepted connection. 60-test suite + oracle green. Deferred (NW-5 rest): max-connection limits, backpressure, connection pooling — most need the concurrent-serving model (NW-2, contra the single-owner thesis).*

## 6. Resource management & failure handling

| ID | Gap | Why | Sev | Effort | Local? |
|----|-----|-----|-----|--------|--------|
| RM-1 | `CUDA_CHECK` aborts the process on any GPU error | A transient GPU error kills the whole DB; needs graceful degradation/retry | P1 | M | partial |
| RM-2 | No memory limits / quotas / admission control | One big query can OOM the box **[partial — RM-2: runtime-tunable per-query group cap]** | P1 | M | yes |
| RM-3 | No eviction / spill when VRAM or RAM is full | Working set > capacity → crash, not graceful | P2 | L | partial |
| RM-4 | No graceful shutdown / drain beyond the demo harness | Can't stop cleanly under load **[FIXED — RM-4: shutdown()]** | P1 | S | yes |

*RM-2 partial (per-query admission control, CPU): the grouped-query `num_groups` ceiling — formerly the compile-time `MAX_QUERY_GROUPS` (2^28, the out-vector alloc guard) — is now a runtime-settable engine member `max_query_groups_` (default = that constant, so every existing query is byte-identical). `set_max_query_groups(n)` / `max_query_groups()` let an operator tighten the cap so one runaway GROUP BY can't OOM the box (the out vector is `num_groups × 8` bytes); a query over the cap returns `ERR_TOO_MANY_GROUPS` before any allocation. The 3 `execute_query` group checks (u32/i64/f64) read the member. Also a first step toward OB-4 (runtime config — a knob that was constexpr is now tunable). test_admission_control.cpp (default cap allows; tightened cap rejects with empty out; strict `>` boundary at num_groups==cap; knob is live both ways). 51-test suite + oracle green. Deferred: budgets for `count_distinct`/`hash_join` result memory (O(n)), a global RAM admission gate, per-principal quotas.*

*RM-4 landed (graceful shutdown, CPU): `shutdown()` stops the engine cleanly and bounds restart-recovery — it rolls back any open (uncommitted) transaction (its writes correctly discarded on a clean stop), then, if a WAL is attached, `checkpoint()`s (snapshot `kv_` + truncate the log) so a restart replays an ~empty WAL. Idempotent and safe to call before destruction; a no-op without a WAL. Pure composition over the existing `rollback()`/`checkpoint()` (no new durability mechanism; the destructor still reports any dropped writes). test_shutdown.cpp (committed writes survive shutdown→restart with WAL truncated; an open txn is rolled back so its write is gone post-restart; repeated shutdown stays clean; no-WAL shutdown is a no-op). 52-test suite + oracle green. Deferred: request-draining under concurrent load (contra the single-owner thesis — needs NW-2), signal-handler wiring (a `main`/transport concern).*

## 7. Observability & operability

| ID | Gap | Why | Sev | Effort | Local? |
|----|-----|-----|-----|--------|--------|
| OB-1 | No structured logging (just `cout`) | Can't diagnose production issues **[FIXED — OB-1: leveled Log + runtime threshold]** | P1 | S | yes |
| OB-2 | No metrics/telemetry export (latency, throughput, queue depth, GPU util) | Operators are blind **[partial — OB-2/2b: latency mean/max + p50-p99 histogram; STATS wire op exports them]** | P1 | M | yes |
| OB-3 | No health checks / readiness probes | Can't run under an orchestrator **[FIXED — OB-3: health()]** | P2 | S | partial |
| OB-4 | No runtime config (constants are compile-time `constexpr`) | Can't tune without recompiling **[partial — OB-4: query group cap + rebalance interval runtime-tunable]** | P1 | M | yes |
| OB-5 | No admin/management interface | No way to inspect/operate a running instance **[partial — OB-5: HEALTH + STATS wire ops]** | P2 | M | partial |

*OB-3 landed (health/readiness probe, CPU): `HealthStatus health()` returns a `ready` verdict plus the gauges behind it — `durable` (WAL attached), `catalog_columns`, `host_resident_bytes`, `wal_records_pending` (un-checkpointed records ≈ restart-recovery cost), and `dropped_writes`. `ready` is **false when any point-op write has been dropped** (the KVStore filled = data loss in progress), a genuine degradation signal an orchestrator can act on (pull from rotation, page). Cheap + const, safe to poll on a liveness interval; composes over existing counters (no new state). test_health.cpp pins the gauges (catalog/resident track loads; `durable` flips with a WAL; `wal_records_pending` tracks commits and resets after `shutdown()`) and the verdict invariant `ready == (dropped_writes == 0)`. (The degraded `ready=false` path needs a release build + a full KVStore — the overflow asserts in debug — so it's covered by the invariant, not a forced 65k-key overflow.) 53-test suite + oracle green. Deferred: a `/healthz`-style endpoint, structured-log emission (OB-1).*

*OB-3 over the wire landed (the natural completion — orchestrators probe remotely): the server protocol gained `ReqKind::HEALTH` (=4). `serve_core` dispatches it by packing `health()` into the response result vector in a fixed order `[ready, durable, catalog_columns, host_resident_bytes, wal_records_pending, dropped_writes]` (no `MatrixResponse` change — reuses the status+results frame). HEALTH is **authorized unconditionally** (operational status, not data), so a liveness/readiness probe works with no grants — verified: a principal with an empty `AccessPolicy` gets the snapshot, while its GET is still `ERR_FORBIDDEN`. Deserialize bound widened to kind ≤ 4 (fuzz-safe: HEALTH calls only the const `health()`). test_server.cpp `test_serve_health` (6-field snapshot == direct `health()`, resident bytes over the wire, allowed-without-grants vs forbidden GET). All 6 server-dependent tests (server/security/audit/server_tcp/fuzz/integration) green. 53-test suite + oracle green. Nudges OB-5 (a real over-the-wire admin/status op). Deferred: a text `/healthz` endpoint, exposing `stats()`/latency percentiles over the wire too.*

*OB-5/OB-2 STATS wire op landed (remote metrics — the deferred sibling of HEALTH): the server protocol gained `ReqKind::STATS` (=5), dispatched by packing `stats()` + latency percentiles into the response vector in fixed order `[cold_borrows, rebalances, migrations, catalog_columns, host_resident_bytes, cold_resident_bytes, query_count, total_query_ns, max_query_ns, p50_ns, p99_ns]`. Like HEALTH, authorized unconditionally (operational metrics, no row data) — verified readable by a grant-less principal. So a remote monitoring/admin client can now pull the full ops picture (tiering activity, throughput, p50/p99 latency) over the wire — the OB-2 "metrics export" + OB-5 "inspect a running instance" gaps. Deserialize bound widened to kind ≤ 5 (fuzz-safe: const `stats()`). test_server.cpp `test_serve_stats` (11-field snapshot; query_count ≥ 3 over the wire; p99 ≥ p50; allowed without grants). All 6 server-dependent tests green. 54-test suite + oracle green. Deferred: a finer admin grant (vs unconditional), per-op-kind metrics, a Prometheus-style text exposition.*

*OB-4 partial (runtime config, CPU): the heat-rebalance cadence — formerly the compile-time `REBALANCE_EVERY` (4) — is now a runtime-settable `rebalance_every_` (default = the constant, byte-identical). `set_rebalance_interval(n)` / `rebalance_interval()` let an operator tune how aggressively the engine re-tiers (every N tiered scans) without recompiling — small N = more responsive + more migration work, large N = relaxed; clamped to ≥ 1 (0 → rebalance every scan). `maybe_rebalance` reads the member. Together with the RM-2 query-group cap, the two main compile-time tiering/admission knobs are now operator-tunable. test_rebalance_config.cpp (default fires on the 4th scan; interval 1 → every scan; interval 1000 → none over 5 scans; 0 clamps to 1) — observed via `stats().rebalances`. 54-test suite + oracle green. Deferred: a single runtime-config struct + a wire op to set it, tunable host RAM budget / SWAP_MARGIN / MIN_RESIDENCY_TICKS, config file / env load.*

*OB-1 landed (structured logging, CPU): `logging.hpp` — a leveled `Log` (DEBUG<INFO<WARN<ERROR) with a runtime-settable threshold (default WARN), writing `[LEVEL] msg` to stderr (logs are not data → stdout stays clean). `Log::enabled(l)` lets callers skip building an expensive message below threshold. The engine's one genuinely-diagnostic message — the dropped-write (KVStore-full = data loss) path in the destructor — now logs at **ERROR** (was an unconditional `cout`), and `set_log_level()`/`log_level()` expose the knob (OB-4 synergy). Informational `cout` (init/shutdown) left as-is. test_logging.cpp (the threshold filter at WARN/DEBUG/ERROR; actual emission verified by capturing `cerr`'s rdbuf — below-threshold suppressed, WARN/ERROR emitted with their prefix). 59-test suite + oracle green. Deferred: a structured/JSON sink, per-subsystem levels, routing the informational `cout` through INFO, a wire op to set the level remotely.*

## 8. Correctness, testing & CI

| ID | Gap | Why | Sev | Effort | Local? |
|----|-----|-----|-----|--------|--------|
| QA-1 | No CI/CD pipeline | Every change verified by hand; CUDA only via manual Colab **[local CI gate landed — `run_tests.sh`]** | P1 | M | partial |
| QA-2 | Thin test suite (a few oracle checks) — no unit/integration coverage | Regressions slip through **[grown to 37 CPU tests; `test_integration.cpp` covers the full stack end-to-end]** | P1 | L | yes |
| QA-3 | No sanitizers (ASan/UBSan/TSan) on the concurrent code | Data races / UB in lock-free + multithread paths undetected **[FIXED — QA-3: ASan+UBSan and TSan now both run in CI on every push, not just locally by hand]** | P1 | S | yes |
| QA-4 | No fuzzing / property-based testing | Edge cases unexplored **[FIXED — QA-4: test_fuzz.cpp, 64k seeded random+mutated inputs, crash-safe under ASan/UBSan]** | P2 | M | yes |
| QA-5 | No stress / chaos / failure-injection testing | Behavior under load & failure unknown **[stress/load FIXED — QA-5: test_stress.cpp (sustained queries + tiering churn + append + join at scale, oracle-checked); failure-injection FIXED — QA-5: test_fault_injection.cpp (engine-level corrupt-WAL recovery)]** | P2 | L | partial |
| QA-6 | CUDA path has no automated test — host-syntax probe + manual runs only | GPU regressions only caught by hand **[partial — BP-4 CI added a real `nvcc` compile-check; kernel execution still needs a GPU runner]** | P1 | M | needs GPU CI |

*QA-1 partial (local CI gate landed): `run_tests.sh` — one command that auto-discovers every `test_*.cpp` (skips the nvcc-only `test_migration_gpu.cpp`), compiles each under `-std=c++20 -O2 -Wall -Wextra`, runs it, then builds `main.cpp` and asserts the pipeline oracle (`83886070`); exits 0 only if ALL pass, non-zero (= failure count) otherwise. Portable (plain `-O3`, no `-mcpu`; `CXX` override; clang++→g++ fallback). Codifies the per-increment gate I'd been running by hand into a repeatable build verification. Verified ALL GREEN (34 tests + oracle, exit 0) and non-vacuous (a deliberately-failing throwaway test → `FAIL` + exit 1). This is the LOCAL CI gate; full CI/CD with the CUDA path on GPU runners remains QA-6 (needs GPU CI). The CPU suite is now 34 tests (QA-2 substantially improved from "a few oracle checks"). BP-4 (2026-06-30) automated this same gate in CI (`.github/workflows/ci.yml`) on Linux x86 + macOS
ARM on every push to `main`, plus a real `nvcc` compile-check and a `docker build`/`run` smoke test —
see BP-4's own note in §9 for specifics; QA-6 (GPU kernel execution in CI) remains open.*

*QA-3 FIXED (sanitizers wired into CI, not just runnable by hand): `run_tests.sh` gained a `TSAN=1`
mode (mirroring the existing `SAN=1` ASan+UBSan mode — mutually exclusive, pick one) and
`.github/workflows/ci.yml` gained two new jobs, `test-linux-asan-ubsan` and `test-linux-tsan`, that
run on every push to `main` alongside the plain build. Before this, both sanitizers existed and were
genuinely used during development (this register cites specific clean runs throughout), but neither
was enforced automatically — the workflow that actually gates every push ran the plain, unsanitized
build, so a memory-safety bug or a data race could land and stay green indefinitely unless someone
remembered to run `SAN=1`/manually check under TSan by hand. Both new jobs verified green locally
before landing (67-test suite + oracle, both modes) — as with BP-4, the actual CI run itself is a
manual host-verification step from this sandbox (no GitHub Actions access here).*

*QA-2 coverage gap CLOSED for the ring buffer, two new gaps OPENED by the same audit (2026-07-01):
`ring_buffer.hpp`'s `SPSCRingBuffer` — the one hand-rolled lock-free primitive in the codebase,
custom `memory_order_relaxed`/`acquire`/`release` cursor caching — had zero dedicated tests;
`main.cpp` only drove it as a benchmark, asserting nothing about its own contract. Added
`test_ring_buffer.cpp`: FIFO order, full/empty boundary (including that a failed push/pop doesn't
mutate size or the output param), wraparound correctness across ~500 multiples of Capacity, size()
accounting, and a genuine two-thread producer/consumer stress test (2M items) — the only way to
exercise the cross-thread memory-ordering contract. Confirmed non-vacuous (injected an off-by-one
into the full-check boundary, watched the test catch it, reverted). Clean under ASan+UBSan and TSan.
**Of the two gaps this same pass found, one is now CLOSED, one remains open:** (1) **CLOSED** —
`test_cold_store.cpp` gained direct unit coverage of `cold_store.hpp`'s transactional buffering path
(`append_txn_put`/`append_commit`) in isolation: committed txn-puts replay together; uncommitted
ones (no commit marker — a simulated crash) are discarded, not applied; an uncommitted txn group
doesn't poison an unrelated auto-commit write around it; two sequential committed groups both
replay correctly (proves the buffer is actually cleared after each commit). Confirmed non-vacuous
(made `OP_TXN_WRITE` apply immediately instead of buffering, watched the "discarded on EOF"
assertion fail, reverted). (2) **Still open** — `test_catalog_snapshot.cpp` remains 100%
single-threaded despite `save_catalog` (no locking, no documented single-writer contract) being
exactly the kind of whole-catalog operation that needs a concurrent-modification test; low risk
today (nothing currently calls it from a background thread) but untested if that ever changes — not
fixed this pass, lower priority than the other items given the confirmed absence of any current
concurrent caller. 67-test suite + oracle green.*

*QA-5 failure-injection landed (engine-level corrupt-WAL recovery): test_fault_injection.cpp injects WAL corruption and proves a fresh `CPUMockEngine` degrades gracefully — (1) a **torn tail** (a partial record appended, simulating a crash mid-write) → all committed writes before it recover and the engine stays usable; (2) an **early flipped payload byte** → the CRC catches it, replay stops at that record (recovering nothing past it), no crash, and the engine is fully usable afterward (new writes commit). This is the integration-level complement to test_cold_store's ColdStore-unit corruption tests — it verifies the database SURVIVES a corrupt log, the load-bearing durability guarantee. Clean under ASan+UBSan (the replay buffer handles adversarial length fields via the `≤ MATRIX_WAL_MAX_RECORD` guard). 58-test suite + oracle green. Remaining QA-5: fault injection on the catalog-snapshot / column-file readers (they already `abort()` fail-loud on our own corrupt format — a graceful-vs-abort policy call), randomized chaos scheduling.*

## 9. Build, packaging & deployment

| ID | Gap | Why | Sev | Effort | Local? |
|----|-----|-----|-----|--------|--------|
| BP-1 | Build is manual `clang++`/`nvcc` one-liners; cmake not even installed | Not reproducible; no real build system in use **[FIXED — BP-1: build_all.sh]** | P1 | S | yes |
| BP-2 | No packaging (container/binary/release artifact) | Nothing to deploy **[partial — BP-2: Dockerfile]** | P1 | M | partial |
| BP-3 | No versioning / release process | Can't ship or roll back **[partial — BP-3: build version + wire-exposed]** | P2 | S | yes |
| BP-4 | No multi-platform build matrix (Apple ARM / Linux x86 / CUDA) | "Works on my Mac" only **[FIXED — BP-4: .github/workflows/ci.yml]** | P1 | M | partial |

*BP-3 partial (build versioning, CPU): `version.hpp` carries the semver build version (`MATRIXDB_VERSION` "0.1.0" + major/minor/patch macros). The engine reports it via `version()` (string) and `version_u64()` (packed `major<<32|minor<<16|patch`, so versions compare with `<` and fit a wire field). STATS gained a 12th field = the packed version, and `MatrixClient::server_version()` reads it — so a client/monitor can see and compare which build it's talking to over the wire. test_version.cpp (string/packed/engine-getter agree; packed forms order like semver) + the server/client STATS tests assert the version field. ponytail: the release *process* (bump + git tag + artifact) is manual (the user pushes tags); this is the version a running instance reports, not an automated release pipeline. 57-test suite + oracle green. Deferred: a `git describe` build stamp, the release/tag automation, packaging (BP-2).*

*BP-1 & BP-2 landed (build system + packaging, CPU): `build_all.sh` (repo root) compiles both `./matrixdb` and `./matrixdbd` in one command with clang++/g++ (respects `CXX` override), echoing the version from `version.hpp` and exiting non-zero on failure — closes the "manual one-liners" build-reproducibility gap (BP-1 FIXED). A multi-stage `Dockerfile` + `.dockerignore` (repo root) builds both binaries in a `debian:12-slim` image with clang, then strips the runtime to a fresh `debian:12-slim` with only the compiled binaries, running as a non-root user (uid 10001) with `/data` as a chowned mount point for snapshots (EXPOSE 7070). The entrypoint wires `MATRIXDB_OPEN`/`MATRIXDB_TOKEN`/`PORT` env vars into the matrixdbd flags — closes the "no packaging" gap with a production-grade container image (BP-2 CLOSED as partial — container only, no OS packages/release-automation pipeline exist). Bundled side-fix: `server_tcp.hpp` now sets `TCP_NODELAY` on all accepted sockets, closing the Nagle/delayed-ACK network stall from FINDINGS §3.7. Documented in `docs/USAGE.md` "Docker" section. Deferred: TLS (SE-3), OS packages (deb/rpm/Homebrew), remote CI/CD (**since landed — see BP-4 below**), durable-volume/WAL wiring for matrixdbd, secrets-manager for `MATRIXDB_TOKEN` (currently a plain env var).*

*BP-4 landed (CI build matrix): `.github/workflows/ci.yml` — four jobs, triggered on every push to
`main` (this repo has no PR workflow, so there's nothing to gate; the workflow is informational,
flagging a bad commit fast). `test-linux` (`ubuntu-latest`) and `test-macos` (`macos-14`, native
Apple Silicon) each run `./build_all.sh` then `./run_tests.sh` — the exact local gate, now on two
real platforms instead of whichever machine a human happened to use. `cuda-compile-check`
(`ubuntu-latest` + the `nvidia-cuda-toolkit` apt package) runs the same `nvcc` command already
documented in `README.md` — compile-only, no GPU on this runner, but a *real* `nvcc` compile
(upgrading the old clang-only "host-syntax probe"; this project's own history shows that distinction
matters — two `nvcc`-only `atomicAdd(double*)` arch-guard bugs once slipped past a clang-only local
build). `docker-build` (`ubuntu-latest`, Docker preinstalled) runs `docker build` then a log-based
smoke test (`docker run` the image, grep its stderr for the dev-mode startup line, stop it) — the
first time the `Dockerfile` and `matrixdbd`'s bind/listen path are exercised end-to-end on a real
host instead of reviewed by inspection (this sandbox has no `docker`/`nvcc`/GitHub Actions access, so
the actual green run is a manual host-verification step, same status as `matrixdbd`'s own `bind()`).
Deferred: Windows (no existing build convention targets it), branch protection (no PR flow to attach
one to), a README status badge (cosmetic), and closing QA-6 fully (GPU kernel *execution* in CI still
needs a paid/self-hosted GPU runner — the compile-check upgrade is real progress on QA-6 but doesn't
close it; see QA-6's own note in §8).*

## 10. Reliability & HA (mostly P3 for the single-box wedge)

| ID | Gap | Why | Sev | Effort | Local? |
|----|-----|-----|-----|--------|--------|
| HA-1 | No replication | No redundancy | P3 | XL | no |
| HA-2 | No failover / HA | Single point of failure | P3 | XL | no |
| HA-3 | No clustering / sharding across nodes | Bounded to one box | P3 | XL | no |
| HA-4 | No consensus (Raft/Paxos) | Needed only if distributed | P3 | XL | no |

*HA-1..4 are deliberately P3: the wedge client runs on one box. Promote to P1 only when we
move up-market to the datacenter tier.*

## 11. Known deferred items (from our own FINDINGS)

| ID | Gap | Sev | Effort | Local? |
|----|-----|-----|--------|--------|
| KD-1 | Cost-model constants uncalibrated (~313 KB derived vs ~4–8 MB practical crossover) | P1 | S | needs GPU |
| KD-2 | Per-batch GPU sync — double-buffer/async to hide it | P2 | M | needs GPU |
| KD-3 | Page-binning runs on host — fold into the dual-trigger batcher | P2 | S | yes |
| KD-4 | Unified-memory path is a stub — implement when hardware is available | P2 | L | needs HW |
| KD-5 | Hyper-Q multi-stream, `cudaHostRegister` pinned DMA | P2 | M | needs GPU |
| KD-6 | `compute_mock.cpp` (1990 lines, the biggest file by ~4×) does at least 5 separable jobs in one class: engine lifecycle/WAL/txns, catalog management, a hand-rolled SQL tokenizer+parser (several hundred lines, zero dependency on tiering internals beyond column accessors), query execution/reduction dispatch, and joins/projection. None of these are the CPU/GPU hardware-abstraction duplication that's inherent to this project's design (that split is load-bearing, not a smell) — they're independent responsibilities that landed on one file because each was one more increment. A reasonable split: `query_parser.hpp` (the tokenizer/parser — currently untestable in isolation since it's a private method suite on `CPUMockEngine`, forcing every parser test to stand up a full engine) and `relational_ops.hpp` (joins/gather/project), leaving lifecycle+catalog+execution at roughly half the current size. Found by an audit (2026-07-01); not refactored — the file works, and a mechanical split of a 1990-line file was a bigger risk than this pass's budget justified. | P2 | M | yes |

*2026-07-01 audit note, updated same day after a follow-up pass closed what could safely be closed:
of the items found by the full adversarial review, every Critical/High-severity finding that was
actionable without a GPU was fixed (DM-3j NULL persistence, NW-3 wire-protocol field-dropping, SE-1
timing side-channel, NW-2 daemon wiring + AccessPolicy dangling reference, QA-2 ring-buffer
coverage, QA-3 CI sanitizer wiring), and a follow-up pass closed both remaining CPU-only testing
gaps that were safely closeable (TX-2's concurrent-multi-key-transaction test, QA-2's cold_store
transactional-buffering test) plus corrected DM-1b's severity after verifying it's currently
unreachable rather than an active risk. **What's left is now genuinely irreducible from this
sandbox:** DM-1b (needs a GPU to fix + verify a nontrivial concurrent kernel rewrite — attempting
it blind was explicitly declined, see DM-1b's own note for why) and QA-6 (needs an actual GPU CI
runner, an infrastructure/billing decision, not a code change). KD-6 (the `compute_mock.cpp` split)
and the `test_catalog_snapshot.cpp` concurrency gap remain open by choice, not by constraint — both
are safely CPU-only work, deliberately not attempted ad hoc in this pass because they're structural
changes with real design decisions (see KD-6's own entry), better served by this project's normal
brainstorm → spec → plan cycle than an improvised edit to a 1990-line file.*

---

## Critical path — recommended phasing

Each phase produces something demonstrably more "real." Sequenced by dependency and by the
wedge client's needs. Phases are roughly quarter-sized.

**Phase A — "It's actually a database" (correctness + durability core)**
The non-negotiables. Without these it's a benchmark, not a DB.
- DM-1 (fix key collisions — silent data loss) ← *do first, it's a P0 correctness bug*
- DU-1/DU-2/DU-3 (persistence + WAL + recovery)
- DM-5 (a real data-loading path)
- TX-1 (basic atomic multi-key transactions) + TX-3 (the OCC we deferred)
- QA-3 (sanitizers on the concurrent code — cheap, high value, find races now)

**Phase B — "Someone other than us can use it" (access + model)**
- NW-2 (multi-producer ingestion — unblocks multiple clients)
- DM-2/DM-3 (schema + real types)
- DM-4 (a minimal query interface — even a tiny one, not full SQL)
- NW-1/NW-3/NW-4 (network layer + wire protocol + a client)

**Phase C — "Operable & trustworthy" (production hygiene)**
- OB-1/OB-2/OB-4 (logging, metrics, runtime config)
- DU-4/DU-5/DU-6 (checkpoints, fsync levels, backup)
- SE-1/SE-2/SE-3/SE-5 (authn, authz, TLS, boundary validation)
- RM-1/RM-4 (graceful GPU-error handling, clean shutdown)
- BP-1/BP-2/QA-1/QA-2 (real build system, packaging, CI, test suite)

**Phase D — "Faster & richer" (perf + analytics depth)**
- DM-6/DM-7/DM-8 (aggregations, indexes, joins)
- KD-1..KD-5 (the deferred GPU perf work) — needs the GPU calibration loop
- RM-2/RM-3 (quotas, spill)

**Phase E — up-market only (when leaving the single-box wedge)**
- HA-1..HA-4 (replication, failover, clustering, consensus)

---

## How we execute each gap

Same proven loop, one gap (or tight cluster) at a time:
1. **Brainstorm** the gap into a design (the hard decisions surface here).
2. **Spec** → self-review → your approval.
3. **Plan** → bite-sized TDD tasks.
4. **Implement** via subagent-driven development, two-stage review per task.
5. Merge. Update this register (check the item off, note follow-ups).

Locally-buildable items (most of Phases A–C minus networking/CUDA-CI) we can fully build
and verify here. GPU-dependent items (KD-*) batch into Colab runs as before. Infra-dependent
items (network, CI, HA) need a real target environment and are flagged "Local? = no/partial."

---

*Living document. As each gap is designed/built, link its spec + plan and mark status.*


## 2026-12-05 HTAP M1-M4 status (CPU-verified; M1b GPU-verified)

- **M1 (cut + NULL):** GPU point-op collision-kernel path cut (CPU-only point ops). Device NULL-mask parity added for u32/i64/f64 scalar and grouped reduce paths. CPU-verified by suites. **M1b GPU-verified (Quadro P2200 CC6.1, nvcc 12.4):** `test_gpu_catalog` ALL PASS (TGC_EXIT:0), `test_gpu_catalog_grouped` ALL PASS (TGCG_EXIT:0) incl. NULL masks U32/I64/F64. nvcc available locally.
- **M2 (MT + cost):** CPU reduces parallelized (std::thread, `T=min(hardware_concurrency,8)`, `n>=262144`). CostModel resident-aware with PCIe H2D (`device_scan_us` / `is_resident_on_device`). Calibration harness `bench_gpu_roofline --calibrate`. `filter_col` authz fix. CPU-verified. **Calibration measured:** host MT 26.60 GB/s (12 threads, 268MB), GPU resident 157.94 GB/s (79% of 200 GB/s peak), PCIe H2D 9.02 GB/s. Cost model assumed 10/240/12 vs measured 26.6/157.9/9.0 — retune deferred.
- **M3 (gateway):** Router + CUDAGPUEngine wired into `matrixdbd.cpp` under `MATRIX_USE_CUDA` (guarded). `TCP_NODELAY` in `server_tcp.hpp`. Bounded admission cap + drain; CUDA fallback + pre-auth cap. CPU-verified; host bind/drain and CUDA runtime path untested in this sandbox.
- **M4 (HTAP delta sync):** `ColumnDelta` (U32-only) from `apply_committed_write` (`compute_mock.cpp` / `kv_`) to `TieredColumn`; merged on scan (HOST/DEVICE). Delta cap + fold hardening for DoS/growth bound; `NEEDS_EXCLUSIVE`. Concurrent_server `filter_col` authz regression covered. CPU-verified.
- **Open (not claimed):** host bind/drain under real network, cost-model retune to measured calibration, typed/grouped delta coverage. `run_tests.sh` full run timeout (300s) still open (no final ALL-GREEN line observed). SAN not completed (partial). Unbounded growth folded with cap (current cap bounds it).
