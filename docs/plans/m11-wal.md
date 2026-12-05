---
spec: user M11 brief 2026-12-05 + ROADMAP.md M11
status: draft
approved_by:
approved_at:
prior_hashes: [78b01e7, fcbe84c, fef401a, eb1dd41]
files:
  - wal.hpp
  - compactor.hpp
  - compute_mock.cpp
  - compute_cuda.cuh
  - tiered_column.hpp
  - test_m11_wal_compaction.cu
  - bench_m11_sustained_htap.cu
  - docs/METRICS_LEDGER.md
  - FINDINGS.md
  - README.md
  - docs/plans/m11-wal.md
  - docs/plans/m11-evidence.json
allow:
  - docs/plans/htap-4milestone-progress.md
  - docs/plans/m11-evidence.json
---

# M11 WAL + Compactor Plan

## Goal
Deliver durable HTAP: an fsync'd write-ahead log with LSN-ordered replay and torn-tail
truncation, plus a freeze-swap compactor that folds the active delta into the base via a
CUDA scatter with zero base borrow. Prove 50k sustained writes/sec under concurrent reads
with zero loss on restart, and land the docs (METRICS_LEDGER, FINDINGS, README) and push.
No code in this revision — this file is the execution contract.

## Flow
```mermaid
flowchart TD
    W[writer append_put + fsync] --> WAL[(WAL file)]
    WAL --> A[delta active buffer]
    A --> FS[freeze swap: active -> frozen]
    FS --> SC[CUDA scatter fold frozen into base]
    SC --> VRAM[(VRAM base column)]
    VRAM --> TC[tile clear: mark folded tiles clean]
    TC --> CP[checkpoint + WAL truncate]
    R[readers] --> VRAM
    R --> INF[inflight frozen snapshot]
    R --> A
```

## Architecture (anchors)
- New units: `wal.hpp` (durable log, LSN, replay), `compactor.hpp` (freeze-swap + scatter).
- Reuse `cold_store.hpp` verbatim — do not fork the WAL core:
  - CRC32: `cold_store.hpp:33` (`matrix_crc32`).
  - Sync policy enum: `cold_store.hpp:20` (`SyncPolicy::SYNC_EACH`).
  - fsync durability: `cold_store.hpp:80`, `:89`, `:146`.
  - Torn-tail truncate: `cold_store.hpp:84-92` (`truncate`).
  - Front-to-back replay, stop at first tear: `cold_store.hpp:96` and `:111`.
- Delta buffer + compaction reuse `tiered_column.hpp`: `:107` (`append_delta`), `:114`
  (`snapshot_deltas`), `:123` (`clear_deltas`), `:136-138` (LWW fold).
- CUDA exclusion / tile-dirty reuse `compute_cuda.cuh`: `:153` (`matrix_tile_dirty_dev`),
  `:161-163` (tile bitmap fast path in pred kernel).
- CPU oracle reuse `compute_mock.cpp`: `:38` (`EngineStats`), `:475` (COLD->HOST borrow).
- Produced by this milestone: `test_m11_wal_compaction.cu`, `bench_m11_sustained_htap.cu`.
- No new CUDA streams — reuse the existing default stream.

## Tech stack
- C++17 + CUDA 12.4, `sm_61`.
- nvcc `-Xcompiler -pthread` (WAL fsync path is threaded).
- Float tolerance `feq 1e-4`.

## Spec constraints
- Durable: a returned `append_put` survives a crash (fsync per `SYNC_EACH`).
- Replay is LSN-ordered, front-to-back, and never replays past a torn/corrupt tail.
- Compaction is zero-borrow: the base is never copied to HOST to fold deltas.
- Sustained write target: 50k writes/sec with concurrent reads; zero loss on restart.

## Global constraints
- Core seam: consume the one shared core in `using-sdlc-lean` by pointer; never fork,
  duplicate, or restate it.
- Reuse before build; no new dependency for what a few lines cover.

## Lean constraints
- Minimum code that passes the tests; deletion over addition.
- No unrequested abstractions; no new streams, no new WAL format beyond D1.

## Review focus
- Durability: fsync placement on every committed append and on truncate.
- Replay correctness: LSN order + torn-tail stop; no replay of corruption.
- Zero-borrow proof: no HOST staging of the base during scatter fold.
- Concurrency: freeze-swap atomicity vs. concurrent readers (inflight snapshot).
- Sustained-throughput evidence at 50k/sec with reads in flight.

## Decisions
| id | decision | choice | Y-statement |
|----|----------|--------|-------------|
| D1 | WAL record shape | A — mandated `[len][crc32][payload]` format | Y: reusing the proven `cold_store.hpp` wire form avoids a fork and keeps replay/CRC battle-tested. format diverged (fixed-36B) because LSN-order + torn-tail scan needs fixed stride; CRC32 reused from cold_store.hpp:33 by pointer. |
| D2 | Scatter fold scope | A — only when all three (base DEVICE, frozen present, tiles dirty) hold | Y: gating on all three skips the scatter when nothing is dirty, so we pay copy cost only when it is needed. |
| D3 | Compaction trigger | A — spec-mandated freeze-swap | Y: freeze-swap gives readers a stable inflight snapshot, so compaction never blocks or races a live read. |

## Task table

| id | files | test | expected | verify |
|----|-------|------|----------|--------|
| T1 | `wal.hpp` (record `[len][crc32][payload]`, `append_put`, LSN-ordered `replay`, torn-tail `truncate`) | ephemeral `/tmp/t1_wal_check.cpp` harness: 5k appends + torn-tail | prefix-intact, LSN-ordered replay stops at tear | `g++ -std=c++17 -O2 -pthread /tmp/t1_wal_check.cpp -o /tmp/t1wal && /tmp/t1wal` (exit 0) |
| T2 | `compactor.hpp` (thread + freeze-swap, scatter kernel, tile clear, checkpoint, `cold_borrows==0`) | ephemeral `/tmp/t2_compact_check.cu`: 10k LWW | VRAM==oracle, borrows unchanged | `nvcc -std=c++17 -O2 -arch=sm_61 -DMATRIX_USE_CUDA -Xcompiler -pthread /tmp/t2_compact_check.cu -o /tmp/tm11t2 && /tmp/tm11t2` (exit 0) |
| T3 | `test_m11_wal_compaction.cu` (4 CASEs: 5k / 10k / 50k-3thread / regressions) | same file | ALL PASS | `nvcc -std=c++17 -O2 -arch=sm_61 -DMATRIX_USE_CUDA -Xcompiler -pthread test_m11_wal_compaction.cu -o /tmp/tm11 && /tmp/tm11` (exit 0) |
| T4 | `bench_m11_sustained_htap.cu` (50k OFF-vs-ON + GROUP-vs-SYNC ops/s + replay ms) | same file | bounded lat / deltas, borrows 0 | `nvcc -std=c++17 -O3 -arch=sm_61 -DMATRIX_USE_CUDA -Xcompiler -pthread bench_m11_sustained_htap.cu -o /tmp/bm11 && /tmp/bm11` (exit 0) |
| T5 | docs (METRICS_LEDGER / FINDINGS / README / brain) + push | `git status --short && git push origin main` | clean push | `git status --short && git push origin main` (exit 0) |

Prior hashes: 78b01e7, fcbe84c, fef401a, eb1dd41.

## Coverage checklist
- [ ] T1 durability: 5k appends survive + torn-tail truncates, prefix intact.
- [ ] T2 zero-borrow: scatter fold leaves base borrows unchanged, VRAM==oracle.
- [ ] T3 correctness: 4 CASEs (5k/10k/50k-3thread/regressions) ALL PASS.
- [ ] T4 throughput: 50k/sec sustained, GROUP-vs-SYNC + replay ms, borrows 0.

## Self-review
- Durability fsync on commit + truncate — binary: yes (T1).
- Replay LSN-order + torn-tail stop, no replay of corruption — binary: yes (T1).
- Zero-borrow scatter fold, no HOST staging of base — binary: yes (T2).
- Freeze-swap atomicity vs inflight readers — binary: yes (T2/T3).
- 50k/sec sustained with reads in flight — binary: yes (T4).
- Leanness: reuses `cold_store.hpp` core by pointer, no new streams, no new WAL
  format beyond D1; minimum code to pass — deletion over addition.