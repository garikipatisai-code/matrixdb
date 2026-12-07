# M19 + M20 Plan (Wave 1)

## Spec
- `docs/plans/m19-m20-progress.md`

## Status
- draft

## Scope / Files (allowed edit boundary for this wave)
- `compute_cuda.cuh`
- `src/cuda_agg.cuh`
- `src/cuda_vec_flat.cuh`
- `src/cuda_vec_ivf.cuh`
- `http_server.hpp`
- `src/http_json.hpp`
- `src/ivf_index.hpp`
- `src/http_table.hpp`
- `tests/verify_m19_wal_i64_f64.py`
- `tests/verify_m20_live_delta_ivf.py`
- `docs/METRICS_LEDGER.md`

## Goal
- **M19:** Modularize kernels, add WAL, add scratch allocator.
- **M20:** Add delta store, incremental IVF, persistence.

## Acceptance
- `build sm_61` 0 spill.
- All regs exit 0.
- New proofs exit 0.
- 200 inserts + 100 deletes < 2s.
- Critics PASS.
- 2 commits pushed.

## Budget
- 3 iterations.

## Tasks

### T1 — M19: Modularize kernels (compute_cuda.cuh / src/cuda_*.cuh)
**Intent:** Split monolithic kernel surface into focused translation units/headers while preserving behavior.
**Files:** `compute_cuda.cuh`, `src/cuda_agg.cuh`, `src/cuda_vec_flat.cuh`, `src/cuda_vec_ivf.cuh`
**Steps:**
1. Identify kernel groups (agg, vec flat, vec IVF) and move/organize into the corresponding `src/cuda_*.cuh` headers.
2. Keep `compute_cuda.cuh` as the stable include/dispatch surface (thin shim) to avoid widening call sites.
3. Preserve signatures and launch configs; no behavior change.
**Verify:**
- Build for `sm_61` with 0 spills (ptxas/compile log evidence).
- Existing reg/verification targets exit 0.
**Done when:** Kernel code is modularized into the three headers, build clean, no spills.

### T2 — M19: WAL (write-ahead log) for i64/f64 mutations
**Intent:** Add durable write-ahead logging for scalar (i64/f64) mutations so state can be recovered.
**Files:** `http_server.hpp`, `src/http_json.hpp`, `src/http_table.hpp`, `tests/verify_m19_wal_i64_f64.py`
**Steps:**
1. Define WAL record format (op, table/column, key/id, value, checksum/len) and append path.
2. Hook insert/update/delete paths in table/server layer to append-before-apply.
3. Add replay on open/startup (idempotent) and fsync policy consistent with existing durability stance.
4. Expose minimal status/health surface only if already present (no scope growth).
**Verify:**
- `python3 tests/verify_m19_wal_i64_f64.py` exit 0.
- All existing regs exit 0.
**Done when:** WAL append+replay proven by M19 proof; no regressions.

### T3 — M19: Scratch allocator
**Intent:** Replace ad-hoc scratch allocations with a reusable scratch allocator to cut alloc churn and spill pressure.
**Files:** `compute_cuda.cuh`, `src/cuda_agg.cuh`, `src/cuda_vec_flat.cuh`, `src/cuda_vec_ivf.cuh`, `src/http_table.hpp`
**Steps:**
1. Introduce a small scratch allocator (arena/stack) for per-query temporary buffers.
2. Route kernel scratch/temp buffers through the allocator; keep lifetimes explicit.
3. Ensure no leaks/double-free; allocator reset per request/batch.
**Verify:**
- `build sm_61` 0 spill.
- All regs exit 0.
**Done when:** Scratch allocator used for temp buffers, build clean, regs green.

### T4 — M20: Delta store
**Intent:** Add an in-memory delta store for recent inserts/deletes so reads see live updates without full rebuild.
**Files:** `src/ivf_index.hpp`, `src/http_table.hpp`, `http_server.hpp`, `src/http_json.hpp`
**Steps:**
1. Define delta structure (insert vectors/ids, delete tombstones) with bounded memory.
2. Apply mutations to delta store on write path; mark deletes as tombstones.
3. Merge delta into read/search path (flat/delta scan union) with delete filtering.
**Verify:**
- `python3 tests/verify_m20_live_delta_ivf.py` exit 0 (delta portion).
- All regs exit 0.
**Done when:** Inserts/deletes visible in queries via delta store; proof passes.

### T5 — M20: Incremental IVF update
**Intent:** Support incremental IVF list updates from delta without full index rebuild.
**Files:** `src/ivf_index.hpp`, `src/cuda_vec_ivf.cuh`, `http_server.hpp`
**Steps:**
1. Map new vectors to IVF lists (nearest centroid) and append incrementally.
2. Apply tombstones to IVF postings / filter at search time.
3. Trigger compact/merge when delta threshold reached (bounded); keep within budget.
**Verify:**
- `python3 tests/verify_m20_live_delta_ivf.py` exit 0.
- 200 inserts + 100 deletes < 2s.
**Done when:** Incremental IVF updates work, perf target met, proof passes.

### T6 — M20: Persistence + metrics/docs
**Intent:** Persist delta/IVF state and record metrics; finalize evidence.
**Files:** `src/ivf_index.hpp`, `src/http_table.hpp`, `http_server.hpp`, `docs/METRICS_LEDGER.md`
**Steps:**
1. Serialize/deserialize delta + IVF incremental state (versioned, checksummed).
2. Ensure WAL replay + persisted state converge to consistent index.
3. Update `docs/METRICS_LEDGER.md` with M19/M20 evidence (build/spill, regs, proofs, perf).
**Verify:**
- `python3 tests/verify_m19_wal_i64_f64.py` exit 0.
- `python3 tests/verify_m20_live_delta_ivf.py` exit 0.
- 200 inserts + 100 deletes < 2s (recorded).
- All regs exit 0.
**Done when:** Persistence round-trip proven, metrics recorded, critics PASS, ready for 2 commits pushed.

## Verification (wave gates)
- Gate A (after T1-T3): `build sm_61` 0 spill; all regs exit 0; M19 proofs exit 0.
- Gate B (after T4-T6): 200ins+100del < 2s; M20 proofs exit 0; critics PASS.

## Risks / Notes
- Keep edits within allowed file list; no scope growth.
- Preserve existing kernel signatures/behavior; modularization is structural.
- WAL/persistence must be crash-safe (append-before-apply, checksum).
- Perf target: 200 inserts + 100 deletes < 2s (measure and record).

## Handoff
- Status: draft (awaiting approval).
- Next: T1 (M19 kernel modularization).
