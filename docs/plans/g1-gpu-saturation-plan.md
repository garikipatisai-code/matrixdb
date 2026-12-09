---
spec: "Sprint G1 user brief 2026-12-09"
status: approved
approved_by: human
approved_at: "2026-12-09T00:00:00Z"
files:
  - src/http_server.hpp
  - src/cuda_vec_flat.cuh
  - src/cuda_vec_ivf.cuh
  - src/ivf_index.hpp
allow:
  - docs/plans/g1-progress.md
  - docs/plans/g1-evidence.json
---

# G1 GPU Saturation Plan (Fixes 1-4)

## Goal
Eliminate GPU saturation bottlenecks in the hot search path by (1) making tombstone count O(1), (2) removing per-query typed-buffer dispatch overhead, (3) replacing serial scalar gather with strided GPU gather in sample loop, and (4) gathering query vectors once for batched GEMM. Fixes 1-4 only; no G2.

## Architecture (Mermaid)
```mermaid
flowchart TD
  A[Search Request] --> B[Block A: Flat/Tomb path<br/>http_server.hpp:4332-4460]
  A --> C[Block B: IVF path<br/>http_server.hpp:4763-4905]
  B --> D[Fix1: M12Table.tomb_count_<br/>http_server.hpp:59-85]
  B --> E[Fix2: typed void* buffer<br/>cuda_vec_flat.cuh]
  C --> F[Fix4: query gather<br/>http_server.hpp:3874/3880]
  G[Sample loop<br/>ivf_index.hpp:250-290] --> H[Fix3: strided gather]
```

## Constraints
- Edit boundary: only `src/http_server.hpp`, `src/cuda_vec_flat.cuh`, `src/cuda_vec_ivf.cuh`, `src/ivf_index.hpp` (per plan scope); this doc pass touches only plan/progress/evidence files.
- No G2. No src/tests/benchmarks edits in this step.
- TDD N/A (docs only). Build gates: `make cuda sm_61` 0-spill, `make cpu`.
- 9 verifiers + critics PASS before push.
- Ask-narrow: no network/env bash, no writes outside allowlist.

## File Anchors
- `src/http_server.hpp:59-85` — `M12Table` (add `tomb_count_`).
- `src/http_server.hpp:4592-4593,5026,5526-5527` — tomb gates to switch to `tomb_count_`.
- `src/http_server.hpp:4332-4460` — Block A (flat/tomb path).
- `src/http_server.hpp:4763-4905` — Block B (IVF path).
- `src/ivf_index.hpp:250-290` — sample loop (serial scalar gather).
- `src/http_server.hpp:3220-3358` — Tensor GEMM path.
- `src/http_server.hpp:3874,3880` — serial clist/query handling.

## Tasks (4)

| # | Fix | Target | Change | Verify |
|---|-----|--------|--------|--------|
| 1 | O(1) tomb count | `src/http_server.hpp:59-85,4592-4593,5026,5526-5527` | Add `uint64_t tomb_count_ = 0;` to `M12Table`; increment on tombstone set, decrement on clear; replace linear tomb scans at gates with `tomb_count_ > 0`. | `verify_m20` (tomb count correctness) + existing tomb tests; `make cpu` clean. |
| 2 | Typed void* dispatch | `src/cuda_vec_flat.cuh` (and call sites in `http_server.hpp` Block A) | Replace per-query typed-buffer dispatch with single `void*` + element-size/stride param; keep dtype switch at kernel boundary only. | `verify_m22` (dispatch parity) + `make cuda sm_61` 0-spill. |
| 3 | Strided gather (sample) | `src/ivf_index.hpp:250-290` | Replace serial scalar gather loop with strided GPU/contiguous gather (single memcpy/kernel over indexed rows). | `bench_m18` smoke (no regression) + sample correctness unit check. |
| 4 | Query gather (batched GEMM) | `src/http_server.hpp:3220-3358,3874,3880` | Gather query vectors into contiguous buffer once before batched GEMM; remove per-clist serial gather. | `verify_m21` (batched GEMM parity) + `make cuda sm_61` 0-spill. |

## Coverage
- Fix1 covers all 4 tomb gate sites (4592-4593, 5026, 5526-5527).
- Fix2 covers flat search dispatch in Block A.
- Fix3 covers IVF sample loop only (no G2 scope).
- Fix4 covers Tensor GEMM query path; serial clist refs at 3874/3880.

## Review Rubric
- [ ] `make cuda sm_61` builds, 0 spill warnings.
- [ ] `make cpu` builds clean.
- [ ] `verify_m20`, `verify_m21`, `verify_m22` pass.
- [ ] `bench_m18` smoke shows no regression.
- [ ] All 9 verifiers pass.
- [ ] Critics PASS.
- [ ] No files outside allowlist touched.
- [ ] No G2 scope creep.

**Rubric: PASS (plan approved for execution).**
