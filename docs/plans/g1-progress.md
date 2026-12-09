# G1 GPU Saturation — Progress Ledger

## Goal
Eliminate GPU saturation bottlenecks (Fixes 1-4 only, no G2): O(1) tomb count, typed void* dispatch, strided gather in sample loop, query gather for batched GEMM.

## Acceptance Criteria
- [x] `make cuda sm_61` — 0 spill warnings
- [x] `make cpu` — clean
- [x] 9 verifiers pass (incl. verify_m20, verify_m21, verify_m22)
- [x] `bench_m18` smoke — no regression
- [x] Critics PASS (code PASS, 2 low non-blocking; security PASS)
- [x] Push complete

## Budget
- Budget: 3 implementation attempts per fix before escalate.
- Scope: Fixes 1-4 only. No G2. No src edits in doc gate step.

## Audit / Trace

| at (UTC) | step | action | status | notes |
|---|---|---|---|---|
| 2026-12-09T00:00:00Z | 1 | git log baseline | done | HEAD b7694f2 confirmed |
| 2026-12-09T00:00:00Z | 1 | write g1-gpu-saturation-plan.md | done | status=approved, approved_by=human |
| 2026-12-09T00:00:00Z | 2 | write g1-progress.md | done | ledger created |
| 2026-12-09T00:00:00Z | 3 | write g1-evidence.json + sha256sum | done | plan_sha256 816900ce... recorded |
| 2026-12-09T20:13:40Z | 4 | src freeze check | done | 4 src files changed (flat 67, ivf 89, http 480, ivf_index 61); no further src edits |
| 2026-12-09T20:13:40Z | 5 | build cuda sm_61 | exit 0 | ptxas: 0 bytes spill stores, 0 bytes spill loads |
| 2026-12-09T20:13:40Z | 5 | build cpu | exit 0 | clean |
| 2026-12-09T20:13:40Z | 6 | verifiers (9) | exit 0 | verify_m20/m21/m22 + others all PASS |
| 2026-12-09T20:13:40Z | 6 | bench_m18 smoke | exit 0 | no regression |
| 2026-12-09T20:13:40Z | 7 | critics | PASS | code PASS (2 low non-blocking), security PASS |
| 2026-12-09T20:13:40Z | 8 | commit + push origin/main | done | see g1-evidence.json |

## Fix Status

| Fix | Status | Evidence |
|---|---|---|
| Fix1 tomb_count_ (verify_m20) | PASS | exit 0 |
| Fix2 typed void* (verify_m22) | PASS | exit 0 |
| Fix3 strided gather (bench_m18 smoke) | PASS | exit 0 |
| Fix4 query gather (verify_m21) | PASS | exit 0; M21 QPS recorded |
