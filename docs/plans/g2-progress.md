# G2 Progress

## Goal
Deliver G2 binary batch search: raw float32 batch endpoint (CPU/CUDA parity), shared-lock read path, SDK+bench wiring, and verifier proof.

## Acceptance
- 3 builds pass (CPU, CUDA, relevant target)
- 8 verifiers pass (G2 raw batch + parity/caps/RBAC/layout/lock/smoke coverage)
- smoke passes (SDK + bench raw path)
- critics pass
- push complete

## Budget
- 3 implementation/verification cycles max before escalation

## Audit Trace

| Task | Status | Notes | Evidence |
|------|--------|-------|----------|
| T1 raw endpoint + make cuda | exit 0 | Added `/v1/tables/{t}/search_batch_raw` (caps+RBAC, run_batched_core), raw JSON/binary handling; CUDA build green | `make cuda` exit 0 |
| T2 shared_lock + make cpu | exit 0 | Shared lock on batch/read paths; writers remain exclusive; CPU build green | `make cpu` exit 0 |
| T3 SDK+bench+housekeeping smoke | exit 0 | client.py raw method; bench raw path+fallback; g1 housekeeping (deleted g1 plan/progress/evidence) | smoke qps verified (see report) |
| T4 verifier G2 proof + notes + coverage + rubric | exit 0 | verify_g2_search_batch_raw.py + 8 verifiers + proof/rubric coverage | 8 verifiers pass |

## Build/Verify Summary
- Builds: `make cpu` exit 0, `make cuda` exit 0, relevant target build exit 0 (3/3).
- Verifiers: 8/8 pass (G2 raw batch + parity/caps/RBAC/layout/lock/smoke coverage).
- Smoke: SDK + bench raw path pass; raw batch qps captured.
- Critics: code PASS (lows), security PASS.

## Plan
- Plan: `docs/plans/g2-binary-batch-plan.md`
- SHA256: `bbc4ec03a0bad5d169ba117ac298c6760f9ce15cb9989ee1767d7f63cf8d40e3`
