# M19+M20 Progress Ledger (Wave 1)

## Goal
- M19: modularize kernels, WAL, scratch allocator.
- M20: delta store, incremental IVF, persistence.

## Acceptance
- `build sm_61` 0 spill.
- All regs exit 0.
- New proofs exit 0.
- 200 inserts + 100 deletes < 2s.
- Critics PASS.
- 2 commits pushed.

## Budget
- 3 iterations.

## Provenance
- run: wave1
- domain: feature/refactor
- sources: explorer maps
- budget: 3
- result: M19+M20 done

## Phase A (M19)
- [x] A1: Modularize kernels
- [x] A2: WAL
- [x] A3: Scratch allocator
- Gate A: build sm_61 0 spill; all regs exit 0; M19 proofs exit 0

## Phase B (M20)
- [x] B1: Delta store
- [x] B2: Incremental IVF
- [x] B3: Persistence
- Gate B: 200ins+100del <2s; M20 proofs exit 0; critics PASS

## Status
- M20 fixes: F1 width8, F2 compact-before-persist + unlink + validate, F3 filter + col_order, persist guard >=65536, full gate green (list exits)
- Prior: cfe380f M20+F1-F3+persist guard; 15f8393 M19; 116c723 M20 code
- Evidence: build 0 spill; M19 verify 0; M20 live delta IVF 0; full gate green (list exits)

## Ledger
| Iter | Phase/Task | Action | Result | Evidence | Next |
|------|------------|--------|--------|----------|------|
| 1 | Plan | Drafted M19+M20 plan (T1-T6) | drafted, awaiting approval | docs/plans/m19-m20-plan.md written (wc/grep verified) | T1 |
| 2 | M19 | Modularize kernels/WAL/scratch allocator | done | commit 15f8393; BUILD 0; M19 0 | M20 |
| 3 | M20 | O(1) delta + incremental IVF + ivf.bin persist | done | BUILD 0; M19 0; M20 0 (779ms); compact+ivf.bin persist; SIGKILL parity | commit |
| 4 | M20 fixes | F1-F3 + persist guard | done | F1 width8; F2 compact-before-persist+unlink+validate; F3 filter+col_order; persist guard >=65536; full gate green (list exits) | commit |
