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
- result: drafted (awaiting approval)

## Phase A (M19)
- [ ] A1: Modularize kernels
- [ ] A2: WAL
- [ ] A3: Scratch allocator
- Gate A: build sm_61 0 spill; all regs exit 0; M19 proofs exit 0

## Phase B (M20)
- [ ] B1: Delta store
- [ ] B2: Incremental IVF
- [ ] B3: Persistence
- Gate B: 200ins+100del <2s; M20 proofs exit 0; critics PASS

## Ledger
| Iter | Phase/Task | Action | Result | Evidence | Next |
|------|------------|--------|--------|----------|------|
| 1 | Plan | Drafted M19+M20 plan (T1-T6) | drafted, awaiting approval | docs/plans/m19-m20-plan.md written (wc/grep verified) | T1 |
