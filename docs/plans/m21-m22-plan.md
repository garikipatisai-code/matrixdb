# M21-M22 Implementation Plan (Wave2)

Spec: docs/plans/m21-m22-progress.md
Status: draft

## Goal

Close residual debt and ship M21 (TensorCore/PQ) + M22 (filters/SQL) plus one L4 run:
debt cleanup, sm_61 0 spill, all verify_* 0, critics PASS, 1 L4 full run, push.

## Files

- src/tensorcore/** (TensorCore path)
- src/pq/** (PQ index)
- src/filters/** (filters)
- src/sql/** (SQL)
- tests/** (unit + integration)
- docs/plans/m21-m22-progress.md (ledger)
- docs/plans/m21-m22-plan.md (this plan)

## Constraints

- Base commit: e35fe9f (Wave1 pushed)
- Max 3 steps (Wave2 budget)
- TDD RED -> GREEN -> verify -> REFACTOR
- sm_61 spill must be 0
- all verify_* must be 0
- critics must PASS
- 1 L4 full run recorded
- push to origin

## Tasks

### Pre: debt cleanup

- Identify residual debt items from Wave1.
- Remove dead code, fix lint/type errors.
- Ensure baseline tests pass.
- Evidence: verify_* = 0 baseline.

### A1: TensorCore path

- Implement TensorCore execution path.
- RED: failing test for tensorcore kernel dispatch.
- GREEN: minimal implementation.
- Verify: unit tests + spill check.
- Files: src/tensorcore/**

### A2: PQ index

- Implement PQ (product quantization) index.
- RED: failing test for PQ encode/search.
- GREEN: minimal implementation.
- Verify: unit tests.
- Files: src/pq/**

### A3: integration

- Integrate TensorCore path with PQ index.
- RED: failing integration test.
- GREEN: wiring.
- Verify: integration tests pass.
- Files: src/tensorcore/**, src/pq/**

### A4: verification

- Run full verification suite.
- Confirm sm_61 spill = 0.
- Confirm all verify_* = 0.
- Evidence: captured outputs.

### B1: filters

- Implement filter pushdown.
- RED: failing test for filter evaluation.
- GREEN: minimal implementation.
- Verify: unit tests.
- Files: src/filters/**

### B2: SQL

- Implement SQL frontend for filters.
- RED: failing test for SQL parse/execute.
- GREEN: minimal implementation.
- Verify: unit + integration tests.
- Files: src/sql/**

### C: L4 full run

- Execute one L4 full run end to end.
- Record run evidence in ledger.
- Critics review: must PASS.
- Push to origin.

## TDD Discipline

Every task follows RED -> GREEN -> verify -> REFACTOR.
No implementation code before a failing test.
Lean ladder: minimum code that passes.

## Verification Gates

- sm_61 spill = 0
- all verify_* = 0
- critics PASS
- 1 L4 full run recorded
- push to origin

## Ledger Rows

| Phase | Task | Status | Evidence | Date |
|-------|------|--------|----------|------|
| Pre | debt cleanup | pending | - | - |
| A1 | TensorCore path | pending | - | - |
| A2 | PQ index | pending | - | - |
| A3 | integration | pending | - | - |
| A4 | verification | pending | - | - |
| B1 | filters | pending | - | - |
| B2 | SQL | pending | - | - |
| C | L4 full run | pending | - | - |

## Acceptance Criteria

- sm_61 spill = 0
- all verify_* = 0
- critics PASS
- 1 L4 full run recorded
- push to origin

## Risk Notes

- TensorCore availability varies by GPU.
- PQ recall tradeoff must be measured.
- SQL parser scope limited to filters.

## Notes

Plan drafted; next Pre debts. Follow executing-plans task by task.