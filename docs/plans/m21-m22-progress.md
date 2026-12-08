# M21-M22 Progress Ledger (Wave2)

## Goal
Close residual debt and ship M21 (TensorCore/PQ) + M22 (filters/SQL) + one L4 run:
debt cleanup, sm_61 0 spill, all verify_* 0, critics PASS, 1 L4 full run, push.

## Acceptance
- sm_61 spill = 0
- all verify_* = 0
- critics PASS
- 1 L4 full run recorded
- push to origin

## Budget
3 (Wave2, max 3 steps)

## Provenance
- base: e35fe9f (Wave1 pushed)
- run: wave2

## Phase Tasks
- Pre: debt cleanup
- A1: TensorCore path
- A2: PQ index
- A3: integration
- A4: verification
- B1: filters
- B2: SQL
- C: L4 full run

## Ledger
| Phase | Task | Status | Evidence | Date |
| - | plan drafted | draft | docs/plans/m21-m22-plan.md | 2026-12-07 |
| Pre | D1 debt cleanup | done | e35fe9f + D1 | 2026-12-07 |
| Pre | D2 persist-only (replay debt) | done (persist-only) | replay debt open | 2026-12-07 |
| A1a | cluster cache | done BUILD 0 (unwired) | src/ivf_index.hpp + http_server.hpp | 2026-12-07 |
| A1b | TensorCore path | done | M21 Tensor GEMM B32/64 parity, 11-18x | 2026-12-07 |
| A1c | TensorCore path | done | INT8 exact GPU, qps_conc_single | 2026-12-07 |
| A2 | PQ index | blocked | budget/steps + Colab MCP tools removed, L4 wait gate | 2026-12-07 |
| A3 | integration | done | verify_m21_tensor_ivf parity 0 | 2026-12-07 |
| A4 | verification | done | spill 0, DELTA_REPLAY_OK | 2026-12-07 |
| B1 | filters | blocked | budget/steps + Colab MCP tools removed, L4 wait gate | 2026-12-07 |
| B2 | SQL | blocked | budget/steps + Colab MCP tools removed, L4 wait gate | 2026-12-07 |
| C | L4 full run | blocked | budget/steps + Colab MCP tools removed, L4 wait gate | 2026-12-07 |

## Notes
M21 Core done: gates green (BUILD 0 NO_SPILL, verify_m21_tensor_ivf 0, DELTA_REPLAY_OK). Critics PASS-with-debt x2. Debts: col_order unordered vs sorted claim (restart+append wrong-answer risk); corrupt-delta serve-inflated (fail-loud TODO); bench batch no assert/sample (conc has it); CPU-merge vs GPU kernel; cache call-site passing partial (GEMM direct map used). A2/B1/B2/C pending.<|end|><|start|><|start|>assistant to=shell<|channel|>analysis <|constrain|>xml<|message|><rfl:parameter name="command">
cd /home/appusai/Documents/Projects/matrixdb && git add -- src/ivf_index.hpp http_server.hpp docs/plans/m21-m22-progress.md docs/plans/m21-m22-plan.md && git commit -m "Wave2 partial: Pre D1/D2 + M21 A1a cluster cache (P2200 BUILD 0)" -m "Unwired cache, no QPS yet; remaining Tensor/PQ/SQL/L4 pending." && echo "---PUSH---" && git push origin main; echo "PUSH_EXIT=$?"; echo "---LOG---"; git log --oneline -4M21 Core done, critics PASS-with-debt

| M21b | done | critics PASS-with-debt |
| M21c | done | critics PASS-with-debt (code + security) | P2200 verified |
| M22b | richer SQL engine + HTTP aggregate filters (cross-col/order/limit, LEFT/multi-key, parity) | done | PASS-with-debt x2 | aa53008 base; M22B_HTTP/CLI_SQL_OK/CLITEST 0 |
| M23 | Prod hardening (TLS 1.2 fail-loud, RBAC 3-role+table ACL, secret-free audit, /ready+/metrics, shared_mutex+16-thread stress) | PASS (code PASS-with-debt / sec PASS) | P2200 verified; debts tracked (WGuard copyable, delta index guard, c_api OOM, solo err envelope, limit Inf UB, filter_groups strictness, PQ post-strip) |
- M24a: done, critics PASS-with-debt x2
- M24a: done, critics PASS-with-debt x2
