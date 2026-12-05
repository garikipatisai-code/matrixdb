# HTAP 4-Milestone — Progress Ledger
- Goal: approved spec M1-M4 + Final. Spec: user message 2026-12-05. Plan: docs/plans/htap-4milestone-plan.md (approved).
- Tasks: [x] plan approved, [x] T-M1a (CPU-verified), [x] T-M1b (CPU-verified), [x] T-M2 (CPU-verified: tcm/ta/tg PASS, full suite timeout 120s no fails; GPU calibrate pending nvcc; debt: grouped OOM cap done, filter_col authz done, f64 epsilon note), [x] T-M3 (CPU-verified, GPU wiring guarded; debt: host bind/drain untested, CUDA runtime pending), [x] T-M4 (CPU-verified: tcs/ths PASS; ColumnDelta append-only + merge-on-scan; delta cap+fold DoS hardening; concurrent_server filter_col authz regression), [ ] T-Final
- GPU debt: Quadro P2200 present, nvcc missing, sudo blocked. Colab cmds pending: `nvcc test_gpu_catalog.cu` + `test_gpu_catalog_grouped.cu` (and full GPU suite) to verify device NULL-mask parity on real hardware. M2 GPU calibrate pending nvcc.
- Next: T-Final.
