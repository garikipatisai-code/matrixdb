---
spec: user-message-2026-12-05 (4 milestones M1-M4 + Final Deliverable, no separate spec file)
status: approved
approved_by: user
approved_at: 2026-12-05
files:
  - compute_cuda.cuh
  - compute.hpp
  - compute_mock.cpp
  - router.hpp
  - cost_model.hpp
  - bench_gpu_roofline.cu
  - test_cost_model.cpp
  - test_gpu_catalog.cu
  - test_gpu_catalog_grouped.cu
  - test_gpu_pointop_collision.cu
  - matrixdbd.cpp
  - server_tcp.hpp
  - concurrent_server.hpp
  - spike/spike_server.cpp
  - test_server_tcp.cpp
  - test_concurrent_serving.cpp
  - kv_store.hpp
  - tiered_column.hpp
  - test_htap_sync.cpp
  - make_notebook.py
  - FINDINGS.md
  - PRODUCTION_READINESS.md
---

# HTAP 4-Milestone Upgrade Plan (APPROVED)

## Goal
M1 cuts GPU point-op path and fixes device NULL-masks; M2 parallelizes CPU reduces and corrects cost model; M3 wires Router+GPU into matrixdbd with bounded admission; M4 adds ColumnDelta sync; Final gates suites+notebook.

## Tasks
- T-M1a (M1 cut): delete matrix_page_kernel + CUDAGPUEngine::execute_batch from compute_cuda.cuh, remove refs in test_gpu_pointop_collision.cu, enforce CPU-only in router.hpp+compute.hpp, update make_notebook.py. Verify: `! grep -q matrix_page_kernel compute_cuda.cuh`
- T-M1b (M1 NULL): add const uint8_t* value_nulls to matrix_gpu_reduce_dev_u32/i64/f64 + matrix_gpu_group_reduce_dev_*, skip NULLs, add cases to test_gpu_catalog.cu + test_gpu_catalog_grouped.cu. Verify: nvcc Colab + ./run_tests.sh
- T-M2: multithread matrix_cpu_reduce_all/pred/group_reduce_impl in compute.hpp (std::thread when n>=262144, SIMD-friendly), fix CostModel::device_scan_us with is_resident_on_device + PCIe H2D, harness in bench_gpu_roofline.cu + test_cost_model.cpp. Verify: test_cost_model.cpp + run_tests.sh
- T-M3: wire Router+CUDAGPUEngine into matrixdbd.cpp under MATRIX_USE_CUDA, TCP_NODELAY from spike/spike_server.cpp into server_tcp.hpp, bounded admission cap + drain, tests test_server_tcp.cpp + test_concurrent_serving.cpp. Verify: TSAN=1 run_tests.sh
- T-M4: ColumnDelta from apply_committed_write (compute_mock.cpp) kv_ to TieredColumn, merge on scan HOST/DEVICE, new test_htap_sync.cpp (a,b,c). Verify: test_htap_sync.cpp + run_tests.sh
- T-Final: run_tests.sh + SAN=1, python3 make_notebook.py, update FINDINGS.md + PRODUCTION_READINESS.md only verified. Verify: both suites green.
