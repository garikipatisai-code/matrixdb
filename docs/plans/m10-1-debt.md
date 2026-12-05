---
spec: user M10.1 brief 2026-12-05
status: draft
approved_by:
approved_at:
prior_hashes: [fef401a, a6d1f69, e17bc5d, 6912ccb, eb1dd41]
files:
  - tiered_column.hpp
  - compute.hpp
  - compute_cuda.cuh
  - compute_mock.cpp
  - test_m10_hybrid_enterprise.cu
  - bench_m10_enterprise.cu
  - docs/METRICS_LEDGER.md
  - FINDINGS.md
  - README.md
  - docs/plans/m10-1-debt.md
  - docs/plans/m10-1-evidence.json
---

# M10.1 Debt-Clear Plan

Goal: clear all critic debts — 1-pass fused FP16/INT8 with no temp buffer (FP16>FP32, INT8>FP16) at 100/50/10% on 1Mx128D; wired DictString + fused M-AND on 1M rows with 1k mutations; MATCH + recall@10 with non-vacuous cold_borrows==0 on every branch; docs + push origin/main; L4 queued.

```mermaid
flowchart LR
    Q[Query] --> L{dtype load}
    L -->|FP32| A[FP32 path]
    L -->|FP16| B[FP16 path]
    L -->|INT8| C[INT8 path]
    A --> M[mask+AND before load]
    B --> M
    C --> M
    M --> D[dot]
    D --> T[topK]
    T --> S[sort]
    S --> R[MATCH / recall@10]
```

## Decisions

| # | Decision | Rationale |
|---|----------|-----------|
| 1 | Duplicate-per-dtype kernels over templated functor | sm_61/75/89 clean, no temp buffer, mask-before-load |
| 2 | Wire intern→codes via load_string_column_dict (compute_mock.cpp:345-377) over delete | keeps DictString wired instead of removed |
| 3 | Brute-force dot+sort oracle over mand self-compare | kills tautology at test_m10:148 |

## Tasks

| ID | Description | Files | Tests | Verify |
|---|---|---|---|---|
| T1 | 1-pass FP16 + leak fix | compute_cuda.cuh, tiered_column.hpp | test_m10 FP16 MATCH + faster-than-FP32 | `nvcc -std=c++17 -O3 -arch=sm_61 -DMATRIX_USE_CUDA test_m10_hybrid_enterprise.cu -o /tmp/tm10 && /tmp/tm10` exit 0 |
| T2 | 1-pass INT8 + scale | compute_cuda.cuh | recall>=0.99 + faster-than-FP16 | `nvcc -std=c++17 -O3 -arch=sm_61 -DMATRIX_USE_CUDA test_m10_hybrid_enterprise.cu -o /tmp/tm10 && /tmp/tm10` exit 0 |
| T3 | DictString wire via load_string_column_dict + fused M-AND overload + mand tie-break/sort/col<M/size_t, AND MATCH 1M | compute_cuda.cuh, compute_mock.cpp, tiered_column.hpp | AND MATCH 1M | `nvcc -std=c++17 -O3 -arch=sm_61 -DMATRIX_USE_CUDA test_m10_hybrid_enterprise.cu -o /tmp/tm10 && /tmp/tm10` exit 0 |
| T4 | non-vacuous borrows via engine stats, MATCH+recall prints all branches, 1M AND x3 dtypes, regressions tght/tvht exit 0 | compute_cuda.cuh, tiered_column.hpp, test_m10_hybrid_enterprise.cu | MATCH+recall all branches, tght/tvht | `nvcc -std=c++17 -O3 -arch=sm_61 -DMATRIX_USE_CUDA test_m10_hybrid_enterprise.cu -o /tmp/tm10 && /tmp/tm10` exit 0 |
| T5 | bench 1M FP32/FP16/INT8 100/50/10 + AND-1M with FP16>FP32 && INT8>FP16 asserts + docs + `git push origin main` exit 0 | bench_m10_enterprise.cu, docs/METRICS_LEDGER.md, README.md, FINDINGS.md | bench asserts | `git push origin main` exit 0 |

## Coverage

- AC1 1-pass FP16 no temp buffer -> T1
- AC2 INT8 scale recall>=0.99 -> T2
- AC3 FP16>FP32 && INT8>FP16 -> T1,T2,T5
- AC4 DictString wired + fused M-AND -> T3
- AC5 mand tie-break/sort/col<M/size_t -> T3
- AC6 AND MATCH 1M -> T3,T4
- AC7 non-vacuous borrows cold_borrows==0 -> T4
- AC8 MATCH+recall prints all branches -> T4
- AC9 1M AND x3 dtypes -> T4
- AC10 regressions tght/tvht exit 0 -> T4
- AC11 bench asserts + docs + push -> T5

## Self-review

- Rubric binary: every AC maps to >=1 task; no orphan task; no task edits its own grader.
- Leanness: reuse float merge + dict path + brute oracle; delete temp buffers; no new infra.