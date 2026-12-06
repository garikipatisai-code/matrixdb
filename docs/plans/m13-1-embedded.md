---
spec: user M13.1 brief steps 1-3 + push
status: approved
approved_by: user M13.1 brief 2026-12-05 (Steps 1-3 + push)
approved_at: 2026-12-06T05:30:00Z
files:
  - src/c_api.cu
  - include/matrixdb_c.h
  - python/matrixdb/embedded.py
  - http_server.hpp
  - matrixdbd.cpp
  - python/matrixdb/client.py
  - benchmarks/bench_m13_killshot.py
  - scripts/run_m13_colab_l4.sh
  - docs/METRICS_LEDGER.md
  - FINDINGS.md
  - README.md
  - docs/plans/m13-1-embedded.md
  - docs/plans/m13-evidence.json
allow:
  - docs/plans/m13-1-embedded-progress.md
  - docs/plans/m13-evidence.json
prior_hashes:
  - a7aa309
  - c5d0327
  - b36e52b
---

# M13.1 Embedded MatrixDB Plan

## Goal
Ship an in-process embedded MatrixDB surface (C ABI + Python `embedded.py`) that reuses the proven CPU/GPU engine and HTTP serving path, then prove parity against the M13 killshot baseline (recall/latency) with a reproducible bench + evidence stub. No new deps, no secrets, free-only.

## Flow
```mermaid
flowchart LR
  PY[python/matrixdb/embedded.py] -->|ctypes C ABI| CAPI[src/c_api.cu + include/matrixdb_c.h]
  CAPI --> ENG[CPUMockEngine compute_mock.cpp]
  CAPI --> GPU[CUDAGPUEngine compute_cuda.cuh]
  ENG --> WAL[(WAL per table)]
  HTTP[http_server.hpp / matrixdbd.cpp] --> ENG
  SDK[python/matrixdb/client.py] -->|HTTP/1.1| HTTP
  BENCH[benchmarks/bench_m13_killshot.py] --> SDK
  BENCH --> PY
  BENCH --> LEDGER[docs/METRICS_LEDGER.md + FINDINGS.md]
  RUN[scripts/run_m13_colab_l4.sh] --> BENCH
```

## Architecture (reuse list, file:line)
- `compute_mock.cpp:224` `CPUMockEngine` — serving authority (catalog/kv/wire); `:285` `load_scan_column`, `:448` `load_vector_column`, `:466` `vector_topk_cpu`, `:773` `stats`, `:783` `health`.
- `compute_cuda.cuh:1733` `CUDAGPUEngine` — DEVICE scan/topk engine; `:1965` `matrix_scatter_lww_u32`.
- `router.hpp:14` `Router` — HOST/DEVICE placement for scan dispatch (CPU-only point ops by design).
- `matrixdbd.cpp:66-81` GPU wiring (`cudaGetDeviceCount` -> `CUDAGPUEngine` + `Router`); `:67-68` CPU engine remains serving authority. **Dead-wire note:** `CUDAGPUEngine`/`Router` are wired for scan dispatch in the daemon but HTTP handlers (`http_server.hpp:363+`) execute against `CPUMockEngine` directly; the GPU/router path is not on the HTTP request path (dead wire for HTTP). Embedded C ABI must choose one authority explicitly (CPU-direct parity) and not claim GPU routing through HTTP.
- `http_server.hpp:243` caps (1 GiB raw / 1 MiB JSON); `:363` `HttpServer`; `:559` `load_raw`; `:882` `vector_search` — bounded HTTP/1.1, loopback.
- `tiered_column.hpp` / `wal.hpp` / `compactor.hpp` — reused by pointer (no fork).
- New (this milestone): `include/matrixdb_c.h` (C ABI), `src/c_api.cu` (C ABI impl), `python/matrixdb/embedded.py` (ctypes wrapper).

## Tech Stack
- C++17/CUDA 12.4 `sm_61` (GPU), C++20 CPU/HTTP; hand-rolled HTTP/1.1 + JSON (zero deps).
- C ABI (`extern "C"`) in `src/c_api.cu`, header `include/matrixdb_c.h`.
- Python 3 stdlib `ctypes` wrapper (`embedded.py`); SDK `client.py` (pyarrow+numpy, pinned).
- Bench: `benchmarks/bench_m13_killshot.py`; runner: `scripts/run_m13_colab_l4.sh` (Colab L4, free).

## Spec (R1-R3)
- R1: C ABI exposes open/close/load_raw/vector_search/stats with explicit ownership/lifetime; no leaks, no UB; CPU-parity results match HTTP path.
- R2: Python `embedded.py` wraps C ABI via `ctypes` with safe defaults (null checks, error codes to exceptions); SDK/client parity preserved.
- R3: Killshot bench + runner reproduce M13 baseline (recall/latency envelope) on free L4; evidence recorded in ledger/findings/evidence stub; no production code regression.

## Option Selection (Y-statements)

| Option | Choice | Y-statement (why) |
|--------|--------|-------------------|
| A. Embedded binding: (A) C ABI + ctypes vs (B) pybind11 | **A** | In the context of a flat-root, no-new-deps repo, choosing C ABI + ctypes over pybind11 lets us ship an embedded surface with zero build-system churn and stdlib-only Python, accepting manual type marshalling. |
| A. Serving authority: (A) CPU-direct `CPUMockEngine` vs (B) route via GPU/Router | **A** | In the context of HTTP dead-wire (GPU/Router wired but not on HTTP path), choosing CPU-direct authority over GPU routing lets us guarantee parity with proven HTTP behavior, accepting we defer GPU-routed embedded dispatch to a follow-up. |
| Batch vs single: (batch) batch load/search API vs (single) per-row | **batch** | In the context of 1M-row killshot, choosing batch calls over per-row lets us amortize FFI/WAL overhead and match bench throughput, accepting a slightly wider ABI surface. |
| Fairness: (fairness) same dataset/query/metric for embedded vs HTTP vs baseline | **fairness** | In the context of killshot claims, choosing identical dataset/query/metric over ad-hoc runs lets us compare recall/latency honestly, accepting longer bench runtime. |

## Global Constraints
- 15 files scope (this plan's `files` list is the boundary); flat root layout preserved.
- No new deps (stdlib ctypes; existing pyarrow/numpy pinned). FREE-ONLY (local/Colab L4); no paid APIs.
- No secrets in repo/artifacts/logs.
- TDD: write failing test/verify first per task, then minimum code to pass.
- Core seam: reuse `using-sdlc-lean` shared core by pointer; never fork/duplicate/restat e.

## Lean Constraints
- Minimum code that passes tests; deletion over addition.
- No new abstraction layers beyond the C ABI + thin ctypes wrapper.
- Reuse existing engine/WAL/HTTP/bench by pointer; no parallel implementations.

## Review Focus
- C ABI: symbol naming, ownership/lifetime, null/error handling, no leaks/UB, thread-safety note.
- HTTP: caps/bounds preserved, loopback-only, no behavior regression, dead-wire note stays true.
- SDK/embedded: parity with client.py, error mapping, no secret leakage.
- Bench: same dataset/query/metric, recall/latency reported honestly, free-only runner.

## Tasks

| ID | Task | Verify (verbatim) |
|----|------|-------------------|
| T1a | Define C ABI header + failing compile check for embedded surface (open/close/load_raw/vector_search/stats). | `test -f include/matrixdb_c.h && grep -q "matrixdb_open" include/matrixdb_c.h && echo T1a:PASS` |
| T1b | Implement `src/c_api.cu` (CPU-direct authority) + minimal build; make T1a pass. | `grep -q "matrixdb_open" src/c_api.cu && grep -q "matrixdb_vector_search" src/c_api.cu && echo T1b:PASS` |
| T2a | Add `python/matrixdb/embedded.py` ctypes wrapper with failing import/call test. | `python -c "from python.matrixdb.embedded import MatrixDBEmbedded; print('T2a:PASS')"` |
| T2b | Wire SDK parity (embedded vs client) + HTTP path unchanged; fix to green. | `python -m pytest -q tests/test_m12_sdk_e2e.py -k "not slow" && echo T2b:PASS` |
| T3a | Extend killshot bench/runner for embedded-vs-HTTP comparison (same dataset/query/metric). | `python benchmarks/bench_m13_killshot.py --help && bash -n scripts/run_m13_colab_l4.sh && echo T3a:PASS` |
| T3b | Record measured results to METRICS_LEDGER/FINDINGS/README and finalize evidence stub. | `python -c "import json; d=json.load(open('docs/plans/m13-evidence.json')); assert d['plan']=='docs/plans/m13-1-embedded.md'; print('T3b:PASS')"` |

## Requirement Coverage
- R1 (C ABI, CPU-parity, ownership) -> T1a, T1b, T2b.
- R2 (Python ctypes wrapper, SDK parity) -> T2a, T2b.
- R3 (killshot bench, free-only, evidence) -> T3a, T3b.

## Self-Review
- Scope: 13 named files in frontmatter within 15-file constraint; flat root preserved; no new deps.
- Dead-wire noted: CUDAGPUEngine/Router wired in `matrixdbd.cpp:66-81` but not on HTTP path; embedded chooses CPU-direct authority.
- TDD: each task has a failing-first verify cmd; no speculative code.
- Safety: loopback-only, caps preserved, no secrets, FREE-ONLY.
- Evidence: `docs/plans/m13-evidence.json` stub written (plan_sha256 TODO) for T3b finalization.
- Prior hashes cited: a7aa309, c5d0327, b36e52b.

Checklist: verbatim cmd; exit 0; 2 steps; hashes cited.
