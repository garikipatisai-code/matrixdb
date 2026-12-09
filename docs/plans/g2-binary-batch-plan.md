---
status: approved
approved_by: human
approved_at: 2026-12-09T00:00:00Z
files:
  - src/http_server.hpp
  - src/http_rbac.hpp
  - src/http_json.hpp
  - python/matrixdb/client.py
  - benchmarks/bench_m18_vdbbench_l4.py
  - tests/verify_g2_search_batch_raw.py
  - docs/plans/g1-*
allow:
  - docs/plans/g2-progress.md
  - docs/plans/g2-evidence.json
---

# G2 Binary Batch Plan

## Goal
Deliver G2 binary batch search path: add raw float32 binary batch endpoint (CPU/CUDA parity), relax batch lock to shared where safe, wire SDK + bench, and ship a verifier proving correctness and contract.

## Mermaid
```mermaid
flowchart LR
  C[Client/bench] -->|POST /v1/tables/{t}/search_batch_raw| H[http_server.hpp]
  H -->|RBAC reader| R[http_rbac.hpp]
  H -->|parse raw float32 body + dims/n/k/ef| J[http_json.hpp caps]
  H -->|run_batched_core shared_lock| E[Engine search_batch_cpu/cuda]
  E -->|raw float32 distances+ids| H
  H -->|binary response| C
```

## Architecture
- **T1 (endpoint/make cuda):** Add `POST /v1/tables/{name}/search_batch_raw` in `src/http_server.hpp` near existing batch route. Reuse `run_batched_core` (`:3065-3079`) for execution. Enforce caps from `src/http_json.hpp` (`:229-233`, `:335-339`). RBAC reader gate via `src/http_rbac.hpp` (`:120-131`). Request: header/params for `n,dim,k,ef` + raw `float32` query matrix body (`n*dim*4` bytes). Response: binary packed results (ids/distances) with fixed header; no JSON parse of vectors. CUDA/CPU path selected by engine build/runtime as existing batch.
- **T2 (lock/make cpu):** Change batch search handler lock from exclusive to `std::shared_lock` at `src/http_server.hpp` batch sites (`:4718`, `:5217`, `:4298`, `:2309` as anchors) where read-only; keep exclusive for mutating routes. Confirm `run_batched_core` and engine search are const-safe/read-only.
- **T3 (SDK+bench+housekeeping smoke):** Add `search_batch_raw`/binary batch method in `python/matrixdb/client.py` near `:298-307` (send raw float32, parse binary response). Update `benchmarks/bench_m18_vdbbench_l4.py` (`:367-376`, `:424-427`) to use raw path when available; keep JSON fallback. Housekeeping: remove/mark G1 plan artifacts only if in allow (`docs/plans/g1-*`) after G2 proof; smoke check imports/call path.
- **T4 (verifier/proof):** Add `tests/verify_g2_search_batch_raw.py` proving: parity CPU vs CUDA (when available) / parity raw vs JSON batch; caps enforced; RBAC reader allowed; binary layout correct; shared lock allows concurrent batch reads (smoke). Produce G2 proof notes + coverage + rubric; update evidence.

## Stack
- C++17 HTTP server (`src/http_server.hpp`, `src/http_json.hpp`, `src/http_rbac.hpp`)
- Engine batch core (`run_batched_core`) CPU/CUDA builds
- Python SDK (`python/matrixdb/client.py`)
- Benchmark harness (`benchmarks/bench_m18_vdbbench_l4.py`)
- Python verifier tests (`tests/verify_g2_search_batch_raw.py`)

## Spec
- Endpoint: `POST /v1/tables/{name}/search_batch_raw`
- Auth: reader role minimum (RBAC).
- Input: query params/headers `n`, `dim`, `k`, optional `ef`; body = `n*dim*sizeof(float32)` bytes.
- Validation: enforce existing batch caps (`http_json.hpp:229-233/335-339`); reject mismatched body size/dim/k/n.
- Output: binary response, deterministic layout (count + ids + distances float32) matching JSON batch semantics.
- Behavior: uses `run_batched_core` (`http_server.hpp:3065-3079`); read-only path takes shared lock.
- Parity: results equivalent to JSON batch search (same ids/distances within float tolerance).

## Constraints
- Allowed edits only: `src/http_server.hpp`, `src/http_rbac.hpp`, `src/http_json.hpp`, `python/matrixdb/client.py`, `benchmarks/bench_m18_vdbbench_l4.py`, `tests/verify_g2_search_batch_raw.py`, `docs/plans/g1-*` (housekeeping), plus plan/progress/evidence docs.
- Out of scope: unrelated src/*, python/*, benchmarks/*, tests/* not listed; no G1 deletions unless explicitly safe and allowed.
- No scope growth, no re-plan, no shell redirection writes outside allowlist.
- Follow TDD/verification discipline; stop on spec-gate block.

## Review / Risk Notes
- Binary framing must be unambiguous (endianness/native float32 documented; assume little-endian host like existing).
- Shared lock change must not weaken write exclusion; audit mutating routes keep unique lock.
- Large body handling: enforce caps before allocation.
- CUDA/CPU parity depends on runtime; verifier must gate on availability.

## Task Table

| Task | Scope | Key changes | Verification |
|------|-------|-------------|--------------|
| T1 | raw endpoint + make cuda | Add `search_batch_raw` handler in `src/http_server.hpp`; parse/validate raw float32 body; enforce caps (`http_json.hpp:229-233/335-339`); RBAC reader (`http_rbac.hpp:120-131`); wire to `run_batched_core` (`:3065-3079`); build CUDA | `make`/CUDA build target passes; handler compiles; manual smoke (curl/binary) exit 0 |
| T2 | shared_lock + make cpu | Replace exclusive lock with `std::shared_lock` on batch read paths (`http_server.hpp:4718/5217/4298/2309` anchors); keep writers exclusive; build CPU | CPU build passes; existing batch tests pass; concurrency smoke shows parallel batch reads |
| T3 | SDK+bench+housekeeping smoke | Add `client.search_batch_raw` (`python/matrixdb/client.py:298-307` area); bench uses raw path (`bench_m18_vdbbench_l4.py:367-376/424-427`) with fallback; G1 doc housekeeping per allow | Python import/smoke run exit 0; bench dry/smoke path exit 0 |
| T4 | verifier G2 proof + notes + coverage + rubric | Add `tests/verify_g2_search_batch_raw.py`; run 8 verifiers (parity/caps/rbac/layout/lock/smoke as applicable); write proof notes + coverage + rubric; update `docs/plans/g2-evidence.json` | `python tests/verify_g2_search_batch_raw.py` exit 0; all listed verifiers exit 0; evidence JSON updated |
