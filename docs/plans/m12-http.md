---
spec: user M12 brief 2026-12-05
status: approved
approved_by: user M12 brief 2026-12-05
approved_at: 2026-12-05
prior_hashes: [f2c9ff2, 9b4f737, 89e7567]
files:
  - http_server.hpp
  - matrixdbd.cpp
  - python/pyproject.toml
  - python/matrixdb/__init__.py
  - python/matrixdb/client.py
  - tests/test_m12_sdk_e2e.py
  - docs/METRICS_LEDGER.md
  - FINDINGS.md
  - README.md
  - docs/plans/m12-http.md
  - docs/plans/m12-evidence.json
allow:
  - docs/plans/htap-4milestone-progress.md
  - docs/plans/m12-evidence.json
---

# M12 HTTP API + Python SDK Plan

## Goal
Expose the proven GPU HTAP engine over a bounded HTTP/1.1 surface, ship a
pip-installable Python SDK, ingest parquet, and prove one end-to-end path:
load -> search -> aggregate -> durable upsert -> restart replay. No code in this
revision — this file is the execution contract.

## Flow
```mermaid
flowchart LR
    SDK[python client] -->|HTTP/1.1| HTTP[http_server.hpp]
    HTTP --> T[M12Table]
    T --> VC[VectorColumn fp32/fp16/int8]
    T --> TC[TieredColumn / DictString]
    T --> WAL[(WAL per table)]
    T --> CP[Compactor]
    T --> ENG[CPUMockEngine + CUDAGPUEngine]
    ENG --> GPU[(sm_61 kernels)]
```

## Architecture (anchors)
- New unit `http_server.hpp:14` — hand-rolled HTTP/1.1 accept/read loop, no deps.
- `matrixdbd.cpp:36-84` — `main` arg parse + engine wiring; `:68` GPU wiring
  (`cudaGetDeviceCount` -> `CUDAGPUEngine` + `Router`). Add opt-in `--http`.
- `compute_mock.cpp` serving authority: `:231-259` ctor (`wal_path`), `:285`
  `load_scan_column`, `:448` `load_vector_column`, `:466` `vector_topk_cpu`,
  `:709` `kv_get`, `:732-743` txn `begin`/commit, `:773` `stats`, `:783`
  `health`, `:872` `save_catalog`, `:940` `load_catalog`.
- `compute_cuda.cuh` kernels: `:1423`/`:1449`/`:1500` fp32 topk (plain/mand/
  devfilt), `:1532`/`:1588` fp16, `:1630`/`:1686` int8, `:1965`
  `matrix_scatter_lww_u32`, `:1972-1981` tile set/clear.
- `tiered_column.hpp`: `:107` `append_delta`, `:114` `snapshot_deltas`,
  `:318-467` `VectorColumn`, `:471-489` `DictStringColumn`.
- `wal.hpp`: `:37` `WAL`, `:54` `open`, `:69` `append`, `:81` `commit`, `:104`
  `replay`.
- `compactor.hpp`: `:42` `Compactor`, `:59` ctor (`wal=nullptr`), `:73` `note`,
  `:79` `notify`, `:86` `compact_once`, `:200` `start`.
- `M12Table` composition (per table): a `VectorColumn` (`fp32`/`fp16`/`int8`),
  a `TieredColumn` + `DictStringColumn` for u32/dict columns, one `WAL`, and one
  `Compactor`; the engine (`CPUMockEngine` + `CUDAGPUEngine`) is shared, not
  per-table.
- Produced by this milestone: `http_server.hpp`, `python/*`,
  `tests/test_m12_sdk_e2e.py`.

## Design
- HTTP is opt-in via `--http`; default build is unchanged (TCP server only).
- Wire envelope: `u32 json_len | JSON | raw`. Server reads the length prefix,
  caps it, then reads exactly `json_len` bytes before the raw body.
- One request = one JSON command; the raw tail carries columnar payloads
  (fp32/fp16/int8 vectors, u32/dict filter masks) sized by the JSON header.
- WAL is per-table, `GROUP_COMMIT`, commit-per-request: fsync before ACK.
- Compactor is constructed with `wal=nullptr`; compaction is on-demand via
  `compact_once` (no background thread in M12).
- Filters over HTTP are u32/dict only (proven devfilt kernels); fp16/int8 are
  unfiltered topk only.
- E2E runs the daemon as a subprocess and drives it through the SDK; teardown
  kills the child and asserts the WAL replays clean on the next boot.

## Tech stack
- C++17 + CUDA 12.4 `sm_61` (GPU path); C++20 (CPU/HTTP path).
- Hand-rolled HTTP/1.1 + JSON — zero third-party deps.
- Python SDK: pyarrow 26.0.1 + numpy (pinned).
- Scratch/sandbox root: `/tmp/opencode/m12`.

## Spec constraints
| id | requirement |
|----|-------------|
| R1 | HTTP opt-in (`--http`), loopback bind, default off. |
| R2 | Bounded envelope: 1 MiB JSON cap, 1 GiB raw cap, no chunked. |
| R3 | Vector topk over HTTP: fp32 / fp16 / int8. |
| R4 | Scan + aggregate with u32/dict filters. |
| R5 | Durable upsert: per-table WAL GROUP_COMMIT, ACK-after-fsync. |
| R6 | Restart replay: recover catalog + replay WAL, no loss. |
| R7 | Parquet ingest through the SDK (pyarrow). |
| R8 | E2E subprocess: load -> search -> aggregate -> upsert -> restart -> replay. |

## Global constraints
- Core seam: consume the one shared core in `using-sdlc-lean` by pointer; never
  fork, duplicate, or restate it.
- Reuse-only: no new engine, no new WAL format, no new kernel.
- Loopback bind only; no 0.0.0.0, no auth secrets in the repo.
- Caps enforced: 1 MiB JSON, 1 GiB raw; no chunked transfer.
- Docs are verified-only: METRICS_LEDGER / FINDINGS / README record measured
  results, never projections.

## Lean constraints
- Minimum code that passes the tests; deletion over addition.
- No unrequested abstractions; no new dependency for what a few lines cover.
- Reuse `cold_store.hpp` / `wal.hpp` / `compactor.hpp` cores by pointer.

## Review focus
- Security: cap enforcement, length overflow, table-name regex, thread count,
  socket timeouts; loopback-only bind; no secrets in the repo.
- Durability: ACK only after fsync; WAL never truncated on the HTTP path;
  restart replay is front-to-back and stops at a torn tail.
- Exactness: delta-fold and quant-match (fp16/int8) match the CPU oracle.
- Test integrity: E2E asserts real subprocess behavior, not mocks; caps are
  exercised with an actually-oversize request, not a stubbed return.

## Decisions
| id | decision | choice | Y-statement |
|----|----------|--------|-------------|
| D1 | HTTP transport | A — hand-rolled HTTP/1.1, zero deps | Y: keeps the build hermetic and reuses the existing hand-rolled serving seam; a framework would fork it. |
| D2 | Wire envelope | A — `u32 json_len \| JSON \| raw` | Y: the length prefix lets the server cap before parsing, so a hostile length cannot force a huge read. |
| D3 | Durability model | A — per-table WAL, GROUP_COMMIT, commit-per-request | Y: ACK-after-fsync gives the SDK the same crash-replayable contract as M11; group commit amortizes fsync per request. |
| D4 | Compactor wiring | A — `wal=nullptr`, on-demand `compact_once` | Y: reusing the M11 compactor with WAL disabled keeps the HTTP path single-threaded and deterministic. |
| D5 | Filter scope | A — u32/dict filters only | Y: only the proven devfilt kernels are exposed; fp16/int8 filtered topk stays out to avoid unproven exactness. |
| D6 | SDK packaging | A — pip-installable, pyarrow 26.0.1 + numpy, stdlib client | Y: pinning pyarrow gives reproducible parquet ingest; a stdlib `http.client` client avoids a requests dependency. |

## Task table
| Task | Spec req | Files | Test | Expected | Verify |
|------|----------|-------|------|----------|--------|
| T1a | R1,R2 | `http_server.hpp`, `matrixdbd.cpp` | ephemeral `/tmp/m12_probe_health.cpp`: parse + caps + `--http` | health 200, oversize rejected | `clang++ -std=c++20 -O2 /tmp/m12_probe_health.cpp -o /tmp/m12p1a && /tmp/m12p1a` (exit 0) |
| T1b | R3 | `http_server.hpp`, `compute_cuda.cuh:1423/1449/1500` | ephemeral `/tmp/m12_probe_vec32.cu`: fp32 topk | topk==oracle | `nvcc -std=c++17 -O2 -arch=sm_61 -DMATRIX_USE_CUDA /tmp/m12_probe_vec32.cu -o /tmp/m12p1b && /tmp/m12p1b` (exit 0) |
| T1c | R3 | `http_server.hpp`, `compute_cuda.cuh:1532/1588/1630/1686` | ephemeral `/tmp/m12_probe_vec16int8.cu`: fp16/int8 | quant-match oracle | `nvcc -std=c++17 -O2 -arch=sm_61 -DMATRIX_USE_CUDA /tmp/m12_probe_vec16int8.cu -o /tmp/m12p1c && /tmp/m12p1c` (exit 0) |
| T1d | R4,R5,R6 | `http_server.hpp`, `wal.hpp`, `compactor.hpp`, `tiered_column.hpp` | ephemeral `/tmp/m12_probe_scan_upsert.cu`: scan/agg + upsert + replay | durable, replay exact | `nvcc -std=c++17 -O2 -arch=sm_61 -DMATRIX_USE_CUDA /tmp/m12_probe_scan_upsert.cu -o /tmp/m12p1d && /tmp/m12p1d` (exit 0) |
| T2 | R7 | `python/pyproject.toml`, `python/matrixdb/__init__.py`, `python/matrixdb/client.py` | `tests/test_m12_sdk_e2e.py -k t2` | install + parquet ingest | `pip install --target /tmp/opencode/m12/site python/ && PYTHONPATH=/tmp/opencode/m12/site python -m pytest tests/test_m12_sdk_e2e.py -k t2` (exit 0) |
| T3 | R8 | `tests/test_m12_sdk_e2e.py`, docs, `README.md` | full e2e subprocess | load->search->agg->upsert->restart->replay green | `python -m pytest tests/test_m12_sdk_e2e.py && cmake --build build_all && git grep -n "M12" docs/METRICS_LEDGER.md && git push origin main` (exit 0) |

Prior hashes: f2c9ff2, 9b4f737, 89e7567.

## Dependency order
T1a -> T1b -> T1c -> T1d -> T2 -> T3. Each T1x lands a probe-green slice of the
server; T2 wraps the SDK over the live server; T3 drives the full subprocess E2E.

## Task notes
- Caps: reject `json_len > 1 MiB` and raw `> 1 GiB` before allocation; 413-style.
- Offsets: envelope is `u32` little-endian length then `json_len` JSON bytes then
  raw; read exactly, never assume a single `recv`.
- Wrappers: keep `http_server.hpp` a thin adapter over `CPUMockEngine` — no
  engine logic moves into the server.
- Threads: fixed worker count (matches the existing TCP `64`), never unbounded;
  every socket carries a recv/send timeout so a stalled peer cannot pin a worker.
- WAL order: open per table, append ops, `commit()` (fsync), then ACK; replay
  front-to-back on restart via `wal.hpp:104`; never truncate on the HTTP path.
- Table names: accept only `[A-Za-z0-9_]{1,64}` — reject path/scheme characters.
- SDK details: `client.py` uses stdlib `http.client`; parquet via pyarrow;
  `__init__.py` exports the client surface only; no hidden global state.
- Docs anchors: METRICS_LEDGER records measured e2e latency/throughput; FINDINGS
  records the durability proof; README shows the pip + e2e quickstart.

## Coverage checklist
- [ ] R1/R2: `--http` opt-in, loopback, 1 MiB / 1 GiB caps, no chunked (T1a).
- [ ] R3: fp32/fp16/int8 topk over HTTP match oracle (T1b/T1c).
- [ ] R4/R5/R6: scan/agg + durable upsert + restart replay (T1d).
- [ ] R7: pip install + parquet ingest (T2).
- [ ] R8: full subprocess e2e green + docs + push (T3).

## Self-review
- Reuse-only, no new engine/WAL/kernel — binary: yes (anchors reused by pointer).
- Caps + overflow + name-regex + threads + timeouts — binary: yes (T1a).
- ACK-after-fsync, no WAL truncate on HTTP path — binary: yes (T1d).
- Exactness delta-fold + quant-match — binary: yes (T1b/T1c/T1d).
- Test integrity (real subprocess, not mocks) — binary: yes (T3).
- Leanness: minimum code to pass, deletion over addition — yes.