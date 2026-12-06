# MatrixDB — Findings & Engineering Journal

A running record of what we built, what we *measured*, what we got wrong, and the
ideas worth chasing later. The point of this file: when MatrixDB is mature, we mine
these findings for a genuinely new (possibly disruptive) thing to build.

All numbers are from a **Tesla T4** (Google Colab, 40 SMs, ~320 GB/s peak VRAM
bandwidth) and an **Apple M-series** / **Colab Xeon** CPU. Treat them as order-of-
magnitude, not benchmark-grade — they move ±15% run to run on a shared VM.

---

## 1. The one-sentence thesis (measured, not assumed)

> **A GPU cannot beat a CPU at small key-value point operations, but it wins by ~1–2
> orders of magnitude at scans/aggregations over data that lives resident in VRAM.**

MatrixDB's whole design follows from that: route point ops to the CPU, route scans to
the GPU, keep the analytical data resident on the device so it's never shipped per query.

---

## 2. What we built

A low-latency batched query engine, two interchangeable compute backends behind one
`ComputeInterface`, selected at compile time:

- **Ingestion:** lock-free SPSC ring buffer (wait-free, cache-line isolated cursors) →
  dual-trigger batcher (cut a batch when it hits N queries **or** an age in µs).
- **Point-op execution (page ownership):** the key space is split into pages; exactly
  one owner (one CUDA block / one CPU loop) touches a page's slots. Same key → same
  owner → writes serialize by ownership. **No store atomics, no OCC, no delta log** —
  the conflict those mechanisms exist to resolve is removed by construction.
- **Scan execution:** a resident `uint32` column (16M values, 64 MB) lives in VRAM,
  filled once; `OP_SCAN` queries (threshold in the payload) run a vectorized `uint4`
  filter-count kernel over it in place.
- **Two backends:** `CPUMockEngine` (runs anywhere, the no-GPU fallback and the
  correctness oracle) and `CUDAGPUEngine` (the real thing). Both assert byte-identical
  results — a cross-backend store checksum and a scan-result oracle.

---

## 3. Measured findings (the spine of the journey)

### 3.1 Ingestion is genuinely sub-microsecond
Raw SPSC handoff (ping-pong, one item in flight): **~64 ns p50, ~85 ns p99** on the T4
host. The spec's "sub-microsecond ingestion" claim holds — but only for the *handoff*.
Under burst (producer outruns a single consumer) **queue residency** is milliseconds:
that's backlog, not handoff cost. Two different numbers; report both honestly.

### 3.2 Point ops: the GPU loses, by physics
GPU point-op throughput plateaus ~20M ops/sec; CPU does ~85–100M. Root cause is not
code — it's three structural facts:
- the KV store is tiny (fits CPU L1/L2), so the GPU's bandwidth edge is neutralized;
- ~1 memory op per query, no compute to amortize a kernel launch;
- queries cross **PCIe (~12 GB/s)**, which is *slower than the CPU's own cache*.

**A GPU cannot be a faster KV cache.** This is a ceiling, not a tuning target.

### 3.3 Scans: the GPU wins big, on resident data
Filter-count over a resident column, swept 64 KB → 64 MB:
- CPU scan **degrades** as data grows (16 → 9 GB/s) — it spills cache to DRAM.
- GPU scan **climbs** as data grows (6 → ~250 GB/s) — it saturates VRAM bandwidth.
- **Crossover ≈ 4–8 MB** (where the CPU runs out of cache).
- At 64 MB: GPU **~250 GB/s (≈78% of peak)** vs CPU ~10 GB/s → **~24× standalone.**

Same silicon that *lost* 5× on point ops *wins* 24× on scans. Workload shape is
everything.

### 3.4 The scan kernel: bandwidth-bound, narrowest-type-vectorized wins
Tested four kernel variants on the T4:
- `u64` scalar — highest GB/s (it moves 8 B/load) but half the rows/byte.
- `u32` scalar — underfills the bus (memory-level parallelism too shallow).
- **`u32x4` (uint4 vectorized, 16 B/load) — the winner.** Recovered u32's lost
  bandwidth back to ~250 GB/s **and** processes 2× the rows/sec of u64 (narrower type).
- `ipt8` (register blocking, CUB's `ITEMS_PER_THREAD` lever) — close second.

Research (NVIDIA vectorized-access blog, CUDA best-practices, CUB source) pointed at
register blocking as *the* lever; the hardware said vectorization edged it out. **Theory
informs, measurement decides.** Design law confirmed: *store each column in its
narrowest type and load it vectorized.*

### 3.5 End-to-end scan through the real engine
`OP_SCAN` flowing ring → batcher → kernel → result, verified on hardware (result ==
oracle, both backends): GPU **~0.4–0.7 ms/scan** vs CPU **~8 ms/scan → ~12–19×**.

### 3.6 The "70% overhead" that wasn't (a debugging win)
We believed the integrated scan wasted ~70% on per-scan launch/copy/sync. cudaEvent
instrumentation (kernel time vs host-wall time) measured the real overhead at **4%** —
the integrated scan is ~96% efficient. The apparent gap was a **measurement artifact**:
host-wall vs cudaEvent timing, and comparing a 16M-column integrated scan against a 64M
standalone number. **There was no gap to close.** Instrumenting before fixing saved a
wasted optimization pass.

### 3.7 The network+GPU spike: the in-process win survives a real TCP hop — PASS
The one open question gating Leg 1 (package MatrixDB) / Leg 2 (Java/Spring Boot dependency):
does §3.5's ~12–19× in-process GPU scan win survive a real TCP + serialization hop to a JVM
client, or does that hop eat it alive? A standalone `spike/spike_server.cpp` (loopback TCP,
length-prefixed frames, the real `CUDAGPUEngine`/`CPUMockEngine`) driven by a raw-socket
`spike/SpikeClient.java`, measured on Colab T4 across two independent runs (different shared-VM
allocations each time):

| | Run 1 | Run 2 |
|---|---|---|
| CPU scan round_trip | 24.2 ms | 13.2 ms |
| CPU scan server_seconds (compute only) | not captured | 13.0 ms |
| GPU scan round_trip | 0.64 ms | 0.76 ms |
| GPU scan server_seconds (compute only) | not captured | 0.58 ms |
| via-network speedup (round_trip) | 37.9× | 17.3× |
| via-network speedup (server_seconds) | — | 22.3× |
| GPU tax_fraction | 13.9% | 12.5% |

Run 1's round-trip-only numbers drew a fair challenge: CPU degraded ~3× vs its 8 ms in-process
baseline while GPU matched its baseline almost exactly — an asymmetry generic "shared host is
noisy" shouldn't produce evenly. The mechanism: `CPUMockEngine::execute_scan` is a single-core
hot loop over 16M elements; `CUDAGPUEngine::execute_scan` mostly blocks on
`cudaStreamSynchronize`, off-CPU. A CPU-hungry JVM client sharing Colab's ~2 vCPUs contends
directly with the CPU engine's scan but barely touches the GPU engine's, so CPU is far more
exposed to whatever else that VM allocation was doing.

Run 2 added `server_seconds` — compute time timed purely server-side around `execute_scan()`,
already embedded in the wire response but never surfaced by the first analysis pass (a real
gap: the field was designed in and then not used). It settles the question: CPU's
`server_seconds` (13.0 ms) tracks its `round_trip` (13.2 ms) almost exactly, so run 2's slowdown
vs the 8 ms in-process baseline is genuine compute-time variance from that VM allocation, not a
measurement artifact. And the **compute-only speedup, 22.3×, lands squarely inside the
independently-measured in-process range (12–25×, §3.3/§3.5)** — strong cross-validation that
nothing in this network harness is biased against CPU; it's the same physics, re-measured
through a different path and landing back where the unrelated, no-network benchmark already
put it.

- **Verdict: PASS**, on both metrics, across both runs — round-trip speedup (37.9×, 17.3×) and
  compute-only speedup (22.3×) all clear the spec's ≳10× bar with room to spare.
- GPU tax_fraction is consistently 12–14% across both runs — repeatable, not noise: once
  compute drops under ~1 ms, a fixed ~90 µs per-request network+framing cost is a real, if
  non-dominant, fraction of it. Doesn't sink the verdict (the win holds well past the tax
  either way), but it's a concrete argument for request pipelining/batching in the Leg 2
  client design once GPU compute gets this fast.
- Side-finding, not yet fixed: the Nagle + delayed-ACK stall this spike hit and fixed
  (`TCP_NODELAY` on the accepted socket, once the response is split across two `send()`
  calls) also exists, unfixed, in production `matrixdbd`'s `server_tcp.hpp`
  (`matrix_serve_conn`, used by both `matrix_serve_tcp` and `matrix_serve_tcp_auth`) — worth
  folding into Leg 1 hardening regardless.
- **Proceed to Leg 1/Leg 2** per `docs/superpowers/specs/2026-06-30-network-gpu-spike-design.md`.

### 3.8 The honest-review pass: extensive process didn't catch what an adversarial audit did

Leg 1 (packaging) landed, and the standing goal shifted to "be as production-ready as a frontier
DB." Before writing more code, we ran the thing this project's own discipline had never actually
run on itself: a from-scratch adversarial audit — four independent passes over the core engine,
the serving/security layer, the test suite, and docs/build hygiene — explicitly told not to be
diplomatic, not to trust "landed" markers, and to re-derive every claim from the code rather than
the register's own account of itself.

**What it found that months of spec → plan → subagent-review → merge had not:**
- **`save_catalog`/`load_catalog` never persisted NULL masks** (DM-3j). Every backup/restore or
  restart silently turned NULL rows into ordinary 0/0.0 — a different, wrong answer for the same
  query, with no error. This had been sitting in "landed, tested, green" code since DM-3j shipped.
- **The wire protocol silently dropped 8 of `MatrixQuery`'s 14 fields.** A networked client using
  BETWEEN, a non-default comparison, typed filter bounds, or cross-column WHERE got a completely
  different query executed server-side, silently. Every one of those features had landed on the
  engine (QRY-3, DM-3j, DM-4) and been declared done — nobody had re-checked the wire format
  against the struct it was supposed to carry as the struct kept growing.
- **`ConcurrentServer` — a real, unit-tested, `ThreadSanitizer`-verified component — was never
  called by the actual daemon.** `matrixdbd` served one connection at a time regardless. A
  validated-in-isolation library function is not the same claim as "the shipped product does this."
- A timing side-channel on the bearer token, a dangling reference in the fix for the item above
  (caught by the fix's OWN new test, not by writing the fix), a copy-paste double-count in tiering
  heat, and a `UINT32_MAX` overflow masked by an accidental downstream safety net.
- Zero dedicated tests on the one hand-rolled lock-free primitive in the codebase (`ring_buffer.hpp`),
  and sanitizers that existed, were genuinely used, and were never actually wired into the CI gate
  that runs on every push.

**All of the above were fixed the same session** (see `PRODUCTION_READINESS.md`'s per-gap notes
dated 2026-07-01 for the mechanics of each fix). What's still open, honestly: the GPU point-op
kernel never received the collision fix the CPU store got (DM-1b) — falsifying this project's own
header-comment claim that the two backends are byte-identical — and it can't be fixed or verified
here; there's no GPU in this sandbox, and `compute_cuda.cuh` has had zero automated execution in CI
for its entire life (QA-6), which is very likely *how* DM-1b went unnoticed this long.

**The lesson, stated plainly because it's uncomfortable:** this project's process — brainstorm →
spec → self-review → plan → subagent-driven implementation → two-stage review → merge — is
genuinely more rigorous than most solo projects ever get, and it still let two silent-wrong-answer
bugs and one silently-half-built feature through, because every one of those reviews checked "does
this increment do what its own spec says" and none of them checked "does the thing three layers
away that's supposed to consume this still agree with it." Depth of process is not a substitute for
periodically looking at the whole system adversarially, from outside the frame of whatever
increment is currently being built. **Schedule the adversarial pass; don't wait for someone to ask
for one.**

---

## 4. Hypotheses we overturned (kept on purpose — the misses are the lessons)

| Believed | Measured | Lesson |
|---|---|---|
| GPU will be faster everywhere | GPU loses 5× on point ops | Match workload to hardware, don't assume |
| "sub-microsecond" = the pipeline | only the *handoff* is; residency is ms | Name what you measure |
| Register blocking (CUB) is the top scan lever | vectorized `uint4` edged it | Measure on the actual chip |
| ~70% per-scan overhead | 4% | Instrument before optimizing |
| Spec's thread-per-query + delta log | replaced by page ownership | Ownership > conflict resolution |
| "Landed + tested" == "works in the shipped product" | `ConcurrentServer` was landed + TSan-verified + never called by `matrixdbd` | Unit-tested-in-isolation ≠ integrated; check the actual call path, not just that a test constructs the component |
| "Byte-identical CPU/GPU store" (compute.hpp's own header claim) | GPU point-op kernel never got the collision fix CPU's did (DM-1b) | An invariant is only as true as its least-recently-audited backend |

---

## 5. Methodology that worked (worth reusing)

- **Measure, then cut.** Every design turn was decided by a benchmark, not a guess.
- **CPU-simulate GPU logic.** `test_scan_coverage.cpp` reproduces the scan kernel's
  *integer index math* on the CPU and asserts exact coverage. It caught a GPU-only
  striding bug **before** spending a Colab run — pure logic is hardware-independent.
- **Host-syntax probe.** A stubbed `cuda_runtime.h` lets `clang` syntax-check the `.cuh`
  on a machine with no nvcc, catching real errors (missing includes, a swallowed class
  decl) before the remote build.
- **Self-contained notebook, generated from source.** `make_notebook.py` embeds the
  real files via `%%writefile`, so the Colab notebook can never drift from the code.
- **Cross-backend oracle.** CPU and GPU must produce identical checksums/results; "it
  works" means the same thing on both.
- **Remote runs are precious** → batch many questions into one run (sweep all sizes,
  all kernel variants, all metrics at once).

---

## 6. Known limits / deferred (none are blockers)

- **Cost-based router — built.** Both engines live in one process; a measured cost model
  places each dataset (point store -> HOST, scan column -> HOST/DEVICE by size) and
  queries run where their data lives. No duplication, no coherence protocol. Unified-memory
  seam present, discrete-only implemented. Open item: one calibration pass on the cost
  constants (the derived ~313 KB crossover vs the ~4-8 MB practical one).
- **HTAP head-of-line blocking — FIXED.** Point ops and scans now run on separate
  queues + threads (GPU: separate CUDA streams). A multi-ms scan no longer stalls point
  ops. Measured on CPU: point-op queue-residency p99 ~1.8 ms with ten 8 ms scans running
  concurrently, vs ~40 ms when they shared one queue (~22×). On GPU the residency is no
  longer scan-bound; what remains (~2.6 ms p99) is the point-op path's own per-batch
  `cudaStreamSynchronize` cost (hypothesis — not yet instrumented), addressable with
  async/double-buffered batches.
- Scans return a **count, not matching rows**; no SUM/MIN/MAX/AVG yet.
- **Full OCC** (TEV lock-bit + read-set validation) — unnecessary while page ownership
  holds; needed only if a page gains multiple concurrent writers.
- Page binning runs on the **host** — folding it into the dual-trigger batcher is free
  (the batcher already touches every query).
- **Hyper-Q multi-stream**, `cudaHostRegister` pinned-DMA — throughput upgrades, not
  needed to prove anything.
- No persistence, no network ingestion — it's an engine, not yet a system.

---

## 6b. Live tiering integration (INT-1) — the brain is now driving

The TierManager/MigrationExecutor/TieredColumn machinery was built and tested across Inc 2/4
but sat **dormant** — nothing in the live engine called it. INT-1 wired it in: the engine now
holds a *catalog* of analytical columns (OP_SCAN targets one by id; id 0 stays the legacy fixed
column, oracle unchanged) and auto-tiers them by access heat under a RAM budget. A 3-column
catalog in a 2-column budget keeps the two hottest in RAM and demotes the coldest to SSD — the
engine holds **more than fits in RAM**, and a scan of the cold column borrows it back to RAM,
returns correct results, and releases it. Proven non-vacuous (disable the rebalance trigger and
the test fails). This makes seed #2 ("resident-first analytics") *partly real*.

**The honest seam (CLOSED by INT-1b):** what INT-1 delivered was *borrow-on-access*, not
*heat-driven residency*. Under a full budget, a column that becomes hot again was re-read from SSD
on every scan — the TierManager wanted to promote it back (its `should_promote` fired) but couldn't,
because promotion only filled *free* HOST space with no swap-on-promote to evict a colder resident.
INT-1b added swap-on-promote: a re-hot column now displaces the lowest-keep_score resident (when
it's >1.5x more valuable and the victim is past min-residency), so "hot columns pinned in RAM" —
the actual win in seed #2 — is now real and live. The lesson repeated Inc 2's: a unit test under
*ample* capacity proved promotion works; only the live integration under *pressure* exposed that
promotion couldn't reclaim occupied space. A second lesson from INT-1b: the re-promotion test first
*failed* because the column wasn't scanned hard enough to clear the COLD→HOST cost-benefit gate —
"re-hot" must mean *worth the SSD→RAM migration*, not merely "accessed again." The economics gate
is correct; the test parameters were wrong. The full RAM↔SSD auto-tiering loop (demote cold +
re-promote hot) now runs in the live CPU engine; VRAM is the remaining tier (needs the GPU).

---

## 7. Disruptive-tech seeds (for the future brainstorm)

Raw ideas the findings suggest. Not committed — just captured while fresh.

1. **HTAP on one box via workload routing.** We empirically showed point-ops (CPU) and
   scans (GPU) want *different hardware*. A DB that routes each query to its winning
   processor — same data, two engines — is the natural product. The hard part (and the
   opportunity) is keeping the CPU KV store and the GPU column in sync cheaply.
2. **"Resident-first" analytics.** The crossover is ~4–8 MB. Anything bigger than CPU
   cache and queried repeatedly *wants* to live in VRAM. A cache/tier manager that
   decides what's resident on the GPU by query pressure (hot columns pinned in VRAM)
   could beat both a pure-CPU DB and a ship-it-every-time GPU DB.
3. **Ownership-as-concurrency, generalized.** Page ownership deleted OCC entirely for
   point ops. How far does "route by owner, never lock" scale — across GPUs? across a
   cluster? A shared-nothing GPU-native store where the *routing* is the concurrency
   control.
4. **The sub-µs ring as a building block.** 64 ns handoff is fast enough to be a
   substrate for things beyond a DB: a low-latency event bus, a feature store for
   inference, a market-data tap. The ingestion layer may be more reusable than the DB.
5. **GPU column engine as a library.** The u32x4 scan + resident column + oracle harness
   is a clean, fast, verifiable columnar-scan primitive. Stripped of the DB framing it's
   a drop-in accelerator for any filter/aggregate workload.

## From engine to product: the CLI

The engine was complete but only reachable from C++ tests. Four increments turned it into a tool you run:

1. **A REPL is just a function over two streams.** `matrix_repl(std::istream&, std::ostream&, CPUMockEngine&)`
   holds all the logic — line loop, dot-commands, SQL router, decoded output — so `test_cli.cpp` drives it
   with `std::istringstream`/`ostringstream` and `matrixdb_cli.cpp` is a 12-line `main`. The product is
   unit-tested end-to-end without a pty, a socket, or a subprocess. The decision that paid off: never put
   logic in `main`.
2. **Decode by meaning, not by storage.** A `COUNT` is always an integer even on an `f64` column; a `SUM` is
   typed; a dictionary code is a string only in a *key* or *projection* position, never as an aggregate
   value. The router carries the parsed query so it decodes each result correctly — the difference between a
   tool and a hex dump.
3. **A REPL must never abort.** The engine's `save_catalog`/`load_catalog` and CSV readers `abort()`/
   `assert()` on bad input — fine for a programmer, fatal for a prompt. The CLI pre-checks every footgun
   (file readability before `.open`/`.save`; a non-empty-catalog guard before `.open`, since `load_catalog`
   wants a fresh engine) and turns every engine error status into one `Error:` line. The bundled
   `examples/tour.sql` crashing at `.open` is exactly what surfaced the last of these.
4. **Honest joins on a flat catalog.** There are no SQL tables, so a join relates two key columns and
   projects one per side (positional left/right). Dictionary-string keys are *rejected*: two dictionaries
   have independent code spaces, so joining their codes is silently wrong — better a clear error than a
   plausible lie.

The lesson across all four: shipping a capability as a *product* is a different engineering problem than
building it — mostly about the boundary (testable seams, typed output, never crashing, honest limits), not
the algorithm.

---

## 8. 2026-12-05 HTAP M1-M4 (CPU-verified; GPU pending hardware)

- **M1 (cut + NULL):** GPU point-op collision-kernel path cut (CPU-only point ops). Device NULL-mask parity added for u32/i64/f64 scalar and grouped reduce paths. CPU-verified by suites; real-GPU verification pending nvcc/Colab (Quadro P2200 present, nvcc missing).
- **M2 (MT + cost):** CPU reduces parallelized (std::thread, `T=min(hardware_concurrency,8)`, `n>=262144` threshold, SIMD-friendly). CostModel made resident-aware with PCIe H2D component (`device_scan_us` / `is_resident_on_device`). Calibration harness in `bench_gpu_roofline --calibrate`. `filter_col` authz fix included. CPU-verified; calibration numbers pending hardware.
- **M3 (gateway):** Router + CUDAGPUEngine wired into `matrixdbd.cpp` under `MATRIX_USE_CUDA` (guarded). `TCP_NODELAY` in `server_tcp.hpp`. Bounded admission cap + drain in concurrent server path; CUDA fallback + pre-auth cap. CPU-verified; host bind/drain and CUDA runtime path untested in this sandbox.
- **M4 (HTAP delta sync):** `ColumnDelta` (U32-only) from `apply_committed_write` (`compute_mock.cpp` / `kv_`) to `TieredColumn`; merged on scan (HOST/DEVICE). Delta cap + fold hardening for DoS/growth bound; `NEEDS_EXCLUSIVE`. Concurrent_server `filter_col` authz regression covered. CPU-verified (`test_htap_sync`, suites). Open: typed/grouped deltas; unbounded growth folded with cap (current cap bounds it); full GPU exec.
- **M1b GPU-verified (2026-12-05, Quadro P2200 CC6.1, nvcc 12.4):** `test_gpu_catalog` ALL PASS (TGC_EXIT:0), `test_gpu_catalog_grouped` ALL PASS (TGCG_EXIT:0) incl. NULL masks U32/I64/F64. Calibration measured: host MT 26.60 GB/s (12 threads, 268MB), GPU resident 157.94 GB/s (79% of 200 GB/s peak), PCIe H2D 9.02 GB/s. Cost model assumed 10/240/12 vs measured 26.6/157.9/9.0 — retune deferred (note only).
- **Open / not claimed:** host bind/drain under real network, cost-model retune to measured calibration, typed/grouped delta coverage, full run_tests timeout/SAN closure.

## 9. 2026-12-05 M5 Step3 HTAP bench (GPU-verified, Quadro P2200 CC6.1)

- **What:** `bench_gpu_roofline.cu --htap-bench` on 256MB U32 (N=67,108,864, 268.4 MB) with 1000 deltas (500 overwrites + 500 appends), exclusion list 500 unique overwritten base indices. Compares 12-thread HOST scan+merge (deterministic chunks, ordered merge, per-element binary-search exclusion) vs DEVICE GPU scan with same exclusion pattern + zero-borrow CPU delta fold (1000 values). GPU timed with CUDA events; host timed with steady_clock.
- **Verified P2200 numbers (nvcc 12.4, `-O3 -std=c++17`):**
  - HOST MT scan+merge (12 threads): **160.195 ms**, **1.68 GB/s**, result 144116249447635072
  - DEVICE GPU + zero-borrow merge: **10.436 ms** (kernel), **25.72 GB/s**, result 144116249447635072
  - Speedup (HOST/DEVICE): **15.35x**
  - Delta fold (CPU, zero-borrow): 2,147,889,359,584 (1000 deltas); correctness: **MATCH**
- **Verification:** `test_gpu_catalog` ALL PASS (TGC_EXIT:0), `test_gpu_catalog_grouped` ALL PASS (TGCG_EXIT:0), `test_gpu_htap_sync` ALL PASS (TGH_EXIT:0). `python3 make_notebook.py` regenerated (262 cells, 101 source files embedded).
- **Note:** HOST path includes per-element binary-search exclusion over 500 indices (realistic merge cost; hurts SIMD/branches), which explains lower GB/s than the pure-scan host baseline (26.6 GB/s in §8). DEVICE applies same exclusion pattern in-kernel; delta fold stays on CPU (zero-borrow, no HOST migrate).

*Living document — append as the engine matures. Numbers are snapshots; the lessons are
the durable part.*

## 10. 2026-12-05 M6 Step3 typed+grouped zero-borrow (GPU-verified, Quadro P2200 CC6.1)

- **What:** U32 grouped zero-borrow done (I64/F64 scalar zero-borrow done Step3-partial; typed grouped ERR-open). Grouped U32 path uses sorted exclusion list on device + CPU delta fold, no HOST migrate/cold_borrows++ on the grouped zero-borrow path.
- **Bench (256MB U32, 64M, 1000 deltas, 500 overwrites+500 appends, excl=500, `--htap-bench`):**
  - BEFORE (M6 Step2, post dirty-tile skip): HOST 10.741 ms 24.99 GB/s, DEVICE 2.169 ms 123.74 GB/s, speedup 4.95x, correctness MATCH.
  - NOW (M6 Step3): HOST 10.538 ms 25.47 GB/s, DEVICE 2.913 ms 92.14 GB/s, speedup 3.62x, correctness MATCH.
  - **Note:** DEVICE dip (grouped excl params + measurement variance, not claimed as improvement). Correctness preserved (MATCH).
- **Verification:** `test_gpu_catalog` ALL PASS (TGC_EXIT:0), `test_gpu_catalog_grouped` ALL PASS (TGCG_EXIT:0), `test_gpu_htap_sync` ALL PASS (TGH_EXIT:0).
- **Correction (2026-12-05, warm-P0 clean, P8/Ollama contention ruled out):** the "NOW" 2.913 ms / 92.14 GB/s / 3.62x above was captured with P8 idle + Ollama `llama-server` x3 contention (not a regression). Clean warm-P0 (3 back-to-back runs, same build `nvcc -O3 -std=c++17 -arch=sm_61 -DMATRIX_USE_CUDA bench_gpu_roofline.cu -o bench_gpu_roofline`): Run1 HOST 9.082 ms / 29.56 GB/s vs DEVICE 2.064 ms / 130.04 GB/s = 4.40x; Run2 HOST 9.101 ms / 29.50 GB/s vs DEVICE 1.946 ms / 137.93 GB/s = 4.68x; Run3 HOST 9.100 ms / 29.50 GB/s vs DEVICE 1.745 ms / 153.87 GB/s = 5.22x (97.4% of 157.94 GB/s ceiling, <3% HTAP overhead, MATCH). Warm-up fix applied in `--htap-bench` (2 untimed full e2e device iterations + 1 untimed host pass) to avoid P8->P0 ramp distortion.
- **Open:** typed grouped ERR-open; host bind/drain; close run_tests timeout/SAN.

## 11. 2026-12-05 M7 Step2 DuckDB vs MatrixDB HTAP (GPU-verified, Quadro P2200 CC6.1)

- **What:** Head-to-head benchmark (`bench_vs_duckdb.py` + `bench_htap_duckdb.cu`) of MatrixDB (GPU-resident, zero-borrow HTAP delta merge) vs DuckDB 2.0.1 in-memory (threads=12) on the same 64M-row U32 workload. 3 workloads: W1 read-only scan (`SUM/COUNT WHERE val > THRESH`), W2 live HTAP (1000 mutations: 500 overwrites + 500 appends, then fresh scan; reports write + scan + total), W3 live HTAP grouped (1000 mutations, `SUM(val) GROUP BY gkey` over 64 groups, zero-borrow). 2 warmups, median/p99 over 10 runs. Parity = exact numeric match.
- **Hardware / config:** ThinkStation P330, 12-thread CPU, Quadro P2200 (CC 6.1), nvcc 12.4, DuckDB 2.0.1 in-memory `threads=12`, N=64M `U32` (256 MB value column + 256 MB `gkey` for GROUP BY), deltas 1000 (500+500). P0 clocks.
- **Results (median / p99, ms; scan GB/s = value bytes scanned):**

| Workload | DuckDB write | MatrixDB write | DuckDB scan (GB/s) | MatrixDB scan (GB/s) | DuckDB total | MatrixDB total | Speedup (total) |
|---|---:|---:|---:|---:|---:|---:|---:|
| W1 RO scan | — | — | 81.203 / 82.523 (3.15) | 3.090 / 3.114 (82.85) | 81.203 / 82.523 | 3.090 / 3.114 | **26.28x** |
| W2 HTAP write+scan | 13.788 / 20.932 | 0.020 / 0.020 (write 689.40x) | 82.270 / 84.611 (3.11) | 2.994 / 3.002 (85.50, scan 27.48x) | 95.985 / 103.115 | 3.014 / 3.022 | **31.85x** |
| W3 HTAP GROUP BY | 18.363 / 21.138 | 0.019 / 0.110 (write 966.47x) | 85.269 / 86.626 (6.00, 2-col) | 5.319 / 7.200 (96.26, scan 16.03x) | 103.247 / 106.458 | 5.338 / 7.219 | **19.34x** |

- **Parity (exact):** W1 sum=103079217135330829 cnt=32000000; W2 sum=103080032118792597 cnt=32000253; W3 group_total=137440040407833434 (64 groups). All PASS.
- **Zero-borrow confirmed:** `zero_borrow=true`, `cold_borrows=0`, `host_migrate=false`, `base_on_device=true` (live deltas merged on scan without HOST migrate).
- **Repro:**
  ```sh
  python3 -m venv /tmp/opencode/m7venv && /tmp/opencode/m7venv/bin/pip install duckdb
  nvcc -O3 -std=c++17 -arch=sm_61 -DMATRIX_USE_CUDA bench_htap_duckdb.cu -o /tmp/opencode/bench_htap_duckdb
  python3 bench_vs_duckdb.py                # full 64M, 2 warmups, 10 runs
  python3 bench_vs_duckdb.py --smoke        # 1M quick sanity
  ```
- **Caveats:** resident VRAM (data pre-loaded on device; not an end-to-end ingest-to-query claim), U32 scope only (I64/F64 scalar zero-borrow done, typed grouped ERR-open per M6), DuckDB in-memory warm threads=12 (fair warm comparison), P0 clocks, single-card P2200. Speedup reflects GPU-resident scan + zero-borrow delta merge vs DuckDB's CPU scan; not a general SQL/transaction claim.

## 12. 2026-12-05 M8 Step3 hybrid GPU vector + live metadata (GPU-verified, Quadro P2200 CC6.1)

- **What:** Hybrid GPU vector top-K over a float32 vector column joined with a live (delta-mutated) U32 metadata column. Vector scoring is dot-product (K=10); metadata predicate (none / LE49 / EQ5) filters candidates. GPU path keeps vectors + metadata resident (pinned DEVICE) and merges live deltas with zero borrow; CPU path is the oracle. Three selectivities: 100% (no filter), 50% (LE49), 10% (EQ5).
- **Bench (1M x 128 f32 = 512 MB vector + 1M U32 = 4 MB metadata; 1000 deltas rows 0..999, K=10, 2 warmups, median/p99 x10, `bench_vector_htap.cu`):**

| Selectivity | CPU med/p99 (ms) | CPU GB/s | GPU med/p99 (ms) | GPU GB/s | Speedup | MATCH |
|---|---:|---:|---:|---:|---:|---:|
| 100% (no filter) | 638.086 / 655.078 | 0.80 | 39.815 / 42.194 | 12.86 | 16.03x | YES |
| 50% (LE49) | 627.857 / 643.269 | 0.82 | 16.401 / 18.354 | 31.22 | 38.28x | YES |
| 10% (EQ5) | 620.340 / 627.627 | 0.83 | 2.864 / 3.546 | 178.77 | 216.59x | YES |

- **Zero-borrow:** cold_borrows unchanged per path (12→12 / 24→24 / 36→36); GPU top-K runs over pinned vector + metadata with no HOST migrate. Exact match GPU==CPU on all three selectivities (MATCH YES).
- **Repro:**
  ```sh
  nvcc -O3 -std=c++17 -arch=sm_61 -DMATRIX_USE_CUDA bench_vector_htap.cu -o /tmp/bvht && /tmp/bvht
  nvcc -O3 -std=c++17 -arch=sm_61 -DMATRIX_USE_CUDA test_gpu_vector_htap.cu -o /tmp/tvht && /tmp/tvht
  ```
- **Caveats:** (1) 1000-overwrite deviation — all 1000 deltas overwrite rows 0..999 (no vector append API exists; scalar append/OOB path proven in M5), unlike M6/M7 (500 overwrites + 500 appends). (2) Resident VRAM (vector+metadata pre-pinned; not an end-to-end ingest-to-query claim). (3) U32 metadata filter only; vector float32; dot-product scoring; K=10. (4) CPU borrow is counted separately from the GPU zero-borrow check (cold_borrows delta measured across the GPU path). (5) P0 warmed (2 untimed warmups); single-card P2200 CC6.1, nvcc 12.4.

---

## 13. 2026-12-05 Colab 3-GPU scaling (T4 + L4 verified)

- **What:** Cross-GPU scaling of the M7 DuckDB head-to-head and the M8 hybrid vector top-K, reproduced on Colab T4 and L4 per the portable-arch harness (`MATRIXDB_SM` / nvidia-smi auto-detect). All results exact-match (PARITY PASS / MATCH) with zero-borrow (`cold_borrows=0`, no HOST migrate). Numbers below are the verified Colab figures; P2200 column is the local baseline from §11/§12.
- **Hardware:**

| GPU | VRAM | CC | nvcc | host nproc | DuckDB | DuckDB threads |
|---|---|---|---|---:|---|---:|
| Quadro P2200 (local) | — | 6.1 | 12.4 | 12 | 2.0.1 | 12 |
| Tesla T4 (Colab) | 15360 MiB | 7.5 | 13.0 | 2 | 1.3.2 | 12 (harness PRAGMA, oversubscribed) |
| NVIDIA L4 (Colab) | 23034 MiB | 8.9 | 13.0 | 12 | 1.3.2 | 12 |

- **M7 (64M U32, 256 MB value + 256 MB gkey, 1000 deltas 500+500, 2 warmups, median/p99 x10, exact parity, zero_borrow=true, cold_borrows=0):** W1 = read-only scan; W2 = live HTAP (write + scan); W3 = live HTAP GROUP BY (64 groups). MatrixDB write/scan/total in ms; effective scan GB/s = value bytes (256 MB W1/W2, 512 MB W3) / scan ms. Speedup = DuckDB total / MatrixDB total (median).

| GPU | Workload | MDB write (med/p99) | MDB scan (med/p99, GB/s) | MDB total (med/p99) | DuckDB total (med/p99) | Speedup |
|---|---|---:|---:|---:|---:|---:|
| P2200 | W1 | — | 3.090 / 3.114 (82.85) | 3.090 / 3.114 | 81.203 / 82.523 | 26.28x |
| P2200 | W2 | 0.020 / 0.020 (689.40x) | 2.994 / 3.002 (85.50) | 3.014 / 3.022 | 95.985 / 103.115 | 31.85x |
| P2200 | W3 | 0.019 / 0.110 (966.47x) | 5.319 / 7.200 (96.26) | 5.338 / 7.219 | 103.247 / 106.458 | 19.34x |
| T4 | W1 | — | 3.172 / 3.187 (80.71) | 3.172 / 3.187 | 862.477 / 1529.520 | 271.87x |
| T4 | W2 | 0.019 / 0.025 (11944x) | 3.054 / 3.159 (83.82) | 3.076 / 3.178 | 1126.910 / 1875.746 | 366.35x |
| T4 | W3 | 0.019 / 0.040 (11991x) | 2.669 / 2.676 (191.83) | 2.689 / 2.715 | 1517.341 / 2591.356 | 564.22x |
| L4 | W1 | — | 1.645 / 1.659 (155.62) | 1.645 / 1.659 | 155.796 / 160.021 | 94.69x |
| L4 | W2 | 0.019 / 0.028 (2588x) | 1.630 / 1.645 (157.06) | 1.649 / 1.666 | 208.804 / 215.340 | 126.62x |
| L4 | W3 | 0.019 / 0.025 (2779x) | 2.007 / 2.027 (255.11) | 2.025 / 2.047 | 303.909 / 307.888 | 150.08x |

  Write-speedup in parentheses for W2/W3 is MatrixDB write vs DuckDB write (median). Parity exact all: W1 sum=103079217135330829 cnt=32000000; W2 sum=103080032118792597 cnt=32000253; W3 group_total=137440040407833434 (64 groups).

- **M8 (1M x 128 f32 = 512 MB vector + 1M U32 = 4 MB metadata, 1000 in-range overwrites rows 0..999, K=10, 2 warmups, median/p99 x10, exact GPU==CPU match, zero-borrow cold_borrows unchanged):** selectivity 100% (no filter), 50% (LE49), 10% (EQ5). GB/s = 512 MB / ms.

| GPU | Selectivity | CPU med/p99 (ms) (GB/s) | GPU med/p99 (ms) (GB/s) | Speedup |
|---|---|---:|---:|---:|
| P2200 | 100% | 638.086 / 655.078 (0.80) | 39.815 / 42.194 (12.86) | 16.03x |
| P2200 | 50% | 627.857 / 643.269 (0.82) | 16.401 / 18.354 (31.22) | 38.28x |
| P2200 | 10% | 620.340 / 627.627 (0.83) | 2.864 / 3.546 (178.77) | 216.59x |
| T4 | 100% | 934.183 / 1169.680 (0.55) | 25.454 / 31.430 (20.11) | 36.70x |
| T4 | 50% | 888.973 / 1098.748 (0.58) | 18.422 / 20.552 (27.79) | 48.26x |
| T4 | 10% | 834.557 / 864.245 (0.61) | 2.630 / 3.416 (194.71) | 317.38x |
| L4 | 100% | 851.224 / 855.939 (0.60) | 13.706 / 13.982 (37.36) | 62.11x |
| L4 | 50% | 843.310 / 847.198 (0.61) | 7.805 / 8.128 (65.60) | 108.05x |
| L4 | 10% | 830.865 / 838.786 (0.62) | 1.640 / 2.327 (312.17) | 506.58x |

- **nproc note:** DuckDB baselines are NOT cross-comparable across GPUs — host nproc differs (P2200 12, T4 2, L4 12) and the T4 harness oversubscribes DuckDB to 12 threads on 2 cores. GPU medians (scan ms / effective GB/s) are the portable row; speedups mix a GPU-resident engine against a CPU baseline whose quality varies by host. Treat cross-GPU speedup deltas as host-dependent, not device-dependent.
- **Caveats (unchanged from §11/§12):** resident VRAM (data pre-loaded; not an end-to-end ingest-to-query claim); U32 scope for M7 (I64/F64 scalar zero-borrow done, typed grouped ERR-open per M6); M8 U32 metadata + float32 vector, dot-product, K=10, 1000 in-range overwrites (no vector append API); DuckDB in-memory warm; P0 warmed (M8 warmup iters; M6 92.14 P8 contention debunked); exact parity/PASS all; zero-borrow true, cold_borrows 0.
- **Repro (Colab):** `SM=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '.')` (=75 on T4, =89 on L4); `git clone https://github.com/garikipatisai-code/matrixdb.git`; `pip install -q duckdb`; `nvcc -O3 -std=c++17 -arch=sm_${SM} -DMATRIX_USE_CUDA bench_htap_duckdb.cu -o /tmp/opencode/bench_htap_duckdb`; `python3 bench_vs_duckdb.py`; `nvcc -O3 -std=c++17 -arch=sm_${SM} -DMATRIX_USE_CUDA bench_vector_htap.cu -o /tmp/bvht`; `/tmp/bvht`. Same flow on L4 (SM=89).

---

## 14. 2026-12-05 M10 Step3.1 enterprise (GPU-verified, Quadro P2200 CC6.1)

- **What:** M10 enterprise on P2200 1M x128 f32 (512 MB vector + 4 MB U32 meta, 1000 deltas, K=10, 2 warmups, median/p99 x10): FP32 baseline re-run + FP16 (M10-BENCH-FP16) + INT8 (M10-BENCH-INT8) + multi-col AND (M10-BENCH-AND). Zero-borrow borrows unchanged on GPU path. Commits 6912ccb (Step1 FP16/INT8 stubs + DictString + multi-AND fuse), e17bc5d (Step2 parity FP16/INT8/AND/ACL), a6d1f69 (Step3.1 P2200 1M bench green); prior eb1dd41.
- **HW:** Quadro P2200 CC6.1 5 GB sm_61, nvcc 12.4, mem pre-run 2462/5120 MiB.
- **FP32:** 100% cpu 646.997/682.630 (0.79) gpu 38.428/40.210 (13.32) 16.84x MATCH YES 12->12; 50% 655.111/668.927 (0.78) / 16.134/18.627 (31.73) 40.60x YES 24->24; 10% 663.012/670.647 (0.77) / 2.852/3.553 (179.50) 232.45x YES 36->36.
- **FP16:** med=48.464 p99=50.131 GB/s=5.36 recall=1.00 MATCH=YES borrows=36->36.
- **INT8:** med=49.059 p99=50.036 GB/s=2.69 borrows=36->36 (NO recall/MATCH printed — gap).
- **AND:** cpu=0.559 gpu med=0.607 p99=0.610 n=10 borrows=36->36 (NO MATCH printed — gap).
- **Gates (exit 0):** /tmp/tm10 ALL M10 ENTERPRISE PASS (M10-FP16 MATCH, M10-INT8 recall=1.000000, M10-AND-CPU MATCH n=5, M10-AND MATCH n=5, M10-ACL-REVOKE OK r0 absent, M10-ACL-PROMOTE OK r1 present); /tmp/tght ALL M5 STEP2 GPU HTAP SYNC TESTS PASSED (+8 reg); /tmp/tvht ALL M8 STEP2 VECTOR HTAP TESTS PASSED; BUILD_EXIT 0 (sm_61); BENCH_EXIT 0.
- **L4-blocked:** 10M x128 (FP16 2.56 GB / INT8 1.28 GB) NOT RUN — colab-mcp code/run tools removed from catalog; sub-5 ms claim UNVERIFIED. No L4 numbers invented.
- **Debts (code PASS-with-debt + security PASS-with-debt):** DictString dead stub tiered_column.hpp:409-428; m10_eval_and dead :969 (AND via excl+single-predicate); quant wrappers ignore mask :1138/:1172/:1156/:1190 + temp-buffer 2-pass not fused; mand tie-break/unsorted; tautological AND-CPU; vacuous borrows FP16/INT8/AND; INT8/AND MATCH print gaps; VectorColumn quant lifecycle leak; int total overflow guard 10M; col<M assert; size_t N/D; dict cap; sorted-excl assert.
- **Caveats:** resident VRAM (pre-pinned, not end-to-end ingest); U32 meta filter + float32 vector; 1000 in-range overwrites (no vector append API); P0 warmed; single-card P2200 CC6.1. Canonical numbers: docs/METRICS_LEDGER.md §M10-P2200-1M.

## 15. 2026-12-05 M10.1 debt-clear enterprise (GPU-verified, Quadro P2200 CC6.1)

- **What:** M10.1 clears every M10 critic debt (§14) on P2200 1M x128 f32 (512 MB vector + 4 MB U32 meta, 1000 live mutations, K=10, 2 warmups, median/p99 x10): 1-pass fused FP16/INT8/M-AND kernels (no temp buffer, mask+AND before load), DictString wired, m10_eval_and live, non-vacuous borrows, MATCH+recall on every branch. Commit fcbe84c (T1–T4); prior fef401a.
- **HW:** Quadro P2200 CC6.1 5 GB sm_61, nvcc 12.4; bench pre-util 20%, 12 MATCH=YES.
- **Legacy FP32:** 100% 41.045/41.683 (12.47) 15.84x 12->12; 50% 16.059/17.594 (31.88) 39.71x 24->24; 10% 2.801/2.978 (182.78) 222.39x 36->36.
- **FP16:** 100% 23.517/24.068 (10.89) recall=1.00 MATCH skipped=0 leak=0; 50% 8.115/8.170 (31.55) skipped=499000 leak=0; 10% 2.556/2.566 (100.16) skipped=899000 leak=0.
- **INT8:** 100% 21.294/22.349 (6.01) recall=1.00 MATCH; 50% 7.781/7.842 (16.40); 10% 2.518/2.536 (50.75).
- **Fused-FP32F (100/50/10%):** 36.440 / 8.202 / 2.458.
- **AND (1M, sel~10%):** AND-FP32 3.343/3.443 MATCH recall=1.00; AND-FP16 3.092/3.112 MATCH recall=1.00 skipped=899667 leak=0; AND-INT8 3.060/3.067 MATCH recall=1.00 skipped=899667 leak=0.
- **ORDER BY top-K:** unfilt=YES sel10=NO and=YES.
- **Multi-run:** r6/r7/r9/r10/r11 confirm FP16<legacyFP32 and INT8<FP16 at 100/50/10%; r8 under neighbor load (live eval PID + 2.4 GB, pre-util high) flipped 100% — contention exhibit, not cherry-picked. Fused-family: INT8<FP16 8/8; FP16<FP32F at 100% + AND, tie 50% (±1%), −6% at 10% (fixed-cost floor; L4 clean-room re-resolves).
- **Gates (exit 0):** /tmp/tm10 ALL M10 ENTERPRISE PASS (FP16 MATCH skipped=0/999 FILT leak=0; INT8 recall=1.00 MATCH skipped=0/999 leak=0; AND-CPU indep-vs-mand n=5 skipped=416 leak=0; AND/MAND exact n=5; AND-FP16 exact n=5; AND-INT8 recall=1.00 asserted>=0.90; ACL revoke absent/promote present dirty=1 leak=0); /tmp/tght ALL M5 STEP2 +8 PASS; /tmp/tvht ALL M8 STEP2 PASS.
- **Debts closed:** temp-buffer dequant gone (1-pass fused fp16/int8/mand, mask+AND before load); quant lifecycle frees+branches; DictString intern→append_bytes live in test+bench; m10_eval_and live + GPU/CPU col guards; mand tie-break/sort/size_t + independent brute oracle; vacuous borrows→measured skipped/leak (only live check = FP32-legacy eng.stats :73); INT8/AND MATCH+recall asserts (recall>=0.90 restored post-scale-fix; AND-INT8 0.50→1.00 was scale-inversion artifact); _devfilt upload-free overloads + timed kernel+sync-only; match_topk unified; no-truncate verdicts.
- **Remaining hardening (security review, non-blocking):** size_t mand/int8 sigs; CUDA_CHECK on M10 mallocs; dict 1M cap/checked cast; DevicePtr wrapper. L4 10M queued (needs Colab).
- **Critics:** code CLOSE (fix batch); security PASS-with-debt (0 traced exploits).
- **Caveats:** shared-GPU variance (r8 contention); fused-10% floor; AND-INT8 0.50→1.00 bug artifact; resident VRAM; 1000 in-range mutations; single-card P2200. L4 10M UNVERIFIED — no L4 numbers invented. Canonical: docs/METRICS_LEDGER.md §M10.1-P2200-1M.

## 16. 2026-12-05 M11 WAL + freeze-swap compactor (GPU-verified, Quadro P2200 CC6.1)

- **What:** Durable HTAP — an fsync'd write-ahead log (LSN-ordered replay, torn-tail truncate) plus a freeze-swap compactor that folds the active delta into the base via a CUDA scatter with zero base borrow. Reuses `cold_store.hpp` core (CRC32, SyncPolicy, fsync, truncate, front-to-back replay) by pointer; no new streams. Commits 89e7567 (T1 WAL crash-safe), b196c56 (T2 async compactor freeze-swap+scatter), 2f42d01 (T3 crash-recovery + stress), 9b4f737 (stress bound 4×threshold, contention spike 5951 observed); prior 78b01e7. (§15 = M10.1.)
- **HW/config:** Quadro P2200 CC6.1 5 GB sm_61, nvcc 12.4; 64M U32 `SCAN_N=67,108,864` (256 MB), 1M×128 FP16 vectors (512 MB), 50k live mutations, 10 windows (5k each); bench pre-util 8%, 20 MATCH=YES.
- **Tests (exit 0):** `/tmp/tm11` ALL M11 WAL COMPACTION PASS — torn-tail 5k (replayed=5000 truncated=13 oracle match); compaction 10k LWW (applied 9514 deltas0 tier DEVICE); stress 50k (maxdelta=2151 checkpoint=50000 final_match; maxdelta across runs 1513–5951, bound 8000 = 4×threshold); MERGE-VIEW MATCH sampled=391; regressions tght +8 / tvht / tm10 ALL PASS.
- **T1/T2 harnesses:** `/tmp/t1wal` PASS replayed=5000 truncated=27 checkpoint_ok (RED baseline replayed=2500 / truncated=90027); `/tmp/tm11t2` PASS applied=9514 oracle_match borrows=0.
- **Bench (exit 0):** WAL SYNC **581,192 ops/s** (50k, 86.0 ms); GROUP **2,369,792 ops/s** (50k, 21.1 ms); REPLAY **22.5 ms** replayed=50000 (/tmp likely tmpfs — caveat).
- **OFF (deltas ramp 5000→50000):** SCAN w0 **24.365 → w9 19.843 ms**; VEC **32.226 → 26.102 ms** MATCH=YES; final deltas=50000.
- **ON:** SCAN **3.209/2.713/2.661/2.658/2.663/2.949/2.691/2.704/2.670/2.689 ms** flat; VEC **25.5–28.1 ms** MATCH=YES; WRITE-ON per-window **6.987/5.006/6.091/5.171/3.960/4.871/5.649/5.590/5.605/5.590 ms** per 5k (gated window pacing, not free-run); LEAK-ON quiescent=YES leak=0 n=67108864; finals deltas=0 checkpoint=50000 borrows=0 maxdelta=0.
- **The lesson — bounded deltas beat raw scan speed:** with the compactor OFF the scan degrades as deltas pile up (24.4→19.8 ms, 50k deltas) and the final state carries 50000 un-folded deltas; with it ON the scan is flat (~2.66 ms) and deltas are bounded to 0 (checkpoint=50000, borrows=0, maxdelta=0). Durable HTAP is not "write fast" — it is "keep the read path flat while writes land durably," proven by the freeze-swap fold leaving the base zero-borrow.
- **Hardening (recorded):** WAL mutex + fflush + checked writes + atomic mkstemp + rename + dir-fsync, magic verify, pending CRC; compactor OOB nrows filter + hold-checkpoint + re-inject return checks, error-path flight re-inject, tile-cap realloc, commit-before-truncate, n==0 guard; witnesses fail-loud atomics + merge-equality + tile asserts + quiescent leak.
- **Critics:** code PARTIAL (all listed remainders then fixed; final tm11 + bench green); security PASS-with-debt (F1/F3 fixed in batch; F2 recorded debt; F1 re-check done).
- **Remaining debt:** engine fallback `clear_deltas` at `compute_mock.cpp:3115` (F2, needs own spec); bench window pacing is not free-run throughput; no TSan; L4 10M queued (Colab tools absent).
- **Caveats:** REPLAY 22.5 ms on /tmp likely tmpfs (not disk-representative); WRITE-ON per-window is gated window pacing, not free-run rate; bench pre-util 8%; resident VRAM (pre-pinned); 50k in-range mutations; single-card P2200 CC6.1. L4 10M UNVERIFIED — no L4 numbers invented. Canonical: docs/METRICS_LEDGER.md §M11-WAL-P2200-64M.

## 17. 2026-12-05 M12 HTTP + Python SDK E2E (GPU-verified, Quadro P2200 CC6.1)

- **What:** End-to-end over HTTP driven by the Python SDK — load → vector search → aggregate → upsert → WAL restart. P2200 CC6.1 sm_61, 100k×128 fp16 vectors, 3-column AND filter (tenant eq acme + acl eq public + price le 500), WAL restart. Commit d15dbbc (Step1); SDK/E2E fixes pending commit. (§15 = M10.1, §16 = M11.)
- **E2E (PASS, final hardened run; earlier run in range):** LOAD rows=100000 time=0.437–0.440s 116.3–117.2 MB/s; SEARCH gpu_ms=2.40–2.41 top1=5 oracle=5 (fp16, tenant eq acme + acl eq public + price le 500); UPSERT revoked row5 top1 5->47434 (oracle3=47434); AGG groups={globex:7120738, acme:42875375} scalar=49996113; RESTART_OK; MALFORMED_OK; T3_E2E_OK; SEC_OK {F1:400,F2:400,F6_load:200,F6_search:200,health_final:200}.
- **Earlier probes (same tree):** HEALTH_OK (6/6 incl 400/404/405/413); LOAD_OK rows=512 cold=0; SEARCH_OK fp32/fp16/int8 top1=101 overlap 5/5 cold=0; AGG_OK/UPSERT_OK/RESTART_OK (sum 130816→131588 le500=125250 groups [43605,43776,43435]).
- **API latency:** server-side GPU kernel latency gpu_ms=2.40–2.41 ms; client wall not separately instrumented — HTTP round-trip measured as load throughput + E2E total.
- **Regressions:** C++/CUDA suites re-run in M12 gate (no numbers claimed).
- **Caveats:** 100k rows; fp16 E2E search; P2200 CC6.1 sm_61 single-card; server-side gpu_ms is GPU kernel latency, not HTTP round-trip; WAL replay restart; scope u32/dict filters, same-column WHERE. Canonical: docs/METRICS_LEDGER.md §M12-HTTP-E2E.
- **Security probe:** SEC_OK F1/F2/F6 (F1 overflow + F2 traversal + F5 reload + F6 quant FIXED, probe-verified).
- **Hardening debt (recorded):** torn-tail auto-repair (needs WAL API); restart requires base re-load (catalog/base not persisted); unbounded WAL growth (no truncate); F3 no auth/Origin on loopback; F4 worker/body resource debt (being fixed: detached workers + caps); CPU build load_raw guarded 501; cosine unsupported for quantized; i64/f64 aggregate rejected; group_by dict-only; k≤32. torn-tail repair + catalog persistence queued.

## 18. 2026-12-05 M13 final 1M head-to-head (GPU-verified, Quadro P2200 CC6.1)

- **What:** Final 1M (N=1000000 dim=128 K=10 muts=1000, fp16, threads=12, WAL=True, sel 0.1028 = 102792/1000000, 2 warmups, median/p99 x10) on P2200 CC6.1; exit 0, git=b36e52b, duckdb=2.0.1 qdrant_client=1.20.0, bin sha b6c8174ca094c25c, tenant dict ['globex','acme'], top2_pre=[5,956147]. (§15 M10.1 / §16 M11 / §17 M12.)
- **P1 mutations (1k, client API):** MatrixDB 506.368 / 521.078 ms; Qdrant 12.053 / 13.440 ms; DuckDB 595.220 / 623.400 ms. (Transports differ: MDB 2xHTTP/row, Qdrant 1 in-process call/row, DuckDB 1 txn — do NOT headline as engine win.)
- **P2 AND top-K (sel 0.1028):** MatrixDB 5.971 / 7.669 ms recall 1.00; Qdrant 20795.321 / 21710.505 ms recall 1.00; DuckDB 60.501 / 67.961 ms recall 1.00.
- **P3 GROUP BY:** MatrixDB unfiltered 1.411 / 2.224 ms; Qdrant N/A (not zero); DuckDB filtered 4.861 / 5.829 ms, unfiltered 4.732 / 5.688 ms. Parity all True.
- **Caveats:** Qdrant in-process `:memory:` (transport favors Qdrant) + payload indexes (KEYWORD/KEYWORD/INTEGER) + DOT + default HNSW + 17-21s filtered scan = honest local-mode cost; DuckDB brute-force scan (no vector index); MatrixDB gpu_ms internal vs HTTP wall — wall reported (handicaps MDB); P3 asymmetry (MDB unfiltered only, M12 where==agg-col limit) vs DuckDB filtered+unfiltered; fp16 quant disclosed, recall 1.00 exact; nproc=12, P2200 CC6.1.
- **Micro/critics:** S1/S2 micro (M11 rig): WAL GROUP 2.43M / SYNC 1.40M ops/s, replay 22.5ms (tmpfs). SMOKE (100k, exit 0): recall 1.00x3, P3 parity True, SMOKE_OK. Fairness PASS-with-debt (no strawman; disclosures applied); security PASS-with-debt (D1 mkdtemp outdir + sha print; D2 pinned checkout/pins; no traced remote path). Prior b36e52b; this step pending.

## 19. 2026-12-05 M13.1 even-ground 1M head-to-head (GPU-verified, hardened, Quadro P2200 CC6.1)

- **What (FINAL, hardened):** Even-ground 1M (1M×128, K=10, 2 warmups, median/p99 ×10, sel 0.1028, recall@10 1.00 ×4) on P2200 sm_61; git=ba99b06 (bin ad9a7060), lib rebuilt from ba99b06+tree (hardened), duckdb 2.0.1, qdrant 1.20.0, quant fp16, threads=12, WAL=True, nproc=12. Exit 0, no cherry-pick. Extends §18 M13.
- **P1 mutations (1k, write, client API):** MDB-embedded 18.040/18.823; MDB-http 6.264/6.574; Qdrant 9.933/10.435; DuckDB 544.102/550.694 ms.
- **P2 AND top-K (sel 0.1028):** MDB-embedded 5.164/6.235; MDB-http 5.723/7.548; Qdrant 17038.456/17535.282; DuckDB 48.001/48.164 ms (recall@10 1.00 ×4).
- **P3 GROUP BY (unfiltered):** MDB-embedded 2.191/2.586; MDB-http 1.281/1.293; Qdrant N/A; DuckDB filtered 4.499/4.546 + unfiltered 4.357/4.449 ms. Parity all True.
- **Evidence:** SMOKE2/EMB_OK/bisect verdicts; keep-alive KA_OK; batch 1000/3.585ms atomic; SEC_OK + SEC2_OK. Code CLOSE (fix batch verified). Security PASS-with-debt → CLOSE on H1-H3+L1-L2.
- **Debt:** resolved H1-H3+L1-L2. Remaining OPEN: F2 engine fallback (needs own spec); F3 dir-fsync best-effort; Colab L4 rerun queued.
- **Caveats:** P1 transports differ (embedded per-mutation loop vs HTTP single GROUP_COMMIT batch vs Qdrant in-process vs DuckDB 1 txn — client API cost, not engine race); HTTP wall-clock includes JSON (handicaps MDB-http); fp16 disclosed; DuckDB brute-force, no index; Qdrant `:memory:` local; P3 MDB unfiltered-only (M12 where==agg-col); fused-family 10% floor (M10.1, L4 will re-resolve); runs=10, warmup=2, nproc=12; no cherry-pick (full logs).
- **Status:** M13.1 VERIFIED (hardened). M10-M13 locked; Colab L4 rerun queued. Canonical: docs/METRICS_LEDGER.md §M13.1-EVEN-GROUND-1M.

## 20. 2026-12-06 M14 L4 kill-shot + SIFT-tiled monster (GPU-verified, NVIDIA L4 CC8.9)

- **What:** Colab L4 run (free tier) of the 4-column kill-shot (1M) and a real-data monster sweep (10M/20M) on tiled SIFT1M. Hardware (verbatim): NVIDIA L4, 23034 MiB, compute 8.9; nvcc 13.0 (V13.0.88); nproc 12; 52 GiB RAM. Monster at git 793c010; 1M kill-shot at git aaf1af5 (bin sha 26c5a4dd). All runs exit 0; SPEC tables verified (GB_ALL_OK, match=True ×4). (§19 = M13.1.)
- **Dataset:** real SIFT1M from `ann-benchmarks.com/sift-128-euclidean.hdf5` (train 1,000,000×128 f32; HF mirror 401, texmex 404 → ann-benchmarks used; 525 MB). Tiled to N with per-tile `0.01*tile*randn` jitter + renorm; `tenant=(i+tile)%4` [acme,globex,initech,umbrella]; `acl` independent `rng(seed+777)` 50/50 [public,private]; `price=(i*7919+tile*131)%1000`. Filter `tenant='acme' AND acl='public' AND price<=800`; measured selectivity 0.1005 (10M), 0.1005 (20M). 10,000 live mutations incl top-1 revoke; ground truth chunked numpy matvec post-mutation.
- **1M 4-column kill-shot (fp16, sel 0.1028, 2 warmup, median/p99 ×10, wall ms):** P1 mutations — MDB-embedded 4965.944/5080.620 (per-mutation loop, client-API cost), MDB-http 15.281/16.080 (single `upsert_batch`), Qdrant 14.706/14.776, DuckDB 845.057/866.402. P2 AND top-K — MDB-embedded 1.447/1.462 r1.00, MDB-http 1.894/1.929 r1.00, Qdrant 19380.670/19568.023 r1.00, DuckDB 54.685/58.579 r1.00. P3 GROUP BY — MDB-embedded 2.177/2.211 (unfiltered, exact), MDB-http 2.617/2.656 (unfiltered, exact), Qdrant N/A, DuckDB filtered 7.030/7.643 + unfiltered 6.500/6.674. Parity all True; cold_borrows=0.
- **Monster 10M fp16:** load 19.9 s; search wall 6.197/6.229 (gpu_ms 5.196); post-live 5.910/21.095; upsert 10k 16.566 ms; recall@10 1.00; borrows 0; GROUP BY 37.352/37.587 exact. Resident 2.56 GB ⇒ 413 GB/s resident-equiv (≈41.5 GB/s read-effective at 10.06% rows read, predicate short-circuit).
- **Monster 10M int8:** load 20.0 s; 4.791/4.820 (gpu 3.842); post 4.61/18.64; upsert 15.7 ms; recall 1.00; GB 37.820/38.073 exact. 1.28 GB ⇒ 267 GB/s resident-equiv (≈26.9 read-eff). **20M fp16:** load 39.2 s; 10.525/10.610 (gpu 9.603); post 10.48/24.93; upsert 15.3 ms; recall 1.00; GB 75.960/76.504 exact. 5.12 GB ⇒ 486 GB/s resident-equiv (≈48.9 read-eff). **20M int8:** load 39.8 s; 7.934/8.400 (gpu 7.285); post 7.74/22.68; upsert 15.9 ms; recall 1.00; GB 77.070/77.972 exact. 2.56 GB ⇒ 323 GB/s resident-equiv (≈32.5 read-eff). All four: recall@10 1.00, cold_borrows 0.
- **DuckDB same L4 (10M only, threads=12, guard rows>10M skips, 60 s timeout guard):** 10M fp16 — 10k UPDATE batch 338.130 ms (3-run median); filtered search 207.208/213.871 r1.00; GROUP BY filtered 51.760, unfiltered 47.876 ms. 10M int8 — P1 364.124 ms; search 204.945/213.989 r1.00; GB 51.351/47.948 ms. 20M skipped by guard (rows>10M), recorded "skipped", no OOM/timeout.
- **Caveats (must state):** L4 HBM peak ≈300 GB/s — resident-equivalent >peak is explained by ~90% predicate rejection before vector load; both numbers reported. P1 transports differ (embedded per-mutation loop vs HTTP single GROUP_COMMIT batch vs Qdrant in-process vs DuckDB 1 txn) — client-API cost, not engine race. Qdrant local `:memory:` (payload-index no-op warning, >20k-point warning; 19.4 s filtered scan is honest local-mode cost). DuckDB brute-force `array_dot_product` (no index). MatrixDB filtered GROUP BY N/A (M12 where==agg-col) — unfiltered exact reported. Real SIFT provenance + tiling documented; jitter makes tiles non-identical but distribution-faithful. No L4 10M Qdrant (out of scope). SIFT download 525 MB. fp16/int8 quant disclosed; nproc=12.
- **Status:** M14 VERIFIED on L4; Colab L4 run done; M14 docs locked. Canonical: docs/METRICS_LEDGER.md §M14-L4-MONSTER; README M14 block; docs/plans/htap-4milestone-progress.md. No commit in this docs append.
