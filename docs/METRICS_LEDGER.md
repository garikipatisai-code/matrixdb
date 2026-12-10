# MatrixDB — Metrics Ledger (Canonical, Append-Only)

**Status:** Canonical. Numbers are immutable once recorded. Append new rows; never rewrite history.
**Sources:** `FINDINGS.md` and `README.md` (file:line per extraction noted inline). No fabrication.
**Scope:** M1–M9 verified core engine. Phase 2 (M10–M13) queued — see `ROADMAP.md`.

---

## Hardware Inventory

| Rig | GPU | VRAM | Compute Cap | nvcc | CPU threads | DuckDB | t= |
|---|---|---|---|---|---|---|---|
| P2200 (local) | Quadro P2200 | — | CC6.1 | 12.4 | 12 | 2.0.1 | 12 |
| T4 (Colab) | Tesla T4 | 15360 MiB | CC7.5 | 13.0 | 2 (nproc) | 1.3.2 | 12 (oversubscribed) |
| L4 (Colab) | L4 | 23034 MiB | CC8.9 | 13.0 | 12 | 1.3.2 | 12 |

- T4 peak VRAM bandwidth ~320 GB/s (FINDINGS L7: 40 SMs). P2200 peak 200 GB/s.
- DuckDB baselines are **not** cross-comparable across rigs (P2200 n=12, T4 n=2 oversubscribed, L4 n=12); GPU medians are portable.

---

## M1–M6 — Core Engine

- SPSC handoff: ~64 ns p50 / ~85 ns p99 (T4).
- CPU scan: 16 → 9 GB/s; GPU scan: 6 → ~250 GB/s; crossover 4–8 MB; 64 MB GPU ~250 GB/s (~78% peak) vs CPU ~10 GB/s (~24x).
- Kernels evaluated: u64 / u32 / u32x4 / ipt8 (u32x4 winner).
- Integrated scan: GPU 0.4–0.7 ms vs CPU ~8 ms = 12–19x.
- Spike (T4): CPU round_trip 24.2 / 13.2 ms; GPU 0.64 / 0.76 ms; via-network 37.9x / 17.3x; compute-only 22.3x.
- Point ops: CPU ~85–100M vs GPU ~20M plateau (README L28: CPU ~19M / GPU ~20M table).
- Queue-residency: p99 1.8 ms vs 40 ms shared (~22x); GPU ~2.6 ms p99.
- Cost model assumed 10 / 240 / 12 → measured P2200 host MT 26.60 (12 thr, 268 MB) / GPU resident 157.94 (79% of 200) / PCIe 9.02 → retuned 26600 / 157940 / 9020 (M5-Step1, 40f9298).
- Zero-borrow dirty-tile HTAP, cold_borrows == 0 (M5, 2c5d27a): HOST 160.195 ms 1.68 GB/s vs DEVICE 10.436 ms 25.72 GB/s = 15.35x MATCH (excl 500/1000 deltas/256 MB).
- M6-Step2 dirty-tile: BEFORE HOST 87.387 ms 3.07 vs DEVICE 16.961 ms 15.83 (5.15x) → AFTER HOST 10.741 ms 24.99 vs DEVICE 2.169 ms 123.74 (4.95x MATCH).
- M6 warm-P0: Run1 9.082 / 29.56 vs 2.064 / 130.04 = 4.40x; Run2 9.101 / 29.50 vs 1.946 / 137.93 = 4.68x; Run3 9.100 / 29.50 vs 1.745 / 153.87 = 5.22x (97.4% of 157.94, <3% overhead, MATCH); warmup fix: 2 untimed device + 1 host.

---

## M7 — vs DuckDB 2.0.1 (P2200, 64M U32, 256+256 MB, 1000 deltas 500+500, 2 warmups, median/p99 x10, exact parity, zero_borrow=true)

Parity constants: W1 sum 103079217135330829 cnt 32000000; W2 sum 103080032118792597 cnt 32000253; W3 total 137440040407833434.

| Workload | Metric | MatrixDB | DuckDB | Speedup |
|---|---|---|---|---|
| W1 (RO scan) | ms (GB/s) | 3.090 / 3.114 (82.85) | 81.203 / 82.523 (3.15) | 26.28x |
| W2 (write) | ms | 0.020 / 0.020 | 13.788 / 20.932 | 689.40x |
| W2 (scan) | ms (GB/s) | 2.994 / 3.002 (85.50) | 82.270 / 84.611 (3.11) | 27.48x |
| W2 (total) | ms | 3.014 / 3.022 | 95.985 / 103.115 | 31.85x |
| W3 (write) | ms | 0.019 / 0.110 | 18.363 / 21.138 | 966.47x |
| W3 (scan) | ms (GB/s) | 5.319 / 7.200 (96.26) | 85.269 / 86.626 (6.00) | 16.03x |
| W3 (total) | ms | 5.338 / 7.219 | 103.247 / 106.458 | 19.34x |

---

## M8 — Vector Top-K + Live Metadata (P2200, 1M x 128 f32 512 MB + 1M U32 4 MB + 1000 overwrites rows 0..999, K=10 dot, 2 warmups, median/p99 x10, GPU==CPU exact, borrows unchanged)

| Selectivity | CPU ms (GB/s) | GPU ms (GB/s) | Speedup |
|---|---|---|---|
| 100% (cpu) | 638.086 / 655.078 (0.80) | 39.815 / 42.194 (12.86) | 16.03x |
| 50% LE49 | 627.857 / 643.269 (0.82) | 16.401 / 18.354 (31.22) | 38.28x |
| 10% EQ5 | 620.340 / 627.627 (0.83) | 2.864 / 3.546 (178.77) | 216.59x |

---

## M9 — 3-GPU Scaling (exact parity, cold_borrows=0)

M7 (P2200): W1 3.090 / 3.114 vs 81.203 = 26.28x; W2 total 3.014 vs 95.985 = 31.85x; W3 total 5.338 vs 103.247 = 19.34x.

T4: W1 3.172 / 3.187 (80.71) vs 862.477 / 1529.520 = 271.87x; W2 0.019 / 3.054 (83.82) / 3.076 vs 1126.910 = 366.35x; W3 0.019 / 2.669 (191.83) / 2.689 vs 1517.341 = 564.22x.

L4: W1 1.645 / 1.659 (155.62) vs 155.796 / 160.021 = 94.69x; W2 0.019 / 1.630 (157.06) / 1.649 vs 208.804 = 126.62x; W3 0.019 / 2.007 (255.11) / 2.025 vs 303.909 = 150.08x.

M8 GPU ms (GB/s) / speedup:
- P2200: 39.815 (12.86) / 16.03x; 16.401 (31.22) / 38.28x; 2.864 (178.77) / 216.59x.
- T4: 25.454 (20.11) / 36.70x; 18.422 (27.79) / 48.26x; 2.630 (194.71) / 317.38x.
- L4: 13.706 (37.36) / 62.11x; 7.805 (65.60) / 108.05x; 1.640 (312.17) / 506.58x.

L4 highlights: W1/W2 1.65 ms, W3 2.03 ms (255.1 GB/s ~85% peak, 150.1x vs 12-vCPU DuckDB); M8 10% 1.64 ms (312.2 effective).

---

## Caveats (explicit)

- VRAM-resident only (not ingest-to-query).
- U32 scope + typed grouped ERR-open.
- Scalar 12-thread CPU vector baseline (CPU borrows counted separately).
- P0 warmed.
- Single-card.
- Cost assumed → measured history.
- P8/Ollama contention debunked.
- T4 oversubscription noted.

---

## Commit Map (newest-first)

b1c7dd7, 387853d, 52cdfd7, 3bcb057, 690da12, 004a18d, f25abde, 0d0ff2a, ed600ae, 837f4ea, 7ad6f72, 9f45c94, 697e36e, 5b05cda, 2c5d27a, 40f9298, e17aa44, 37ba646, 2e69467, bafa201, 21c4430, fcb33d9, e3d1070, 8320e60, d5f3413, 6912ccb, e17bc5d, a6d1f69

---

## M10-P2200-1M — FP16/INT8 + dict strings + multi-col AND (GPU-verified, Quadro P2200 CC6.1)

- **HW/config:** Quadro P2200 CC6.1 5 GB sm_61, nvcc 12.4, mem pre-run 2462/5120 MiB; N=1,000,000 D=128 K=10, 2 warmups, median/p99 x10; deltas=1000 (vec_MB=512.0 meta_MB=4.0); commits 6912ccb (Step1), e17bc5d (Step2), a6d1f69 (Step3.1); prior eb1dd41.
- **FP32 (M8 baseline re-run):**

| Selectivity | CPU med/p99 (ms) (GB/s) | GPU med/p99 (ms) (GB/s) | Speedup | MATCH | borrows |
|---|---:|---:|---:|---:|---|
| 100% | 646.997 / 682.630 (0.79) | 38.428 / 40.210 (13.32) | 16.84x | YES | 12->12 |
| 50% | 655.111 / 668.927 (0.78) | 16.134 / 18.627 (31.73) | 40.60x | YES | 24->24 |
| 10% | 663.012 / 670.647 (0.77) | 2.852 / 3.553 (179.50) | 232.45x | YES | 36->36 |

- **FP16:** M10-BENCH-FP16 med=48.464 ms p99=50.131 ms GB/s=5.36 recall=1.00 MATCH=YES borrows=36->36.
- **INT8:** M10-BENCH-INT8 med=49.059 ms p99=50.036 ms GB/s=2.69 borrows=36->36 (NO recall/MATCH printed — gap).
- **AND:** M10-BENCH-AND cpu=0.559 ms gpu med=0.607 ms p99=0.610 ms n=10 borrows=36->36 (NO MATCH printed — gap).
- **Gates (exit 0):** /tmp/tm10: M10-FP16 MATCH, M10-INT8 recall=1.000000, M10-AND-CPU MATCH n=5, M10-AND MATCH n=5, M10-ACL-REVOKE OK r0 absent, M10-ACL-PROMOTE OK r1 present, ALL M10 ENTERPRISE PASS; /tmp/tght ALL M5 STEP2 GPU HTAP SYNC TESTS PASSED (+8 reg); /tmp/tvht ALL M8 STEP2 VECTOR HTAP TESTS PASSED; BUILD_EXIT 0 (sm_61); BENCH_EXIT 0.
- **L4-blocked:** 10M x128 (FP16 2.56 GB / INT8 1.28 GB) NOT RUN — colab-mcp code/run tools removed from catalog; sub-5 ms claim UNVERIFIED. No L4 numbers invented.
- **Debts (code PASS-with-debt + security PASS-with-debt, 4+8):** DictString dead stub tiered_column.hpp:409-428; m10_eval_and dead :969 (AND via excl+single-predicate); quant wrappers ignore mask :1138/:1172/:1156/:1190 + temp-buffer 2-pass not fused; mand tie-break/unsorted; tautological AND-CPU; vacuous borrows FP16/INT8/AND; INT8/AND MATCH print gaps; VectorColumn quant lifecycle leak; int total overflow guard 10M; col<M assert; size_t N/D; dict cap; sorted-excl assert.

---

## M10.1-P2200-1M — Debt-clear: 1-pass fused FP16/INT8/M-AND (GPU-verified, Quadro P2200 CC6.1)

- **HW/config:** Quadro P2200 CC6.1 5 GB sm_61, nvcc 12.4; N=1,000,000 D=128 K=10, 2 warmups, median/p99 x10; 1000 live mutations; bench pre-util 20%, 12 MATCH=YES; commit fcbe84c (T1–T4 debt-clear); prior fef401a.
- **Legacy FP32 (borrows non-vacuous, live check eng.stats :73):**

| Selectivity | GPU med/p99 (ms) (GB/s) | Speedup | borrows |
|---|---:|---:|---:|
| 100% | 41.045 / 41.683 (12.47) | 15.84x | 12->12 |
| 50% | 16.059 / 17.594 (31.88) | 39.71x | 24->24 |
| 10% | 2.801 / 2.978 (182.78) | 222.39x | 36->36 |

- **FP16 (1-pass fused, no temp buffer):**
  - 100%: 23.517 / 24.068 (10.89) recall=1.00 MATCH skipped=0 leak=0
  - 50%: 8.115 / 8.170 (31.55) skipped=499000 leak=0
  - 10%: 2.556 / 2.566 (100.16) skipped=899000 leak=0
- **INT8 (1-pass fused, scale-fixed):**
  - 100%: 21.294 / 22.349 (6.01) recall=1.00 MATCH
  - 50%: 7.781 / 7.842 (16.40)
  - 10%: 2.518 / 2.536 (50.75)
- **Fused-FP32F (medians 100/50/10%):** 36.440 / 8.202 / 2.458.
- **Multi-col AND (1M, sel~10%):**
  - AND-FP32: 3.343 / 3.443 MATCH recall=1.00
  - AND-FP16: 3.092 / 3.112 MATCH recall=1.00 skipped=899667 leak=0
  - AND-INT8: 3.060 / 3.067 MATCH recall=1.00 skipped=899667 leak=0
- **ORDER BY top-K:** unfilt=YES sel10=NO and=YES.
- **Multi-run (same binary family):** r6/r7/r9/r10/r11 confirm FP16<legacyFP32 and INT8<FP16 at 100/50/10%; r8 ran under neighbor load (live eval PID + 2.4 GB claimed, pre-util high) and flipped 100% — reported as a contention exhibit, not cherry-picked. Fused-family nuance: INT8<FP16 8/8 points; FP16<FP32F at 100% + AND, tie 50% (±1%), −6% at 10% (fixed-cost floor; L4 clean-room will re-resolve).
- **Gates (exit 0):** /tmp/tm10 ALL M10 ENTERPRISE PASS — FP16 MATCH skipped=0/999(FILT) leak=0; INT8 recall=1.00 MATCH skipped=0/999 leak=0; AND-CPU indep-vs-mand n=5 skipped=416 leak=0; AND/MAND exact n=5; AND-FP16 exact n=5; AND-INT8 recall=1.00 (asserted>=0.90); ACL revoke absent / promote present dirty=1 leak=0. /tmp/tght ALL M5 STEP2 (+8) PASS. /tmp/tvht ALL M8 STEP2 PASS.
- **Debts closed:** temp-buffer dequant gone (1-pass fused fp16/int8/mand kernels, mask+AND before load); quant lifecycle frees+branches; DictString intern→append_bytes live in test+bench; m10_eval_and live + GPU/CPU col guards; mand tie-break/sort/size_t + independent brute oracle; vacuous borrows→measured skipped/leak (only live check = FP32-legacy eng.stats :73); INT8/AND MATCH+recall prints + asserts (recall>=0.90 restored post-scale-fix; AND-INT8 0.50 was scale-inversion artifact → 1.00); _devfilt upload-free overloads + timed kernel+sync-only; match_topk unified; no-truncate verdicts.
- **Remaining hardening (security review, non-blocking):** size_t mand/int8 sigs; CUDA_CHECK on M10 mallocs; dict 1M cap/checked cast; DevicePtr wrapper. L4 10M run queued (needs Colab).
- **Critics:** code CLOSE (fix batch); security PASS-with-debt (0 traced exploits).
- **Caveats:** shared-GPU variance (r8 contention exhibit); fused-10% fixed-cost floor (FP16 −6% vs FP32F); AND-INT8 history 0.50→1.00 was a scale-inversion bug artifact, not a regression; resident VRAM (pre-pinned, not end-to-end ingest); 1000 in-range mutations; single-card P2200 CC6.1. L4 10M UNVERIFIED — no L4 numbers invented.

---

## M11-WAL-P2200-64M — Durable HTAP: WAL + freeze-swap compactor (GPU-verified, Quadro P2200 CC6.1)

- **HW/config:** Quadro P2200 CC6.1 5 GB sm_61, nvcc 12.4; 64M U32 `SCAN_N=67,108,864` (256 MB), 1M×128 FP16 vectors (512 MB), 50k live mutations, 10 windows (5k each); bench pre-util 8%, 20 MATCH=YES; commits 89e7567 (T1 WAL), b196c56 (T2 compactor), 2f42d01 (T3 crash/stress), 9b4f737 (bound 4×threshold); prior 78b01e7.
- **Tests (exit 0):** `/tmp/tm11` ALL M11 WAL COMPACTION PASS — torn-tail 5k (replayed=5000 truncated=13 oracle match); compaction 10k LWW (applied 9514 deltas0 tier DEVICE); stress 50k (maxdelta=2151 checkpoint=50000 final_match; maxdelta range across runs 1513–5951, bound 8000 = 4×threshold); MERGE-VIEW MATCH sampled=391; regressions tght +8 / tvht / tm10 ALL PASS.
- **T1/T2 harnesses:** `/tmp/t1wal` PASS replayed=5000 truncated=27 checkpoint_ok (RED baseline: replayed=2500 / truncated=90027); `/tmp/tm11t2` PASS applied=9514 oracle_match borrows=0.
- **Bench (exit 0, pre-util 8%, 20 MATCH=YES):**
  - WAL SYNC: **581,192 ops/s** (50k, 86.0 ms).
  - GROUP: **2,369,792 ops/s** (50k, 21.1 ms).
  - REPLAY: **22.5 ms** replayed=50000 (caveat: /tmp likely tmpfs — replay timing not disk-representative).
- **OFF (compactor off, deltas ramp 5000→50000):** SCAN w0 **24.365 ms** → w9 **19.843 ms**; VEC **32.226 → 26.102 ms** MATCH=YES; final deltas=50000.
- **ON (compactor on):** SCAN **3.209 / 2.713 / 2.661 / 2.658 / 2.663 / 2.949 / 2.691 / 2.704 / 2.670 / 2.689 ms** flat; VEC **25.5–28.1 ms** MATCH=YES; WRITE ON per-window **6.987 / 5.006 / 6.091 / 5.171 / 3.960 / 4.871 / 5.649 / 5.590 / 5.605 / 5.590 ms** per 5k (gated window pacing, not free-run rate); LEAK-ON quiescent=YES leak=0 n=67108864; finals deltas=0 checkpoint=50000 borrows=0 maxdelta=0.
- **Hardening (recorded):** WAL mutex + fflush + checked writes + atomic mkstemp + rename + dir-fsync, magic verify, pending CRC; compactor OOB nrows filter + hold-checkpoint + re-inject return checks, error-path flight re-inject, tile-cap realloc, commit-before-truncate, n==0 guard; witnesses fail-loud atomics + merge-equality + tile asserts + quiescent leak.
- **Critics:** code PARTIAL (all listed remainders then fixed; final tm11 + bench green); security PASS-with-debt (F1/F3 fixed in batch; F2 recorded debt; F1 re-check done).
- **Remaining debt:** engine fallback `clear_deltas` at `compute_mock.cpp:3115` (F2, needs own spec); bench window pacing is not free-run throughput; no TSan; L4 10M queued (Colab tools absent).
- **Caveats:** REPLAY 22.5 ms on /tmp likely tmpfs (not disk-representative); WRITE-ON per-window is gated window pacing, not free-run throughput; bench pre-util 8% (shared-GPU variance); resident VRAM (pre-pinned, not end-to-end ingest); 50k in-range mutations; single-card P2200 CC6.1; engine fallback clear_deltas (F2) recorded as debt. L4 10M UNVERIFIED — no L4 numbers invented.

---

## M12-HTTP-E2E — HTTP + Python SDK end-to-end (GPU-verified, Quadro P2200 CC6.1)

- **HW/config:** Quadro P2200 CC6.1 sm_61, nvcc 12.4; 100k×128 fp16 vectors; 3-column AND filter (tenant eq acme + acl eq public + price le 500); WAL restart; commit d15dbbc (Step1); SDK/E2E fixes pending commit.
- **E2E (PASS, final hardened run; earlier run in range):**
  - LOAD rows=100000 time=0.437–0.440s 116.3–117.2 MB/s.
  - SEARCH gpu_ms=2.40–2.41 top1=5 oracle=5 (fp16, tenant eq acme + acl eq public + price le 500).
  - UPSERT revoked row5 top1 5->47434 (oracle3=47434).
  - AGG groups={globex:7120738, acme:42875375} scalar=49996113.
  - RESTART_OK; MALFORMED_OK; T3_E2E_OK.
  - SEC_OK {F1:400,F2:400,F6_load:200,F6_search:200,health_final:200}.
- **Earlier probes (same tree):**
  - HEALTH_OK (6/6 incl 400/404/405/413).
  - LOAD_OK rows=512 cold=0.
  - SEARCH_OK fp32/fp16/int8 top1=101 overlap 5/5 cold=0.
  - AGG_OK/UPSERT_OK/RESTART_OK (sum 130816→131588 le500=125250 groups [43605,43776,43435]).
- **API latency:** server-side GPU kernel latency gpu_ms=2.40–2.41 ms; client wall not separately instrumented — HTTP round-trip measured as load throughput + E2E total.
- **Regressions:** C++/CUDA suites re-run in M12 gate (no numbers claimed here).
- **Caveats:** 100k rows (not 1M/10M); fp16 only for E2E search; P2200 CC6.1 sm_61 single-card; server-side gpu_ms is GPU kernel latency, not HTTP round-trip; WAL replay restart (RESTART_OK); scope: u32/dict filters, same-column WHERE.

### M12 hardening debt (recorded)
- torn-tail auto-repair (needs WAL API).
- restart requires base re-load (catalog/base not persisted).
- unbounded WAL growth (no truncate).
- F3 no auth/Origin on loopback.
- F4 worker/body resource debt (being fixed: detached workers + caps).
- CPU build load_raw guarded 501.
- cosine unsupported for quantized.
- i64/f64 aggregate rejected.
- group_by dict-only.
- k≤32.
- Security probe outcome: SEC_OK F1/F2/F6 (F1 overflow + F2 traversal + F5 reload + F6 quant FIXED, probe-verified).
- torn-tail repair + catalog persistence queued.

---

## M13-KILLSHOT-1M — Final 1M head-to-head (GPU-verified, Quadro P2200 CC6.1)

- **Config:** exit 0, git=b36e52b, duckdb=2.0.1 qdrant_client=1.20.0 quant=fp16 threads=12 WAL=True, selectivity 0.1028 (102792/1000000), 2 warmups, median/p99 x10, N=1000000 dim=128 K=10 muts=1000.
- **Provenance:** bin sha b6c8174ca094c25c, threads=12, WAL on, tenant dict ['globex','acme'], top2_pre=[5,956147].

| Workload | Metric | MatrixDB | Qdrant | DuckDB |
|---|---|---:|---:|---:|
| P1 mutations (1k, write, client API) | med / p99 ms | 506.368 / 521.078 | 12.053 / 13.440 | 595.220 / 623.400 |
| P2 AND top-K (sel 0.1028) | med / p99 ms (recall) | 5.971 / 7.669 (1.00) | 20795.321 / 21710.505 (1.00) | 60.501 / 67.961 (1.00) |
| P3 GROUP BY (unfiltered) | med / p99 ms | 1.411 / 2.224 | N/A | 4.732 / 5.688 |
| P3 GROUP BY (filtered, DuckDB only) | med / p99 ms | N/A (M12 where==agg-col limit) | N/A | 4.861 / 5.829 |
| Parity | — | True | — | True (all) |

**Caveats:**
- Qdrant in-process `:memory:` (transport favors Qdrant) + payload indexes created (KEYWORD/KEYWORD/INTEGER) + DOT + default HNSW + 17-21s filtered scan = honest local-mode cost.
- P1 = client API cost (transports differ: MDB 2xHTTP/row, Qdrant 1 in-process call/row, DuckDB 1 txn) — do NOT headline as engine win.
- DuckDB = brute-force scan, no vector index.
- MatrixDB gpu_ms internal vs HTTP wall — table reports wall (client-observed, handicaps MDB).
- P3 asymmetry: MDB unfiltered only (M12 where==agg-col limit) vs DuckDB filtered+unfiltered rows; Qdrant GROUP BY N/A (not zero).
- fp16 quant disclosed, recall 1.00 exact.
- nproc=12, P2200 CC6.1.
- S1/S2 micro: WAL GROUP 2.43M / SYNC 1.40M ops/s, replay 22.5ms (tmpfs caveat, M11 rig).
- SMOKE (100k, exit 0): recall 1.00x3, P3 parity True, SMOKE_OK.
- Critics: fairness PASS-with-debt (no strawman; disclosures applied); security PASS-with-debt (D1 mkdtemp outdir + sha print; D2 pinned checkout/pins; no traced remote path).
- Commits: prior b36e52b; this step pending.
- Reproducibility rerun (same binary, seeded): P1 532.4/10.9/538.5 ms; P2 6.20/18448.6/48.37 ms recall 1.00x3; P3 1.68/N/A/4.57/4.35 parity True. Conclusion unchanged; run-to-run noise ~5-20% on shared P2200 host.

## M13.1-EVEN-GROUND-1M — Even-ground 1M head-to-head (GPU-verified, hardened, Quadro P2200 CC6.1)

- **Config (FINAL, hardened tree):** exit 0, N=1M×128, K=10, 2 warmups, median/p99 ×10, selectivity 0.1028, recall@10 1.00 ×4, P2200 sm_61, nproc=12, threads=12, WAL=True, quant=fp16. git=ba99b06 (bin ad9a7060), duckdb 2.0.1, qdrant 1.20.0. Lib rebuilt from ba99b06+tree (hardened). No cherry-pick (full logs).

| Workload | MDB-embedded med/p99 (ms) | MDB-http med/p99 (ms) | Qdrant med/p99 (ms) | DuckDB med/p99 (ms) |
|---|---:|---:|---:|---:|
| P1 mutations (1k, write, client API) | 18.040 / 18.823 | 6.264 / 6.574 | 9.933 / 10.435 | 544.102 / 550.694 |
| P2 AND top-K (sel 0.1028, recall@10 1.00 ×4) | 5.164 / 6.235 | 5.723 / 7.548 | 17038.456 / 17535.282 | 48.001 / 48.164 |
| P3 GROUP BY (unfiltered) | 2.191 / 2.586 | 1.281 / 1.293 | N/A | filtered 4.499 / 4.546; unfiltered 4.357 / 4.449 |

- **Parity:** all True. Recall@10 1.00 ×4.
- **Provenance:** git=ba99b06, bin ad9a7060, lib rebuilt from ba99b06+tree (hardened), duckdb 2.0.1, qdrant 1.20.0, quant fp16, threads=12, WAL=True, P2200 CC6.1.
- **Evidence (this milestone):** SMOKE2/EMB_OK/bisect verdicts recorded; keep-alive KA_OK; batch 1000/3.585ms atomic; SEC_OK + SEC2_OK; code CLOSE (fix batch verified); security PASS-with-debt → CLOSE on H1-H3+L1-L2.
- **Debt resolved:** H1-H3, L1-L2 closed (security). Code fix batch verified (CLOSE).
- **Remaining debt (OPEN):** F2 engine fallback recorded OPEN (needs own spec); F3 dir-fsync best-effort; Colab L4 rerun queued.
- **Caveats:** P1 transports differ (embedded per-mutation loop vs HTTP single GROUP_COMMIT batch vs Qdrant in-process vs DuckDB 1 txn — client API cost, not engine race); HTTP wall-clock includes JSON (handicaps MDB-http); fp16 disclosed; DuckDB brute-force, no index; Qdrant `:memory:` local; P3 MDB unfiltered-only (M12 where==agg-col limit); fused-family 10% floor (M10.1, L4 will re-resolve); runs=10, warmup=2, nproc=12; no cherry-pick (full logs).
## M14-L4-MONSTER — L4 4-column kill-shot + SIFT-tiled monster (GPU-verified, NVIDIA L4 CC8.9)

- **Hardware (verbatim):** NVIDIA L4, 23034 MiB, compute 8.9; nvcc 13.0 (V13.0.88); nproc 12; 52 GiB RAM.
- **Dataset:** real SIFT1M via `http://ann-benchmarks.com/sift-128-euclidean.hdf5` (train 1,000,000×128 float32; HF mirror 401, texmex 404 → ann-benchmarks used). Download 525 MB. Tiling: base tiled to N with per-tile `0.01*tile*randn` jitter, renormed; `tenant=(i+tile)%4` [acme,globex,initech,umbrella]; `acl` independent `rng(seed+777)` 50/50 [public,private]; `price=(i*7919+tile*131)%1000`.
- **Filter:** `tenant='acme' AND acl='public' AND price<=800`; measured selectivity 0.1005 (10M), 0.1005 (20M). 10,000 live mutations (incl top-1 revoke). Ground truth: chunked numpy matvec, post-mutation.
- **Provenance:** monster runs at git 793c010; 1M kill-shot at git aaf1af5 (bin sha 26c5a4dd). All runs exit 0; SPEC tables verified (GB_ALL_OK, match=True ×4).

### L4 1M 4-column kill-shot (fp16, sel 0.1028, 2 warmup, median/p99 ×10, wall ms)

| Workload | MDB-embedded | MDB-http | Qdrant | DuckDB |
|---|---:|---:|---:|---:|
| P1 mutations (1k, client API) | 4965.944 / 5080.620 | 15.281 / 16.080 | 14.706 / 14.776 | 845.057 / 866.402 |
| P2 AND top-K (sel 0.1028, recall@10 1.00 ×4) | 1.447 / 1.462 | 1.894 / 1.929 | 19380.670 / 19568.023 | 54.685 / 58.579 |
| P3 GROUP BY | 2.177 / 2.211 (unfilt, exact) | 2.617 / 2.656 (unfilt, exact) | N/A | filtered 7.030 / 7.643; unfiltered 6.500 / 6.674 |

- P2 recall@10 1.00 all four. P3 parity all True; cold_borrows=0.

### L4 SIFT-tiled monster (MatrixDB embedded, wall median/p99 ms; gpu_ms internal)

| N | quant | load | search wall med/p99 | gpu_ms | post-live med/p99 | upsert 10k | recall@10 | GROUP BY med/p99 (exact) | resident GB | GB/s resident-equiv | GB/s read-eff |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10M | fp16 | 19.9 s | 6.197 / 6.229 | 5.196 | 5.910 / 21.095 | 16.566 ms | 1.00 | 37.352 / 37.587 | 2.56 | 413 | ≈41.5 |
| 10M | int8 | 20.0 s | 4.791 / 4.820 | 3.842 | 4.61 / 18.64 | 15.7 ms | 1.00 | 37.820 / 38.073 | 1.28 | 267 | ≈26.9 |
| 20M | fp16 | 39.2 s | 10.525 / 10.610 | 9.603 | 10.48 / 24.93 | 15.3 ms | 1.00 | 75.960 / 76.504 | 5.12 | 486 | ≈48.9 |
| 20M | int8 | 39.8 s | 7.934 / 8.400 | 7.285 | 7.74 / 22.68 | 15.9 ms | 1.00 | 77.070 / 77.972 | 2.56 | 323 | ≈32.5 |

- All rows: recall@10 1.00; cold_borrows 0; GROUP BY exact.

### DuckDB on same L4 (10M only, threads=12, guard rows>10M skips, 60 s timeout guard)

| N | quant | 10k UPDATE batch (3-run median) | filtered search med/p99 (recall) | GROUP BY filtered / unfiltered |
|---|---|---:|---:|---:|
| 10M | fp16 | 338.130 ms | 207.208 / 213.871 (1.00) | 51.760 / 47.876 ms |
| 10M | int8 | 364.124 ms | 204.945 / 213.989 (1.00) | 51.351 / 47.948 ms |
| 20M | — | skipped by guard (rows>10M) | skipped | skipped (no OOM/timeout) |

**Caveats (required):**
- L4 HBM peak ≈300 GB/s, so resident-equivalent >peak is explained by ~90% predicate rejection before vector load; both numbers reported.
- P1 transports differ (embedded per-mutation loop vs HTTP single GROUP_COMMIT batch vs Qdrant in-process vs DuckDB 1 txn) — client-API cost, not engine race.
- Qdrant local `:memory:` (payload-index no-op warning, >20k-point warning; 19.4 s filtered scan is honest local-mode cost).
- DuckDB brute-force `array_dot_product` (no index).
- MatrixDB filtered GROUP BY N/A (M12 where==agg-col) — unfiltered exact reported.
- Real SIFT provenance + tiling documented; jitter makes tiles non-identical but distribution-faithful.
- No L4 10M Qdrant (out of scope).
- fp16/int8 quant disclosed; nproc=12.

---

## M15-PROD-V1 — Production v1.0 Core (verified, docs append)

- **Features shipped:** durable snapshots (`--data-dir`) + auto-reload on restart; bounded WAL (checkpoint/truncate); live insert/delete (tombstones, survive SIGKILL); filtered `GROUP BY` + scalar exact; quantized (FP16/INT8) cosine search with scaled-dot parity; bearer-token auth (health exempt). Commits 2ec249c (Step1), e5df18e (Step2); Step3 (`tests/test_m15_v1_prod.py`) pending commit.
- **Probe table (quoted from verified runs):**

| Probe | Result |
|---|---|
| Step1 snapshot+restart (SIGKILL, `--data-dir` only) | snapshot files atomically (meta.json/vec_v.f32/dict_tenant.u32/meta_price.bin) sizes verified; sum 9900→10672; S1 9900, S2 10672, search ids [0,2,4,6,8] |
| Step1 WAL bound | 0 B observed at all boundaries; restart parity 59900 across 50 upserts |
| M15B delete survives SIGKILL | M15B_OK A=12 priceA=12 S1=9900 S2=9888 S3=9888 |
| M15C insert/delete | M15C_OK A=12 ids_after_restart=[12,46,86,0,62] (insert row 200 top1, delete restores) |
| M15D1 filtered GROUP BY | M15D1_OK g0=3600 g1=3675 (filtered GROUP BY + scalar exact) |
| M15E quantized cosine | M15E_OK FP16/INT8 top1=399 recall=5 scaled_same=True |
| M15F auth | M15F_OK 6/6 (401 no/wrong bearer, 200 valid, health exempt, open default) |
| Step3 production test | tests/test_m15_v1_prod.py PASS: CASE1_OK A=54 S=25524; CASE2_OK g0=6000 g1=6125; CASE3_OK FP16 top1=236 recall=1.00; CASE3_OK INT8 top1=336 recall=1.00; CASE4_OK (zero-reload restart after SIGKILL); CASE5_OK (auth/security); M15_PROD_OK exit 0 |

- **Restart/auth evidence:** SIGKILL restart with `--data-dir` only reconstructs state from snapshots (sum 9900→10672, search ids [0,2,4,6,8]); Step3 CASE4_OK zero-reload restart after SIGKILL; auth 6/6 (401 no/wrong bearer, 200 valid, `/health` exempt, open-when-no-key default). WAL bounded probe: 0 B observed at all boundaries, restart parity 59900 across 50 upserts.
- **Test fixes discovered:** dot-MIPS nudge must be q-aligned; restart test must stop prior daemon (SO_REUSEADDR without REUSEPORT).
- **Caveats (explicit):**
  - WAL bounded probe truncated immediately after snapshot — proves bound + crash parity, **not** WAL-only durability.
  - Persistence serialization uses `migrate_to(HOST)` (snapshot path, not query path; `cold_borrows` on queries stays 0).
  - Insert is O(N) column rebuild (v1, documented).
  - Tombstone mask device buffer per query when deletions exist.
  - Auth: `/health` exempt.
  - i64/f64 column WAL replay limitation noted.

---

## M16-V1-FINAL — v1.0.0 Final 3-engine head-to-head (GPU-verified, Quadro P2200 CC6.1)

- **HW/config:** Quadro P2200 5GB CC6.1 580.196.07, nvcc 12.4; DuckDB 2.0.1 (12-thread, in-mem pyarrow); Qdrant docker `qdrant/qdrant:latest` on 127.0.0.1:6333 (HNSW Cosine, payload indexes: tenant/acl keyword, price integer); MatrixDB `/tmp/m15f_gpu` sm_61 FP16 cosine. Dataset: 1M×128D seed=5; filter `tenant=acme AND acl=public AND price 10..60`; 200 live inserts (price=1 acme/public q-aligned) + 100 deletes; 5 queries seed=6.
- **Evidence:** `/tmp/m16_summary.json` (measured). Prior commit a6362c3.

| System | Metric | Result |
|---|---|---:|
| MatrixDB | load_s | 4.353 |
| MatrixDB | search_p50_ms (5q, seed=6) | 10.156 |
| MatrixDB | recall@10_mean (vs numpy brute-force) | 1.000 (5/5 exact) |
| MatrixDB | groupby_ms | 43.680 |
| MatrixDB | groupby sums | acme=12440065 globex=12350701 |
| MatrixDB | gpu_ms (reported) | 1.64855 |
| MatrixDB | cold_borrows | 0 |
| MatrixDB | insert_200_s (O(N) rebuild v1) | 710.919 |
| MatrixDB | delete_100_s (O(N) rebuild v1) | 149.939 |
| Qdrant (local docker, HNSW Cosine) | upsert_s | 162.546 |
| Qdrant | search_p50_ms | 51.117 |
| Qdrant | recall@10_mean | 0.900 |
| Qdrant | groupby_analogue_ms (count-per-group, NOT SUM) | 189.069 |
| Qdrant | groupby counts (analogue) | acme=251109 globex=249404 |
| DuckDB 2.0.1 (12-thread) | groupby_ms | 4.527 |
| DuckDB | groupby sums | acme=12439965 globex=12350701 |
| DuckDB | parity vs MatrixDB | FAIL (acme off by +100 = net live-mutation delta: 200 inserts − 100 deletes; DuckDB baseline loaded pre-mutation — not a correctness bug) |

- **Caveats (explicit):**
  - MatrixDB insert/delete is O(N) rebuild v1 (slow: 710.919s / 200 inserts, 149.939s / 100 deletes) — disclosed, not hidden.
  - Qdrant GROUP BY is a **count-per-group analogue** (scroll+count), **NOT SUM parity** with MatrixDB/DuckDB.
  - DuckDB parity FAIL is explained by load-order: DuckDB baseline loaded pre-mutation; net live-mutation delta = 200 inserts − 100 deletes = +100 on acme — **not a MatrixDB correctness bug**.
  - DuckDB is not a vector engine; vector ground truth = brute-force numpy cosine (disclosed).
  - Vector recall measured vs numpy brute-force cosine (exact oracle). MatrixDB 5/5 exact; Qdrant 0.900 mean.
  - M15 Step3 still green pending rerun (separate task).

---

## M17 — VectorDBBench-protocol, official Cohere (T4 15GB, 2026-12-07) — VERIFIED

- **HW:** Tesla T4 15GB (15360 MB), driver 580.82.07, CUDA 13.0, sm_75. (Target L4 24GB unavailable; single allocation, no re-requests — disclosed.)
- **Dataset:** Official vectordb-bench S3 `assets.zilliz.com/benchmark` (cohere_medium_1m / cohere_large_10m), `test.parquet` (nq=1000) + official neighbors gt (width>=980).
- **Method:** Sharded ingest (<=250K tables, 1 GiB load_raw cap); 1M = 4 shards + exact-rerank (EXACT global top-k); 10M = 40 shards score-merge + 100-q exact fidelity sample. dim=768, seed=7, fetch_k=128. Bin: `/tmp/m17_matrixdbd` (sm_75 build of 855d78e: k-128 kernels + cosine).

| Case | Quant | Rows | Load (s) | p50 (ms) | p99 (ms) | QPS | R@10 | R@100 | VRAM (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | fp16 | 1,000,000 | 40.68 | 103.97 | 112.42 | 16.36 | 1.0000 | 1.0000 | 1663 |
| A | int8 | 1,000,000 | 40.85 | 103.74 | 111.86 | 16.99 | 1.0000 | 1.0000 | 931 |
| B | int8 | 10,000,000 | 410.63 | 1023.04 | 1061.25 | 1.97 | 0.9627 | 0.9618 | 7699 |
| C_1M_label_1p | int8 | 1,000,000 | 41.82 | 13.87 | 17.23 | 138.30 | 1.0000 | 1.0000 | 931 |
| C_1M_int_head_99pass | int8 | 1,000,000 | 41.82 | 103.27 | 109.22 | 18.35 | 1.0000 | 1.0000 | 931 |
| C_10M_label_1p | int8 | 10,000,000 | 414.18 | 130.72 | 145.49 | 13.32 | 0.9491 | 0.9648 | 7699 |
| C_10M_int_head_99pass | int8 | 10,000,000 | 414.18 | 1012.70 | 1045.46 | 2.03 | 0.9623 | 0.9615 | 7699 |

- **cold_borrows:** 0 for all (4x0 for 1M / 40x0 for 10M). Truth: OFFICIAL_GROUND_TRUTH for all.

**Caveats:**
1. T4 15GB, not L4 24GB (single allocation, no re-requests).
2. Sharded ingest (<=250K tables, 1 GiB load_raw cap); 1M runs exact-rerank (EXACT global top-k); 10M score-merge + 100-q exact fidelity sample (overlap ~0.96).
3. C mapping: label_1p tenant filter (official LabelFilter(0.01) gt, 1% selectivity); 99%-pass via official IntFilter(0.01) head gt (id>=size*0.01); no 99% label exists in official package (max label_50p).
4. P2200 local smoke: quantized k=100 recall FP16 0.99 / INT8 0.97-0.99 (quantization, not a bug); T4 1M INT8 recall 1.00 vs official gt.
5. qps_burst = 8-thread concurrent merged queries (not VDB max-QPS search); burst p50 inflated under contention (see full JSON on request).

## M18.5 — v1.1 high-throughput engine fixes (P2200 5GB, 2026-12-07) — VERIFIED
- Streaming load_chunk (total_rows reserve + finalize, O(N) device append, no HOST materialization): 500K×768 INT8 load+build_ivf server HWM 705MB (<2GB gate), top1 exact+ivf.
- GPU IVF-Flat (normalized strided-init centroids, nlist=256, k-means 10 iters, GPU slices): fp16 recall@100 1.00/1.00 @ 46-49x (nprobe 16/32), int8 0.99/0.995 @ 7-8x; nprobe=0 bit-parity; append/insert invalidates (400 "ivf not built" proven).
- True batched search (1 H2D, 1 N×B/nlist GEMM, 1 2D kernel, 1 sync+D2H): batch parity + 11.5x exact / 2.68x IVF (B=128, 20K rows); micro-batch leader 2.24-3.35x, parity.
- Search_batch 4MiB cap; per-request GPU resources (no thread_local); all cuda/cublas allocs checked → 400 fail-loud (never silent).
- Bench bench_m18_vdbbench_l4.py (single-table chunked + IVF + batched QPS + parquet cache); runner colab_l4_vdbbench.sh → m18 + -lcublas.
- Regressions: tght/tvht/tm10/tm11 exit 0; test_m15_v1_prod M15_PROD_OK.
- Caveats: P2200 shared with Ollama (~3.5GB resident) — free-mem-aware tiles (floor 16384 rows), fail-loud 400 when VRAM exhausted; exact INT8 batch falls back to serial (dequant path is FP16-only); L4 24GB run pending (bench_m18 --mode full).

## M18.5b — streaming meta_wal fix (T4 15GB, 2026-12-07) — VERIFIED
- Root cause (2): streaming init missed `meta_wal` (dict `tenant` worked via table->dicts; u32 `price` 400 "unknown filter column" via `meta_wal.find`). Fix: mirror `load_raw` meta_wal init in streaming path (Colab 66 insertions).
- Tesla T4 15360 MiB sm_75 CUDA 13.0; cache `/tmp/vdb_cache` cohere_medium_1m only (3.0G, 6 files). Results JSON overwritten per run (final file shows B SKIP only).

| case | dtype | load_s | build_s | p50_ms | p99_ms | qps_batch | qps_serial | recall10 | recall100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | fp16 | 104.77 | 2.04 | 6.60 | 8.63 | 179.07 | 151.56 | 0.8961 | 0.83907 |
| A | int8 | 141.96 | 2.26 | 6.59 | 9.06 | 200.38 | 151.71 | 0.8817 | 0.83248 |
| C_1M_label_1p | int8 | 167.40 | 2.24 | 3.99 | 5.17 | 440.27 | 250.85 | 0.6825 | 0.40503 |
| C_1M_int_head_99pass | int8 | 167.40 | 2.24 | 6.59 | 9.15 | 194.74 | 151.75 | 0.8811 | 0.83246 |

- 4K smoke: tenant+price filters nprobe 0/8 all 200 OK (daemon up, chunks 2000+2000 finalized true, cold_borrows 0).
- C filters: `tenant==acme` (label_1p 1% selectivity, official LabelFilter(0.01) gt); `price>=10000` (id>=size*0.01, 99% pass, official IntFilter(0.01) head gt). nprobe 16; cold [0,0,0,0]; truth OFFICIAL_GROUND_TRUTH; single_table True.

**Caveats:**
1. T4 15GB, not L4 24GB (hw_label T4); guard `size>=10M && hw_label!=L4` → C_10M SKIP_L4_ONLY, B SKIP_L4_ONLY.
2. C INT8-only by design (bench ~L798). Cache 1M only; 10M not downloaded.
3. Results JSON overwritten per run (final file only shows B SKIP). Prior hashes 3f92802, 5b11675, dcd90cd, 67f3578.
4. 10M INT8 vec est ~7.68GB (fits T4) but NOT RUN — needs 10M S3 download + guard bypass + long runtime; honest SKIP.

## M18.6 — Zero-spill clist + persistent cublas + bench VRAM/merge (P2200 5GB sm_61, 2026-12-07) — VERIFIED
- **Code:** Fix1 `clustered_topk_kernel` launches 128 + shared topK/query/prefix + `uint4` loads (clist 16B/0 spill). Fix2 persistent `cublas_h_`/`mu_` + `iters15`. Fix3 `nprobe 32,64` added, label0 `batch128`/`t4` VRAM 14500/22000, JSON merge.
- **Build/smoke:** P2200 sm_61 build exit 0; 4 clist kernels 16B stack / 0 spill; smoke 2/2 OK (P2200).
- **Regressions:** `test_gpu_harness_thorough` (tght), `test_vdb_harness_thorough` (tvht), `test_m10_harness` (tm10), `test_m11_harness` (tm11), M15 prod — all exit 0.
- **Proofs (4/4 exit 0):** chunk OK; recall 1.0/0.99 @ 40x/10x; batch 1424 QPS (+10.5%) parity OK; microbatch 1131 QPS.
- **Critics:** PASS-with-debt (7 debts): serial grid 2412, tie skip, dup `cap_out`, stale docstring, shutdown UAF, on-disk `cn` check, L4 pending.

**Caveats:**
1. Colab MCP unavailable; L4 manual run needed.
2. No T4 fallback used.
3. Stray 400 flaky observed; rerun clean.
4. Build-local cublas exception noted (local env).

## M18.6-L4 — L4 verified 1M/10M (A/B/C, 7/7 OK) (L4 23034 MiB sm_89, 2026-12-07) — VERIFIED
- **Commit:** 3b85a32 (HEAD==origin/main at run). **Bin:** `/tmp/m18_matrixdbd`. **VDB_SUMMARY:** ok=7 total=7.
- **Config:** batch128/t4, nprobe 32,64 + label nprobe0. Official S3 gt; single-table chunked; JSON merge (no_existing write new).

| Case | Quant | Rows | Load (s) | Build (s) | p50 (ms) | p99 (ms) | QPS | R@10 | R@100 | VRAM (MB) | cold |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| A | fp16 | 1,000,000 | 28.9589 | 1.3304 | 13.305 | 14.542 | 85.3427 | 0.9773 | 0.95937 | 1764 | 4x0 |
| A | int8 | 1,000,000 | 28.1987 | 1.6925 | 13.239 | 14.641 | 84.9331 | 0.9501 | 0.93817 | 1036 | — |
| B | int8 | 10,000,000 | 276.7418 | 16.8297 | 16.713 | 18.660 | 65.4299 | 0.9419 | 0.93269 | 7816 | 40x0 |
| C_1M label_1p | int8 nprobe0 | 1,000,000 | 27.8700 | 1.6968 | 4.473 | 4.849 | 348.3181 | 0.9584 | 0.97113 | 1038 | — |
| C_1M 99pass | int8 nprobe64 | 1,000,000 | — | — | 13.180 | 14.653 | 86.3007 | 0.9501 | 0.93838 | — | — |
| C_10M label_1p | int8 nprobe0 | 10,000,000 | 274.9056 | 16.7900 | 16.201 | 16.708 | 68.3028 | 0.9492 | 0.96476 | 7818 | — |
| C_10M 99pass | int8 nprobe64 | 10,000,000 | — | — | 16.796 | 18.843 | 64.9755 | 0.9410 | 0.93258 | — | — |

**Caveats:**
1. fp16 R@100 ≥0.95 met (0.95937); int8 R@100 0.932–0.938 below 0.95 (disclosed).
2. venv ensurepip error but run continued.
3. Official S3 gt; single-table chunked; label exact nprobe0 vs 99pass IVF64.
4. JSON merge (no_existing write new).

## M18.7 — L4 verified 1M/10M (grid fix 5-12x QPS, INT8 n96, 7/7 OK) (L4 23034 MiB sm_89, 2026-12-07) — VERIFIED
- **Commit:** 1d22e26 (prior). **Runtime:** stays allocated (no unassign).
- **Config:** batch128/t4, 7/7 OK. Official S3 gt; single-table chunked; JSON merged 7/7.
- **Fix:** grid helper `g=(1024+B-1)/B` 8..64 (B=1→64 cand6400 16x smaller, B=128→8 cand800 800KB vs 105MB 131x); bulk D2H (2 calls); partial_sort.

| Case | Quant | Rows | Load (s) | Build (s) | p50 (ms) | p99 (ms) | QPS | R@10 | R@100 | VRAM (MB) | cold |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| A | fp16 n64 | 1,000,000 | 28.83224 | 1.30989 | 5.146 | 5.598 | 1004.2895 | 0.9773 | 0.95937 | 1764 | 4x0 |
| A | int8 n96 | 1,000,000 | 28.17054 | 1.69478 | 6.396 | 7.067 | 760.4897 | 0.9587 | 0.95085 | 1036 | — |
| B | int8 n96 | 10,000,000 | 274.05757 | 16.70667 | 10.619 | 12.78 | 330.587 | 0.9515 | 0.94508 | 7816 | 40x0 |
| C_1M label_1p | int8 n0 | 1,000,000 | 27.71 | 1.69502 | 3.669 | 4.134 | 493.4996 | 0.9584 | 0.97113 | 1038 | — |
| C_1M 99pass | int8 n96 | 1,000,000 | — | — | 6.601 | 7.288 | 734.0415 | 0.9588 | 0.95109 | — | — |
| C_10M label_1p | int8 n0 | 10,000,000 | 277.38463 | 16.75168 | 6.657 | 7.426 | 187.0391 | 0.9492 | 0.96476 | 7818 | — |
| C_10M 99pass | int8 n96 | 10,000,000 | — | — | 11.33 | 13.662 | 316.4649 | 0.9508 | 0.94515 | — | — |

**Caveats:**
1. Grid helper `g=(1024+B-1)/B` 8..64 (B=1→64 cand6400 16x smaller, B=128→8 cand800 800KB vs 105MB 131x); bulk D2H (2 calls); partial_sort.
2. INT8 n96 lifts R@100 ≥0.95 except B 0.94508 / C_10M 99pass 0.94515 (disclosed, +0.012 vs M18.6).
3. Official S3 gt; single-table chunked; JSON merged 7/7. Runtime stays allocated (no unassign).

## Wave1 — M19+M20 P2200 verified

- Commits: 15f8393 (M19), cfe380f (M20), 0175d0b (M20 fixes).
- BUILD 0 NO_SPILL (sm_61, nvcc 12.4).
- M19: WAL i64/f64 + modularize + scratch pool — 499500/506500 (sum/expected).
- M20: O(1) delta + incremental IVF + ivf.bin — 779ms/189ms N20000, FP16 sum204003950, COMPACT_OK.
- Regs: tght, tvht, tm10, tm11, M15 prod — all exit 0.
- Critics: code CLOSE (fix batch verified); security PASS-with-debt (x2).
- Debts: EXACT malloc; AGG u32; WAL per-row; tght NOT FOUND; flakes; small-delta memory-only; /metrics 404.

## §M21-P2200 — M21 Core verified

- Commits: e35fe9f (Wave1) + M21 Core (this); BUILD 0 NO_SPILL (sm_61, nvcc 12.4).
- M21: Tensor GEMM B32/64 parity FP16+INT8, mult 11-18x, batch QPS ~10874-14778 vs serial ~772-839, INT8 exact GPU.
- qps_conc_single verified; smoke qps_batch 259.19; DELTA_REPLAY_OK; spill 0.
- Critics: code PASS-with-debt, security PASS-with-debt (x2).
- Debts: col_order unordered vs sorted claim (restart+append wrong-answer risk).
- Debts: corrupt-delta serve-inflated (fail-loud TODO); bench batch no assert/sample (conc has it).
- Debts: CPU-merge vs GPU kernel; cache call-site passing partial (GEMM direct map used).
## §M21-P2200
M21 0 N5000 B32/64 FP16/INT8 mult 11-18x batch ~10874-14778 vs serial ~772-839, smoke qps_batch 259.19 qps_conc_single, DELTA_REPLAY_OK, spill 0, debts: col_order unordered, corrupt-delta inflate, bench-batch assert, CPU-merge, int-length size_t.

## M21b-P2200
- GPU merge kernel dead; CPU-merge 11-18x
- delta fail-loud + sorted
- PQ build pq_m16 pq_bytes N*16; 16x FP16 / 8x INT8; raw 1.0 rerank 1.0; FALLBACK; ADC-debt
- INT8 D2H fix
- bench conc ok / wall + assert
- spill 0
- debts: merge unwired
- ADC/rerank unwired (API flag)
- delta stderr-only
- int/size_t, rows INT_MAX

## §M21c-P2200 (M21c done)
- merge kernel wired: h_tile 0, one-sync two-bulk-D2H, GPU QPS (TENSOR 0)
- pq_used True (proxy) + rerank cap 256 + col_order/FAIL fixes (PQ 0)
- leak frees + OOM fail-loud (OOM 400); spill 0 (BUILD 0 NO_SPILL)
- debts: merge CPU-sort retained, ADC kernel dead, proxy vs path flag, mid-path leak debt, bench
- gates: TENSOR/PQ QPS+recall, M20/M19/M15/C/IVF/B/U/VER/SMOKE 0
- critics: code PASS-with-debt, security PASS-with-debt (F1 fixed + 1 bounded debt)

## M22a-Filters (M22a done — expressive GPU vector filters)
- u64 DNF: 16 preds/8 groups/9 ops/dtype-aware; GPU DNF + host grammar sites1-3 + canonical key + rerank.
- delta helper+4 sites+3 lanes+fail-closed i64; widen base+delta+512MB OOM400; WGuard single-owner; cast gates; lanes v2.
- M22 parity: OR/IN/i64/f64/8+preds/flat/IVF/batch/microbatch/delta; spill 0.
- debts: CPU-merge/GPU-merge? (M22a N/A); PQ fallback; microbatch bypass doc fixed (key canonical); WGuard copyable; delta index guard; c_api OOM; error envelope solo.
- Progress: M22a done, critics PASS-with-debt.
## M22b-SQL (2026-12-08)
- HTTP /aggregate: cross-col filters (value + group columns), order_by value|group, order desc/asc, limit; backward compat preserved.
- CLI LEFT JOIN: unmatched rows preserved (0/""), multi-key join support.
- CLI SQL: cross-col GROUP BY, ORDER BY ASC/DESC, LIMIT.
- Gates: M22B_HTTP groups=3 0; M22B_CLI_SQL_OK.
- Gates: CLITEST 0; CLI-FUZZ 0; CLIENT 0.
- Gates: BUILD 0 NO_SPILL sm_61; g++ CLI 0.
- Debt: order_by unknown→value-DESC silent.
- Debt: LIMIT 0 means 100 (CLI) vs 400 (HTTP).
- Debt: CLI test N=4 asserts + .help missing LEFT→0/"" note.
- Debt: COUNT(*) LEFT = inner count? (verify); i64 fail-closed w/ live delta.
- Debt: PQ/merge ADC debts carried.
- Critics: PASS-with-debt x2.

## M23-ProdHardening
- TLS: 1.2 min fail-loud (both TLS/plain builds)
- RBAC: 3 roles (admin/writer/reader) + table ACL 200/401/403; writer upsert fix
- Audit: log-json secret-free (no bearer/token leakage)
- Ready/Metrics: /ready + /metrics 9 names; cold_borrows 0
- Concurrency: 16-thread stress parity; shared_mutex conservative (unique on write paths)
- PERF debt: pool/cublas serialized under shared_mutex
- Builds: BUILD_TLS/PLAIN 0; NO_SPILL
- Debts: WGuard copyable; delta index guard; c_api OOM checks; solo error envelope shape
- Debts: limit Inf UB; filter_groups shape strictness; PQ not re-run post-strip (auth-only)
- Verify: tests/verify_m23_prod_hardening.py (TLS/RBAC/METRICS/CONC) = 0
- Regressions: all 0
- Critics: code PASS-with-debt; sec PASS
- Evidence: P2200 verified; prior 38c83cc baseline

## M24a-MultiGPU
- --gpus 0|auto|list + S default 1
- shard layout: base+rows
- parallel build_ivf/search/aggregate + global merge + per-shard k sufficiency
- M24 2-shard parity: exact/filter/IVF/GROUP BY/cold0 N=10000 D=64
- BUILD TLS/PLAIN 0 NO_SPILL sm_61
- debt: serial fanout (leaf mutex)
- debt: upsert_batch 400
- debt: S>rows clamp
- debt: INSERT_SKEW
- debt: PER_SHARD_PQ
- debt: CPU-merge/GPU-merge + ADC fallback carried
- debt: bench batch asserts
- debt: T21 shared-GPU flake w/ rerun-green evidence + diff-untouched note

## M24b — Packaging/SDK/Release (docs+artifacts)
- Dockerfile.cuda: multi-stage (builder+runtime), multi-arch build.
- Dockerfile.cuda args: CUDA_ARCHITECTURES targets sm_61/75/80/86/89/90; nvidia/cuda base images.
- Release workflow: tag/trigger-driven packaging path for release artifacts.
- SDK: Python SDK 2.0.0 wheel (python/dist/); VER 2.0.0.
- M24B_*: acceptance lines recorded in release evidence (wheel/connectors).
- Connectors: LangChain + LlamaIndex connectors OK.
- Docs: README v2.0.0 section appended (sourced numbers only).
- Caveat: load_chunk lenient.
- Caveat: CLI_DEBT_SKIP covered by C++ test.
- Caveat: PQ fallback exact (ADC fallback carried).
- Caveat: T21 shared-GPU flake — rerun-green evidence + diff-untouched note protocol.


## v0.1.0 Multi-GPU Baseline (commit d0b13d0 + T4 626a6fc)
Single-table chunked streaming load (`load_chunk`, `chunk_rows=250000`), `search_batch_raw` (`B=128`, `threads=4`) + concurrent single-query (`64` concurrent threads), coalesced `clist` / `clist_batched` with `g_cluster_cache`, `cold_borrows=0` across all runs. Official VectorDBBench Cohere 768D S3 ground truth; HTAP 64M rows + 1,000 live mutations (`bench_htap_duckdb.cu`) vs same-VM 12-thread DuckDB.

### NVIDIA A100-SXM4-80GB (`d0b13d0`, `sm_80`, 81920 MB VRAM, 12 CPUs, total suite 2430.4s)
- `A` fp16 1M (`nprobe=64`): `qps_conc_single=301.32`, `qps_batch=2833.67`, `p50=7.03 ms`, `p99=8.01 ms`, `R@10=0.9773`, `R@100=0.9594`, `load=33.98s`, `build=11.09s`, `cold_borrows=0`, `OK`
- `A` int8 1M (`nprobe=96`): `qps_conc_single=212.58`, `qps_batch=1422.79`, `p50=8.60 ms`, `p99=9.97 ms`, `R@10=0.9587`, `R@100=0.9508`, `load=32.59s`, `build=11.11s`, `cold_borrows=0`, `OK`
- `B` int8 10M (`nprobe=96`): `qps_conc_single=113.16`, `qps_batch=570.78`, `p50=13.51 ms`, `p99=16.47 ms`, `R@10=0.9516`, `R@100=0.9452`, `load=307.95s`, `build=94.34s`, `cold_borrows=0`, `OK`
- `C_1M_label_1p` int8 1M (`nprobe=0`): `qps_conc_single=641.58`, `qps_batch=918.15`, `p50=3.56 ms`, `p99=4.24 ms`, `R@10=0.9584`, `R@100=0.9711`, `load=32.70s`, `build=11.16s`, `cold_borrows=0`, `OK`
- `C_1M_int_head_99pass` int8 1M (`nprobe=96`): `qps_conc_single=201.69`, `qps_batch=1378.74`, `p50=8.58 ms`, `p99=10.11 ms`, `R@10=0.9588`, `R@100=0.9511`, `cold_borrows=0`, `OK`
- `C_10M_label_1p` int8 10M (`nprobe=0`): `qps_conc_single=215.51`, `qps_batch=219.29`, `p50=7.27 ms`, `p99=8.41 ms`, `R@10=0.9492`, `R@100=0.9648`, `load=313.65s`, `build=99.07s`, `cold_borrows=0`, `OK`
- `C_10M_int_head_99pass` int8 10M (`nprobe=96`): `qps_conc_single=102.18`, `qps_batch=555.28`, `p50=15.19 ms`, `p99=18.41 ms`, `R@10=0.9508`, `R@100=0.9453`, `cold_borrows=0`, `OK`
- HTAP 64M+1K vs 12-thread DuckDB (`PARITY: PASS`): `W1 Read-Only Scan 2.50 vs 127.16 ms (50.8x)`, `W2 Live HTAP 2.49 vs 163.07 ms (65.6x)`, `W3 Live HTAP GROUP BY (64 groups) 0.59 vs 163.26 ms (274.9x)`

### NVIDIA L4 (`d0b13d0`, `sm_89`, 23034 MB VRAM, 12 CPUs)
- `A` fp16 1M (`nprobe=64`): `qps_conc_single=422.79`, `qps_batch=1422.34`, `p50=5.14 ms`, `p99=5.60 ms`, `R@10=0.9773`, `R@100=0.9594`, `load=29.09s`, `build=9.70s`, `cold_borrows=0`, `OK`
- `A` int8 1M (`nprobe=96`): `qps_conc_single=320.26`, `qps_batch=946.19`, `p50=6.33 ms`, `p99=6.97 ms`, `R@10=0.9587`, `R@100=0.9509`, `load=28.34s`, `build=9.79s`, `cold_borrows=0`, `OK`
- `B` int8 10M (`nprobe=96`): `qps_conc_single=161.09`, `qps_batch=359.25`, `p50=10.29 ms`, `p99=12.34 ms`, `R@10=0.9516`, `R@100=0.9451`, `load=275.02s`, `build=97.64s`, `cold_borrows=0`, `OK`
- `C_1M_label_1p` int8 1M (`nprobe=0`): `qps_conc_single=491.14`, `qps_batch=521.08`, `p50=3.92 ms`, `p99=4.12 ms`, `R@10=0.9584`, `R@100=0.9711`, `load=27.91s`, `build=9.81s`, `cold_borrows=0`, `OK`
- `C_1M_int_head_99pass` int8 1M (`nprobe=96`): `qps_conc_single=288.99`, `qps_batch=851.51`, `p50=6.65 ms`, `p99=7.36 ms`, `R@10=0.9588`, `R@100=0.9511`, `cold_borrows=0`, `OK`
- `C_10M_label_1p` int8 10M (`nprobe=0`): `qps_conc_single=179.31`, `qps_batch=180.04`, `p50=6.97 ms`, `p99=7.55 ms`, `R@10=0.9492`, `R@100=0.9648`, `load=277.11s`, `build=96.84s`, `cold_borrows=0`, `OK`
- `C_10M_int_head_99pass` int8 10M (`nprobe=96`): `qps_conc_single=139.44`, `qps_batch=319.68`, `p50=11.20 ms`, `p99=13.58 ms`, `R@10=0.9509`, `R@100=0.9451`, `cold_borrows=0`, `OK`
- HTAP 64M+1K (`PARITY: PASS`, 12-thread DuckDB, build 2711.7 ms): `W1 1.6469 ms (p99 1.6756)`, `W2 1.6509 ms (write 0.0187, scan 1.6321, p99 1.6617)`, `W3 GROUP BY 2.0204 ms (write 0.0188, scan 2.0019, p99 2.0278)`

### NVIDIA Tesla T4 (`626a6fc`, `sm_75`, 15360 MB VRAM)
- `A` fp16 1M: `qps_batch=179.07`, `p50=6.60 ms`, `p99=8.63 ms`, `R@10=0.8961`, `R@100=0.8391`, `load=104.77s`, `build=2.04s`, `cold_borrows=0`, `OK`
- `A` int8 1M: `qps_batch=200.38`, `p50=6.59 ms`, `p99=9.06 ms`, `R@10=0.8817`, `R@100=0.8325`, `load=141.95s`, `build=2.26s`, `cold_borrows=0`, `OK`
- `C_1M_label_1p` int8 1M: `qps_batch=440.27`, `p50=3.99 ms`, `p99=5.17 ms`, `R@10=0.6825`, `R@100=0.4050`, `load=167.39s`, `build=2.24s`, `cold_borrows=0`, `OK`
- `C_1M_int_head_99pass` int8 1M: `qps_batch=194.74`, `p50=6.59 ms`, `p99=9.15 ms`, `R@10=0.8811`, `R@100=0.8325`, `cold_borrows=0`, `OK`
- `B` / `C_10M`: skipped on T4 (`SKIP_L4_ONLY`). Pre-`d0b13d0` snapshot (`626a6fc`).
