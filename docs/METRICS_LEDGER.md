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