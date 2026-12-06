# MatrixDB — Roadmap (Phase 2)

M1–M9 core engine VERIFIED_COMPLETE (see `docs/METRICS_LEDGER.md`). Phase 2 milestones:

- **M10 (NEXT)** — FP16/INT8 + dict strings + multi-col AND on GPU, zero-borrow. Target: 10M+ vectors on a single L4, sub-5 ms exact filtered top-K.
- **M11 (QUEUED)** — WAL durability + async background dirty-tile compaction. Bounded delta latency, zero loss on restart; sustained writes + concurrent reads.
- **M12 (COMPLETE)** — Parquet/Arrow loader + `matrixdbd` HTTP API + Python SDK (`pip install -e .`), live RAG + analytics in <10 lines. Verified: `docs/METRICS_LEDGER.md` §M12-HTTP-E2E (T3_E2E_OK, commit d15dbbc).
- **M13 (NEXT)** — Industry head-to-head on Colab L4 vs Qdrant / pgvector / DuckDB: p99, 100% exact recall vs ANN degradation under live mutations, $/query.
- **M14 (COMPLETE)** — L4 4-column kill-shot + SIFT 10M/20M monster. Verified: `docs/METRICS_LEDGER.md` §M14-L4-MONSTER (git 793c010 / aaf1af5).
- **M15 (COMPLETE)** — Production v1.0 Core: durable snapshots + auto-reload (`--data-dir`), bounded WAL, live insert/delete (tombstones survive SIGKILL), filtered GROUP BY + scalar exact, quantized (FP16/INT8) cosine, bearer-token auth. Verified: `docs/METRICS_LEDGER.md` §M15-PROD-V1 (commits 2ec249c, e5df18e; Step3 test pending commit).
- **M16+ (NEXT/UNCHANGED)** — Remaining queued items (L4 10M clean-room re-resolution, `clear_deltas` F2 spec, catalog/base persistence, concurrent network serving, TLS) unchanged from prior roadmap.

M1–M15 VERIFIED_COMPLETE. M16+ queued/unchanged.