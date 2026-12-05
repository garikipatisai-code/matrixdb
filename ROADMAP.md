# MatrixDB — Roadmap (Phase 2)

M1–M9 core engine VERIFIED_COMPLETE (see `docs/METRICS_LEDGER.md`). Phase 2 milestones:

- **M10 (NEXT)** — FP16/INT8 + dict strings + multi-col AND on GPU, zero-borrow. Target: 10M+ vectors on a single L4, sub-5 ms exact filtered top-K.
- **M11 (QUEUED)** — WAL durability + async background dirty-tile compaction. Bounded delta latency, zero loss on restart; sustained writes + concurrent reads.
- **M12 (COMPLETE)** — Parquet/Arrow loader + `matrixdbd` HTTP API + Python SDK (`pip install -e .`), live RAG + analytics in <10 lines. Verified: `docs/METRICS_LEDGER.md` §M12-HTTP-E2E (T3_E2E_OK, commit d15dbbc).
- **M13 (NEXT)** — Industry head-to-head on Colab L4 vs Qdrant / pgvector / DuckDB: p99, 100% exact recall vs ANN degradation under live mutations, $/query.

M1–M12 VERIFIED_COMPLETE. M13 active next.