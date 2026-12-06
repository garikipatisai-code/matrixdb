---
spec: docs/specs/m13-killshot.md
status: draft
approved_by:
approved_at:
files:
  - benchmarks/bench_m13_killshot.py
  - scripts/run_m13_colab_l4.sh
  - docs/METRICS_LEDGER.md
  - FINDINGS.md
  - README.md
  - docs/plans/m13-killshot.md
  - docs/plans/m13-evidence.json
allow:
  - docs/plans/m13-evidence.json
prior_hashes:
  - b36e52b
  - f2c9ff2
  - 89e7567
---

# M13 Killshot Plan

## Goal

Deliver a single reproducible killshot benchmark that proves the M13 vector
search stack (Qdrant in-memory with payload indexes, DuckDB array_dot_product
scoring, fp16-primary matrix) beats the recorded baselines on the agreed
recall/latency envelope, and capture the run as ledger + findings + evidence
without touching production code paths.

## Architecture

```mermaid
flowchart TD
  A[bench_m13_killshot.py] --> B[Qdrant :memory: + payload indexes]
  A --> C[DuckDB array_dot_product scoring]
  A --> D[fp16-primary matrix]
  B --> E[recall/latency capture]
  C --> E
  D --> E
  E --> F[METRICS_LEDGER.md]
  E --> G[FINDINGS.md]
  E --> H[m13-evidence.json]
  A --> I[run_m13_colab_l4.sh]
  I --> A
```

## Tech Stack

- Python benchmark harness (`benchmarks/bench_m13_killshot.py`)
- Qdrant in-memory mode with payload indexes
- DuckDB `array_dot_product` for scoring
- fp16-primary embedding matrix
- Colab L4 runner shell script
- Markdown ledger/findings + JSON evidence stub

## Spec

- R1: Reproduce baseline recall/latency numbers from prior hashes b36e52b, f2c9ff2, 89e7567.
- R2: Use Qdrant `:memory:` with payload indexes for candidate retrieval.
- R3: Score with DuckDB `array_dot_product` over the fp16-primary matrix.
- R4: Emit metrics to `docs/METRICS_LEDGER.md` and narrative to `FINDINGS.md`.
- R5: Produce `docs/plans/m13-evidence.json` as the machine-checkable stub.

## Global Constraints

- No production code changes; benchmark + docs only.
- Free-only compute (local GPU / free-tier Colab); no paid API calls.
- No secrets in any artifact.
- Evidence stub is the only file this plan may mutate post-approval.

## Lean Constraints

- Minimum harness that exercises the three retrieval/scoring choices.
- No speculative abstraction; one script, one runner, three docs.
- Reuse existing ledger/findings formats rather than inventing new ones.

## Review Focus

- Recall/latency numbers match prior-hash baselines within tolerance.
- Qdrant payload-index and DuckDB scoring wiring is correct.
- fp16-primary matrix is actually exercised, not silently upcast.
- Evidence stub schema is valid JSON with TODO sha placeholder.

## Decisions

- Qdrant `:memory:` — zero-setup, reproducible, no server dependency.
- Payload indexes — required for filtered candidate retrieval parity.
- DuckDB `array_dot_product` — single-call scoring, matches baseline math.
- fp16-primary matrix — primary precision path under test.

## Tasks

| ID | Task | Verify |
|----|------|--------|
| T1 | Write `benchmarks/bench_m13_killshot.py` harness (Qdrant :memory:, DuckDB scoring, fp16 matrix) | `python benchmarks/bench_m13_killshot.py --check` |
| T2 | Add `scripts/run_m13_colab_l4.sh` runner and update `docs/METRICS_LEDGER.md`, `FINDINGS.md`, `README.md` | `bash scripts/run_m13_colab_l4.sh --dry-run` |
| T3 | Emit `docs/plans/m13-evidence.json` stub and confirm schema | `python -c "import json;json.load(open('docs/plans/m13-evidence.json'))"` |

## Task Notes

- T1: keep harness single-file; no shared lib extraction.
- T2: runner must be idempotent; ledger append-only.
- T3: stub carries `plan_sha256: TODO` until plan is finalized.

## Requirement Coverage

- R1 → T1, T2
- R2 → T1
- R3 → T1
- R4 → T2
- R5 → T3

## Test Integrity

- Verify commands are read-only/dry-run; no network, no paid calls.
- Evidence stub validated by JSON parse only.
- No test weakened to pass; baselines cited from prior hashes.

## Self-review

- Scope limited to benchmark + docs; allow-list respected.
- All spec requirements mapped to tasks.
- Free-only, no-secrets constraints restated.
- Prior hashes b36e52b, f2c9ff2, 89e7567 cited for baseline provenance.