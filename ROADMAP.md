# Roadmap

Forward-looking plan. Shipped, verified results are in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) and the raw [`docs/METRICS_LEDGER.md`](docs/METRICS_LEDGER.md).

## v0.2 — Serving quality & packaging

- **PQ ADC serving:** product-quantization ADC path to lift INT8 recall while keeping VRAM and latency bounded.
- **Connector filter pushdown:** push metadata predicates closer to storage/scan for lower filtered-search overhead.
- **PyPI & GHCR publishing:** publish the Python SDK to PyPI and the CUDA server image to GHCR with versioned releases.

## v0.3 — Scale-out

- **Parallel multi-GPU:** shard vectors/columns across GPUs on one node with merged top-K and aggregate fan-in.
- **Distributed multi-node:** partitioned serving with routing, replication, and failure-aware query execution.

## Guardrails

- Every shipped claim stays tied to a reproducible command and a raw-ledger entry.
- No performance claim without hardware, batch mode, and recall/parity context.
