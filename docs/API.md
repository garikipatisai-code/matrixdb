# MatrixDB API Reference

MatrixDB exposes an HTTP/1.1 JSON API from a single binary. Endpoints accept/return `application/json` unless noted. Mutating endpoints require auth when an API key or RBAC file is configured.

## CLI Flags

| Flag | Description |
|---|---|
| `--http <addr>` | Bind address for the HTTP server (e.g. `0.0.0.0:8080`). |
| `--data-dir <path>` | Durable dir for `wal.log`, `ivf.bin`, `delta.bin`, snapshots. Required for restart. |
| `--api-key <key>` | Static bearer key. Requests send `Authorization: Bearer <key>`. |
| `--rbac-file <path>` | RBAC policy mapping keys/roles to allowed endpoints/actions. |
| `--tls-cert <path>` | PEM TLS certificate (enables HTTPS with `--tls-key`). |
| `--tls-key <path>` | PEM TLS private key. |
| `--gpus <ids>` | Comma-separated GPU device ids (e.g. `0` or `0,1`) for sharding. |
| `--log-json` | Emit structured JSON logs. |

```sh
./matrixdb --http 0.0.0.0:8080 --data-dir ./data --gpus 0 --api-key "$MATRIXDB_API_KEY" --log-json
```

## Authentication

- **Bearer key**: `Authorization: Bearer <key>` (matches `--api-key` or an `--rbac-file` entry).
- **RBAC**: when `--rbac-file` is set, role controls allowed endpoints/methods; denied requests return `403`.
- **Audit**: authorized/denied requests are recorded (JSON when `--log-json` is set).

## Endpoints

### `POST /tables/{name}/load_raw` — load columnar/vector payload into VRAM
Request:
```json
{"table":"items","columns":{"id":{"type":"int64","data":[1,2]},"price":{"type":"float32","data":[9.5,12.0]}},"vectors":{"dim":768,"dtype":"fp16","data":[[0.1,0.2],[0.3,0.4]]}}
```
Response: `{"ok":true,"rows_loaded":2,"vector_rows":2,"dim":768}`

### `POST /tables/{name}/load_chunk` — stream a chunk for large imports
Request:
```json
{"table":"items","chunk_id":2,"eof":false,"columns":{"id":{"type":"int64","data":[1001]}},"vectors":{"dim":768,"dtype":"fp16","data":[[0.01,0.02]]}}
```
Response: `{"ok":true,"chunk_id":2,"rows_loaded":1,"eof":false}`

### `POST /tables/{name}/build_ivf` — build IVF-Flat index over resident vectors
Request:
```json
{"table":"items","nlist":1024,"metric":"l2","dtype":"fp16"}
```
Response: `{"ok":true,"index":"ivf_flat","nlist":1024,"vectors_indexed":1000000,"build_ms":30100}`

### `POST /tables/{name}/vector_search` — single top-k search with optional filter
Request:
```json
{"table":"items","vector":[0.1,0.2,0.3],"top_k":10,"nprobe":32,"filter":{"column":"price","op":"<=","value":20.0}}
```
Response:
```json
{"ok":true,"ids":[42,7,19],"scores":[0.012,0.019,0.031],"top_k":10,"nprobe":32,"tombstones_filtered":0}
```

### `POST /tables/{name}/search_batch` — batched vector search
Request:
```json
{"table":"items","vectors":[[0.1,0.2],[0.3,0.4]],"top_k":10,"nprobe":32,"filter":null}
```
Response:
```json
{"ok":true,"batch":[{"ids":[1,9],"scores":[0.01,0.02]},{"ids":[3,8],"scores":[0.03,0.04]}],"count":2}
```

### `POST /tables/{name}/aggregate` — GPU aggregate with optional filter/grouping
Request:
```json
{"table":"items","op":"sum","column":"price","filter":{"column":"price","op":">","value":0.0},"group_by":"category_id"}
```
Response:
```json
{"ok":true,"op":"sum","groups":[{"key":1,"value":15230.5},{"key":2,"value":9810.0}],"rows_scanned":1000000}
```

### `POST /tables/{name}/insert` — insert rows/vectors into the delta store
Request:
```json
{"table":"items","rows":[{"id":1000001,"price":19.0}],"vectors":{"dim":768,"dtype":"fp16","data":[[0.1,0.2]]}}
```
Response: `{"ok":true,"inserted":1,"delta_rows":3401}`

### `POST /tables/{name}/delete` — tombstone rows by id
Request:
```json
{"table":"items","ids":[42,7]}
```
Response: `{"ok":true,"deleted":2,"tombstones":1202}`

### `POST /tables/{name}/compact` — fold delta/tombstones into base segments
Request: `{"table":"items","rebuild_index":true}`
Response: `{"ok":true,"tombstones_purged":1200,"delta_rows_merged":3400,"compacted_ms":85}`

### `GET /health` — liveness
Response: `{"ok":true,"status":"healthy"}`

### `GET /ready` — readiness (loaded and serving)
Response: `{"ok":true,"status":"ready","tables_loaded":1,"gpus":[0]}`

### `GET /metrics` — Prometheus exposition
Returns `text/plain; version=0.0.4` for Prometheus scraping.

## Prometheus Metrics

| Metric | Type | Description |
|---|---|---|
| `matrixdb_requests_total{endpoint,status}` | counter | HTTP requests by endpoint and status code. |
| `matrixdb_request_latency_seconds{endpoint}` | histogram | Request latency distribution. |
| `matrixdb_rows_loaded` | gauge | Resident row count per table. |
| `matrixdb_vectors_loaded` | gauge | Resident vector count per table. |
| `matrixdb_delta_rows` | gauge | Uncompacted delta rows. |
| `matrixdb_tombstones` | gauge | Active tombstone count. |
| `matrixdb_cold_borrows_total` | counter | Host borrow events on query path (target `0`). |
| `matrixdb_vram_bytes_used{gpu}` | gauge | VRAM bytes used per GPU. |
| `matrixdb_compactions_total` | counter | Completed compaction runs. |
| `matrixdb_wal_fsync_seconds` | histogram | WAL fsync latency. |

## Request Conventions

- `table` identifies the target resident table/index namespace.
- `dtype` for vectors is `fp16` or `int8`; `metric` defaults to `l2` for IVF builds.
- `nprobe` controls recall/latency tradeoff for vector search; higher probes scan more clusters.
- `filter` is a simple predicate object (`column`, `op`, `value`) applied on device.
- Batch endpoints prefer throughput; single-vector endpoints prefer low per-request latency.

## Error Shape

Non-2xx responses return:
```json
{"ok":false,"error":"unauthorized","message":"missing or invalid bearer token"}
```
Codes: `400` invalid request, `401` unauthorized, `403` forbidden (RBAC), `404` unknown table/endpoint, `409` conflict (e.g. index not built), `500` internal error.
