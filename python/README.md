# matrixdb

Python SDK for the [MatrixDB](https://github.com/garikipatisai-code/matrixdb) HTTP API.

## Install

```bash
pip install matrixdb
```

Optional connectors:

```bash
pip install "matrixdb[langchain]"
pip install "matrixdb[llamaindex]"
```

## Quickstart (HTTP client)

Requires a running MatrixDB HTTP server.

```python
from matrixdb import MatrixDBClient

client = MatrixDBClient("http://localhost:8080")
client.ready()

# Load vectors from a Parquet file (vector column + dim required).
client.load_parquet("docs", "docs.parquet", vector="vector", dim=128)
client.build_ivf("docs", 32)

hits = client.search_batch("docs", queries, k=10)
rows = client.aggregate("sales", "amount", op="sum", group_by="region")
```

For raw ingest, use `client.load_chunk(table, raw_bytes)` with the MatrixDB chunk envelope format.

TLS: HTTPS verifies certs by default. Pass `ssl_context=` for a custom context, or `verify_tls=False` to opt in to unverified HTTPS.

## LangChain

```python
from matrixdb import MatrixDBVectorStore

store = MatrixDBVectorStore.from_texts(
    texts,
    embedding=my_embeddings,
    base_url="http://localhost:8080",
    collection="demo",
)
docs = store.similarity_search("vector search", k=4)
```

## LlamaIndex

```python
from matrixdb import MatrixDBLlamaVectorStore

store = MatrixDBLlamaVectorStore(base_url="http://localhost:8080", collection="demo")
store.add(nodes)
results = store.query(query_embedding, k=4)
```

## Scope

`matrixdb` is a client SDK. It talks to a MatrixDB HTTP server and does not embed
the database engine in-process. Vector search uses IVF indexing (GPU-accelerated
when the server is built with GPU support).
