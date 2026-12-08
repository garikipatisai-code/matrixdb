"""Minimal LlamaIndex-style vector store adapter for MatrixDB (stdlib + client only)."""

try:
    import llama_index  # noqa: F401
    _HAS_LLAMAINDEX = True
except Exception:
    _HAS_LLAMAINDEX = False


class MatrixDBLlamaVectorStore:
    def __init__(self, client, table="default", embed_fn=None):
        self.client = client
        self.table = table
        self.embed_fn = embed_fn
        self._nodes = {}  # row_id -> {"text": str, "metadata": dict}

    def _embed(self, text):
        fn = self.embed_fn
        if fn is None:
            raise ValueError("embed_fn is required to embed text")
        if hasattr(fn, "embed_query"):
            return fn.embed_query(text)
        if hasattr(fn, "get_text_embedding"):
            return fn.get_text_embedding(text)
        if hasattr(fn, "embed_documents"):
            return fn.embed_documents([text])[0]
        return fn(text)

    def _node_get(self, node, key, default=None):
        if isinstance(node, dict):
            return node.get(key, default)
        return getattr(node, key, default)

    def add(self, nodes):
        out = []
        for node in nodes:
            text = self._node_get(node, "text", "") or ""
            metadata = self._node_get(node, "metadata", {}) or {}
            node_id = self._node_get(node, "id", None)
            if node_id is None:
                node_id = self._node_get(node, "node_id", None)
            vec = self._embed(text)
            fields = dict(metadata)
            fields["text"] = text
            res = self.client.insert(self.table, vec, **fields)
            rid = int(res.get("row", res.get("id", node_id)))
            self._nodes[rid] = {"text": text, "metadata": dict(metadata), "id": node_id}
            out.append(rid)
        return out

    def _matches_filters(self, metadata, filters):
        if not filters:
            return True
        if callable(filters):
            return bool(filters(metadata))
        if isinstance(filters, dict):
            for k, v in filters.items():
                if metadata.get(k) != v:
                    return False
            return True
        # best-effort: support LlamaIndex-like MetadataFilters(filters=[...])
        flist = getattr(filters, "filters", None)
        if flist is None:
            return True
        for f in flist:
            key = getattr(f, "key", None)
            val = getattr(f, "value", None)
            if key is not None and metadata.get(key) != val:
                return False
        return True

    def query(self, query_text_or_vector, k=4, filters=None):
        if isinstance(query_text_or_vector, str):
            qv = self._embed(query_text_or_vector)
        else:
            qv = list(query_text_or_vector)
        res = self.client.vector_search(self.table, qv, k=k, cosine=True)
        ids = list(res.get("ids", []))
        scores = list(res.get("scores", [0.0] * len(ids)))
        hits = []
        for rid, score in zip(ids, scores):
            rid = int(rid)
            node = self._nodes.get(rid, {"text": "", "metadata": {}, "id": None})
            meta = dict(node.get("metadata", {}))
            if not self._matches_filters(meta, filters):
                continue
            hits.append({"id": rid, "score": float(score), "text": node.get("text", ""), "metadata": meta, "node_id": node.get("id")})
        return hits[:k]

    def delete(self, ids):
        for rid in ids or []:
            rid = int(rid)
            try:
                self.client.delete(self.table, rid)
            except Exception:
                pass
            self._nodes.pop(rid, None)
        return True
