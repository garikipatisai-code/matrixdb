"""Minimal LangChain-style vector store adapter for MatrixDB (stdlib + client only)."""

try:
    from langchain_core.documents import Document
except Exception:  # optional dep
    class Document:  # type: ignore[no-redef]
        def __init__(self, page_content="", metadata=None):
            self.page_content = page_content
            self.metadata = metadata or {}

        def __repr__(self):
            return f"Document(page_content={self.page_content!r}, metadata={self.metadata!r})"


class MatrixDBVectorStore:
    def __init__(self, client, collection="default", table=None, embedding_function=None, metric="cosine"):
        self.client = client
        self.collection = table or collection
        self.embedding_function = embedding_function
        self.metric = metric
        self._docs = {}  # row_id -> {"text": str, "metadata": dict}

    def _embed_docs(self, texts):
        fn = self.embedding_function
        if fn is None:
            raise ValueError("embedding_function is required to embed texts")
        if hasattr(fn, "embed_documents"):
            return list(fn.embed_documents(texts))
        return [fn(t) for t in texts]

    def _embed_query(self, query):
        fn = self.embedding_function
        if fn is None:
            raise ValueError("embedding_function is required to embed query")
        if hasattr(fn, "embed_query"):
            return fn.embed_query(query)
        if hasattr(fn, "embed_documents"):
            return fn.embed_documents([query])[0]
        return fn(query)

    def add_texts(self, texts, metadatas=None, ids=None):
        metadatas = metadatas or [{} for _ in texts]
        ids = ids or [None for _ in texts]
        vectors = self._embed_docs(list(texts))
        out = []
        for text, meta, vec, row_id in zip(texts, metadatas, vectors, ids):
            fields = dict(meta or {})
            fields["text"] = text
            if row_id is not None:
                fields["row"] = int(row_id)
            res = self.client.insert(self.collection, vec, **fields)
            rid = res.get("row", res.get("id", row_id))
            if rid is None:
                raise RuntimeError(f"insert did not return row id: {res!r}")
            rid = int(rid)
            self._docs[rid] = {"text": text, "metadata": dict(meta or {})}
            out.append(rid)
        return out

    @classmethod
    def from_texts(cls, texts, embedding=None, metadatas=None, ids=None, client=None, collection="default", table=None, metric="cosine", **kwargs):
        if client is None:
            raise ValueError("client is required")
        store = cls(client=client, collection=collection, table=table, embedding_function=embedding, metric=metric)
        store.add_texts(texts=texts, metadatas=metadatas, ids=ids)
        return store

    def _matches_filter(self, metadata, filt):
        if not filt:
            return True
        if callable(filt):
            return bool(filt(metadata))
        for k, v in filt.items():
            if metadata.get(k) != v:
                return False
        return True

    def similarity_search_with_score(self, query, k=4, filter=None):
        qv = self._embed_query(query)
        res = self.client.vector_search(
            self.collection, qv, k=k, cosine=(self.metric == "cosine")
        )
        ids = list(res.get("ids", []))
        scores = list(res.get("scores", [0.0] * len(ids)))
        out = []
        for rid, score in zip(ids, scores):
            rid = int(rid)
            doc = self._docs.get(rid, {"text": "", "metadata": {}})
            meta = dict(doc.get("metadata", {}))
            if not self._matches_filter(meta, filter):
                continue
            out.append((Document(page_content=doc.get("text", ""), metadata=meta), float(score)))
        if filter:
            # client-side filter may reduce results; fetch was best-effort at k.
            return out[:k]
        return out[:k]

    def similarity_search(self, query, k=4, filter=None):
        return [doc for doc, _ in self.similarity_search_with_score(query, k=k, filter=filter)]

    def delete(self, ids=None, **kwargs):
        ids = ids or kwargs.get("ids")
        if ids is None:
            return False
        for rid in ids:
            rid = int(rid)
            try:
                self.client.delete(self.collection, rid)
            except Exception:
                pass
            self._docs.pop(rid, None)
        return True
