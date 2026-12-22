# SPDX-License-Identifier: Apache-2.0
"""Qdrant as the first-stage engine: dense vectors (HNSW) and BM25 sparse vectors in one collection.

The local index stays the source of truth for documents and chunk offsets; Qdrant holds, per chunk row,
a ``dense`` vector, a ``bm25`` sparse vector and a small payload (document row, source, ACL) for filters.

    embedded   QdrantClient(path=...) or ":memory:"   no server; exact search; fine up to ~20k chunks
    server     QdrantClient(url=...)                  HNSW index, quantization, replicas, filters at scale

BM25 in Qdrant: each chunk stores tf / (tf + k1 * (1 - b + b * len / avg_len)) per term, the query stores
1 per term, and the collection applies IDF (``Modifier.IDF``). That reproduces the local BM25 ranking up to
ties, with IDF maintained by Qdrant as points are added.
"""
from __future__ import annotations

import warnings
from typing import Iterable

import numpy as np

from .index import SearchIndex, indexed_text


class QdrantStage:
    def __init__(self, index: SearchIndex, client, collection: str = 'chunks'):
        self.index, self.client, self.collection = index, client, collection

    @classmethod
    def connect(cls, index: SearchIndex, url: str | None = None, path: str | None = None, api_key: str | None = None,
                collection: str = 'chunks', **kwargs) -> 'QdrantStage':
        try:
            from qdrant_client import QdrantClient
        except ImportError as exc:
            raise ImportError("Qdrant support needs: pip install 'enterprise-search[qdrant]'") from exc
        if url:
            client = QdrantClient(url=url, api_key=api_key, **kwargs)
        elif path == ':memory:' or path is None:
            client = QdrantClient(':memory:')
        else:
            client = QdrantClient(path=path)
        return cls(index, client, collection)

    # -- upload -----------------------------------------------------------------------------------
    def upload(self, batch: int = 256, hnsw_m: int = 16, ef_construct: int = 100, quantization: str | None = None,
               sparse: bool = True, recreate: bool = False, progress=None, wait_indexed: bool = False) -> dict:
        from qdrant_client import models as m
        index = self.index
        if self.client.collection_exists(self.collection):
            if not recreate:
                raise ValueError(f'Collection {self.collection!r} exists; pass recreate=True to replace it')
            self.client.delete_collection(self.collection)
        dense_cfg = {}
        if index.vectors is not None:
            quant = None
            if quantization == 'scalar':
                quant = m.ScalarQuantization(scalar=m.ScalarQuantizationConfig(type=m.ScalarType.INT8, quantile=0.99, always_ram=True))
            elif quantization == 'binary':
                quant = m.BinaryQuantization(binary=m.BinaryQuantizationConfig(always_ram=True))
            elif quantization:
                raise ValueError("quantization must be None, 'scalar' or 'binary'")
            dense_cfg = {'dense': m.VectorParams(size=int(index.vectors.shape[1]), distance=m.Distance.COSINE,
                                                 hnsw_config=m.HnswConfigDiff(m=hnsw_m, ef_construct=ef_construct),
                                                 quantization_config=quant)}
        sparse_cfg = {'bm25': m.SparseVectorParams(modifier=m.Modifier.IDF)} if sparse else None
        self.client.create_collection(self.collection, vectors_config=dense_cfg, sparse_vectors_config=sparse_cfg)
        bm25, tok = index.bm25, index.bm25.tokenizer
        rows = np.flatnonzero(index.chunks['alive'])
        for at in range(0, len(rows), batch):
            points = []
            for row in rows[at:at + batch]:
                row = int(row)
                doc_row = index.doc_row(row)
                vectors: dict = {}
                if index.vectors is not None:
                    vectors['dense'] = np.asarray(index.vectors[row], np.float32).tolist()
                if sparse:
                    counts = tok.counts(indexed_text(index._document(doc_row)[2], index.chunk_text(row)))
                    norm = bm25.k1 * (1 - bm25.b + bm25.b * sum(counts.values()) / max(bm25.avg_len, 1e-9))
                    pairs = sorted((bm25.vocab[t], tf / (tf + norm)) for t, tf in counts.items() if t in bm25.vocab)
                    vectors['bm25'] = m.SparseVector(indices=[i for i, _ in pairs], values=[v for _, v in pairs])
                payload = {'doc': doc_row, 'source': index._document(doc_row)[1], 'acl': sorted(index._doc_acl.get(doc_row, ()))}
                points.append(m.PointStruct(id=row, vector=vectors, payload=payload))
            self.client.upsert(self.collection, points=points, wait=True)
            if progress:
                progress(at + len(points))
        with warnings.catch_warnings():          # embedded mode has no payload indexes and says so
            warnings.simplefilter('ignore')
            self.client.create_payload_index(self.collection, 'source', m.PayloadSchemaType.KEYWORD)
            self.client.create_payload_index(self.collection, 'acl', m.PayloadSchemaType.KEYWORD)
        return {'points': int(len(rows)), 'dense': index.vectors is not None, 'sparse': sparse,
                'hnsw_m': hnsw_m, 'ef_construct': ef_construct, 'quantization': quantization}

    # -- first-stage interface (same as the local stage) ------------------------------------------
    def prepare(self, sources: Iterable[str] | None, principals: Iterable[str] | None):
        from qdrant_client import models as m
        must = []
        if sources:
            must.append(m.FieldCondition(key='source', match=m.MatchAny(any=list(sources))))
        if principals is not None:
            readable = [m.IsEmptyCondition(is_empty=m.PayloadField(key='acl'))]
            if list(principals):
                readable.append(m.FieldCondition(key='acl', match=m.MatchAny(any=list(principals))))
            must.append(m.Filter(should=readable))
        return m.Filter(must=must) if must else None

    def lexical(self, query: str, k: int, flt=None) -> list[tuple[int, float]]:
        from qdrant_client import models as m
        vocab = self.index.bm25.vocab
        ids = sorted({vocab[t] for t in self.index.bm25.tokenizer.terms(query) if t in vocab})
        if not ids:
            return []
        result = self.client.query_points(self.collection, query=m.SparseVector(indices=ids, values=[1.0] * len(ids)),
                                          using='bm25', limit=k, query_filter=flt, with_payload=False)
        return [(int(p.id), float(p.score)) for p in result.points]

    def dense(self, vector: np.ndarray, k: int, flt=None, ef: int | None = None, exact: bool = False) -> list[tuple[int, float]]:
        from qdrant_client import models as m
        params = m.SearchParams(hnsw_ef=ef, exact=exact) if (ef or exact) else None
        result = self.client.query_points(self.collection, query=np.asarray(vector, np.float32).tolist(), using='dense',
                                          limit=k, query_filter=flt, with_payload=False, search_params=params)
        return [(int(p.id), float(p.score)) for p in result.points]

    def hybrid(self, query: str, vector: np.ndarray, k: int, flt=None, prefetch: int = 100) -> list[tuple[int, float]]:
        """Server-side reciprocal rank fusion of the sparse and dense searches, in one request."""
        from qdrant_client import models as m
        vocab = self.index.bm25.vocab
        ids = sorted({vocab[t] for t in self.index.bm25.tokenizer.terms(query) if t in vocab})
        prefetches = [m.Prefetch(query=np.asarray(vector, np.float32).tolist(), using='dense', limit=prefetch, filter=flt)]
        if ids:
            prefetches.append(m.Prefetch(query=m.SparseVector(indices=ids, values=[1.0] * len(ids)), using='bm25', limit=prefetch, filter=flt))
        result = self.client.query_points(self.collection, prefetch=prefetches, query=m.FusionQuery(fusion=m.Fusion.RRF),
                                          limit=k, with_payload=False)
        return [(int(p.id), float(p.score)) for p in result.points]
