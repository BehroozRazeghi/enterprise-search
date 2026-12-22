# SPDX-License-Identifier: Apache-2.0
"""One object that wires index, retriever, reranker, answerer and tracer together for the CLI and the API."""
from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Iterable

from .answer import AnswerConfig, Answerer
from .index import SearchIndex, build_index
from .llm import make_client
from .models import Answer, Document
from .rerank import make_reranker
from .retrieval import Retriever, SearchConfig, SearchResult
from .tracing import Tracer

DEFAULT_INDEX = os.environ.get('ESEARCH_INDEX', '.esearch')


class SearchService:
    def __init__(self, index_path: str | Path = DEFAULT_INDEX, *, reranker: str | None = None, llm: str = 'auto',
                 model: str | None = None, base_url: str | None = None, qdrant_url: str | None = None,
                 qdrant_collection: str = 'chunks', search: SearchConfig | None = None, answer: AnswerConfig | None = None):
        self.index_path = Path(index_path)
        self._settings = dict(reranker=reranker, qdrant_url=qdrant_url, qdrant_collection=qdrant_collection)
        self.search_config, self.answer_config = search or SearchConfig(), answer or AnswerConfig()
        self.tracer = Tracer()
        self.client = make_client(llm, model, base_url)
        self._lock = threading.RLock()
        self._load()

    def _load(self) -> None:
        self.index = SearchIndex(self.index_path)
        client = self.client
        stage = None
        if self._settings['qdrant_url']:
            from .qdrant_store import QdrantStage
            stage = QdrantStage.connect(self.index, url=self._settings['qdrant_url'], api_key=os.environ.get('QDRANT_API_KEY'),
                                        collection=self._settings['qdrant_collection'])
        self.reranker = make_reranker(self._settings['reranker'], client)
        self.retriever = Retriever(self.index, self.reranker, self.search_config, self.tracer, stage)
        self.answerer = Answerer(self.index, client, self.answer_config, self.tracer)

    def search(self, query: str, **kwargs) -> SearchResult:
        return self.retriever.search(query, **kwargs)

    def ask(self, question: str, **kwargs) -> Answer:
        result = self.retriever.search(question, **kwargs)
        answer = self.answerer.answer(question, result.hits)
        answer.timings_ms = {**{f'search.{k}': v for k, v in result.timings_ms.items()}, **answer.timings_ms}
        answer.timings_ms['total'] = round(result.timings_ms.get('total', 0.0) + answer.timings_ms.get('generate', 0.0), 1)
        return answer

    def add_documents(self, documents: Iterable[Document]) -> dict:
        """Update the index in place and reload it. Not supported while a Qdrant collection is attached,
        because the collection would go out of step with the local chunk rows."""
        if self._settings['qdrant_url']:
            raise RuntimeError('Re-run `esearch index` and `esearch qdrant-upload` to update a Qdrant-backed index')
        with self._lock:
            embedder = self.index.embedder
            self.index.close()
            index = build_index(self.index_path, documents, embedder=embedder)
            stats = index.meta['last_build']
            index.close()
            self._load()
        return stats

    def describe(self) -> dict:
        meta = self.index.meta
        return {'documents': meta['documents'], 'chunks': meta['chunks'], 'sources': self.index.sources,
                'chunking': meta['chunking'], 'embedder': meta['embedder'], 'modes': ['bm25'] if self.index.vectors is None else ['bm25', 'hybrid', 'dense'],
                'default_mode': self.retriever.available_mode(),
                'reranker': getattr(self.reranker, 'name', None), 'first_stage': 'qdrant' if self._settings['qdrant_url'] else 'local',
                'llm': {'provider': self.client.provider, 'model': self.client.model} if self.client else None}
