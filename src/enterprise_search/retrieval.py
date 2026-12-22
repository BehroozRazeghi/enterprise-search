# SPDX-License-Identifier: Apache-2.0
"""Query pipeline: keyword search + semantic search -> rank fusion -> one result per document -> rerank.

    bm25     exact words: identifiers, ticket keys, product names        "ENG-4821", "max_file_size"
    dense    meaning: paraphrases and synonyms                           "leave" ~ "time off"
    hybrid   reciprocal rank fusion (RRF) of both: score(d) = sum_r  w_r / (rrf_k + rank_r(d))

Ranking works on documents. Each ranker's chunk list is first grouped by document: a document scores its
best chunk, and for keyword search a fraction of its next best chunks, so several matching passages count
for more than one. Fusion then combines document ranks, so a document found by both rankers through
different chunks still collects both votes.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Iterable

from .index import SearchIndex
from .models import Hit
from .rerank import Reranker

MODES = ('bm25', 'dense', 'hybrid')


@dataclass(frozen=True)
class SearchConfig:
    mode: str = 'bm25'           # the measured default; 'hybrid' and 'dense' need an index with vectors
    k: int = 10                  # results returned
    candidates: int = 200        # chunks taken from each first-stage ranker
    rrf_k: int = 60
    weight_bm25: float = 1.0
    weight_dense: float = 0.2    # hybrid only; picked on held-out questions for static embeddings, re-tune per model
    collapse: bool = True        # one result per document
    chunk_bonus: float = 0.2     # keyword score of a document = best chunk + chunk_bonus * each of the next
    bonus_chunks: int = 2        # bonus_chunks best chunks (several matching passages beat a single one)
    rerank_top: int = 30         # documents passed to the reranker
    passages_per_doc: int = 3    # matched chunks of a document joined into Hit.text (ignored for parent chunks)

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f'mode must be one of {MODES}')
        if self.k < 1 or self.candidates < 1 or self.rrf_k < 0:
            raise ValueError('k and candidates must be positive')


@dataclass
class SearchResult:
    query: str
    hits: list[Hit]
    mode: str
    timings_ms: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {'query': self.query, 'mode': self.mode, 'timings_ms': self.timings_ms, 'hits': [h.as_dict() for h in self.hits]}


def rrf(rankings: list[list], weights: list[float], k: int = 60) -> list[tuple]:
    """Reciprocal rank fusion of ranked id lists. Returns (id, score), best first; ties keep first-seen order."""
    scores: dict = {}
    for ranking, weight in zip(rankings, weights):
        for rank, item in enumerate(ranking, 1):
            scores[item] = scores.get(item, 0.0) + weight / (k + rank)
    return sorted(scores.items(), key=lambda kv: -kv[1])


class LocalStage:
    """First-stage search on the index's own files: BM25 postings and exact cosine over all vectors."""

    def __init__(self, index: SearchIndex):
        self.index = index

    def prepare(self, sources, principals):
        return self.index.mask(sources, principals)

    def lexical(self, query, k, mask=None):
        return self.index.lexical(query, k, mask)

    def dense(self, vector, k, mask=None):
        return self.index.dense(vector, k, mask)


class Retriever:
    """``stage`` is where candidates come from: the local files (default) or a Qdrant collection."""

    def __init__(self, index: SearchIndex, reranker: Reranker | None = None, config: SearchConfig | None = None, tracer=None, stage=None):
        self.index, self.reranker, self.config, self.tracer = index, reranker, config or SearchConfig(), tracer
        self.stage = stage or LocalStage(index)

    def available_mode(self, mode: str | None = None) -> str:
        mode = mode or self.config.mode
        if mode != 'bm25' and (self.index.vectors is None or self.index.embedder is None):
            return 'bm25'
        return mode

    def search(self, query: str, *, k: int | None = None, mode: str | None = None, sources: Iterable[str] | None = None,
               principals: Iterable[str] | None = None, rerank: bool | None = None) -> SearchResult:
        cfg, index = self.config, self.index
        k = k or cfg.k
        if mode is not None and mode not in MODES:
            raise ValueError(f'mode must be one of {MODES}')
        mode = self.available_mode(mode)
        use_reranker = self.reranker is not None and rerank is not False
        timings: dict = {}
        t_start = t = time.perf_counter()

        def lap(name: str):
            nonlocal t
            now = time.perf_counter()
            timings[name] = round((now - t) * 1000, 3)
            t = now

        if not query.strip():
            return SearchResult(query, [], mode, {'total': 0.0})
        mask = self.stage.prepare(sources, principals)
        lap('filter')
        lexical = dense = []
        if mode in ('bm25', 'hybrid'):
            lexical = self.stage.lexical(query, cfg.candidates, mask)
            lap('bm25')
        if mode in ('dense', 'hybrid'):
            vector = index.embed_query(query)
            lap('embed_query')
            dense = self.stage.dense(vector, cfg.candidates, mask)
            lap('dense')

        # Per ranker: documents ranked by their best chunk, plus a bonus for further matching chunks.
        per_ranker: dict[str, dict[int, tuple[int, float, int]]] = {}
        chunks_of: dict[int, list[int]] = {}
        for name, results in (('bm25', lexical), ('dense', dense)):
            groups: dict[int, list[tuple[int, float]]] = {}
            for chunk, score in results:
                groups.setdefault(index.doc_row(chunk) if cfg.collapse else chunk, []).append((chunk, score))
            bonus = cfg.chunk_bonus if name == 'bm25' else 0.0
            scored = [(key, members[0][0], members[0][1] + bonus * sum(s for _, s in members[1:cfg.bonus_chunks + 1]))
                      for key, members in groups.items()]
            scored.sort(key=lambda item: -item[2])                    # stable: ties keep first-stage order
            for key, members in groups.items():
                merged = chunks_of.setdefault(key, [])
                merged.extend(c for c, _ in members if c not in merged)
            if results:
                per_ranker[name] = {key: (chunk, score, rank) for rank, (key, chunk, score) in enumerate(scored, 1)}
        if mode == 'hybrid' and len(per_ranker) == 2:
            fused = rrf([list(per_ranker['bm25']), list(per_ranker['dense'])], [cfg.weight_bm25, cfg.weight_dense], cfg.rrf_k)
        else:
            only = next(iter(per_ranker.values()), {})
            fused = [(key, score) for key, (_, score, _) in only.items()]
        lap('fuse')

        keep = max(k, cfg.rerank_top) if use_reranker else k
        hits = []
        for key, score in fused[:keep]:
            detail, candidates = {}, []
            for name, best in per_ranker.items():
                if key in best:
                    chunk, raw, rank = best[key]
                    detail[name] = round(raw, 4)
                    detail[f'{name}_rank'] = rank
                    candidates.append((rank, chunk))
            if mode == 'hybrid':
                detail['rrf'] = round(score, 5)
            chunk = min(candidates)[1]
            hit = index.hit(chunk, score, detail)
            hit.text = self._context(key, chunk, chunks_of.get(key, [chunk]), hit.text) if cfg.collapse else hit.text
            hits.append(hit)
        lap('fetch')

        if use_reranker and hits:
            scores = self.reranker.score(query, [h.text for h in hits])
            for hit, s in zip(hits, scores):
                hit.scores['rerank'] = round(float(s), 4)
                hit.score = float(s)
            hits.sort(key=lambda h: -h.score)
            lap('rerank')
        hits = hits[:k]
        timings['total'] = round((time.perf_counter() - t_start) * 1000, 3)
        result = SearchResult(query, hits, mode, timings)
        if self.tracer:
            self.tracer.record('search', timings, {'mode': mode, 'k': k, 'hits': len(hits), 'reranker': getattr(self.reranker, 'name', None) if use_reranker else None})
        return result

    def _context(self, key: int, best_chunk: int, chunks: list[int], best_text: str) -> str:
        """Join the top matched chunks of one document in reading order (parent chunks are already wide)."""
        index, limit = self.index, self.config.passages_per_doc
        c = index.chunks[best_chunk]
        if limit <= 1 or (int(c['pstart']), int(c['pend'])) != (int(c['start']), int(c['end'])):
            return best_text
        chosen = sorted(chunks[:limit], key=lambda row: int(index.chunks['start'][row]))
        if len(chosen) == 1:
            return best_text
        parts, last_end = [], None
        for row in chosen:
            start, end = int(index.chunks['start'][row]), int(index.chunks['end'][row])
            text = index.chunk_text(row)
            if last_end is not None and start <= last_end:       # overlapping windows: append only the new tail
                text = text[last_end - start:]
                parts[-1] += text
            else:
                parts.append(text)
            last_end = max(end, last_end or 0)
        return '\n[...]\n'.join(p for p in parts if p)
