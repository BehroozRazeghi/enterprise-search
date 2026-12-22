# SPDX-License-Identifier: Apache-2.0
"""BM25 over an inverted index held in three NumPy arrays (CSC layout: one posting list per term).

Scores are computed once at build time ("eager" BM25), so a query only adds up the posting lists of its
terms and takes the top k. Scoring follows Lucene: idf = ln(1 + (N - df + 0.5) / (df + 0.5)) and
tf saturation tf / (tf + k1 * (1 - b + b * len / avg_len)).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np

from .text import Tokenizer


class BM25Index:
    def __init__(self, vocab: dict[str, int], indptr, indices, data, n_docs: int, tokenizer: Tokenizer,
                 k1: float, b: float, avg_len: float):
        self.vocab, self.indptr, self.indices, self.data = vocab, indptr, indices, data
        self.n_docs, self.tokenizer, self.k1, self.b, self.avg_len = n_docs, tokenizer, k1, b, avg_len

    # -- build ------------------------------------------------------------------------------------
    @classmethod
    def build(cls, counts: Iterable[dict], tokenizer: Tokenizer | None = None, k1: float = 1.2, b: float = 0.75,
              batch: int = 20000, spill_dir: Path | None = None) -> 'BM25Index':
        """``counts`` yields one {term: frequency} mapping per text, in row order.

        Postings are collected in batches (kept in memory, or written to ``spill_dir`` for large corpora)
        and then placed into the final arrays with a counting sort, so peak memory stays close to the
        size of the finished index.
        """
        tokenizer = tokenizer or Tokenizer()
        vocab: dict[str, int] = {}
        shards, lengths = [], []
        buf_r, buf_c, buf_t = [], [], []

        def flush():
            if not buf_r:
                return
            shard = (np.asarray(buf_r, np.int32), np.asarray(buf_c, np.int32), np.asarray(buf_t, np.float32))
            if spill_dir is not None:
                path = Path(spill_dir) / f'bm25_shard_{len(shards):05d}.npz'
                np.savez(path, r=shard[0], c=shard[1], t=shard[2])
                shards.append(path)
            else:
                shards.append(shard)
            buf_r.clear(); buf_c.clear(); buf_t.clear()

        n = 0
        for n, bag in enumerate(counts, 1):
            lengths.append(sum(bag.values()))
            for term, tf in bag.items():
                tid = vocab.get(term)
                if tid is None:
                    tid = vocab[term] = len(vocab)
                buf_c.append(tid)
                buf_t.append(tf)
            buf_r.extend([n - 1] * len(bag))
            if n % batch == 0:
                flush()
        flush()

        def read(shard):
            if isinstance(shard, tuple):
                return shard
            with np.load(shard) as z:
                return z['r'], z['c'], z['t']

        lengths = np.asarray(lengths, np.float32)
        avg_len = float(lengths.mean()) if n else 0.0
        df = np.zeros(len(vocab), np.int64)
        for shard in shards:
            df += np.bincount(read(shard)[1], minlength=len(vocab))
        idf = np.log1p((n - df + 0.5) / (df + 0.5)).astype(np.float32)
        norm = k1 * (1.0 - b + b * lengths / max(avg_len, 1e-9))
        indptr = np.zeros(len(vocab) + 1, np.int64)
        np.cumsum(df, out=indptr[1:])
        indices = np.empty(int(indptr[-1]), np.int32)
        data = np.empty(int(indptr[-1]), np.float32)
        cursor = indptr[:-1].copy()
        for i, shard in enumerate(shards):
            row, col, tf = read(shard)
            order = np.argsort(col, kind='stable')          # rows stay ascending inside each term
            row, col, tf = row[order], col[order], tf[order]
            terms, first, count = np.unique(col, return_index=True, return_counts=True)
            dest = cursor[col] + (np.arange(col.size) - np.repeat(first, count))
            indices[dest] = row
            data[dest] = idf[col] * tf / (tf + norm[row])
            cursor[terms] += count
            if not isinstance(shard, tuple):
                Path(shard).unlink()
            shards[i] = None
        return cls(vocab, indptr, indices, data, n, tokenizer, k1, b, avg_len)

    # -- query ------------------------------------------------------------------------------------
    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(self.n_docs, np.float32)
        for term in self.tokenizer.terms(query):
            tid = self.vocab.get(term)
            if tid is not None:
                a, b = self.indptr[tid], self.indptr[tid + 1]
                out[self.indices[a:b]] += self.data[a:b]
        return out

    def search(self, query: str, k: int = 10, mask: np.ndarray | None = None) -> list[tuple[int, float]]:
        scores = self.scores(query)
        if mask is not None:
            scores = np.where(mask, scores, 0.0)
        return top_k(scores, k, positive_only=True)

    # -- persistence ------------------------------------------------------------------------------
    def save(self, folder: Path) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / 'bm25_indptr.npy', self.indptr)
        np.save(folder / 'bm25_indices.npy', self.indices)
        np.save(folder / 'bm25_data.npy', self.data)
        terms = sorted(self.vocab, key=self.vocab.get)
        (folder / 'bm25_vocab.json').write_text(json.dumps(
            {'n_docs': self.n_docs, 'k1': self.k1, 'b': self.b, 'avg_len': self.avg_len,
             'tokenizer': self.tokenizer.config, 'terms': terms}, ensure_ascii=False), encoding='utf-8')

    @classmethod
    def load(cls, folder: Path, mmap: bool = False) -> 'BM25Index':
        folder = Path(folder)
        meta = json.loads((folder / 'bm25_vocab.json').read_text(encoding='utf-8'))
        mode = 'r' if mmap else None
        return cls({t: i for i, t in enumerate(meta['terms'])}, np.load(folder / 'bm25_indptr.npy'),
                   np.load(folder / 'bm25_indices.npy', mmap_mode=mode), np.load(folder / 'bm25_data.npy', mmap_mode=mode),
                   meta['n_docs'], Tokenizer(**meta['tokenizer']), meta['k1'], meta['b'], meta['avg_len'])

    @property
    def nbytes(self) -> int:
        return int(self.indptr.nbytes + self.indices.nbytes + self.data.nbytes)


def top_k(scores: np.ndarray, k: int, positive_only: bool = False) -> list[tuple[int, float]]:
    """Indices of the k highest scores, best first; ties broken by lower index."""
    if k < 1:
        raise ValueError('k must be positive')
    n = scores.shape[0]
    if n == 0:
        return []
    k = min(k, n)
    idx = np.argpartition(-scores, k - 1)[:k] if k < n else np.arange(n)
    idx = idx[np.lexsort((idx, -scores[idx]))]
    return [(int(i), float(scores[i])) for i in idx if not positive_only or scores[i] > 0]
