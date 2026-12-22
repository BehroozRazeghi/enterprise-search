# SPDX-License-Identifier: Apache-2.0
"""On-disk search index: documents in SQLite, chunk offsets and vectors in NumPy files, BM25 postings.

    <index>/meta.json        configuration and counts
    <index>/docs.sqlite      documents (text, title, source, uri, metadata, acl)
    <index>/chunks.npy       one row per chunk: document row, start, end, parent start, parent end, alive
    <index>/bm25_*.npy|json  lexical index over "title + chunk text"
    <index>/vectors.npy      one L2-normalised embedding per chunk (absent for BM25-only indexes)

Chunk text is never stored twice: it is ``document.text[start:end]``.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import sqlite3
import sys
import time
from functools import lru_cache
from pathlib import Path
from typing import Callable, Iterable, Iterator

import numpy as np

from . import __version__
from .bm25 import BM25Index, top_k
from .chunking import ChunkConfig, chunk_text
from .embeddings import Embedder, make_embedder
from .models import Document, Hit
from .text import Tokenizer

CHUNK_DTYPE = np.dtype([('doc', np.int32), ('start', np.int32), ('end', np.int32),
                        ('pstart', np.int32), ('pend', np.int32), ('alive', np.bool_)])
SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    row INTEGER PRIMARY KEY, id TEXT NOT NULL, source TEXT NOT NULL, title TEXT NOT NULL, uri TEXT NOT NULL,
    metadata TEXT NOT NULL, acl TEXT NOT NULL, sha TEXT NOT NULL, deleted INTEGER NOT NULL DEFAULT 0, text TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS documents_id ON documents(id, deleted);
"""


def indexed_text(title: str, passage: str) -> str:
    """What is tokenised and embedded for a chunk: the document title gives every chunk its context."""
    return f'{title}\n{passage}' if title else passage


# --- worker side: chunking and term counting run in a process pool --------------------------------
_W: dict = {}


def _init_worker(chunk_cfg: dict, tok_cfg: dict, chunk_embedder: str | None):
    _W['chunk'] = ChunkConfig(**chunk_cfg)
    _W['tok'] = Tokenizer(**tok_cfg)
    _W['embed'] = None
    if _W['chunk'].strategy == 'semantic':
        embedder = make_embedder(chunk_embedder or 'auto') or make_embedder('hash')
        _W['embed'] = embedder.encode


def _work(item):
    """(title, text, spans or None) -> (spans, [term counts per chunk])."""
    title, text, spans = item
    if spans is None:
        spans = [(s.start, s.end, *s.parent()) for s in chunk_text(text, _W['chunk'], _W['embed'])]
    return spans, [dict(_W['tok'].counts(indexed_text(title, text[s[0]:s[1]]))) for s in spans]


def _start_method() -> str:
    """forkserver avoids forking a process that already runs threads (BLAS, tokenizers). It re-imports the
    main module in each worker, which needs a real script file, so interactive sessions fall back to fork."""
    methods = mp.get_all_start_methods()
    main_file = getattr(sys.modules.get('__main__'), '__file__', None)
    if 'forkserver' in methods and main_file and os.path.exists(main_file):
        return 'forkserver'
    return 'fork' if 'fork' in methods else 'spawn'


def _pool_map(items: Iterable, workers: int, init_args: tuple) -> Iterator:
    if workers <= 1:
        _init_worker(*init_args)
        yield from map(_work, items)
        return
    context = mp.get_context(_start_method())
    with context.Pool(workers, _init_worker, init_args) as pool:
        yield from pool.imap(_work, items, chunksize=32)


# --- build ----------------------------------------------------------------------------------------
def _sha(doc: Document) -> str:
    h = hashlib.sha1()
    for part in (doc.title, doc.text, doc.source, json.dumps(sorted(doc.acl))):
        h.update(part.encode('utf-8', 'replace'))
        h.update(b'\x1f')
    return h.hexdigest()


def build_index(path: Path, documents: Iterable[Document], *, chunking: ChunkConfig | None = None,
                embedder: Embedder | None | str = 'auto', tokenizer: Tokenizer | None = None, workers: int = 1,
                vector_dtype: str = 'float32', embed_batch: int = 512, chunk_embedder: str | None = None,
                progress: Callable[[str, int], None] | None = None) -> 'SearchIndex':
    """Create an index, or update one in place.

    ``embedder`` is an :class:`Embedder`, a spec string such as ``"static"`` or ``"st:BAAI/bge-small-en-v1.5"``,
    or ``None`` for a keyword-only index. The default ``"auto"`` means keyword-only for a new index and
    "whatever the index was built with" for an existing one.

    Updating: unchanged documents (same id and content hash) are skipped, changed ones are replaced, new
    ones are appended and only new chunks are embedded. The BM25 postings are rebuilt because document
    frequencies and the average length change with the corpus. Settings of an existing index are kept.
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    meta_path = path / 'meta.json'
    old_meta = json.loads(meta_path.read_text()) if meta_path.exists() else None
    if old_meta:
        chunking = ChunkConfig(**old_meta['chunking'])
        tokenizer = Tokenizer(**old_meta['tokenizer'])
        if isinstance(embedder, str):
            embedder = make_embedder(old_meta['embedder'] or 'none')
        if (embedder.name if embedder else None) != old_meta['embedder']:
            raise ValueError(f"Index was built with embedder {old_meta['embedder']!r}; rebuild to change it")
        vector_dtype = old_meta['vector_dtype']
    else:
        chunking, tokenizer = chunking or ChunkConfig(), tokenizer or Tokenizer()
        if isinstance(embedder, str):
            embedder = None if embedder == 'auto' else make_embedder(embedder)
    say = progress or (lambda stage, n: None)
    started = time.perf_counter()

    db = sqlite3.connect(path / 'docs.sqlite')
    db.executescript(SCHEMA)
    chunks_path = path / 'chunks.npy'
    old_chunks = np.load(chunks_path) if chunks_path.exists() else np.zeros(0, CHUNK_DTYPE)
    known = {i: (row, sha) for row, i, sha in db.execute('SELECT row, id, sha FROM documents WHERE deleted = 0')}
    first_new = next_row = (db.execute('SELECT MAX(row) FROM documents').fetchone()[0] or 0) + 1
    init_args = (chunking.as_dict(), tokenizer.config, chunk_embedder or (embedder.name if embedder else None))
    stats = {'added': 0, 'updated': 0, 'unchanged': 0, 'empty': 0}

    # Pass 1: store new and changed documents; note which stored rows they replace.
    replaced, batch = [], []
    for doc in documents:
        if not doc.text.strip():
            stats['empty'] += 1
            continue
        sha = _sha(doc)
        seen = known.get(doc.id)
        if seen and seen[1] == sha:
            stats['unchanged'] += 1
            continue
        if seen:
            if seen[0] < first_new:
                replaced.append(seen[0])
            stats['updated' if seen[0] < first_new else 'unchanged'] += 1
            if seen[0] >= first_new:      # same id twice in one run: keep the first
                continue
        else:
            stats['added'] += 1
        known[doc.id] = (next_row, sha)
        batch.append((next_row, doc.id, doc.source, doc.title, doc.uri, json.dumps(doc.metadata, ensure_ascii=False),
                      json.dumps(list(doc.acl)), sha, doc.text))
        next_row += 1
        if len(batch) >= 500:
            db.executemany('INSERT INTO documents (row, id, source, title, uri, metadata, acl, sha, text) VALUES (?,?,?,?,?,?,?,?,?)', batch)
            db.commit()
            batch.clear()
            say('store', next_row - first_new)
    if batch:
        db.executemany('INSERT INTO documents (row, id, source, title, uri, metadata, acl, sha, text) VALUES (?,?,?,?,?,?,?,?,?)', batch)
    if replaced:
        db.executemany('UPDATE documents SET deleted = 1 WHERE row = ?', [(r,) for r in replaced])
        old_chunks['alive'] &= ~np.isin(old_chunks['doc'], replaced)
    db.commit()
    n_new_docs = next_row - first_new
    changed = bool(n_new_docs) or bool(replaced)

    # Pass 2: chunk the new documents and (re)build BM25 over every chunk row, streaming.
    new_rows: list[tuple] = []
    bounds = np.flatnonzero(np.diff(old_chunks['doc'], prepend=-1)) if len(old_chunks) else np.zeros(0, np.int64)
    ends = list(bounds[1:]) + [len(old_chunks)]

    def items() -> Iterator[tuple]:
        reader = sqlite3.connect(path / 'docs.sqlite')
        cursor = reader.execute('SELECT row, title, text FROM documents ORDER BY row')
        current = (None, '', '')
        for a, b in zip(bounds, ends):                 # stored chunks keep their spans and row order
            row = int(old_chunks['doc'][a])
            while current[0] != row:
                current = cursor.fetchone()
            if old_chunks['alive'][a]:
                yield current[1], current[2], [(int(c['start']), int(c['end']), int(c['pstart']), int(c['pend'])) for c in old_chunks[a:b]]
            else:
                yield '', '', [(0, 0, 0, 0)] * int(b - a)
        for row, title, text in reader.execute('SELECT row, title, text FROM documents WHERE row >= ? ORDER BY row', (first_new,)):
            yield title, text, None
        reader.close()

    def all_counts() -> Iterator[dict]:
        for n, (spans, counts) in enumerate(_pool_map(items(), workers, init_args)):
            if n >= len(bounds):
                row = first_new + n - len(bounds)
                new_rows.extend((row, *span, True) for span in spans)
                if (n - len(bounds)) % 5000 == 4999:
                    say('chunk', n - len(bounds) + 1)
            yield from counts

    if changed or not (path / 'bm25_vocab.json').exists():
        spill = path if (len(old_chunks) + 4 * n_new_docs) > 300_000 else None
        BM25Index.build(all_counts(), tokenizer, spill_dir=spill).save(path)
    chunks = np.concatenate([old_chunks, np.array(new_rows, CHUNK_DTYPE)]) if new_rows else old_chunks

    # Pass 3: embed the new chunks and append them to the vector file.
    vectors_path = path / 'vectors.npy'
    if embedder is not None and (new_rows or not vectors_path.exists()):
        n_old = len(old_chunks)
        out_path = path / 'vectors.tmp.npy'
        out = np.lib.format.open_memmap(out_path, mode='w+', dtype=vector_dtype, shape=(len(chunks), embedder.dim))
        if n_old:
            old = np.load(vectors_path, mmap_mode='r')
            for i in range(0, n_old, 100_000):
                out[i:min(i + 100_000, n_old)] = old[i:i + 100_000]
            del old
        reader = sqlite3.connect(path / 'docs.sqlite')
        batch, at = [], n_old
        cache: dict = {}
        for i in range(n_old, len(chunks)):
            row = int(chunks['doc'][i])
            if row not in cache:
                cache = {row: reader.execute('SELECT title, text FROM documents WHERE row = ?', (row,)).fetchone()}
            title, text = cache[row]
            batch.append(indexed_text(title, text[chunks['start'][i]:chunks['end'][i]]))
            if len(batch) == embed_batch or i == len(chunks) - 1:
                out[at:at + len(batch)] = embedder.encode(batch, 'document')
                at += len(batch)
                batch = []
                say('embed', at)
        out.flush()
        del out
        out_path.replace(vectors_path)

    np.save(chunks_path, chunks)
    live_docs, sources = db.execute('SELECT COUNT(*) FROM documents WHERE deleted = 0').fetchone()[0], \
        [r[0] for r in db.execute('SELECT DISTINCT source FROM documents WHERE deleted = 0 ORDER BY source')]
    db.close()
    meta = {'version': __version__, 'chunking': chunking.as_dict(), 'tokenizer': tokenizer.config,
            'embedder': embedder.name if embedder else None, 'dim': embedder.dim if embedder else 0,
            'vector_dtype': vector_dtype, 'documents': live_docs, 'chunks': int(chunks['alive'].sum()),
            'chunk_rows': int(len(chunks)), 'sources': sources,
            'built_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'last_build': {**stats, 'seconds': round(time.perf_counter() - started, 2)}}
    meta_path.write_text(json.dumps(meta, indent=2), encoding='utf-8')
    del chunks
    # Large indexes are reopened memory-mapped so that finishing a build does not double peak memory.
    return SearchIndex(path, embedder=embedder, mmap=meta['chunk_rows'] > 500_000)


# --- read side ------------------------------------------------------------------------------------
class SearchIndex:
    """Read-only view of an index folder with the two first-stage searches (lexical and dense)."""

    def __init__(self, path: Path, embedder: Embedder | None | str = 'auto', mmap: bool = False):
        self.path = Path(path)
        if not (self.path / 'meta.json').exists():
            raise FileNotFoundError(f'No index at {self.path}. Create one with: esearch index <folder> --index {self.path}')
        self.meta = json.loads((self.path / 'meta.json').read_text())
        self.chunking = ChunkConfig(**self.meta['chunking'])
        self.chunks = np.load(self.path / 'chunks.npy')
        self.bm25 = BM25Index.load(self.path, mmap=mmap)
        self.vectors = None
        if self.meta['embedder'] and (self.path / 'vectors.npy').exists():
            self.vectors = np.load(self.path / 'vectors.npy', mmap_mode='r' if mmap or self.meta['vector_dtype'] != 'float32' else None)
        if isinstance(embedder, str):
            embedder = make_embedder(self.meta['embedder']) if (embedder == 'auto' and self.meta['embedder']) else None
        if embedder is not None and embedder.name != self.meta['embedder']:
            raise ValueError(f"Index needs embedder {self.meta['embedder']!r}, got {embedder.name!r}")
        self.embedder = embedder
        self._db = sqlite3.connect(self.path / 'docs.sqlite', check_same_thread=False)
        rows = self._db.execute('SELECT row, source, acl FROM documents').fetchall()
        size = (max(r[0] for r in rows) + 1) if rows else 1
        self.sources = sorted({r[1] for r in rows})
        code = {s: i for i, s in enumerate(self.sources)}
        self._doc_source = np.zeros(size, np.int16)
        self._doc_acl: dict[int, frozenset] = {}
        for row, source, acl in rows:
            self._doc_source[row] = code[source]
            if acl != '[]':
                self._doc_acl[row] = frozenset(json.loads(acl))
        self._doc_size = size
        self._document = lru_cache(maxsize=4096)(self._load_document)

    # -- filters ----------------------------------------------------------------------------------
    def mask(self, sources: Iterable[str] | None = None, principals: Iterable[str] | None = None) -> np.ndarray | None:
        """Boolean mask over chunk rows: alive, in the requested sources, and readable by ``principals``.

        Documents without an ACL are readable by everyone. ``principals=None`` skips the permission check
        (single-user use); pass a list, possibly empty, to enforce it.
        """
        mask = self.chunks['alive'].copy()
        doc_ok = None
        if sources:
            wanted = [i for i, s in enumerate(self.sources) if s in set(sources)]
            doc_ok = np.isin(self._doc_source, wanted)
        if principals is not None and self._doc_acl:
            who = set(principals)
            allowed = np.ones(self._doc_size, bool)
            for row, acl in self._doc_acl.items():
                allowed[row] = bool(acl & who)
            doc_ok = allowed if doc_ok is None else doc_ok & allowed
        if doc_ok is not None:
            mask &= doc_ok[self.chunks['doc']]
        return None if mask.all() else mask

    # -- first-stage searches ---------------------------------------------------------------------
    def lexical(self, query: str, k: int, mask: np.ndarray | None = None) -> list[tuple[int, float]]:
        return self.bm25.search(query, k, mask)

    def embed_query(self, query: str) -> np.ndarray:
        if self.embedder is None or self.vectors is None:
            raise RuntimeError('This index has no dense vectors; use mode="bm25" or rebuild with an embedder')
        return self.embedder.encode([query], 'query')[0]

    def dense(self, query_vector: np.ndarray, k: int, mask: np.ndarray | None = None) -> list[tuple[int, float]]:
        """Exact cosine search (one matrix-vector product)."""
        v = self.vectors
        if v.dtype == np.float32 and not isinstance(v, np.memmap):
            scores = v @ query_vector
        else:
            scores = np.empty(v.shape[0], np.float32)
            for i in range(0, v.shape[0], 262144):
                scores[i:i + 262144] = np.asarray(v[i:i + 262144], np.float32) @ query_vector
        if mask is not None:
            scores = np.where(mask, scores, -np.inf)
        return [(i, s) for i, s in top_k(scores, k) if s > -np.inf]

    # -- documents --------------------------------------------------------------------------------
    def _load_document(self, row: int) -> tuple:
        return self._db.execute('SELECT id, source, title, uri, text, metadata FROM documents WHERE row = ?', (row,)).fetchone()

    def hit(self, chunk: int, score: float, scores: dict | None = None, expand_parent: bool = True) -> Hit:
        c = self.chunks[chunk]
        doc_id, source, title, uri, text, _ = self._document(int(c['doc']))
        start, end = (int(c['pstart']), int(c['pend'])) if expand_parent else (int(c['start']), int(c['end']))
        return Hit(doc_id=doc_id, title=title, source=source, uri=uri, text=text[start:end], start=start, end=end,
                   score=float(score), scores=scores or {}, chunk=int(chunk))

    def chunk_text(self, chunk: int) -> str:
        c = self.chunks[chunk]
        return self._document(int(c['doc']))[4][int(c['start']):int(c['end'])]

    def doc_row(self, chunk: int) -> int:
        return int(self.chunks['doc'][chunk])

    def document(self, doc_id: str) -> dict | None:
        row = self._db.execute('SELECT id, source, title, uri, text, metadata FROM documents WHERE id = ? AND deleted = 0',
                               (doc_id,)).fetchone()
        if row is None:
            return None
        return {'id': row[0], 'source': row[1], 'title': row[2], 'uri': row[3], 'text': row[4], 'metadata': json.loads(row[5])}

    def stats(self) -> dict:
        per_source = dict(self._db.execute('SELECT source, COUNT(*) FROM documents WHERE deleted = 0 GROUP BY source'))
        size = sum(f.stat().st_size for f in self.path.iterdir() if f.is_file())
        return {**self.meta, 'documents_per_source': per_source, 'index_bytes': size}

    def close(self) -> None:
        self._db.close()
