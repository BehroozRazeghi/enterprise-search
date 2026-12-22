# SPDX-License-Identifier: Apache-2.0
"""Embedding back ends behind one small interface.

    spec                         back end                                         needs
    ---------------------------  -----------------------------------------------  -------------------------
    none                         no dense vectors: keyword search only (default)  nothing
    static                       WordLlama static embeddings (CPU, no network)    enterprise-search[static]
    st:<model or path>           Sentence Transformers model, e.g. st:BAAI/bge-small-en-v1.5   [neural]
    openai:<model>               OpenAI-compatible /v1/embeddings endpoint        [llm] + API key or base URL
    hash[:dim]                   feature hashing; deterministic, for tests        nothing

Every back end returns L2-normalised float32 rows, so a dot product is the cosine similarity.
"""
from __future__ import annotations

import hashlib
import logging
import os
import shutil
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np

from .text import Tokenizer


class Embedder(Protocol):
    name: str
    dim: int

    def encode(self, texts: Sequence[str], kind: str = 'document') -> np.ndarray: ...


def _normalize(matrix) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.ndim != 2 or not np.isfinite(matrix).all():
        raise ValueError('Embedder returned an invalid matrix')
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


class HashEmbedder:
    """Signed feature hashing of BM25 terms. Captures word overlap only; meant for tests and smoke runs."""

    def __init__(self, dim: int = 256):
        self.dim, self.name = dim, f'hash:{dim}'
        self._tokenizer = Tokenizer()

    def encode(self, texts, kind='document'):
        out = np.zeros((len(texts), self.dim), np.float32)
        for row, text in enumerate(texts):
            for term, tf in self._tokenizer.counts(text).items():
                h = int.from_bytes(hashlib.blake2b(term.encode(), digest_size=8).digest(), 'big')
                out[row, h % self.dim] += (1.0 if (h >> 63) & 1 else -1.0) * (1.0 + np.log(tf))
        return _normalize(out)


class StaticEmbedder:
    """WordLlama: token vectors distilled from LLM embedding tables, mean-pooled. No transformer forward
    pass, so it embeds thousands of passages per second on a CPU; the price is no word-order or context."""

    def __init__(self, dim: int = 256):
        try:
            import wordllama
            from wordllama import WordLlama
        except ImportError as exc:
            raise ImportError("The static embedder needs: pip install 'enterprise-search[static]'") from exc
        # wordllama configures the root logger at INFO on import, which makes every HTTP client chatty
        for noisy in ('wordllama', 'httpx', 'httpcore'):
            logging.getLogger(noisy).setLevel(logging.WARNING)
        self._offline_tokenizer(Path(wordllama.__file__).parent)
        self._model = WordLlama.load(dim=dim)
        self.dim, self.name = dim, f'static:wordllama-l2-supercat-{dim}'

    @staticmethod
    def _offline_tokenizer(package: Path) -> None:
        """The wheel ships the tokenizer under ``tokenizers/`` but looks for it under ``tokenizer/`` before
        downloading. Copy it into the cache so the first run works without network access."""
        bundled = package / 'tokenizers' / 'l2_supercat_tokenizer_config.json'
        cache = Path(os.environ.get('XDG_CACHE_HOME', Path.home() / '.cache')) / 'wordllama' / 'tokenizers'
        if bundled.exists() and not (cache / bundled.name).exists():
            cache.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(bundled, cache / bundled.name)

    def encode(self, texts, kind='document'):
        if not len(texts):
            return np.zeros((0, self.dim), np.float32)
        return _normalize(self._model.embed(list(texts), norm=False))


class SentenceTransformerEmbedder:
    """Any Sentence Transformers bi-encoder. Query/document prompts stored in the model are applied."""

    def __init__(self, model: str, batch_size: int = 32, device: str | None = None, backend: str = 'torch',
                 max_seq_length: int | None = None):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError("Neural embeddings need: pip install 'enterprise-search[neural]'") from exc
        kwargs = {'device': device} if device else {}
        if backend != 'torch':
            kwargs['backend'] = backend
        self._model = SentenceTransformer(model, **kwargs)
        if max_seq_length:
            self._model.max_seq_length = max_seq_length
        self.batch_size = batch_size
        self.name = f'st:{model}'
        dimension = getattr(self._model, 'get_embedding_dimension', None) or self._model.get_sentence_embedding_dimension
        self.dim = int(dimension())

    def encode(self, texts, kind='document'):
        if not len(texts):
            return np.zeros((0, self.dim), np.float32)
        method = getattr(self._model, 'encode_query' if kind == 'query' else 'encode_document', None)
        encode = method or self._model.encode
        return _normalize(encode(list(texts), batch_size=self.batch_size, show_progress_bar=False,
                                 convert_to_numpy=True, normalize_embeddings=True))


class OpenAIEmbedder:
    """OpenAI ``/v1/embeddings`` or any compatible server (set ``base_url`` for Ollama, TEI, vLLM...)."""

    def __init__(self, model: str = 'text-embedding-3-large', dimensions: int | None = None, base_url: str | None = None,
                 batch_size: int = 64, client=None, max_chars: int = 24000):
        if client is None:
            try:
                import openai
            except ImportError as exc:
                raise ImportError("OpenAI embeddings need: pip install 'enterprise-search[llm]'") from exc
            base_url = base_url or os.environ.get('ESEARCH_EMBEDDING_BASE_URL')
            client = openai.OpenAI(base_url=base_url, api_key=None if not base_url else os.environ.get('OPENAI_API_KEY', 'not-needed'))
        self._client, self.model, self.dimensions = client, model, dimensions
        self.batch_size, self.max_chars = batch_size, max_chars
        self.name = f'openai:{model}' + (f'@{dimensions}' if dimensions else '')
        self.dim = dimensions or int(self.encode(['dimension probe']).shape[1])

    def encode(self, texts, kind='document'):
        rows = []
        for i in range(0, len(texts), self.batch_size):
            batch = [t[:self.max_chars] or ' ' for t in texts[i:i + self.batch_size]]
            kwargs = {'dimensions': self.dimensions} if self.dimensions else {}
            response = self._client.embeddings.create(model=self.model, input=batch, **kwargs)
            rows.extend(item.embedding for item in sorted(response.data, key=lambda item: item.index))
        if not rows:
            return np.zeros((0, self.dimensions or 0), np.float32)
        return _normalize(rows)


def make_embedder(spec: str | None, **kwargs) -> Embedder | None:
    """Build an embedder from a spec string (see module docstring). ``auto`` picks ``static`` when its
    package is installed and BM25-only otherwise."""
    spec = (spec or 'auto').strip()
    if spec in ('none', 'bm25'):
        return None
    if spec == 'auto':
        try:
            return StaticEmbedder()
        except ImportError:
            return None
    kind, _, arg = spec.partition(':')
    if kind == 'static':
        dim = int(arg.rsplit('-', 1)[-1]) if arg else 256
        return StaticEmbedder(dim)
    if kind == 'hash':
        return HashEmbedder(int(arg) if arg else 256)
    if kind == 'st' and arg:
        return SentenceTransformerEmbedder(arg, **kwargs)
    if kind == 'openai':
        model, _, dims = (arg or 'text-embedding-3-large').partition('@')
        return OpenAIEmbedder(model, int(dims) if dims else None, **kwargs)
    raise ValueError(f'Unknown embedder spec {spec!r}')
