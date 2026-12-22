# SPDX-License-Identifier: Apache-2.0
"""Five chunking strategies. Each returns :class:`Span` offsets into the document text, so a chunk is
always ``text[span.start:span.end]`` and a citation can point back to an exact character range.

    fixed       windows of ``size`` words with ``overlap`` words shared between neighbours
    paragraph   whole paragraphs packed up to ``size`` words; long paragraphs split at sentences
    section     break at headings; pack small neighbouring sections, split only oversized ones
    semantic    split where the topic shifts: adjacent sentence groups whose embeddings differ most
    parent      small child chunks are matched, the enclosing section-sized parent is returned as context

Sizes are counted in whitespace-separated words (about 1.3 tokens each for English).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

from .models import Span
from .text import sentence_spans, word_spans

STRATEGIES = ('document', 'fixed', 'paragraph', 'section', 'semantic', 'parent')

_HEADING = re.compile(
    r"""^(?:
        \#{1,6}\s+\S.*                                   # Markdown heading
      | \d+(?:\.\d+)*[.)]?\s+[A-Z][^\n.;,!?]{0,80}      # "3.1 Rollout plan" (not a numbered sentence)
      | [A-Z][A-Za-z0-9 /&'()\-]{1,60}:?                 # short title-like line: "Scope", "Owners and roles"
      | From:\s.*                                        # e-mail message boundary
    )$""", re.VERBOSE)


@dataclass(frozen=True)
class ChunkConfig:
    strategy: str = 'section'
    size: int = 200           # target words per chunk
    overlap: int = 40         # fixed strategy only
    child_size: int = 60      # parent strategy: words per matched child
    percentile: float = 85.0  # semantic strategy: break at distances above this percentile

    def __post_init__(self):
        if self.strategy not in STRATEGIES:
            raise ValueError(f'Unknown chunking strategy {self.strategy!r}; choose from {STRATEGIES}')
        if self.size < 1 or not 0 <= self.overlap < self.size or self.child_size < 1:
            raise ValueError('Require size >= 1, 0 <= overlap < size, child_size >= 1')

    def as_dict(self) -> dict:
        return dict(self.__dict__)


def _trim(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def fixed(text: str, size: int = 200, overlap: int = 40) -> list[Span]:
    words = word_spans(text)
    spans, step = [], size - overlap
    for i in range(0, len(words), step):
        window = words[i:i + size]
        spans.append(Span(window[0][0], window[-1][1]))
        if i + size >= len(words):
            break
    return spans


def _paragraphs(text: str, start: int = 0, end: int | None = None) -> list[tuple[int, int]]:
    """Blank-line separated blocks; text without blank lines falls back to single lines."""
    end = len(text) if end is None else end
    blocks = [(m.start() + start, m.end() + start) for m in re.finditer(r'(?:[^\n]|\n(?!\s*\n))+', text[start:end])]
    blocks = [_trim(text, s, e) for s, e in blocks]
    blocks = [b for b in blocks if b[1] > b[0]]
    if len(blocks) <= 1:
        blocks = [_trim(text, m.start() + start, m.end() + start) for m in re.finditer(r'[^\n]+', text[start:end])]
        blocks = [b for b in blocks if b[1] > b[0]]
    return blocks


def _n_words(text: str, s: int, e: int) -> int:
    return len(text[s:e].split())


def _split_long(text: str, s: int, e: int, size: int) -> list[tuple[int, int]]:
    """Split one oversized block at sentence ends, then by words if a sentence is still too long."""
    pieces = []
    for a, b in ([(x + s, y + s) for x, y in sentence_spans(text[s:e])] or [(s, e)]):
        if _n_words(text, a, b) <= size:
            pieces.append((a, b))
        else:
            words = [(x + a, y + a) for x, y in word_spans(text[a:b])]
            pieces.extend((words[i][0], words[min(i + size, len(words)) - 1][1]) for i in range(0, len(words), size))
    return pieces


def _pack(text: str, units: list[tuple[int, int]], size: int) -> list[tuple[int, int]]:
    """Greedily merge consecutive units while the merged chunk stays within ``size`` words."""
    out, cur = [], None
    for s, e in units:
        if _n_words(text, s, e) > size:
            pieces = _split_long(text, s, e, size)
            if pieces == [(s, e)]:
                if cur:
                    out.append(cur)
                out.append((s, e))
                cur = None
                continue
        else:
            pieces = [(s, e)]
        for a, b in pieces:
            if cur and _n_words(text, cur[0], b) <= size:
                cur = (cur[0], b)
            else:
                if cur:
                    out.append(cur)
                cur = (a, b)
    if cur:
        out.append(cur)
    return out


def paragraph(text: str, size: int = 200) -> list[Span]:
    return [Span(s, e) for s, e in _pack(text, _paragraphs(text), size)]


def sections(text: str) -> list[tuple[int, int]]:
    """Top-level spans that start at a heading line (or at the start of the text)."""
    starts, pos = [0], 0
    lines = text.split('\n')
    for i, line in enumerate(lines):
        stripped = line.strip()
        if i and stripped and len(stripped.split()) <= 12 and _HEADING.match(stripped):
            previous_blank = not lines[i - 1].strip()
            markdown_or_mail = stripped.startswith('#') or stripped.startswith('From:')
            has_body = any(l.strip() for l in lines[i + 1:i + 3])
            if has_body and (markdown_or_mail or previous_blank or stripped.endswith(':') or len(stripped.split()) <= 6):
                starts.append(pos)
        pos += len(line) + 1
    starts = sorted(set(starts))
    spans = [_trim(text, s, e) for s, e in zip(starts, starts[1:] + [len(text)])]
    return [s for s in spans if s[1] > s[0]]


def section(text: str, size: int = 200) -> list[Span]:
    """Headings are the preferred break points. Small neighbouring sections are packed together up to
    ``size`` words; a section is only split (at paragraph, then sentence ends) when it alone exceeds ``size``."""
    out, cur = [], None
    for s, e in sections(text):
        if _n_words(text, s, e) > size:
            if cur:
                out.append(cur)
                cur = None
            out.extend(_pack(text, _paragraphs(text, s, e), size))
        elif cur and _n_words(text, cur[0], e) <= size:
            cur = (cur[0], e)
        else:
            if cur:
                out.append(cur)
            cur = (s, e)
    if cur:
        out.append(cur)
    return [Span(a, b) for a, b in out]


def semantic(text: str, embed: Callable, size: int = 200, percentile: float = 85.0, window: int = 2,
             min_words: int = 40) -> list[Span]:
    """Break between sentences where the embeddings of the ``window`` sentences before and after differ
    most (cosine distance above ``percentile``). Groups are then packed up to ``size`` words."""
    import numpy as np
    sents = sentence_spans(text)
    if len(sents) <= 2 * window:
        return paragraph(text, size)
    groups = [text[sents[max(0, i - window + 1)][0]:sents[i][1]] for i in range(len(sents))]
    vectors = np.asarray(embed(groups), dtype=np.float32)
    following = np.vstack([vectors[min(i + window, len(sents) - 1)] for i in range(len(sents) - 1)])
    distance = 1.0 - np.einsum('ij,ij->i', vectors[:-1], following)
    threshold = np.percentile(distance, percentile)
    units, start = [], sents[0][0]
    for i, (s, e) in enumerate(sents):
        words = _n_words(text, start, e)
        last = i == len(sents) - 1
        if last or (distance[i] >= threshold and words >= min_words) or words >= size:
            units.append((start, e))
            if not last:
                start = sents[i + 1][0]
    return [Span(a, b) for a, b in _pack(text, units, size)]


def parent(text: str, size: int = 400, child_size: int = 60) -> list[Span]:
    """Children of ``child_size`` words, each pointing at its section-level parent of up to ``size`` words."""
    out = []
    for p in section(text, size):
        sents = [(a + p.start, b + p.start) for a, b in sentence_spans(text[p.start:p.end])] or [(p.start, p.end)]
        for a, b in _pack(text, sents, child_size):
            out.append(Span(a, b, p.start, p.end))
    return out


def chunk_text(text: str, config: ChunkConfig, embed: Callable | None = None) -> list[Span]:
    """Chunk one document. Empty text yields no chunks."""
    if not text.strip():
        return []
    s = config.strategy
    if s == 'document':
        return [Span(*_trim(text, 0, len(text)))]
    if s == 'fixed':
        return fixed(text, config.size, config.overlap)
    if s == 'paragraph':
        return paragraph(text, config.size)
    if s == 'section':
        return section(text, config.size)
    if s == 'semantic':
        if embed is None:
            raise ValueError('The semantic strategy needs an embedder')
        return semantic(text, embed, config.size, config.percentile)
    return parent(text, max(config.size, 2 * config.child_size), config.child_size)
