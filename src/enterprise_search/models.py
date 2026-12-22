# SPDX-License-Identifier: Apache-2.0
"""Plain data records passed between pipeline stages."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class Document:
    id: str
    text: str
    title: str = ''
    source: str = 'files'            # connector / source system, e.g. "slack", "confluence"
    uri: str = ''                    # path or URL shown with a citation
    metadata: dict = field(default_factory=dict)
    acl: tuple[str, ...] = ()        # principals allowed to read it; empty means everyone


@dataclass(frozen=True)
class Span:
    """A chunk as character offsets into its document. ``parent_*`` is the wider span returned as
    context when the chunk matches (parent-document retrieval); for other strategies it equals the chunk."""
    start: int
    end: int
    parent_start: int = -1
    parent_end: int = -1

    def parent(self) -> tuple[int, int]:
        return (self.start, self.end) if self.parent_start < 0 else (self.parent_start, self.parent_end)


@dataclass
class Hit:
    doc_id: str
    title: str
    source: str
    uri: str
    text: str                        # passage handed to the reader / LLM
    start: int
    end: int
    score: float
    scores: dict = field(default_factory=dict)   # per-stage scores and ranks: bm25, dense, rrf, rerank
    chunk: int = -1                  # chunk row in the index

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class Citation:
    marker: str                      # "S1"
    doc_id: str
    title: str
    uri: str
    quote: str
    start: int                       # offsets of the quote in the document text
    end: int


@dataclass
class Answer:
    question: str
    text: str
    refused: bool
    citations: list[Citation] = field(default_factory=list)
    hits: list[Hit] = field(default_factory=list)
    dropped_citations: int = 0       # citations the model gave that failed verification
    backend: str = 'extractive'
    model: str = ''
    usage: dict = field(default_factory=dict)
    timings_ms: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return asdict(self)
