# SPDX-License-Identifier: Apache-2.0
"""Differentially private topic counts over an index: "how many documents mention each topic?".

Privacy unit: one document (add/remove adjacency). Topics and their keywords are public parameters fixed
before looking at the data. A document votes for at most ``cap`` topics (those with the most keyword
matches; ties by topic name), so adding or removing a document changes the count vector by at most ``cap``
in L1. Counts are released through the discrete Laplace mechanism in ``dp.py``.

Only the returned counts are private. Search results, citations and generated answers are not: they
reveal document content by design and must be protected with access control instead.
"""
from __future__ import annotations

from .dp import alpha_for, noisy_counts
from .index import SearchIndex
from .text import Tokenizer


def topic_votes(text: str, topics: dict[str, list[str]], cap: int, tokenizer: Tokenizer) -> list[str]:
    counts = tokenizer.counts(text)
    matches = {}
    for topic, keywords in topics.items():
        n = sum(counts.get(term, 0) for kw in keywords for term in tokenizer.terms(kw))
        if n:
            matches[topic] = n
    return sorted(matches, key=lambda t: (-matches[t], t))[:cap]


def private_topic_counts(index: SearchIndex, topics: dict[str, list[str]], epsilon: float = 1.0, cap: int = 1) -> dict:
    if not topics or type(cap) is not int or not 1 <= cap <= len(topics):
        raise ValueError('Need at least one topic and 1 <= cap <= number of topics')
    tokenizer = Tokenizer()
    counts = dict.fromkeys(sorted(topics), 0)
    for (text,) in index._db.execute('SELECT text FROM documents WHERE deleted = 0'):
        for topic in topic_votes(text, topics, cap, tokenizer):
            counts[topic] += 1
    alpha = alpha_for(epsilon, cap)
    noisy, realised = noisy_counts(counts, cap, alpha.numerator, alpha.denominator)
    return {'topic_counts': {k: max(0, v) for k, v in noisy.items()}, 'epsilon': realised, 'delta': 0,
            'cap': cap, 'alpha': f'{alpha.numerator}/{alpha.denominator}', 'privacy_unit': 'document'}
