# SPDX-License-Identifier: Apache-2.0
"""Text utilities shared by the lexical index, the chunkers and citation checking."""
from __future__ import annotations

import re
from collections import Counter

# A word, optionally joined to further alphanumeric runs by . _ - / : so that identifiers such as
# "stream.timebox_finalized", "ENG-4821" or "v1.2.1" survive as one term.
_TERM = re.compile(r"[a-z0-9]+(?:[._\-/:][a-z0-9]+)*")
_PART = re.compile(r"[a-z0-9]+")
_SENTENCE = re.compile(r"[^\n]+?(?:[.!?]+[\"')\]]*(?=\s|$)|(?=\n)|$)")
_WORD = re.compile(r"\S+")

STOPWORDS = frozenset("""
a an and are as at be been but by can could did do does for from had has have how i if in into is it its
of on or our should so than that the their them then there these they this those to was we were what
when where which who whom why will with would you your about after all also any both each more most other
some such only own same too very just over under again further once here during before between because
being having doing he she his her him me my myself ours us am not no nor
""".split())


def s_stem(term: str) -> str:
    """Harman's S-stemmer plus "-xes/-ches/-shes/-sses/-zes": folds plural forms only, which rarely
    conflates unrelated words."""
    if len(term) < 4 or not term.isalpha():
        return term
    if term.endswith(('xes', 'ches', 'shes', 'sses', 'zes')):
        return term[:-2]
    if term.endswith('ies') and not term.endswith(('eies', 'aies')):
        return term[:-3] + 'y'
    if term.endswith('es') and not term.endswith(('aes', 'ees', 'oes')):
        return term[:-1]
    if term.endswith('s') and not term.endswith(('us', 'ss')):
        return term[:-1]
    return term


class Tokenizer:
    """Lower-case terms for BM25.

    ``compounds``  keep identifiers whole and also index their parts ("eng-4821" -> eng-4821, eng, 4821).
    ``stem``       apply the S-stemmer.
    ``stopwords``  drop common English function words.
    """

    def __init__(self, compounds: bool = True, stem: bool = True, stopwords: bool = True):
        self.compounds, self.stem, self.stopwords = compounds, stem, stopwords
        self._memo: dict[str, tuple[str, ...]] = {}

    @property
    def config(self) -> dict:
        return {'compounds': self.compounds, 'stem': self.stem, 'stopwords': self.stopwords}

    def _expand(self, raw: str) -> tuple[str, ...]:
        parts = _PART.findall(raw)
        terms = list(parts)
        if self.compounds and len(parts) > 1:
            terms.append(raw)
        out = []
        for t in terms:
            if self.stopwords and t in STOPWORDS:
                continue
            out.append(s_stem(t) if self.stem else t)
        return tuple(out)

    def counts(self, text: str) -> Counter:
        """Term frequencies of one text."""
        memo, out = self._memo, Counter()
        for raw, n in Counter(_TERM.findall(text.lower())).items():
            terms = memo.get(raw)
            if terms is None:
                terms = self._expand(raw)
                if len(memo) < 2_000_000:
                    memo[raw] = terms
            for t in terms:
                out[t] += n
        return out

    def terms(self, text: str) -> list[str]:
        return list(self.counts(text))


def word_spans(text: str) -> list[tuple[int, int]]:
    return [m.span() for m in _WORD.finditer(text)]


def count_words(text: str) -> int:
    return sum(1 for _ in _WORD.finditer(text))


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """Character spans of sentences. A line break also ends a sentence (chat lines, list items), except
    inside a hard-wrapped paragraph: a long line without closing punctuation followed by a lower-case start."""
    spans: list[tuple[int, int]] = []
    for m in _SENTENCE.finditer(text):
        s, e = m.span()
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if e <= s:
            continue
        if spans:
            ps, pe = spans[-1]
            gap = text[pe:s]
            line_start = text.rfind('\n', 0, pe) + 1
            if (gap.count('\n') == 1 and pe - line_start >= 60 and text[pe - 1] not in '.!?:;'
                    and (text[s].islower() or text[s].isdigit() or text[s] in '(`')):
                spans[-1] = (ps, e)
                continue
        spans.append((s, e))
    return spans


_QUOTES = str.maketrans({'‘': "'", '’': "'", '“': '"', '”': '"', '–': '-', '—': '-', ' ': ' '})


def normalize_for_match(text: str) -> tuple[str, list[int]]:
    """Fold case, quote style and whitespace runs. Returns the folded text and, per folded char, its source offset."""
    out, index, space = [], [], False
    for i, ch in enumerate(text):
        if ch.isspace():
            space = bool(out)
            continue
        if space:
            out.append(' ')
            index.append(i)
            space = False
        for c in ch.translate(_QUOTES).lower():
            out.append(c)
            index.append(i)
    return ''.join(out), index


def locate_quote(quote: str, source: str) -> tuple[int, int] | None:
    """Find ``quote`` in ``source`` ignoring case, quote style and whitespace runs. Returns source offsets."""
    needle, _ = normalize_for_match(quote)
    if len(needle) < 3:
        return None
    hay, index = normalize_for_match(source)
    pos = hay.find(needle)
    if pos < 0:
        return None
    return index[pos], index[pos + len(needle) - 1] + 1
