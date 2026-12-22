# SPDX-License-Identifier: Apache-2.0
"""Retrieval metrics against gold document ids, bootstrap intervals and latency percentiles.

For one question with gold set G and ranked result list r_1..r_k:

    recall@k             |G ∩ {r_1..r_k}| / |G|        "context recall": how much of the needed evidence was found
    hit@k                1 if any gold document is in the top k
    precision@k          |G ∩ {r_1..r_k}| / k
    context_precision@k  mean of precision@i over the ranks i <= k that hold a gold document (0 if none):
                         high when the relevant documents sit at the top of the list
    mrr@k                1 / rank of the first gold document (0 if none in the top k)
    ndcg@k               binary-gain nDCG
"""
from __future__ import annotations

import math
import random
from typing import Iterable, Sequence

KS = (1, 3, 5, 10, 20, 50)


def retrieval_metrics(ranked: Sequence[str], gold: Iterable[str], ks: Sequence[int] = KS) -> dict:
    gold = set(gold)
    if not gold:
        raise ValueError('Retrieval metrics need at least one gold document')
    relevant = [doc in gold for doc in ranked]
    out = {}
    for k in ks:
        top = relevant[:k]
        found = sum(top)
        out[f'recall@{k}'] = found / len(gold)
        out[f'hit@{k}'] = float(found > 0)
        out[f'precision@{k}'] = found / k
        precisions = [sum(top[:i + 1]) / (i + 1) for i, rel in enumerate(top) if rel]
        out[f'context_precision@{k}'] = sum(precisions) / len(precisions) if precisions else 0.0
        out[f'mrr@{k}'] = next((1.0 / (i + 1) for i, rel in enumerate(top) if rel), 0.0)
        dcg = sum(1.0 / math.log2(i + 2) for i, rel in enumerate(top) if rel)
        ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(gold), k)))
        out[f'ndcg@{k}'] = dcg / ideal
    return out


def mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def bootstrap_ci(values: Sequence[float], draws: int = 10000, seed: int = 20261222, level: float = 0.95) -> tuple[float, float] | None:
    """Percentile bootstrap interval for the mean, resampling questions."""
    n = len(values)
    if n < 2:
        return None
    rng = random.Random(seed)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(draws))
    lo = means[int((1 - level) / 2 * draws)]
    hi = means[min(draws - 1, int((1 + level) / 2 * draws))]
    return lo, hi


def paired_bootstrap(a: Sequence[float], b: Sequence[float], draws: int = 10000, seed: int = 20261222) -> dict:
    """Mean difference a - b over the same questions, with a 95% interval and the share of draws above 0."""
    if len(a) != len(b):
        raise ValueError('Paired bootstrap needs two equally long score lists')
    if len(a) < 2:                       # nothing to resample
        return {'difference': (a[0] - b[0]) if a else None, 'ci95': None, 'share_positive': None}
    n, rng = len(a), random.Random(seed)
    diffs = [x - y for x, y in zip(a, b)]
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(draws))
    return {'difference': sum(diffs) / n, 'ci95': [means[int(0.025 * draws)], means[min(draws - 1, int(0.975 * draws))]],
            'share_positive': sum(m > 0 for m in means) / draws}


def aggregate(rows: Sequence[dict], keys: Sequence[str], group: str | None = None, ci: Sequence[str] = (),
              draws: int = 10000) -> dict:
    """Mean of each metric over question rows; optionally per value of ``group`` and with bootstrap intervals."""
    def summarise(items):
        out = {'n': len(items)}
        for key in keys:
            values = [r[key] for r in items if r.get(key) is not None]
            out[key] = mean(values)
            if key in ci and len(values) > 1:
                out[f'{key}_ci95'] = list(bootstrap_ci(values, draws))
        return out
    result = {'overall': summarise(rows)}
    if group:
        result['by_' + group] = {g: summarise([r for r in rows if r[group] == g]) for g in sorted({r[group] for r in rows})}
    return result


def percentile(values: Sequence[float], p: float) -> float:
    """Nearest-rank percentile: the smallest value with at least p% of the sample at or below it."""
    if not values:
        raise ValueError('percentile of an empty sample')
    ordered = sorted(values)
    return ordered[max(0, math.ceil(p / 100 * len(ordered)) - 1)]


def latency_summary(values_ms: Sequence[float]) -> dict:
    return {'n': len(values_ms), 'mean': sum(values_ms) / len(values_ms), 'p50': percentile(values_ms, 50),
            'p95': percentile(values_ms, 95), 'p99': percentile(values_ms, 99), 'max': max(values_ms)}
