# SPDX-License-Identifier: Apache-2.0
"""Should a document with several matching chunks outrank a document with one? A held-out test.

    python benchmarks/chunk_bonus.py <bench> runs/erb --index full-section-static --out results/chunk_bonus.json

Document score = best chunk + bonus * (sum of the next n best chunks), among the top 200 chunks of a
ranker. The grid is scored on both halves of the questions (split by a hash of the question id); the
setting is picked on the development half and compared with "best chunk only" on the held-out half
with a paired bootstrap.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from enterprise_search.evals.metrics import paired_bootstrap, retrieval_metrics
from enterprise_search.index import SearchIndex

sys.path.insert(0, str(Path(__file__).parent))
from erb import questions  # noqa: E402
from fusion_sweep import half  # noqa: E402

GRID = [(n, b) for n in (1, 2, 4) for b in (0.1, 0.2, 0.3, 0.5, 1.0)]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('bench', type=Path)
    p.add_argument('runs', type=Path)
    p.add_argument('--index', required=True)
    p.add_argument('--ranker', choices=['bm25', 'dense'], default='bm25')
    p.add_argument('--candidates', type=int, default=200)
    p.add_argument('--out', type=Path)
    args = p.parse_args(argv)
    qs = [q for q in questions(args.bench) if q['expected_doc_ids']]
    index = SearchIndex(args.runs / 'idx' / args.index, embedder='auto' if args.ranker == 'dense' else None, mmap=args.ranker == 'bm25')
    groups, names = {}, {}
    for q in qs:
        hits = index.lexical(q['question'], args.candidates) if args.ranker == 'bm25' else index.dense(index.embed_query(q['question']), args.candidates)
        per: dict[int, list[float]] = {}
        for chunk, score in hits:
            per.setdefault(index.doc_row(chunk), []).append(score)
        groups[q['question_id']] = per

    def run(n: int, bonus: float) -> dict:
        rows = {}
        for q in qs:
            per = groups[q['question_id']]
            ranked = sorted(per, key=lambda d: -(per[d][0] + bonus * sum(per[d][1:n + 1])))[:10]
            for d in ranked:
                if d not in names:
                    names[d] = index._document(d)[0]
            rows[q['question_id']] = retrieval_metrics([names[d] for d in ranked], q['expected_doc_ids'], ks=(1, 10))
        return rows

    def mean(rows, split, metric):
        ids = [i for i in rows if split == 'all' or half(i) == split]
        return sum(rows[i][metric] for i in ids) / len(ids)

    base = run(0, 0.0)
    out = {'index': args.index, 'ranker': args.ranker, 'candidates': args.candidates, 'questions': len(qs),
           'best_chunk_only': {s: {m: mean(base, s, m) for m in ('recall@10', 'mrr@10')} for s in ('all', 'dev', 'test')}, 'grid': []}
    results = {}
    for n, bonus in GRID:
        rows = results[(n, bonus)] = run(n, bonus)
        out['grid'].append({'bonus_chunks': n, 'chunk_bonus': bonus,
                            **{s: {m: mean(rows, s, m) for m in ('recall@10', 'mrr@10')} for s in ('all', 'dev', 'test')}})
        e = out['grid'][-1]
        print(f"n={n} bonus={bonus:<4} all R@10 {e['all']['recall@10']:.3f} MRR {e['all']['mrr@10']:.3f} | dev {e['dev']['recall@10']:.3f} | test {e['test']['recall@10']:.3f}")
    best = max(GRID, key=lambda g: (round(mean(results[g], 'dev', 'recall@10'), 4), mean(results[g], 'dev', 'mrr@10')))
    test_ids = [i for i in base if half(i) == 'test']
    out['selected_on_dev'] = {'bonus_chunks': best[0], 'chunk_bonus': best[1],
                              **{f'{m}_vs_best_chunk_only_on_test': paired_bootstrap([results[best][i][m] for i in test_ids], [base[i][m] for i in test_ids])
                                 for m in ('recall@10', 'mrr@10')}}
    print('best chunk only:', json.dumps(out['best_chunk_only']))
    print('picked on dev:', json.dumps(out['selected_on_dev']))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
