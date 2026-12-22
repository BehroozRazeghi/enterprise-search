# SPDX-License-Identifier: Apache-2.0
"""How much weight should semantic search get in hybrid fusion? Computed offline from saved rankings.

    python benchmarks/fusion_sweep.py <bench> runs/erb --index full-section-static --out results/fusion_sweep.json

Reads the per-question document rankings of the ``bm25`` and ``dense`` runs (``--suffix`` selects the deep
k=200 runs), fuses them with reciprocal rank fusion for a grid of dense weights, and scores each setting.
To avoid choosing the weight on the questions it is reported on, the questions are split in two halves by a
hash of their id: the weight is picked on the development half and reported on the held-out half.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from enterprise_search.evals.metrics import bootstrap_ci, paired_bootstrap, retrieval_metrics
from enterprise_search.retrieval import rrf

sys.path.insert(0, str(Path(__file__).parent))
from erb import questions  # noqa: E402

WEIGHTS = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.5, 2.0)


def half(question_id: str) -> str:
    return 'dev' if int(hashlib.sha1(question_id.encode()).hexdigest(), 16) % 2 == 0 else 'test'


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('bench', type=Path)
    p.add_argument('runs', type=Path)
    p.add_argument('--index', required=True)
    p.add_argument('--suffix', default='')
    p.add_argument('--rrf-k', type=int, default=60)
    p.add_argument('--out', type=Path)
    args = p.parse_args(argv)
    qs = {q['question_id']: q for q in questions(args.bench) if q['expected_doc_ids']}
    load = lambda mode: {r['question_id']: r['ranked'] for r in json.loads((args.runs / 'ranks' / f'{args.index}.{mode}{args.suffix}.json').read_text())['rows']}
    bm25, dense = load('bm25'), load('dense')
    out = {'index': args.index, 'rrf_k': args.rrf_k, 'questions': len(qs), 'list_depth': max(len(v) for v in bm25.values()),
           'split': {s: sum(half(q) == s for q in qs) for s in ('dev', 'test')}, 'weights': {}}
    per_weight = {}
    for w in WEIGHTS:
        rows = {}
        for qid, q in qs.items():
            fused = [d for d, _ in rrf([bm25[qid], dense[qid]], [1.0, w], args.rrf_k)] if w else bm25[qid]
            rows[qid] = retrieval_metrics(fused, q['expected_doc_ids'], ks=(1, 10, 50))
        per_weight[w] = rows
        entry = {}
        for split in ('all', 'dev', 'test'):
            ids = [qid for qid in qs if split == 'all' or half(qid) == split]
            entry[split] = {m: sum(rows[i][m] for i in ids) / len(ids) for m in ('recall@1', 'recall@10', 'recall@50', 'mrr@10', 'ndcg@10')}
        for qtype in sorted({q['question_type'] for q in qs.values()}):
            ids = [qid for qid, q in qs.items() if q['question_type'] == qtype]
            entry.setdefault('recall@10_by_type', {})[qtype] = sum(rows[i]['recall@10'] for i in ids) / len(ids)
        out['weights'][str(w)] = entry
    best = max(WEIGHTS, key=lambda w: (out['weights'][str(w)]['dev']['recall@10'], out['weights'][str(w)]['dev']['mrr@10']))
    test_ids = [qid for qid in qs if half(qid) == 'test']
    out['selected_on_dev'] = {'weight_dense': best, 'test': out['weights'][str(best)]['test'], 'bm25_test': out['weights']['0.0']['test'],
                              'equal_weight_test': out['weights']['1.0']['test']}
    for metric in ('recall@10', 'mrr@10'):
        out['selected_on_dev'][f'{metric}_vs_bm25'] = paired_bootstrap([per_weight[best][i][metric] for i in test_ids],
                                                                         [per_weight[0.0][i][metric] for i in test_ids])
        out['selected_on_dev'][f'{metric}_equal_weight_vs_bm25'] = paired_bootstrap([per_weight[1.0][i][metric] for i in test_ids],
                                                                                      [per_weight[0.0][i][metric] for i in test_ids])
    for w in WEIGHTS:
        e = out['weights'][str(w)]
        print(f"w_dense {w:<5} all R@10 {e['all']['recall@10']:.3f} MRR {e['all']['mrr@10']:.3f} | dev R@10 {e['dev']['recall@10']:.3f} | test R@10 {e['test']['recall@10']:.3f}")
    print('picked on dev:', best, json.dumps(out['selected_on_dev']['recall@10_vs_bm25']))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
