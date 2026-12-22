# SPDX-License-Identifier: Apache-2.0
"""EnterpriseRAG-Bench harness: corpus tiers, index builds, retrieval runs and scoring.

    python benchmarks/erb.py prepare  <EnterpriseRAG-Bench> runs/erb
    python benchmarks/erb.py profile  <EnterpriseRAG-Bench> runs/erb --out results/erb_corpus.json
    python benchmarks/erb.py index    <EnterpriseRAG-Bench> runs/erb --tier 50k --chunking section --embedder static
    python benchmarks/erb.py retrieve <EnterpriseRAG-Bench> runs/erb --index 50k-section-static --modes bm25,dense,hybrid
    python benchmarks/erb.py score    <EnterpriseRAG-Bench> runs/erb --out results/erb_retrieval.json

Tiers are nested samples of the corpus (10k ⊂ 50k ⊂ full) that always contain every gold document; the
rest is drawn per source in proportion to its size, ordered by a hash of the document id. Run folders
hold benchmark text and are git-ignored; only aggregate results are written to ``results/``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

from enterprise_search.chunking import ChunkConfig
from enterprise_search.embeddings import make_embedder
from enterprise_search.evals.metrics import KS, aggregate, latency_summary, paired_bootstrap, retrieval_metrics
from enterprise_search.index import SearchIndex, build_index
from enterprise_search.ingest import load_erb
from enterprise_search.rerank import make_reranker
from enterprise_search.retrieval import Retriever, SearchConfig
from enterprise_search.text import Tokenizer

TIERS = {'10k': 10_000, '50k': 50_000, 'full': None}
BENCH_COMMIT = 'd36685e273713975ee20299bbf1ab64165575b3c'


def questions(bench: Path, extra: bool = False) -> list[dict]:
    name = 'extra_questions.jsonl' if extra else 'questions.jsonl'
    return [json.loads(line) for line in (bench / name).read_text(encoding='utf-8').splitlines() if line.strip()]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def prepare(bench: Path, runs: Path) -> dict:
    index = json.loads((bench / 'generated_data' / 'uuid_index.json').read_text())
    gold = {d for q in questions(bench) + questions(bench, True) for d in q['expected_doc_ids']}
    by_source: dict[str, list[str]] = {}
    for doc_id, rel in index.items():
        by_source.setdefault(rel.split('/', 1)[0], []).append(doc_id)
    for ids in by_source.values():
        ids.sort(key=lambda i: hashlib.sha1(i.encode()).hexdigest())
    tiers = {}
    for name, size in TIERS.items():
        if size is None:
            continue
        chosen = set(gold)
        for source, ids in by_source.items():
            quota = round(size * len(ids) / len(index))
            chosen.update(ids[:quota])
        tiers[name] = sorted(chosen)
    runs.mkdir(parents=True, exist_ok=True)
    (runs / 'tiers.json').write_text(json.dumps(tiers))
    summary = {'documents': len(index), 'gold_documents': len(gold),
               'per_source': {s: len(v) for s, v in sorted(by_source.items())},
               'tiers': {name: {'documents': len(ids), 'per_source': dict(Counter(index[i].split('/', 1)[0] for i in ids))}
                         for name, ids in tiers.items()}}
    print(json.dumps(summary, indent=2))
    return summary


def cmd_profile(args) -> None:
    """Corpus statistics from the raw benchmark files: sizes per source and how many documents needed newline repair."""
    import statistics
    from enterprise_search.ingest import erb_document
    from enterprise_search.text import count_words
    sources_dir = args.bench / 'generated_data' / 'sources'
    stats: dict[str, dict] = {}
    for n, path in enumerate(sorted(sources_dir.rglob('*.json')), 1):
        try:
            data = json.loads(path.read_text(encoding='utf-8'))
            doc = erb_document(data, path.relative_to(sources_dir).as_posix())
        except (KeyError, ValueError, TypeError):
            continue
        raw = data[data['content_field_names'][0]]
        s = stats.setdefault(doc.source, {'documents': 0, 'words': [], 'escaped_newlines': 0, 'empty': 0})
        s['documents'] += 1
        s['empty'] += not doc.text.strip()
        s['escaped_newlines'] += isinstance(raw, str) and len(data['content_field_names']) == 1 and raw != doc.text
        if n % 16 == 0:                                   # word statistics on a 1-in-16 systematic sample
            s['words'].append(count_words(doc.text))
    out = {'benchmark': 'EnterpriseRAG-Bench', 'commit': BENCH_COMMIT, 'word_statistics': '1-in-16 systematic sample', 'sources': {}}
    for source, s in sorted(stats.items()):
        words = sorted(s['words'])
        out['sources'][source] = {'documents': s['documents'], 'empty': s['empty'], 'escaped_newlines': s['escaped_newlines'],
                                  'words_mean': round(statistics.mean(words)), 'words_median': words[len(words) // 2],
                                  'words_p95': words[int(0.95 * len(words))]}
    out['documents'] = sum(v['documents'] for v in out['sources'].values())
    out['escaped_newlines'] = sum(v['escaped_newlines'] for v in out['sources'].values())
    qs = questions(args.bench)
    out['questions'] = {'total': len(qs), 'by_type': dict(Counter(q['question_type'] for q in qs)),
                        'with_gold_documents': sum(bool(q['expected_doc_ids']) for q in qs),
                        'gold_documents': len({d for q in qs for d in q['expected_doc_ids']})}
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def tier_ids(runs: Path, tier: str) -> set[str] | None:
    return None if tier == 'full' else set(json.loads((runs / 'tiers.json').read_text())[tier])


def index_name(args) -> str:
    return args.name or f"{args.tier}-{args.chunking}{'' if args.size == 200 else args.size}-{(args.embedder or 'none').split(':')[0]}"


def cmd_index(args) -> None:
    out = args.runs / 'idx' / index_name(args)
    if (out / 'meta.json').exists():
        print('exists:', out)
        return
    errors = []
    docs = load_erb(args.bench / 'generated_data' / 'sources', tier_ids(args.runs, args.tier), on_error=lambda p, e: errors.append(str(p)))
    tokenizer = Tokenizer(compounds=not args.no_compounds, stem=not args.no_stem, stopwords=not args.no_stopwords)
    chunking = ChunkConfig(args.chunking, size=args.size, overlap=args.overlap if args.chunking == 'fixed' else 0, child_size=args.child_size)
    embedder = make_embedder(args.embedder)
    started = time.perf_counter()
    last = [started]

    def progress(stage, n):
        if time.perf_counter() - last[0] > 30:
            print(f'  {stage}: {n:,}  ({time.perf_counter() - started:.0f}s)', flush=True)
            last[0] = time.perf_counter()

    index = build_index(out, docs, chunking=chunking, embedder=embedder, tokenizer=tokenizer, workers=args.workers,
                        vector_dtype=args.vector_dtype, progress=progress, chunk_embedder=args.chunk_embedder)
    meta = index.stats()
    meta['build_seconds'] = round(time.perf_counter() - started, 1)
    meta['load_errors'] = len(errors)
    (out / 'build.json').write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: meta[k] for k in ('documents', 'chunks', 'embedder', 'build_seconds', 'index_bytes', 'load_errors')}))


def cmd_retrieve(args) -> None:
    qs = questions(args.bench, args.extra)
    index = SearchIndex(args.runs / 'idx' / args.index, mmap=args.mmap)
    reranker = make_reranker(args.reranker)
    for mode in args.modes.split(','):
        tag = f"{args.index}.{mode}" + (f".w{args.weight_dense:g}" if args.weight_dense is not None and mode == 'hybrid' else '') + \
              (f".{args.reranker.replace(':', '-').replace('/', '_')}" if reranker else '') + ('.extra' if args.extra else '') + (args.suffix or '')
        out = args.runs / 'ranks' / f'{tag}.json'
        if out.exists() and not args.force:
            print('exists:', out)
            continue
        overrides = {name: value for name, value in (('weight_dense', args.weight_dense), ('chunk_bonus', args.chunk_bonus)) if value is not None}
        config = SearchConfig(mode=mode, k=args.k, candidates=args.candidates, rerank_top=args.rerank_top, **overrides)
        retriever = Retriever(index, reranker, config)
        if retriever.available_mode() != mode:
            print(f'skip {mode}: index has no dense vectors')
            continue
        rows, started = [], time.perf_counter()
        for n, q in enumerate(qs, 1):
            result = retriever.search(q['question'])
            rows.append({'question_id': q['question_id'], 'ranked': [h.doc_id for h in result.hits], 'timings_ms': result.timings_ms})
            if n % 100 == 0:
                print(f'  {tag}: {n}/{len(qs)}  ({time.perf_counter() - started:.0f}s)', flush=True)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({'index': args.index, 'mode': mode, 'reranker': args.reranker, 'k': args.k,
                                   'candidates': args.candidates, 'weight_dense': config.weight_dense, 'chunk_bonus': config.chunk_bonus,
                                   'index_meta': index.meta, 'rows': rows}))
        print('wrote', out)


def score_run(run: dict, qs: list[dict]) -> dict:
    by_id = {q['question_id']: q for q in qs}
    rows = []
    for row in run['rows']:
        q = by_id[row['question_id']]
        if q['expected_doc_ids']:
            rows.append({'question_id': q['question_id'], 'question_type': q['question_type'],
                         **retrieval_metrics(row['ranked'], q['expected_doc_ids'])})
    keys = [f'{m}@{k}' for m in ('recall', 'hit', 'mrr', 'ndcg', 'context_precision', 'precision') for k in KS]
    summary = aggregate(rows, keys, 'question_type', ci=('recall@10', 'mrr@10', 'ndcg@10'), draws=2000)
    stages = sorted({s for r in run['rows'] for s in r['timings_ms']})
    summary['latency_ms'] = {s: latency_summary([r['timings_ms'][s] for r in run['rows'] if s in r['timings_ms']]) for s in stages}
    summary['per_question'] = {r['question_id']: [r['recall@10'], r['mrr@10']] for r in rows}
    return summary


def cmd_score(args) -> None:
    out = {'benchmark': 'EnterpriseRAG-Bench', 'commit': BENCH_COMMIT, 'questions_sha256': sha256(args.bench / 'questions.jsonl'), 'runs': {}}
    per_question = {}
    for path in sorted((args.runs / 'ranks').glob('*.json')):
        if '.k200' in path.name:                         # deep lists kept for the fusion sweep only
            continue
        run = json.loads(path.read_text())
        extra = path.stem.endswith('.extra')
        summary = score_run(run, questions(args.bench, extra))
        per_question[path.stem] = summary.pop('per_question')
        meta = run['index_meta']
        out['runs'][path.stem] = {'index': run['index'], 'mode': run['mode'], 'reranker': run.get('reranker'), 'k': run['k'],
                                  'candidates': run['candidates'], 'weight_dense': run.get('weight_dense', 1),
                                  'chunk_bonus': run.get('chunk_bonus'), 'documents': meta['documents'], 'chunks': meta['chunks'], 'chunking': meta['chunking'],
                                  'embedder': meta['embedder'], 'tokenizer': meta['tokenizer'],
                                  'build_seconds': meta['last_build']['seconds'], **summary}
        o = summary['overall']
        print(f"{path.stem:58s} R@1 {o['recall@1']:.3f}  R@10 {o['recall@10']:.3f}  R@50 {o['recall@50']:.3f}  MRR@10 {o['mrr@10']:.3f}  p95 {summary['latency_ms']['total']['p95']:.0f} ms")
    # Paired comparisons against BM25 on the same index (same questions, same corpus).
    out['paired_vs_bm25'] = {}
    for name, rows in per_question.items():
        base = per_question.get(f"{out['runs'][name]['index']}.bm25")
        if base is None or name.endswith('.bm25') or set(base) != set(rows):
            continue
        ids = sorted(rows)
        out['paired_vs_bm25'][name] = {metric: paired_bootstrap([rows[i][j] for i in ids], [base[i][j] for i in ids], draws=5000)
                                       for j, metric in enumerate(('recall@10', 'mrr@10'))}
    # Tokenizer ablations and chunk-level against document-level BM25, all on the full corpus.
    reference = 'full-document-none.bm25'
    out['paired_vs_document_bm25'] = {}
    for name in ('full-document-nocompounds.bm25', 'full-document-nostem.bm25', 'full-document-nostopwords.bm25', 'full-section-static.bm25',
                 'full-section-none.bm25'):
        if name in per_question and reference in per_question:
            ids = sorted(per_question[reference])
            out['paired_vs_document_bm25'][name] = {
                metric: paired_bootstrap([per_question[name][i][j] for i in ids], [per_question[reference][i][j] for i in ids], draws=5000)
                for j, metric in enumerate(('recall@10', 'mrr@10'))}
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=1))
        print('wrote', args.out)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    for name in ('prepare', 'profile', 'index', 'retrieve', 'score'):
        s = sub.add_parser(name)
        s.add_argument('bench', type=Path, help='clone of onyx-dot-app/EnterpriseRAG-Bench')
        s.add_argument('runs', type=Path, help='working folder (git-ignored)')
        if name == 'index':
            s.add_argument('--tier', choices=list(TIERS), default='50k')
            s.add_argument('--chunking', default='section')
            s.add_argument('--size', type=int, default=200)
            s.add_argument('--overlap', type=int, default=40)
            s.add_argument('--child-size', type=int, default=60)
            s.add_argument('--embedder', default='none')
            s.add_argument('--chunk-embedder')
            s.add_argument('--vector-dtype', default='float32', choices=['float32', 'float16'])
            s.add_argument('--workers', type=int, default=2)
            s.add_argument('--name')
            s.add_argument('--no-compounds', action='store_true')
            s.add_argument('--no-stem', action='store_true')
            s.add_argument('--no-stopwords', action='store_true')
        if name == 'retrieve':
            s.add_argument('--index', required=True)
            s.add_argument('--modes', default='bm25,dense,hybrid')
            s.add_argument('--k', type=int, default=50)
            s.add_argument('--candidates', type=int, default=200)
            s.add_argument('--weight-dense', type=float, help='default: the library default')
            s.add_argument('--chunk-bonus', type=float, help='default: the library default')
            s.add_argument('--reranker')
            s.add_argument('--rerank-top', type=int, default=30)
            s.add_argument('--extra', action='store_true', help='use the 100 metadata questions')
            s.add_argument('--mmap', action='store_true')
            s.add_argument('--force', action='store_true')
            s.add_argument('--suffix')
        if name in ('score', 'profile'):
            s.add_argument('--out', type=Path)
    args = p.parse_args(argv)
    if args.command == 'prepare':
        prepare(args.bench, args.runs)
    else:
        {'index': cmd_index, 'retrieve': cmd_retrieve, 'score': cmd_score, 'profile': cmd_profile}[args.command](args)
    return 0


if __name__ == '__main__':
    sys.exit(main())
