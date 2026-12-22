# SPDX-License-Identifier: Apache-2.0
"""``esearch`` command line.

    esearch index  ./docs                      build or update an index (default folder: .esearch)
    esearch index  ./docs --embedder static    ... with vectors for semantic and hybrid search
    esearch search "rollback checklist"        ranked passages
    esearch ask    "Who approves VPC betas?"   answer with verified citations
    esearch serve                              web UI and HTTP API on http://127.0.0.1:8000
    esearch eval   questions.jsonl             retrieval metrics on your own labelled questions
    esearch stats                              what is in the index
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import textwrap
import time
from pathlib import Path

from . import __version__
from .chunking import STRATEGIES, ChunkConfig
from .service import DEFAULT_INDEX


def _add_index_arg(p):
    p.add_argument('--index', default=DEFAULT_INDEX, help=f'index folder (default: {DEFAULT_INDEX}, or $ESEARCH_INDEX)')


def _add_query_args(p):
    _add_index_arg(p)
    p.add_argument('-k', type=int, default=5, help='number of results')
    p.add_argument('--mode', choices=['hybrid', 'bm25', 'dense'], help='default: bm25; hybrid and dense need an index built with --embedder')
    p.add_argument('--dense-weight', type=float, help='weight of semantic search in hybrid fusion (keyword = 1; default 0.2)')
    p.add_argument('--source', action='append', help='restrict to a source (repeatable)')
    p.add_argument('--as', dest='principals', action='append', metavar='GROUP',
                   help='search as a member of GROUP (repeatable); enforces document ACLs. Without it the CLI reads everything')
    p.add_argument('--rerank', metavar='SPEC', help='ce[:model], cohere[:model], llm[:model]')
    p.add_argument('--qdrant-url', help='use a Qdrant collection for first-stage search')
    p.add_argument('--json', action='store_true', help='machine-readable output')


def _service(args, llm='none'):
    from .service import SearchService
    from .answer import AnswerConfig
    from .retrieval import SearchConfig
    answer = AnswerConfig(context=getattr(args, 'context', 'passages'))
    search = SearchConfig() if args.dense_weight is None else SearchConfig(weight_dense=args.dense_weight)
    return SearchService(args.index, reranker=args.rerank, llm=llm, model=getattr(args, 'model', None),
                         base_url=getattr(args, 'base_url', None), qdrant_url=args.qdrant_url, search=search, answer=answer)


def cmd_index(args) -> int:
    from .embeddings import make_embedder
    from .index import build_index
    from .ingest import load_any
    skipped = []

    def docs():
        for path in args.paths:
            if not Path(path).exists():
                raise SystemExit(f'No such file or folder: {path}')
            yield from load_any(Path(path), on_error=lambda p, e: skipped.append((p, e)))

    exists = (Path(args.index) / 'meta.json').exists()
    embedder = 'auto' if exists else make_embedder(args.embedder)
    started, last = time.perf_counter(), [0.0]

    def progress(stage, n):
        if time.perf_counter() - last[0] > 5:
            print(f'  {stage}: {n:,}', file=sys.stderr, flush=True)
            last[0] = time.perf_counter()

    index = build_index(args.index, docs(), chunking=ChunkConfig(args.chunking, size=args.size, overlap=min(args.overlap, args.size - 1) if args.chunking == 'fixed' else 0),
                        embedder=embedder, workers=args.workers, progress=progress)
    m = index.meta
    b = m['last_build']
    print(f"Indexed {m['documents']:,} documents as {m['chunks']:,} chunks in {time.perf_counter() - started:.1f}s "
          f"(added {b['added']:,}, updated {b['updated']:,}, unchanged {b['unchanged']:,})")
    print(f"  chunking: {m['chunking']['strategy']} ({m['chunking']['size']} words)   embeddings: {m['embedder'] or 'none (BM25 only)'}   folder: {args.index}")
    for path, exc in skipped[:5]:
        print(f'  skipped {path}: {exc}', file=sys.stderr)
    if len(skipped) > 5:
        print(f'  ... and {len(skipped) - 5} more skipped files', file=sys.stderr)
    return 0


def _print_hits(hits, width=100) -> None:
    for n, h in enumerate(hits, 1):
        detail = ', '.join(f'{k} {v}' for k, v in h.scores.items())
        print(f'\n{n}. {h.title}  [{h.source}]  {h.uri}')
        print(f'   {detail}')
        snippet = ' '.join(h.text.split())
        print(textwrap.fill(snippet[:400] + ('...' if len(snippet) > 400 else ''), width, initial_indent='   ', subsequent_indent='   '))


def cmd_search(args) -> int:
    service = _service(args)
    result = service.search(args.query, k=args.k, mode=args.mode, sources=args.source, principals=args.principals)
    if args.json:
        print(json.dumps(result.as_dict(), indent=2, ensure_ascii=False))
        return 0
    if not result.hits:
        print('No results.')
        return 0
    _print_hits(result.hits)
    t = result.timings_ms
    print(f"\n{len(result.hits)} results, {result.mode}, {t['total']:.0f} ms")
    return 0


def cmd_ask(args) -> int:
    service = _service(args, llm=args.llm)
    answer = service.ask(args.question, k=args.k, mode=args.mode, sources=args.source, principals=args.principals)
    if args.json:
        print(json.dumps(answer.as_dict(), indent=2, ensure_ascii=False))
        return 0
    print('\n'.join(textwrap.fill(line, 100, subsequent_indent='  ' if line.startswith('- ') else '') for line in answer.text.split('\n')))
    if answer.citations:
        print('\nSources')
        for c in answer.citations:
            print(f'  [{c.marker}] {c.title}  ({c.uri})')
            print(textwrap.fill(f'"{c.quote}"', 100, initial_indent='       ', subsequent_indent='       '))
    who = f'{answer.backend} {answer.model}'.strip()
    tokens = f", {answer.usage.get('input_tokens', 0):,} in / {answer.usage.get('output_tokens', 0):,} out tokens" if answer.usage else ''
    print(f"\n{who}, {answer.timings_ms.get('total', 0):.0f} ms{tokens}" + (', refused' if answer.refused else ''))
    if service.client is None:
        print('No LLM credentials found: showing passages only. Run `ant auth login`, set ANTHROPIC_API_KEY, or use --llm openai --base-url ...', file=sys.stderr)
    return 0


def cmd_serve(args) -> int:
    try:
        import uvicorn
    except ImportError:
        raise SystemExit("The server needs: pip install 'enterprise-search[api]'")
    os.environ['ESEARCH_INDEX'] = str(args.index)
    if args.rerank:
        os.environ['ESEARCH_RERANKER'] = args.rerank
    if args.qdrant_url:
        os.environ['ESEARCH_QDRANT_URL'] = args.qdrant_url
    os.environ.setdefault('ESEARCH_LLM', args.llm)
    if args.host not in ('127.0.0.1', 'localhost', '::1') and not os.environ.get('ESEARCH_API_KEY'):
        print('warning: listening on a non-loopback address without ESEARCH_API_KEY', file=sys.stderr)
    uvicorn.run('enterprise_search.api:app', host=args.host, port=args.port, log_level='info')
    return 0


def cmd_eval(args) -> int:
    from .evals.metrics import aggregate, latency_summary, retrieval_metrics
    service = _service(args)
    rows, latencies = [], []
    for line in Path(args.questions).read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        q = json.loads(line)
        gold = q.get('expected_doc_ids') or []
        result = service.search(q['question'], k=max(args.k, 10), mode=args.mode, sources=args.source, principals=args.principals)
        latencies.append(result.timings_ms['total'])
        if gold:
            rows.append(retrieval_metrics([h.doc_id for h in result.hits], gold, ks=(1, 5, 10)))
    if not rows:
        raise SystemExit('No question has expected_doc_ids')
    keys = ['recall@1', 'recall@5', 'recall@10', 'mrr@10', 'ndcg@10', 'context_precision@10']
    summary = {'questions': len(rows), **{k: round(v, 4) for k, v in aggregate(rows, keys)['overall'].items() if k != 'n'},
               'latency_ms': {k: round(v, 2) for k, v in latency_summary(latencies).items()}}
    print(json.dumps(summary, indent=2))
    return 0


def cmd_stats(args) -> int:
    from .index import SearchIndex
    stats = SearchIndex(args.index, embedder=None).stats()
    if args.json:
        print(json.dumps(stats, indent=2))
        return 0
    print(f"{stats['documents']:,} documents, {stats['chunks']:,} chunks, {stats['index_bytes'] / 1e6:,.1f} MB on disk")
    print(f"chunking: {stats['chunking']['strategy']} ({stats['chunking']['size']} words)   embeddings: {stats['embedder'] or 'none'}   built: {stats['built_at']}")
    for source, n in sorted(stats['documents_per_source'].items(), key=lambda kv: -kv[1]):
        print(f'  {source:20s} {n:>10,}')
    return 0


def cmd_qdrant_upload(args) -> int:
    from .index import SearchIndex
    from .qdrant_store import QdrantStage
    index = SearchIndex(args.index, embedder=None)
    stage = QdrantStage.connect(index, url=args.qdrant_url, api_key=os.environ.get('QDRANT_API_KEY'), collection=args.collection)
    info = stage.upload(quantization=args.quantization, recreate=args.recreate,
                        progress=lambda n: print(f'  uploaded {n:,}', file=sys.stderr) if n % 10240 == 0 else None)
    print(json.dumps(info))
    return 0


def cmd_private_stats(args) -> int:
    from .index import SearchIndex
    from .private import private_topic_counts
    topics = json.loads(Path(args.topics).read_text(encoding='utf-8'))
    print(json.dumps(private_topic_counts(SearchIndex(args.index, embedder=None), topics, args.epsilon, args.cap), indent=2))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog='esearch', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--version', action='version', version=f'enterprise-search {__version__}')
    sub = parser.add_subparsers(dest='command', required=True)

    p = sub.add_parser('index', help='build or update an index from files and folders')
    p.add_argument('paths', nargs='+')
    _add_index_arg(p)
    p.add_argument('--chunking', choices=STRATEGIES, default='section')
    p.add_argument('--size', type=int, default=200, help='target chunk size in words')
    p.add_argument('--overlap', type=int, default=40, help='overlap in words (fixed strategy)')
    p.add_argument('--embedder', default='none',
                   help='none (keyword search only, the default), static, st:<model>, openai:<model>')
    p.add_argument('--workers', type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)))
    p.set_defaults(func=cmd_index)

    p = sub.add_parser('search', help='ranked passages')
    p.add_argument('query')
    _add_query_args(p)
    p.set_defaults(func=cmd_search)

    p = sub.add_parser('ask', help='answer with verified citations')
    p.add_argument('question')
    _add_query_args(p)
    p.set_defaults(k=8)
    p.add_argument('--llm', choices=['auto', 'anthropic', 'openai', 'none'], default='auto')
    p.add_argument('--model')
    p.add_argument('--base-url', help='OpenAI-compatible server, e.g. http://localhost:11434/v1')
    p.add_argument('--context', choices=['passages', 'document'], default='passages')
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser('serve', help='web UI and HTTP API')
    _add_index_arg(p)
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--port', type=int, default=8000)
    p.add_argument('--rerank', metavar='SPEC')
    p.add_argument('--qdrant-url')
    p.add_argument('--llm', choices=['auto', 'anthropic', 'openai', 'none'], default='auto')
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser('eval', help='retrieval metrics for a JSONL file with "question" and "expected_doc_ids"')
    p.add_argument('questions')
    _add_query_args(p)
    p.set_defaults(func=cmd_eval, k=10)

    p = sub.add_parser('stats', help='index summary')
    _add_index_arg(p)
    p.add_argument('--json', action='store_true')
    p.set_defaults(func=cmd_stats)

    p = sub.add_parser('qdrant-upload', help='copy the index into a Qdrant collection')
    _add_index_arg(p)
    p.add_argument('--qdrant-url', required=True)
    p.add_argument('--collection', default='chunks')
    p.add_argument('--quantization', choices=['scalar', 'binary'])
    p.add_argument('--recreate', action='store_true')
    p.set_defaults(func=cmd_qdrant_upload)

    p = sub.add_parser('private-stats', help='differentially private topic counts')
    _add_index_arg(p)
    p.add_argument('topics', help='JSON file: {"topic": ["keyword", ...]}')
    p.add_argument('--epsilon', type=float, default=1.0)
    p.add_argument('--cap', type=int, default=1, help='topics one document may vote for')
    p.set_defaults(func=cmd_private_stats)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (FileNotFoundError, ValueError, RuntimeError, ImportError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
