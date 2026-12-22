# SPDX-License-Identifier: Apache-2.0
"""EnterpriseRAG-Bench answers: generate with an LLM, judge, report, export. Every step resumes.

    python benchmarks/erb_answers.py generate <bench> runs/erb --index full-section-static --mode bm25 --name bm25
    python benchmarks/erb_answers.py judge    <bench> runs/erb --name bm25
    python benchmarks/erb_answers.py report   <bench> runs/erb --out results/erb_answers.json
    python benchmarks/erb_answers.py export   <bench> runs/erb --name bm25      # file for the upstream harness

``generate --dry-run`` prints the number of calls and an upper bound on tokens and cost without calling
the API. ``--per-type N`` runs a stratified pilot (N questions of each of the ten types). Files under
``runs/`` contain benchmark text and model output and are git-ignored; ``report`` writes aggregates only.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from enterprise_search.answer import AnswerConfig, Answerer
from enterprise_search.evals.judge import Judge
from enterprise_search.evals.metrics import aggregate, bootstrap_ci, latency_summary, retrieval_metrics
from enterprise_search.index import SearchIndex
from enterprise_search.llm import cost_usd, make_client
from enterprise_search.rerank import make_reranker
from enterprise_search.retrieval import Retriever, SearchConfig

sys.path.insert(0, str(Path(__file__).parent))
from erb import BENCH_COMMIT, questions  # noqa: E402

NO_GOLD_DOCS = ('high_level', 'info_not_found')


def select(qs: list[dict], per_type: int | None, limit: int | None) -> list[dict]:
    if per_type:
        seen: dict[str, int] = {}
        picked = []
        for q in qs:
            if seen.get(q['question_type'], 0) < per_type:
                picked.append(q)
                seen[q['question_type']] = seen.get(q['question_type'], 0) + 1
        qs = picked
    return qs[:limit] if limit else qs


def read_rows(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    return {r['question_id']: r for r in map(json.loads, filter(str.strip, path.read_text(encoding='utf-8').splitlines()))}


def cmd_generate(args) -> None:
    qs = select(questions(args.bench), args.per_type, args.limit)
    out = args.runs / 'answers' / f'{args.name}.jsonl'
    done = read_rows(out)
    todo = [q for q in qs if q['question_id'] not in done]
    index = SearchIndex(args.runs / 'idx' / args.index, mmap=args.mmap)
    config = AnswerConfig(max_sources=args.sources, source_chars=args.source_chars, context=args.context)
    if args.dry_run:
        tokens_in = len(todo) * (args.sources * min(args.source_chars, 4500 if args.context == 'passages' else args.source_chars) // 4 + 600)
        tokens_out = len(todo) * 350
        cost = cost_usd(args.model or 'claude-haiku-5-5', tokens_in, tokens_out)
        print(f'{len(todo)} questions to answer ({len(done)} already done). Upper bound: {tokens_in:,} input and {tokens_out:,} output tokens'
              + (f', about ${cost:.2f}' if cost is not None else '') + '. Nothing was sent.')
        return
    client = make_client(args.llm, args.model, args.base_url)
    if client is None:
        raise SystemExit('No LLM credentials found. Run `ant auth login`, set ANTHROPIC_API_KEY, or pass --llm openai --base-url ...')
    retriever = Retriever(index, make_reranker(args.reranker, client), SearchConfig(mode=args.mode, k=args.sources, candidates=args.candidates,
                                                                                    weight_dense=args.weight_dense, rerank_top=args.rerank_top))
    answerer = Answerer(index, client, config)
    out.parent.mkdir(parents=True, exist_ok=True)
    started, usage = time.perf_counter(), {'input_tokens': 0, 'output_tokens': 0}

    def work(item):
        q, result = item
        try:
            answer = answerer.answer(q['question'], result.hits)
        except Exception as exc:                                   # keep going; failed questions are retried on the next run
            return q, result, None, f'{type(exc).__name__}: {exc}'[:300]
        return q, result, answer, None

    with out.open('a', encoding='utf-8') as handle, ThreadPoolExecutor(args.parallel) as pool:
        retrieved = ((q, retriever.search(q['question'])) for q in todo)          # retrieval stays on this thread
        for n, (q, result, answer, error) in enumerate(pool.map(work, retrieved), 1):
            if error:
                print(f"  {q['question_id']}: {error}", file=sys.stderr)
                continue
            usage['input_tokens'] += answer.usage.get('input_tokens', 0)
            usage['output_tokens'] += answer.usage.get('output_tokens', 0)
            row = {'question_id': q['question_id'], 'question_type': q['question_type'], 'answer': answer.text,
                   'refused': answer.refused, 'document_ids': [h.doc_id for h in result.hits],
                   'cited_document_ids': sorted({c.doc_id for c in answer.citations}), 'citations': len(answer.citations),
                   'dropped_citations': answer.dropped_citations, 'usage': answer.usage, 'model': answer.model,
                   'retrieval_ms': result.timings_ms, 'generate_ms': answer.timings_ms.get('generate'),
                   'sources': [answerer._source_text(h) for h in result.hits],
                   'config': {'index': args.index, 'mode': args.mode, 'reranker': args.reranker, 'context': args.context,
                              'sources': args.sources, 'weight_dense': args.weight_dense}}
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')
            handle.flush()
            if n % 25 == 0 or n == len(todo):
                cost = cost_usd(client.model, usage['input_tokens'], usage['output_tokens'])
                print(f"  {n}/{len(todo)}  {time.perf_counter() - started:.0f}s  {usage['input_tokens']:,} in / {usage['output_tokens']:,} out"
                      + (f'  ${cost:.3f}' if cost is not None else ''), flush=True)
    print('wrote', out)


def cmd_judge(args) -> None:
    by_id = {q['question_id']: q for q in questions(args.bench)}
    answers = read_rows(args.runs / 'answers' / f'{args.name}.jsonl')
    out = args.runs / 'answers' / f'{args.name}.judged.jsonl'
    done = read_rows(out)
    todo = [a for qid, a in answers.items() if qid not in done]
    client = make_client(args.llm, args.model, args.base_url)
    if client is None:
        raise SystemExit('No LLM credentials found. Run `ant auth login`, set ANTHROPIC_API_KEY, or pass --llm openai --base-url ...')
    judge = Judge(client)
    started = time.perf_counter()

    def work(a):
        try:
            return a, judge.evaluate(by_id[a['question_id']], a['answer'], a['sources'], a['refused']), None
        except Exception as exc:
            return a, None, f'{type(exc).__name__}: {exc}'[:300]

    with out.open('a', encoding='utf-8') as handle, ThreadPoolExecutor(args.parallel) as pool:
        for n, (a, verdict, error) in enumerate(pool.map(work, todo), 1):
            if error:
                print(f"  {a['question_id']}: {error}", file=sys.stderr)
                continue
            handle.write(json.dumps({'question_id': a['question_id'], 'judge_model': client.model, **verdict}, ensure_ascii=False) + '\n')
            handle.flush()
            if n % 25 == 0 or n == len(todo):
                cost = cost_usd(client.model, judge.usage['input_tokens'], judge.usage['output_tokens'])
                print(f"  {n}/{len(todo)}  {time.perf_counter() - started:.0f}s  {judge.usage['calls']} calls" + (f'  ${cost:.3f}' if cost is not None else ''), flush=True)
    print('wrote', out)


def summarise(name: str, answers: dict, judged: dict, by_id: dict) -> dict:
    rows = []
    for qid, a in answers.items():
        q, j = by_id[qid], judged.get(qid)
        row = {'question_type': q['question_type'], 'refused': float(a['refused']), 'citations': a['citations'],
               'dropped_citations': a['dropped_citations'], 'generate_ms': a['generate_ms']}
        if q['expected_doc_ids']:
            m = retrieval_metrics(a['document_ids'], q['expected_doc_ids'], ks=(len(a['document_ids']) or 1,))
            row['document_recall'] = next(v for k, v in m.items() if k.startswith('recall@'))
            cited = a['cited_document_ids']
            row['cited_precision'] = (len(set(cited) & set(q['expected_doc_ids'])) / len(cited)) if cited else None
        if j:
            row.update(correct=float(j['correct']), completeness=j['completeness'], score=j['score'], faithfulness=j['faithfulness'])
        rows.append(row)
    keys = ['correct', 'completeness', 'score', 'faithfulness', 'document_recall', 'cited_precision', 'refused']
    summary = aggregate(rows, keys, 'question_type', ci=('correct', 'completeness', 'score', 'faithfulness'), draws=5000)
    answerable = [r for r in rows if r['question_type'] != 'info_not_found']
    unanswerable = [r for r in rows if r['question_type'] == 'info_not_found']
    first = next(iter(answers.values()))
    tokens_in = sum(a['usage'].get('input_tokens', 0) for a in answers.values())
    tokens_out = sum(a['usage'].get('output_tokens', 0) for a in answers.values())
    summary.update({
        'questions': len(rows), 'judged': sum('correct' in r for r in rows), 'model': first['model'], 'config': first['config'],
        'judge_model': next(iter(judged.values()))['judge_model'] if judged else None,
        'refusal': {'false_refusal_rate': sum(r['refused'] for r in answerable) / len(answerable) if answerable else None,
                    'refused_when_unanswerable': sum(r['refused'] for r in unanswerable) / len(unanswerable) if unanswerable else None,
                    'unanswerable_questions': len(unanswerable)},
        'citations': {'per_answer': sum(r['citations'] for r in rows) / len(rows),
                      'failed_verification': sum(r['dropped_citations'] for r in rows),
                      'answers_with_dropped': sum(r['dropped_citations'] > 0 for r in rows)},
        'usage': {'input_tokens': tokens_in, 'output_tokens': tokens_out, 'cost_usd': cost_usd(first['model'], tokens_in, tokens_out)},
        'latency_ms': {'generate': latency_summary([a['generate_ms'] for a in answers.values() if a['generate_ms']]),
                       'retrieval': latency_summary([a['retrieval_ms']['total'] for a in answers.values()])}})
    return summary


def cmd_report(args) -> None:
    by_id = {q['question_id']: q for q in questions(args.bench)}
    out = {'benchmark': 'EnterpriseRAG-Bench', 'commit': BENCH_COMMIT, 'systems': {}}
    for path in sorted((args.runs / 'answers').glob('*.jsonl')):
        if path.name.endswith('.judged.jsonl'):
            continue
        name = path.stem
        summary = summarise(name, read_rows(path), read_rows(path.with_name(f'{name}.judged.jsonl')), by_id)
        out['systems'][name] = summary
        o = summary['overall']
        fmt = lambda v: '  n/a' if v is None else f'{v:.3f}'
        print(f"{name:28s} n={summary['questions']:3d} judged={summary['judged']:3d}  correct {fmt(o['correct'])}  completeness {fmt(o['completeness'])}  "
              f"score {fmt(o['score'])}  faithful {fmt(o['faithfulness'])}  doc recall {fmt(o['document_recall'])}  "
              f"gen p95 {summary['latency_ms']['generate']['p95'] / 1000:.1f}s")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=1))
        print('wrote', args.out)


def cmd_export(args) -> None:
    answers = read_rows(args.runs / 'answers' / f'{args.name}.jsonl')
    out = args.runs / 'answers' / f'{args.name}.upstream.jsonl'
    with out.open('w', encoding='utf-8') as handle:
        for qid, a in sorted(answers.items()):
            handle.write(json.dumps({'question_id': qid, 'answer': a['answer'], 'document_ids': a['document_ids']}, ensure_ascii=False) + '\n')
    print(f'wrote {out}\nScore it with the upstream harness:\n  cd {args.bench} && python -m src.scripts.answer_evaluation.metrics_based_eval --answers-file {out.resolve()}')


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    for name in ('generate', 'judge', 'report', 'export'):
        s = sub.add_parser(name)
        s.add_argument('bench', type=Path)
        s.add_argument('runs', type=Path)
        if name != 'report':
            s.add_argument('--name', required=True, help='label of this system')
        if name in ('generate', 'judge'):
            s.add_argument('--llm', choices=['auto', 'anthropic', 'openai'], default='auto')
            s.add_argument('--model')
            s.add_argument('--base-url')
            s.add_argument('--parallel', type=int, default=4)
        if name == 'generate':
            s.add_argument('--index', required=True)
            s.add_argument('--mode', default='bm25', choices=['bm25', 'dense', 'hybrid'])
            s.add_argument('--reranker')
            s.add_argument('--rerank-top', type=int, default=30)
            s.add_argument('--candidates', type=int, default=200)
            s.add_argument('--weight-dense', type=float, default=1.0)
            s.add_argument('--sources', type=int, default=8, help='documents given to the LLM')
            s.add_argument('--source-chars', type=int, default=6000)
            s.add_argument('--context', choices=['passages', 'document'], default='passages')
            s.add_argument('--per-type', type=int)
            s.add_argument('--limit', type=int)
            s.add_argument('--mmap', action='store_true')
            s.add_argument('--dry-run', action='store_true')
        if name == 'report':
            s.add_argument('--out', type=Path)
    args = p.parse_args(argv)
    {'generate': cmd_generate, 'judge': cmd_judge, 'report': cmd_report, 'export': cmd_export}[args.command](args)
    return 0


if __name__ == '__main__':
    sys.exit(main())
