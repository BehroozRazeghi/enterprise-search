"""Ingestion, index build and update, retrieval, reranking, answers with citations, judging."""
import json

import numpy as np
import pytest

from enterprise_search.answer import REFUSAL, UNVERIFIED, AnswerConfig, Answerer
from enterprise_search.chunking import ChunkConfig
from enterprise_search.evals.judge import Judge, strip_citations
from enterprise_search.index import SearchIndex, build_index
from enterprise_search.ingest import (erb_document, html_to_text, load_any, load_file, record_to_document, stable_id,
                                      unescape_newlines)
from enterprise_search.models import Document
from enterprise_search.rerank import CohereReranker, LLMReranker, make_reranker
from enterprise_search.retrieval import Retriever, SearchConfig, rrf


# --- ingestion -----------------------------------------------------------------------------------
def test_example_corpus_loads_with_sources_ids_and_acl(example_docs):
    by_id = {d.id: d for d in example_docs}
    assert len(example_docs) == 13
    assert by_id['OPS-1432'].source == 'jira' and by_id['mail-brightline-renewal'].acl == ('sales', 'finance')
    wiki = by_id[stable_id('wiki/leave-policy.md')]
    assert wiki.source == 'wiki' and wiki.title == 'Leave and time off policy' and wiki.uri == 'wiki/leave-policy.md'


def test_html_and_record_loaders(tmp_path):
    title, text = html_to_text('<html><head><title>Guide</title><style>p{}</style></head><body><h2>Setup</h2>'
                               '<p>Run <b>make</b>.</p><script>alert(1)</script></body></html>')
    assert title == 'Guide' and '## Setup' in text and 'Run make.' in text and 'alert' not in text and 'p{}' not in text
    doc = record_to_document({'id': 7, 'title': 'T', 'body': 'B', 'notes': ['n1', 'n2'], 'team': 'ops'}, text_fields=['body', 'notes'])
    assert doc.id == '7' and doc.text == 'body:\nB\n\nnotes:\nn1\nn2' and doc.metadata == {'team': 'ops'}
    with pytest.raises(ValueError):
        record_to_document({'title': 'x'})
    (tmp_path / 'a.bin').write_bytes(b'\x00')
    (tmp_path / 'b.txt').write_text('hello world')
    errors = []
    docs = list(load_any(tmp_path, on_error=lambda p, e: errors.append(p.name)))
    assert [d.text for d in docs] == ['hello world'] and errors == ['a.bin']
    assert load_file(tmp_path / 'b.txt').source == 'files'


def test_benchmark_document_mapping_and_newline_repair():
    data = {'channel': 'eng', 'messages': 'a: hi\\nb: Goal\\nc: ok', 'title_field_name': 'channel',
            'content_field_names': ['messages'], 'dataset_doc_uuid': 'dsid_1', 'thread_ts': '1'}
    doc = erb_document(data, 'slack/x.json')
    assert (doc.id, doc.source, doc.title, doc.text) == ('dsid_1', 'slack', 'eng', 'a: hi\nb: Goal\nc: ok')
    multi = erb_document({'t': 'T', 'a': 'A', 'b': ['x', 'y'], 'title_field_name': 't', 'content_field_names': ['a', 'b'],
                          'dataset_doc_uuid': 'dsid_2'}, 'jira/p/y.json')
    assert multi.text == 'a:\nA\n\nb:\nx\ny' and multi.source == 'jira'
    assert unescape_newlines('one\ntwo \\n in code') == 'one\ntwo \\n in code'     # real line breaks dominate: untouched


# --- index ---------------------------------------------------------------------------------------
def test_index_files_and_reopen(index):
    assert index.meta['documents'] == 13 and index.meta['chunks'] == len(index.chunks) >= 13
    assert index.vectors.shape == (len(index.chunks), 256)
    again = SearchIndex(index.path)
    assert again.lexical('kestrel', 3) == index.lexical('kestrel', 3)
    assert SearchIndex(index.path, embedder=None).embedder is None
    with pytest.raises(FileNotFoundError):
        SearchIndex(index.path / 'missing')


def test_update_skips_unchanged_replaces_changed_and_adds_new(tmp_path, example_docs):
    path = tmp_path / 'idx'
    build_index(path, example_docs, chunking=ChunkConfig('fixed', 40, 8), embedder='hash').close()
    changed = Document('OPS-1432', 'The optimizer now uses a threshold of 2500 stops.', 'OPS-1432 revised', 'jira')
    new = Document('wiki-parking', 'Parking permits are issued by Facilities on the ground floor.', 'Parking', 'wiki')
    index = build_index(path, [example_docs[0], changed, new])                       # settings come from the index
    assert index.meta['last_build'] | {'seconds': 0} == {'added': 1, 'updated': 1, 'unchanged': 1, 'empty': 0, 'seconds': 0}
    assert index.meta['documents'] == 14 and index.meta['chunking']['strategy'] == 'fixed'
    assert index.meta['chunk_rows'] > index.meta['chunks']                           # old chunks are tombstoned
    retriever = Retriever(index)
    assert retriever.search('parking permits').hits[0].doc_id == 'wiki-parking'
    top = retriever.search('optimizer threshold stops', mode='bm25').hits[0]
    assert top.doc_id == 'OPS-1432' and '2500' in top.text
    assert not any('heuristic_threshold' in h.text for h in retriever.search('heuristic_threshold', mode='bm25').hits)
    with pytest.raises(ValueError):
        build_index(path, [], embedder=None)                                         # embedder cannot change in place


def test_parallel_build_matches_serial(tmp_path, example_docs):
    a = build_index(tmp_path / 'a', example_docs, chunking=ChunkConfig('paragraph', 50), embedder=None, workers=1)
    b = build_index(tmp_path / 'b', example_docs, chunking=ChunkConfig('paragraph', 50), embedder=None, workers=2)
    assert np.array_equal(a.chunks, b.chunks) and a.lexical('rollback approval', 5) == b.lexical('rollback approval', 5)
    assert a.vectors is None and Retriever(a).search('rollback', mode='hybrid').mode == 'bm25'      # falls back without vectors


# --- retrieval -----------------------------------------------------------------------------------
def test_rrf():
    fused = rrf([['a', 'b', 'c'], ['c', 'a']], [1.0, 1.0], k=60)
    assert [i for i, _ in fused] == ['a', 'c', 'b'] and fused[0][1] == pytest.approx(1 / 61 + 1 / 62)
    assert [i for i, _ in rrf([['a', 'b'], ['b', 'a']], [1.0, 0.0])] == ['a', 'b']


def test_modes_filters_and_one_result_per_document(index):
    retriever = Retriever(index, config=SearchConfig(k=5))
    for mode in ('bm25', 'dense', 'hybrid'):
        result = retriever.search('acceptance criteria for Project Kestrel', mode=mode)
        ids = [h.doc_id for h in result.hits]
        assert ids[0] == 'ENG-2210' and len(ids) == len(set(ids)) and result.timings_ms['total'] >= 0
    hybrid = retriever.search('Kestrel latency target', mode='hybrid').hits[0]
    assert {'bm25_rank', 'dense_rank', 'rrf'} <= set(hybrid.scores)
    assert {h.source for h in retriever.search('Kestrel', sources=['slack']).hits} == {'slack'}
    assert retriever.search('   ').hits == []
    with pytest.raises(ValueError):
        retriever.search('x', mode='magic')


def test_acl_is_enforced_before_ranking(index):
    retriever = Retriever(index)
    query = 'Brightline renewal service credit'
    assert retriever.search(query).hits[0].doc_id == 'mail-brightline-renewal'              # no principal check requested
    assert 'mail-brightline-renewal' not in [h.doc_id for h in retriever.search(query, principals=[]).hits]
    assert 'mail-brightline-renewal' not in [h.doc_id for h in retriever.search(query, principals=['engineering']).hits]
    assert retriever.search(query, principals=['finance']).hits[0].doc_id == 'mail-brightline-renewal'


def test_reranker_reorders_and_records_scores(index):
    class Prefer:
        name = 'prefer-slack'

        def score(self, query, passages):
            return [1.0 if 'priya:' in p else 0.0 for p in passages]
    result = Retriever(index, Prefer(), SearchConfig(k=3, rerank_top=10)).search('Kestrel streaming ETA latency')
    assert result.hits[0].doc_id == 'slack-eng-routing-0412' and result.hits[0].scores['rerank'] == 1.0 and 'rerank' in result.timings_ms
    plain = Retriever(index, Prefer(), SearchConfig(k=3)).search('Kestrel streaming ETA latency', rerank=False)
    assert 'rerank' not in plain.timings_ms


def test_parent_chunks_return_the_wider_passage(tmp_path, example_docs):
    index = build_index(tmp_path / 'p', example_docs, chunking=ChunkConfig('parent', size=200, child_size=15), embedder='hash')
    hit = Retriever(index).search('doctor note for sick leave', mode='bm25').hits[0]
    child = index.chunk_text(hit.chunk)
    assert len(child.split()) <= 15 and child in hit.text and len(hit.text) > len(child)


def test_cohere_and_llm_rerankers(fake_llm):
    class Response:
        def __init__(self, body): self.body = body
        def read(self): return self.body
        def __enter__(self): return self
        def __exit__(self, *a): return False
    seen = {}

    def opener(request, timeout):
        seen['body'] = json.loads(request.data)
        seen['auth'] = request.get_header('Authorization')
        return Response(json.dumps({'results': [{'index': 1, 'relevance_score': 0.9}, {'index': 0, 'relevance_score': 0.2}]}).encode())
    cohere = CohereReranker(api_key='k', opener=opener)
    assert cohere.score('q', ['a', 'b']) == [0.2, 0.9] and seen['body']['top_n'] == 2 and seen['auth'] == 'Bearer k'
    llm = LLMReranker(fake_llm({'grades': [{'passage': 2, 'grade': 3}, {'passage': 1, 'grade': 1}, {'passage': 9, 'grade': 3}]}))
    scores = llm.score('q', ['a', 'b', 'c'])
    assert scores[1] > scores[0] > scores[2] and llm.usage['calls'] == 1
    assert make_reranker('none') is None
    with pytest.raises(ValueError):
        make_reranker('magic')


# --- answers -------------------------------------------------------------------------------------
QUESTION = 'How many unused leave days carry over?'


def _hits(index, query=QUESTION):
    return Retriever(index, config=SearchConfig(k=4)).search(query).hits


def test_answer_keeps_verified_citations_and_drops_invented_ones(index, fake_llm):
    hits = _hits(index)
    label = next(f'S{i}' for i, h in enumerate(hits, 1) if 'carry over' in h.text and h.source == 'wiki')
    llm = fake_llm({'answerable': 'full', 'answer': f'Up to 5 unused days carry over [{label}] and expire on 31 March [S9].',
                    'citations': [{'source': label, 'quote': 'up to 5 unused days carry over into the next year'},
                                  {'source': label, 'quote': 'ten days carry over'}, {'source': 'S9', 'quote': 'anything'}],
                    'missing': ''})
    answer = Answerer(index, llm).answer(QUESTION, hits)
    assert not answer.refused and len(answer.citations) == 1 and answer.dropped_citations == 2
    citation = answer.citations[0]
    document = index.document(citation.doc_id)['text']
    assert document[citation.start:citation.end].lower().startswith('up to 5 unused days')
    assert f'[{label}]' in answer.text and '[S9]' not in answer.text
    assert 'untrusted' in llm.calls[0][0] and '<source label="S1"' in llm.calls[0][1]
    assert answer.usage == {'input_tokens': 100, 'output_tokens': 20, 'calls': 1} and answer.model == 'fake-1'


def test_answer_repairs_once_then_withholds(index, fake_llm):
    hits = _hits(index)
    bad = {'answerable': 'full', 'answer': 'Twelve days [S1].', 'citations': [{'source': 'S1', 'quote': 'twelve days carry over'}], 'missing': ''}
    good = {'answerable': 'full', 'answer': 'Up to 5 days [S1].', 'citations': [{'source': 'S1', 'quote': hits[0].text.split('\n')[0][:40]}], 'missing': ''}
    repaired_llm = fake_llm(bad, good)
    repaired = Answerer(index, repaired_llm).answer(QUESTION, hits)
    assert not repaired.refused and repaired.usage['calls'] == 2 and 'could not be verified' in repaired_llm.calls[1][1]
    withheld = Answerer(index, fake_llm(bad)).answer(QUESTION, hits)
    assert withheld.refused and withheld.text == UNVERIFIED and withheld.citations == []
    shown = Answerer(index, fake_llm(bad), AnswerConfig(require_citations=False)).answer(QUESTION, hits)
    assert not shown.refused and shown.usage['calls'] == 1


def test_refusal_partial_answers_and_document_context(index, fake_llm):
    hits = _hits(index, 'policy on pets in the office')
    refused = Answerer(index, fake_llm({'answerable': 'none', 'answer': '', 'citations': [], 'missing': 'No pet policy was found.'})).answer('pets?', hits)
    assert refused.refused and refused.text == f'{REFUSAL} No pet policy was found.'
    assert Answerer(index, fake_llm({})).answer('pets?', []).refused                         # nothing retrieved: no LLM call
    hits = _hits(index)
    quote = 'Up to 5 unused days carry over'
    label = next(f'S{i}' for i, h in enumerate(hits, 1) if quote in h.text)
    llm = fake_llm({'answerable': 'partial', 'answer': f'Five days [{label}].', 'citations': [{'source': label, 'quote': quote}], 'missing': 'the cash-out rule'})
    partial = Answerer(index, llm, AnswerConfig(context='document', source_chars=300)).answer(QUESTION, hits)
    assert partial.text.endswith('Not found in the indexed documents: the cash-out rule')
    with pytest.raises(ValueError):
        AnswerConfig(context='everything')


def test_extractive_answer_without_llm(index):
    answer = Answerer(index, None).answer(QUESTION, _hits(index))
    assert answer.backend == 'extractive' and not answer.refused and answer.citations
    assert all(index.document(c.doc_id)['text'][c.start:c.end] for c in answer.citations)
    assert 'not a written answer' in answer.text


# --- judge ---------------------------------------------------------------------------------------
def test_judge_metrics_and_leaderboard_score(fake_llm):
    question = {'question': 'q', 'gold_answer': 'g', 'answer_facts': ['f1', 'f2', 'f3', 'f4']}

    def reply(system, user):
        if 'aligned' in system:
            assert '[S1]' not in user
            return {'reason': 'matches', 'aligned': True}
        if 'one verdict per statement' in system:
            return {'verdicts': [{'statement': 1, 'supported': True}, {'statement': 2, 'supported': True},
                                 {'statement': 3, 'supported': False}, {'statement': 7, 'supported': True}]}
        return {'claims': [{'claim': 'a', 'supported': True}, {'claim': 'b', 'supported': False}]}
    judge = Judge(fake_llm(reply))
    out = judge.evaluate(question, 'An answer [S1].', ['source text'])
    assert out['correct'] and out['completeness'] == 0.5 and out['score'] == 0.5
    assert out['faithfulness'] == 0.5 and out['unsupported'] == ['b'] and judge.usage['calls'] == 3
    refused = judge.evaluate(question, 'Not available.', ['s'], refused=True)
    assert refused['faithfulness'] is None
    wrong = Judge(fake_llm(lambda s, u: {'reason': 'no', 'aligned': False} if 'aligned' in s else {'verdicts': [{'statement': 1, 'supported': True}]}))
    assert wrong.evaluate({'question': 'q', 'gold_answer': 'g', 'answer_facts': ['f']}, 'x')['score'] == 0.0
    assert strip_citations('A [S1]. B [S12].') == 'A. B.'


def test_keyword_search_is_the_default_and_several_matching_chunks_count(tmp_path):
    from enterprise_search.models import Document
    filler = ' '.join(f'filler{i}' for i in range(60))
    one = Document('one', f'rollback rollback checklist {filler}', 'A', 'wiki')
    many = Document('many', '\n\n'.join(f'## Part {i}\n\nrollback checklist step {i} {filler}' for i in range(4)), 'B', 'wiki')
    other = Document('other', f'unrelated text {filler}', 'C', 'wiki')
    index = build_index(tmp_path / 'i', [one, many, other], chunking=ChunkConfig('section', 70), embedder='hash')
    assert SearchConfig().mode == 'bm25' and Retriever(index).search('rollback checklist').mode == 'bm25'
    best_only = Retriever(index, config=SearchConfig(chunk_bonus=0.0)).search('rollback checklist').hits
    with_bonus = Retriever(index, config=SearchConfig(chunk_bonus=1.0)).search('rollback checklist').hits
    assert best_only[0].doc_id == 'one' and with_bonus[0].doc_id == 'many'
    assert with_bonus[0].score > best_only[1].score                      # the bonus adds the further chunks' scores
    assert '[...]' in with_bonus[0].text or with_bonus[0].text.count('rollback') >= 2   # matched chunks are joined as context
    dense = Retriever(index, config=SearchConfig(chunk_bonus=1.0)).search('rollback checklist', mode='dense').hits
    assert all('rrf' not in h.scores for h in dense)
