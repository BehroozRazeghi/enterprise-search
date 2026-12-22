"""The EnterpriseRAG-Bench harness, run end to end on a three-document corpus in the benchmark's format."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    sys.path.insert(0, str(ROOT / 'benchmarks'))
    spec = importlib.util.spec_from_file_location(name, ROOT / 'benchmarks' / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def bench(tmp_path):
    root = tmp_path / 'bench'
    docs = {'dsid_a': ('confluence/space/leave.json', {'title': 'Leave policy', 'body': 'Employees get 25 days of annual leave.'}),
            'dsid_b': ('slack/eng.json', {'title': 'eng', 'body': 'ana: the p95 of the eta endpoint is 118 ms\nbo: great'}),
            'dsid_c': ('jira/OPS-1.json', {'title': 'OPS-1 timeout', 'body': 'Raise optimizer.heuristic_threshold to 1000.'})}
    for doc_id, (rel, data) in docs.items():
        path = root / 'generated_data' / 'sources' / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({**data, 'title_field_name': 'title', 'content_field_names': ['body'], 'dataset_doc_uuid': doc_id}))
    (root / 'generated_data' / 'uuid_index.json').write_text(json.dumps({k: v[0] for k, v in docs.items()}))
    qs = [{'question_id': 'q1', 'question_type': 'basic', 'question': 'How many days of annual leave?', 'expected_doc_ids': ['dsid_a'],
           'gold_answer': '25 days.', 'answer_facts': ['Employees get 25 days.']},
          {'question_id': 'q2', 'question_type': 'semantic', 'question': 'What is the heuristic threshold?', 'expected_doc_ids': ['dsid_c'],
           'gold_answer': '1000.', 'answer_facts': ['The threshold is 1000.']},
          {'question_id': 'q3', 'question_type': 'info_not_found', 'question': 'What is the pet policy?', 'expected_doc_ids': [],
           'gold_answer': 'Not available.', 'answer_facts': ['The answer must say it is not available.']}]
    (root / 'questions.jsonl').write_text(''.join(json.dumps(q) + '\n' for q in qs))
    (root / 'extra_questions.jsonl').write_text('')
    return root


def test_retrieval_harness(bench, tmp_path, capsys):
    erb = load('erb')
    runs = tmp_path / 'runs'
    summary = erb.prepare(bench, runs)
    assert summary['documents'] == 3 and summary['gold_documents'] == 2 and summary['tiers']['10k']['documents'] == 3
    assert erb.main(['index', str(bench), str(runs), '--tier', '10k', '--embedder', 'hash', '--workers', '1', '--name', 'tiny']) == 0
    assert erb.main(['retrieve', str(bench), str(runs), '--index', 'tiny', '--k', '3']) == 0
    out = tmp_path / 'results.json'
    assert erb.main(['score', str(bench), str(runs), '--out', str(out)]) == 0
    results = json.loads(out.read_text())
    assert set(results['runs']) == {'tiny.bm25', 'tiny.dense', 'tiny.hybrid'}
    bm25 = results['runs']['tiny.bm25']
    assert bm25['overall']['n'] == 2 and bm25['overall']['recall@1'] == 1.0 and bm25['documents'] == 3
    assert set(bm25['by_question_type']) == {'basic', 'semantic'} and bm25['latency_ms']['total']['n'] == 3
    assert 'Employees get' not in out.read_text()                 # aggregates only, no benchmark text


def test_answer_harness_with_a_fake_llm(bench, tmp_path, monkeypatch, capsys, fake_llm):
    erb, answers = load('erb'), load('erb_answers')
    runs = tmp_path / 'runs'
    erb.prepare(bench, runs)
    erb.main(['index', str(bench), str(runs), '--tier', '10k', '--embedder', 'none', '--workers', '1', '--name', 'tiny'])

    def reply(system, user):
        if 'internal company search engine' in system and 'grade' not in system:
            if 'pet policy' in user:
                return {'answerable': 'none', 'answer': '', 'citations': [], 'missing': 'No pet policy.'}
            quote = 'Employees get 25 days of annual leave.' if 'annual leave?' in user else 'Raise optimizer.heuristic_threshold to 1000.'
            label = next(f'S{i}' for i, block in enumerate(user.split('<source ')[1:], 1) if quote in block)
            return {'answerable': 'full', 'answer': f'{quote} [{label}]', 'citations': [{'source': label, 'quote': quote}], 'missing': ''}
        if 'aligned' in system:
            return {'reason': 'ok', 'aligned': True}
        if 'one verdict per statement' in system:
            return {'verdicts': [{'statement': 1, 'supported': True}]}
        return {'claims': [{'claim': 'c', 'supported': True}]}
    monkeypatch.setattr(answers, 'make_client', lambda *a, **k: fake_llm(reply))
    common = [str(bench), str(runs)]
    assert answers.main(['generate', *common, '--index', 'tiny', '--name', 'sys', '--dry-run']) == 0
    assert '3 questions to answer' in capsys.readouterr().out
    assert answers.main(['generate', *common, '--index', 'tiny', '--name', 'sys', '--parallel', '2']) == 0
    assert answers.main(['generate', *common, '--index', 'tiny', '--name', 'sys']) == 0          # resume: nothing left
    rows = answers.read_rows(runs / 'answers' / 'sys.jsonl')
    assert len(rows) == 3 and rows['q3']['refused'] and rows['q1']['cited_document_ids'] == ['dsid_a']
    assert answers.main(['judge', *common, '--name', 'sys', '--parallel', '2']) == 0
    out = tmp_path / 'answers.json'
    assert answers.main(['report', *common, '--out', str(out)]) == 0
    system = json.loads(out.read_text())['systems']['sys']
    assert system['overall']['correct'] == 1.0 and system['overall']['score'] == 1.0 and system['judged'] == 3
    assert system['refusal'] == {'false_refusal_rate': 0.0, 'refused_when_unanswerable': 1.0, 'unanswerable_questions': 1}
    assert system['overall']['document_recall'] == 1.0 and system['overall']['cited_precision'] == 1.0
    assert system['by_question_type']['info_not_found']['faithfulness'] is None
    assert answers.main(['export', *common, '--name', 'sys']) == 0
    exported = [json.loads(line) for line in (runs / 'answers' / 'sys.upstream.jsonl').read_text().splitlines()]
    assert set(exported[0]) == {'question_id', 'answer', 'document_ids'}


def test_fusion_sweep_and_chunk_bonus_scripts(bench, tmp_path, capsys):
    erb, sweep, bonus = load('erb'), load('fusion_sweep'), load('chunk_bonus')
    runs = tmp_path / 'runs'
    erb.prepare(bench, runs)
    erb.main(['index', str(bench), str(runs), '--tier', '10k', '--embedder', 'hash', '--workers', '1', '--name', 'tiny'])
    erb.main(['retrieve', str(bench), str(runs), '--index', 'tiny', '--modes', 'bm25,dense', '--k', '3', '--suffix', '.k200'])
    out = tmp_path / 'sweep.json'
    assert sweep.main([str(bench), str(runs), '--index', 'tiny', '--suffix', '.k200', '--out', str(out)]) == 0
    result = json.loads(out.read_text())
    assert result['questions'] == 2 and result['weights']['0.0']['all']['recall@10'] == 1.0
    assert sum(result['split'].values()) == 2 and 'weight_dense' in result['selected_on_dev']
    assert sweep.half('qst_0001') in ('dev', 'test') and sweep.half('qst_0001') == sweep.half('qst_0001')
    out = tmp_path / 'bonus.json'
    assert bonus.main([str(bench), str(runs), '--index', 'tiny', '--out', str(out)]) == 0
    result = json.loads(out.read_text())
    assert result['best_chunk_only']['all']['recall@10'] == 1.0 and len(result['grid']) == len(bonus.GRID)
    scored = tmp_path / 'scored.json'
    erb.main(['score', str(bench), str(runs), '--out', str(scored)])
    assert json.loads(scored.read_text())['runs'] == {}                  # deep lists are for the sweep only
