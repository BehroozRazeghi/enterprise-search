"""Text utilities, chunking, BM25, embeddings and metrics."""
import math

import numpy as np
import pytest

from enterprise_search.bm25 import BM25Index, top_k
from enterprise_search.chunking import STRATEGIES, ChunkConfig, chunk_text, sections
from enterprise_search.embeddings import HashEmbedder, OpenAIEmbedder, make_embedder
from enterprise_search.evals.metrics import (aggregate, bootstrap_ci, latency_summary, paired_bootstrap, percentile,
                                             retrieval_metrics)
from enterprise_search.text import Tokenizer, locate_quote, s_stem, sentence_spans

LONG = ('# Rollout plan\n\nThe rollout starts in eu-west. ' + 'Each region is enabled after a 24 hour soak. ' * 30 +
        '\n\n## Risks\n\nThe main risk is cache eviction under load. ' + 'Mitigation is to pin the KV cache. ' * 25 +
        '\n\n## Owners\n\nPlatform SRE owns the rollout.')


def test_tokenizer_keeps_identifiers_and_their_parts():
    terms = Tokenizer().terms('ENG-4821 adds stream.timebox_finalized in v1.2.1')
    assert {'eng-4821', 'eng', '4821', 'stream.timebox_finalized', 'timebox', 'finalized', 'v1.2.1'} <= set(terms)
    assert 'in' not in terms                                     # stopword


def test_tokenizer_options_and_stemmer():
    assert Tokenizer(compounds=False).terms('ENG-4821') == ['eng', '4821']
    assert 'the' in Tokenizer(stopwords=False).terms('the policy')
    assert Tokenizer(stem=False).terms('policies') == ['policies']
    assert [s_stem(w) for w in ('policies', 'boxes', 'classes', 'dogs', 'status', 'class', 'databases', 'gas')] == \
        ['policy', 'box', 'class', 'dog', 'status', 'class', 'database', 'gas']


def test_sentences_split_at_lines_but_not_inside_wrapped_paragraphs():
    chat = 'ana: is v1.2 out?\nbo: yes, since Monday\nana: thanks'
    assert [chat[s:e] for s, e in sentence_spans(chat)] == ['ana: is v1.2 out?', 'bo: yes, since Monday', 'ana: thanks']
    wrapped = 'Passwords do not expire, but they must be changed after a suspected\ncompromise of the account. Next one.'
    assert [wrapped[s:e] for s, e in sentence_spans(wrapped)][0].endswith('compromise of the account.')


def test_locate_quote_ignores_case_whitespace_and_quote_style():
    source = 'Intro.\nUp to 5 unused   days “carry over”\ninto the next year.'
    span = locate_quote('up to 5 unused days "carry over" into the next year', source)
    assert span and source[span[0]:span[1]].startswith('Up to 5') and source[span[0]:span[1]].endswith('next year')
    assert locate_quote('up to 6 unused days', source) is None
    assert locate_quote('a', source) is None                      # too short to be evidence


@pytest.mark.parametrize('strategy', STRATEGIES)
def test_chunks_are_exact_spans_and_cover_every_word(strategy):
    embed = HashEmbedder(32).encode
    spans = chunk_text(LONG, ChunkConfig(strategy, size=60, overlap=10 if strategy == 'fixed' else 0, child_size=20), embed)
    assert spans and all(0 <= s.start < s.end <= len(LONG) for s in spans)
    covered = set()
    for s in spans:
        assert LONG[s.start:s.end] == LONG[s.start:s.end].strip()
        covered.update(range(s.start, s.end))
        ps, pe = s.parent()
        assert ps <= s.start and s.end <= pe
    assert all(i in covered for i, ch in enumerate(LONG) if not ch.isspace())
    if strategy not in ('document', 'parent'):
        assert max(len(LONG[s.start:s.end].split()) for s in spans) <= 60


def test_section_chunks_start_at_headings_and_parent_children_are_small():
    assert [LONG[s:e].split('\n')[0] for s, e in sections(LONG)] == ['# Rollout plan', '## Risks', '## Owners']
    children = chunk_text(LONG, ChunkConfig('parent', size=120, child_size=20))
    assert max(len(LONG[c.start:c.end].split()) for c in children) <= 20
    assert any(c.parent() != (c.start, c.end) for c in children)
    assert chunk_text('   ', ChunkConfig('fixed')) == []
    with pytest.raises(ValueError):
        ChunkConfig('fixed', size=10, overlap=10)
    with pytest.raises(ValueError):
        chunk_text(LONG, ChunkConfig('semantic'))                 # needs an embedder


def test_bm25_matches_the_formula_and_survives_save_load(tmp_path):
    docs = ['the quick brown fox', 'lazy dogs sleep all day in the sun', 'fox and dog are friends', 'ENG-4821 fixes the timeout'] * 3
    tok = Tokenizer()
    bags = [tok.counts(d) for d in docs]
    index = BM25Index.build(iter(bags), tok, batch=5)
    spilled = BM25Index.build(iter(bags), tok, batch=5, spill_dir=tmp_path)
    n, avg = len(docs), sum(sum(b.values()) for b in bags) / len(docs)
    expected = []
    for bag in bags:
        score = 0.0
        for term in tok.terms('fox dog'):
            if term in bag:
                df = sum(term in b for b in bags)
                score += math.log(1 + (n - df + 0.5) / (df + 0.5)) * bag[term] / (bag[term] + 1.2 * (0.25 + 0.75 * sum(bag.values()) / avg))
        expected.append(score)
    assert np.allclose(index.scores('fox dog'), expected, atol=1e-5)
    assert np.allclose(spilled.scores('fox dog'), expected, atol=1e-5)
    assert not list(tmp_path.glob('bm25_shard_*'))                # spill files are removed
    index.save(tmp_path)
    loaded = BM25Index.load(tmp_path, mmap=True)
    assert loaded.search('eng-4821', 2) == index.search('eng-4821', 2)
    assert index.search('zebra', 3) == []                         # no match is an empty list, not zeros
    mask = np.zeros(n, bool)
    mask[6] = True
    assert [i for i, _ in index.search('fox', 5, mask)] == [6]


def test_top_k_orders_ties_by_index():
    assert top_k(np.array([0.5, 0.9, 0.9, 0.1]), 3) == [(1, pytest.approx(0.9)), (2, pytest.approx(0.9)), (0, 0.5)]
    with pytest.raises(ValueError):
        top_k(np.zeros(3), 0)


def test_embedders():
    hash_embedder = make_embedder('hash:64')
    vectors = hash_embedder.encode(['annual leave policy', 'leave policy annual', 'gpu scheduler'])
    assert vectors.shape == (3, 64) and np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
    assert vectors[0] @ vectors[1] > 0.99 > vectors[0] @ vectors[2]
    assert make_embedder('none') is None
    with pytest.raises(ValueError):
        make_embedder('unknown:model')

    class Client:
        class embeddings:
            @staticmethod
            def create(model, input, **kwargs):
                data = [type('E', (), {'embedding': [float(len(t)), 1.0, 0.0], 'index': i}) for i, t in enumerate(input)]
                return type('R', (), {'data': list(reversed(data))})
    openai_embedder = OpenAIEmbedder('text-embedding-3-large', client=Client, batch_size=2)
    out = openai_embedder.encode(['a', 'bbb', 'cc'])
    assert openai_embedder.dim == 3 and out.shape == (3, 3) and out[1, 0] > out[2, 0] > out[0, 0]   # order restored


def test_static_embedder_if_installed():
    pytest.importorskip('wordllama')
    e = make_embedder('static')
    v = e.encode(['annual leave policy for staff', 'vacation and time off allowance', 'GPU kernel scheduler'])
    assert v.shape == (3, 256) and v[0] @ v[1] > v[0] @ v[2]


def test_retrieval_metrics():
    m = retrieval_metrics(['x', 'a', 'y', 'b'], ['a', 'b'], ks=(1, 2, 4))
    assert m['recall@1'] == 0 and m['recall@2'] == 0.5 and m['recall@4'] == 1
    assert m['mrr@4'] == 0.5 and m['hit@2'] == 1 and m['precision@4'] == 0.5
    assert m['context_precision@4'] == pytest.approx((1 / 2 + 2 / 4) / 2)
    assert m['ndcg@4'] == pytest.approx((1 / math.log2(3) + 1 / math.log2(5)) / (1 + 1 / math.log2(3)))
    with pytest.raises(ValueError):
        retrieval_metrics(['a'], [])


def test_aggregate_bootstrap_and_percentiles():
    rows = [{'t': 'a', 'r': 1.0}, {'t': 'a', 'r': 0.0}, {'t': 'b', 'r': 1.0}, {'t': 'b', 'r': 1.0}]
    summary = aggregate(rows, ['r'], 't', ci=['r'], draws=200)
    assert summary['overall']['r'] == 0.75 and summary['by_t']['a']['r'] == 0.5 and summary['by_t']['b']['n'] == 2
    lo, hi = summary['overall']['r_ci95']
    assert 0 <= lo <= 0.75 <= hi <= 1
    assert bootstrap_ci([1.0]) is None
    assert bootstrap_ci([0.0, 1.0] * 20, draws=300) == bootstrap_ci([0.0, 1.0] * 20, draws=300)      # seeded
    paired = paired_bootstrap([1, 1, 1, 0], [0, 1, 0, 0], draws=300)
    assert paired['difference'] == 0.5 and paired['ci95'][0] >= 0
    values = list(range(1, 101))
    assert percentile(values, 95) == 95 and percentile(values, 99) == 99 and percentile(values, 50) == 50
    assert latency_summary([1.0, 2.0, 3.0])['p95'] == 3.0
