# SPDX-License-Identifier: Apache-2.0
"""Render the charts in docs/figures from committed result files and from the example corpus.

    python scripts/make_figures.py            # writes docs/figures/*.png and *.svg

Inputs: results/erb_retrieval.json, results/fusion_sweep.json, results/vectordb.json, results/erb_answers.json
(if present) and examples/corpus. Every number drawn is read from those files or computed by the
package on the example corpus; nothing is simulated.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'docs' / 'figures'
# Categorical slots used with a fixed meaning in every chart: keyword = orange, semantic = aqua, hybrid = blue.
BLUE, ORANGE, AQUA, GRAY, VIOLET = '#257de0', '#f47230', '#00b894', '#9a9a9a', '#7c5cd6'
INK, INK2, GRID = '#191919', '#5c5c5c', '#e6e6e6'
MODE_COLOR = {'bm25': ORANGE, 'dense': AQUA, 'hybrid': BLUE}
MODE_LABEL = {'bm25': 'Keyword (BM25)', 'dense': 'Semantic (static embeddings)', 'hybrid': 'Hybrid (RRF)'}

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 10.5, 'axes.edgecolor': GRID, 'axes.linewidth': 1,
    'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK, 'axes.titlesize': 12,
    'axes.titleweight': 'bold', 'axes.titlecolor': INK, 'axes.titlelocation': 'left', 'axes.titlepad': 10,
    'figure.facecolor': 'white', 'axes.facecolor': 'white', 'svg.fonttype': 'none',
})


def load(name):
    path = ROOT / 'results' / name
    return json.loads(path.read_text()) if path.exists() else None


def clean(ax, grid_axis='x'):
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f'{name}.png', dpi=170, bbox_inches='tight')
    fig.savefig(OUT / f'{name}.svg', bbox_inches='tight')
    plt.close(fig)
    print('wrote', OUT / f'{name}.png')


def chunking_strategies():
    """The five strategies applied by the real chunkers to one example document."""
    from enterprise_search.chunking import ChunkConfig, chunk_text
    from enterprise_search.embeddings import make_embedder
    text = (ROOT / 'examples' / 'corpus' / 'wiki' / 'incident-runbook.md').read_text()
    embedder = make_embedder('auto') or make_embedder('hash')
    size, overlap, child = 60, 15, 18
    panels = [('fixed', f'Fixed-size\n{size} words, {overlap} shared', dict(size=size, overlap=overlap)),
              ('paragraph', f'Paragraph\npacked up to {size} words', dict(size=size)),
              ('section', f'Section\nbreaks at headings', dict(size=size)),
              ('semantic', 'Semantic\nsplits at topic shifts', dict(size=size)),
              ('parent', 'Parent-document\nsmall match, wide context', dict(size=2 * size, child_size=child))]
    lines, pos = [], 0
    for line in text.split('\n'):
        lines.append((pos, pos + len(line), line))
        pos += len(line) + 1
    width = max(len(l[2]) for l in lines)
    tints = ['#bcd6f7', '#7fb2ee']
    fig, axes = plt.subplots(1, 5, figsize=(15.5, 6.6), gridspec_kw={'wspace': 0.08})
    for ax, (strategy, title, kwargs) in zip(axes, panels):
        spans = chunk_text(text, ChunkConfig(strategy, **kwargs), embedder.encode)
        for row, (a, b, line) in enumerate(lines):
            y = -row
            if not line.strip():
                continue
            heading = line.startswith('#')
            ax.add_patch(Rectangle((0, y - 0.32), len(line), 0.64, color='#eef0f3', lw=0))
            covered = [0] * len(line)
            for n, s in enumerate(spans):
                lo, hi = max(a, s.start), min(b, s.end)
                if hi > lo:
                    shared = any(covered[lo - a:hi - a])
                    ax.add_patch(Rectangle((lo - a, y - 0.32), hi - lo, 0.64, color=tints[n % 2], lw=0))
                    if shared:                                    # words that belong to two neighbouring windows
                        first = next(i for i in range(lo - a, hi - a) if covered[i])
                        last = max(i for i in range(lo - a, hi - a) if covered[i]) + 1
                        ax.add_patch(Rectangle((first, y - 0.32), last - first, 0.64, facecolor='#1b4f9c', lw=0))
                    for i in range(lo - a, hi - a):
                        covered[i] = 1
            if heading:
                ax.add_patch(Rectangle((0, y - 0.32), len(line), 0.64, fill=False, edgecolor=INK, lw=1.1))
        if strategy == 'parent':
            for ps, pe in sorted({s.parent() for s in spans}):
                rows = [r for r, (a, b, line) in enumerate(lines) if line.strip() and a < pe and b > ps]
                ax.add_patch(Rectangle((-2.5, -rows[-1] - 0.5), width + 5, rows[-1] - rows[0] + 1, fill=False, edgecolor=ORANGE, lw=1.6, ls=(0, (4, 2))))
        # chunk starts
        for s in spans:
            row = next(r for r, (a, b, _) in enumerate(lines) if a <= s.start < max(b, a + 1))
            ax.plot([s.start - lines[row][0]] * 2, [-row - 0.5, -row + 0.5], color=INK, lw=1.4, solid_capstyle='butt')
        ax.set_xlim(-4, width + 4)
        ax.set_ylim(-len(lines) + 0.3, 1)
        ax.set_title(title, fontsize=11)
        ax.text(0, -len(lines) + 0.1, f'{len(spans)} chunks' + (f', {len({s.parent() for s in spans})} parents' if strategy == 'parent' else ''),
                fontsize=10, color=INK2, va='top')
        ax.axis('off')
    fig.text(0.125, 0.045, 'Each bar is one line of examples/corpus/wiki/incident-runbook.md (outlined bars are headings). Alternating blue tints are consecutive chunks, a black tick marks '
             'where a chunk starts,\ndark blue marks words shared by two fixed-size windows, and dashed orange boxes are the parent passages returned when a small child chunk matches.',
             fontsize=9.5, color=INK2, va='top')
    fig.suptitle('Five chunking strategies on the same document', x=0.125, y=1.0, ha='left', fontsize=14, fontweight='bold', color=INK)
    save(fig, 'chunking_strategies')


TYPE_LABEL = {'basic': 'Basic', 'semantic': 'Semantic (paraphrased)', 'intra_document_reasoning': 'Intra-document reasoning',
              'project_related': 'Project related', 'constrained': 'Constrained', 'conflicting_info': 'Conflicting info',
              'completeness': 'Completeness', 'miscellaneous': 'Miscellaneous'}
STRATEGY_LABEL = {'document': 'Whole document', 'fixed': 'Fixed-size', 'paragraph': 'Paragraph', 'section': 'Section',
                  'semantic': 'Semantic', 'parent': 'Parent-document'}


def retrieval_modes():
    """Full corpus: keyword, semantic and hybrid retrieval, overall and per question type."""
    runs = load('erb_retrieval.json')['runs']
    base = 'full-section-static'
    w = runs[f'{base}.hybrid']['weight_dense']
    systems = [('Keyword (BM25)', ORANGE, runs[f'{base}.bm25']), ('Semantic (static embeddings)', AQUA, runs[f'{base}.dense']),
               ('Hybrid, equal weights', GRAY, runs[f'{base}.hybrid.w1']), (f'Hybrid, semantic weight {w:g}', BLUE, runs[f'{base}.hybrid'])]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13.5, 4.6), gridspec_kw={'width_ratios': [1, 1.55], 'wspace': 0.42})
    for i, (label, color, run) in enumerate(systems):
        y, value = len(systems) - 1 - i, run['overall']['recall@10']
        lo, hi = run['overall']['recall@10_ci95']
        ax.barh(y, value, height=0.56, color=color)
        ax.plot([lo, hi], [y, y], color=INK, lw=1.3)
        ax.text(hi + 0.015, y, f'{value:.3f}', va='center', color=INK, fontsize=10.5)
    ax.set_yticks(range(len(systems))[::-1], [s[0] for s in systems])
    ax.set_xlim(0, 1)
    ax.set_xlabel('Recall@10 (share of gold documents in the top 10)\nblack line: 95% bootstrap interval')
    ax.set_title(f"All {systems[0][2]['overall']['n']} questions with gold documents")
    clean(ax)
    types = sorted(TYPE_LABEL, key=lambda t: -systems[0][2]['by_question_type'][t]['recall@10'])
    shown = systems[:3]                       # the weighted hybrid coincides with BM25 in every row
    for row, t in enumerate(types):
        xs = [s[2]['by_question_type'][t]['recall@10'] for s in shown]
        bx.plot([min(xs), max(xs)], [len(types) - 1 - row] * 2, color=GRID, lw=2, zorder=1)
    for label, color, run in shown:
        bx.scatter([run['by_question_type'][t]['recall@10'] for t in types], range(len(types))[::-1], s=62, color=color, label=label,
                   zorder=3, edgecolor='white', linewidth=1.2)
    counts = systems[0][2]['by_question_type']
    bx.set_yticks(range(len(types))[::-1], [f"{TYPE_LABEL[t]} ({counts[t]['n']})" for t in types])
    bx.set_xlim(0, 1.02)
    bx.set_xlabel('Recall@10')
    bx.set_title('By question type (number of questions)')
    clean(bx)
    bx.legend(loc='upper center', bbox_to_anchor=(0.45, -0.16), ncol=3, frameon=False, fontsize=9.5, handletextpad=0.2, columnspacing=1.2)
    fig.suptitle(f"Retrieval on the full corpus ({systems[0][2]['documents']:,} documents, {systems[0][2]['chunks']:,} chunks)", x=0.02, y=1.02,
                 ha='left', fontsize=14, fontweight='bold', color=INK)
    save(fig, 'retrieval_modes')


def chunking_tradeoff():
    """50k tier: strategy and chunk size against keyword recall, semantic recall and build cost."""
    runs, build = load('erb_retrieval.json')['runs'], load('chunking_build.json')
    strategies = [s for s in STRATEGY_LABEL if f'50k-{s}-static.bm25' in runs]
    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(15, 4.3), gridspec_kw={'width_ratios': [1.25, 1, 0.9], 'wspace': 0.3})
    y = list(range(len(strategies)))[::-1]
    for mode, color, dy in (('bm25', ORANGE, 0.14), ('dense', AQUA, -0.14)):
        for yi, s in zip(y, strategies):
            o = runs[f'50k-{s}-static.{mode}']['overall']
            ax.plot(o['recall@10_ci95'], [yi + dy] * 2, color=color, lw=1.6, alpha=0.55)
            ax.scatter([o['recall@10']], [yi + dy], s=60, color=color, zorder=3, edgecolor='white', linewidth=1.1)
            ax.text(o['recall@10_ci95'][1] + 0.012, yi + dy, f"{o['recall@10']:.3f}", va='center', fontsize=9.5, color=INK)
    ax.set_yticks(y, [STRATEGY_LABEL[s] for s in strategies])
    ax.set_xlim(0.35, 1.0)
    ax.set_xlabel('Recall@10, with 95% bootstrap interval')
    ax.set_title('Strategy (200-word chunks; parent-document: 60-word children)', fontsize=11)
    clean(ax)
    sizes = [('fixed100', '100'), ('fixed', '200'), ('fixed400', '400'), ('document', 'whole\ndocument')]
    for mode, color, label in (('bm25', ORANGE, 'Keyword (BM25)'), ('dense', AQUA, 'Semantic (static)')):
        ys = [runs[f'50k-{name}-static.{mode}']['overall']['recall@10'] for name, _ in sizes]
        bx.plot(range(len(sizes)), ys, color=color, lw=2, marker='o', ms=7, markeredgecolor='white', label=label)
        for i, v in enumerate(ys):
            bx.annotate(f'{v:.3f}', (i, v), textcoords='offset points', xytext=(0, 8), ha='center', fontsize=9.5, color=INK)
    bx.set_xticks(range(len(sizes)), [label for _, label in sizes])
    bx.set_xlim(-0.4, len(sizes) - 0.6)
    bx.set_ylim(0.35, 1.0)
    bx.set_xlabel('Chunk size in words (fixed-size strategy)')
    bx.set_title('Chunk size', fontsize=11)
    clean(bx, 'y')
    bx.legend(loc='center right', frameon=False, fontsize=9.5)
    values = [build['strategies'][s]['seconds_per_1000_documents'] for s in strategies]
    cx.barh(y, values, height=0.56, color=GRAY)
    for yi, s, v in zip(y, strategies, values):
        cx.text(v + max(values) * 0.03, yi, f"{v:.1f} s, {build['strategies'][s]['chunks_per_document']:.1f} chunks/doc", va='center', fontsize=9.5, color=INK)
    cx.set_yticks(y, [])
    cx.set_xlim(0, max(values) * 1.9)
    cx.set_xlabel(f"Seconds per 1,000 documents\n({build['documents']:,}-document subset, {build['cpu_count']} CPU cores)")
    cx.set_title('Index build with static embeddings', fontsize=11)
    clean(cx)
    docs = runs['50k-fixed-static.bm25']['documents']
    fig.suptitle(f'Chunking decisions, measured on a {docs:,}-document subset', x=0.02, y=1.04, ha='left', fontsize=14, fontweight='bold', color=INK)
    fig.legend(handles=[plt.Line2D([], [], color=ORANGE, marker='o', lw=1.6, label='Keyword (BM25)'), plt.Line2D([], [], color=AQUA, marker='o', lw=1.6, label='Semantic (static embeddings)')],
               loc='lower left', bbox_to_anchor=(0.11, -0.1), ncol=2, frameon=False, fontsize=9.5)
    save(fig, 'chunking_tradeoff')


def scaling():
    """Recall falls as the corpus grows; how fast depends on the retriever."""
    runs = load('erb_retrieval.json')['runs']
    series = [('Keyword (BM25), section chunks', ORANGE, 'o', [f'{t}-section-static.bm25' for t in ('10k', '50k', 'full')]),
              ('Semantic (static), section chunks', AQUA, 's', [f'{t}-section-static.dense' for t in ('10k', '50k', 'full')])]
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    for label, color, marker, names in series:
        xs = [runs[n]['documents'] for n in names]
        ys = [runs[n]['overall']['recall@10'] for n in names]
        ax.plot(xs, ys, color=color, lw=2, marker=marker, ms=8, markeredgecolor='white', markeredgewidth=1.2)
        for x, yv in zip(xs, ys):
            ax.annotate(f'{yv:.2f}', (x, yv), textcoords='offset points', xytext=(0, 9), ha='center', fontsize=10, color=INK)
        ax.annotate(label, (xs[-1], ys[-1]), textcoords='offset points', xytext=(10, -3), fontsize=10, color=INK)
    ax.set_xscale('log')
    xs = [runs[n]['documents'] for n in series[0][3]]
    ax.set_xticks(xs, [f'{x:,}' for x in xs])
    ax.minorticks_off()
    ax.set_xlim(xs[0] * 0.75, xs[-1] * 9)
    ax.set_ylim(0, 1)
    ax.set_xlabel('Documents in the corpus (nested subsets; every gold document is in each)')
    ax.set_ylabel('Recall@10')
    ax.set_title('The same questions get harder as the corpus grows')
    clean(ax, 'y')
    save(fig, 'scaling')


def fusion_weight():
    sweep = load('fusion_sweep.json')
    weights = sorted(float(w) for w in sweep['weights'])
    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    for metric, color, label in (('recall@10', BLUE, 'Recall@10'), ('mrr@10', VIOLET, 'MRR@10')):
        ys = [sweep['weights'][str(w)]['all'][metric] for w in weights]
        ax.plot(range(len(weights)), ys, color=color, lw=2, marker='o', ms=6, markeredgecolor='white')
        ax.annotate(label, (len(weights) - 1, ys[-1]), textcoords='offset points', xytext=(9, -3), fontsize=10, color=INK)
        ax.annotate(f'{ys[0]:.3f}', (0, ys[0]), textcoords='offset points', xytext=(0, 9), ha='center', fontsize=9.5, color=INK)
        i = weights.index(1.0)
        ax.annotate(f'{ys[i]:.3f}', (i, ys[i]), textcoords='offset points', xytext=(0, 9), ha='center', fontsize=9.5, color=INK)
    ax.annotate('keyword\nonly', (0, 0.07), ha='center', fontsize=9.5, color=INK2)
    ax.annotate('equal\nweights', (weights.index(1.0), 0.07), ha='center', fontsize=9.5, color=INK2)
    ax.set_xticks(range(len(weights)), [f'{w:g}' for w in weights])
    ax.set_xlim(-0.6, len(weights) + 1.2)
    ax.set_ylim(0, 1)
    ax.set_xlabel('Weight of semantic search in reciprocal rank fusion (keyword search = 1)')
    ax.set_title(f"Fusing static embeddings into keyword search, full corpus, {sweep['questions']} questions")
    clean(ax, 'y')
    save(fig, 'fusion_weight')


def vector_db():
    d = load('vectordb.json')
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    for quant, color, label in ((None, BLUE, 'Qdrant HNSW, float32'), ('scalar', VIOLET, 'Qdrant HNSW, int8 quantized')):
        pts = sorted(((v['latency_ms']['p95'], v['recall_vs_exact'], v['hnsw_ef']) for v in d['configs'].values()
                      if v['engine'] == 'qdrant' and v.get('hnsw_ef') and v['quantization'] == quant), key=lambda p: p[2])
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, lw=2, marker='o', ms=7, markeredgecolor='white', label=label)
        if quant is None:
            for x, yv, ef in pts:
                ax.annotate(f'ef={ef}', (x, yv), textcoords='offset points', xytext=(7, -11), fontsize=8.5, color=INK2)
    exact = d['configs']['numpy exact']
    ax.scatter([exact['latency_ms']['p95']], [1.0], s=90, color=ORANGE, marker='D', zorder=3, edgecolor='white', label='NumPy exact search')
    ax.annotate(f"exact: {exact['latency_ms']['p95']:.0f} ms", (exact['latency_ms']['p95'], 1.0), textcoords='offset points', xytext=(-8, -16), ha='right', fontsize=10, color=INK)
    ax.set_xscale('log')
    ticks = [2, 3, 5, 10, 20, 30]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_ylim(0.5, 1.03)
    ax.set_xlabel('P95 latency per query, ms (log scale; Qdrant includes the HTTP round trip)')
    ax.set_ylabel('Recall@10 against exact search')
    ax.set_title(f"Vector search over {d['vectors']:,} chunk vectors ({d['dim']} dimensions, {d['cpu_count']} CPU cores)")
    clean(ax, 'y')
    ax.legend(loc='lower right', frameon=False, fontsize=9.5)
    save(fig, 'vector_db')


def latency():
    """P50 / P95 / P99 per stage, hybrid search on the full corpus."""
    run = load('erb_retrieval.json')['runs']['full-section-static.hybrid']
    stages = [('bm25', 'Keyword search (BM25)', ORANGE), ('embed_query', 'Embed the query', GRAY), ('dense', 'Semantic search (exact)', AQUA),
              ('fuse', 'Rank fusion', GRAY), ('fetch', 'Fetch passages', GRAY), ('total', 'Total', INK)]
    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    for row, (key, label, color) in enumerate(stages):
        y = len(stages) - 1 - row
        lat = run['latency_ms'][key]
        ax.plot([lat['p50'], lat['p99']], [y, y], color=color, lw=2.2, solid_capstyle='round')
        ax.scatter([lat['p50']], [y], s=70, color=color, zorder=3, edgecolor='white', linewidth=1.2)
        ax.scatter([lat['p95'], lat['p99']], [y, y], s=70, color='white', zorder=3, edgecolor=color, linewidth=1.6, marker='o')
        ax.annotate(f"{lat['p50']:.3g} / {lat['p95']:.3g} / {lat['p99']:.3g} ms", (lat['p99'], y), textcoords='offset points', xytext=(10, -4), fontsize=9.5, color=INK)
    ax.set_yticks(range(len(stages))[::-1], [s[1] for s in stages])
    ax.set_xscale('log')
    lo, hi = ax.get_xlim()
    ax.set_xlim(lo, hi * 12)
    ax.set_xticks([1, 10, 100, 1000], ['1', '10', '100', '1,000'])
    ax.minorticks_off()
    ax.set_xlabel('Milliseconds per query, log scale. Filled dot: P50; open dots: P95 and P99')
    ax.set_title(f"Retrieval latency by stage: {run['documents']:,} documents, {run['chunks']:,} chunks, {run['latency_ms']['total']['n']} queries")
    clean(ax)
    save(fig, 'latency')


FIGURES = [chunking_strategies, retrieval_modes, chunking_tradeoff, scaling, fusion_weight, vector_db, latency]

if __name__ == '__main__':
    import sys
    wanted = sys.argv[1:]
    for figure in FIGURES:
        if wanted and figure.__name__ not in wanted:
            continue
        try:
            figure()
        except (KeyError, TypeError, FileNotFoundError) as exc:      # a result file is missing: say which figure was skipped
            print(f'skipped {figure.__name__}: missing {exc!r}')
