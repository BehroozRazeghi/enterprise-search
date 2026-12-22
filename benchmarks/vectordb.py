# SPDX-License-Identifier: Apache-2.0
"""Vector database trade-off: exact search in NumPy against Qdrant (HNSW, optional int8 quantization).

    ./qdrant &                                        # Qdrant server on localhost:6333
    python benchmarks/vectordb.py <bench> runs/erb --index 50k-section-static --out results/vectordb.json

For the benchmark questions as queries it reports, per configuration:
    recall@10 against exact search (share of the true ten nearest chunks returned)
    P50 / P95 / P99 latency per query (client side; Qdrant numbers include the HTTP round trip)
    build time (upload plus HNSW indexing)
and checks that Qdrant's BM25 (sparse vectors with the IDF modifier) returns the same top results as the
local BM25 index.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from enterprise_search.evals.metrics import latency_summary
from enterprise_search.index import SearchIndex
from enterprise_search.qdrant_store import QdrantStage

sys.path.insert(0, str(Path(__file__).parent))
from erb import questions  # noqa: E402


def timed(fn, queries) -> tuple[list, dict]:
    out, times = [], []
    for q in queries:
        t = time.perf_counter()
        out.append(fn(q))
        times.append((time.perf_counter() - t) * 1000)
    return out, {k: round(v, 3) for k, v in latency_summary(times).items()}


def overlap(a: list[list[int]], b: list[list[int]], k: int = 10) -> float:
    return float(np.mean([len(set(x[:k]) & set(y[:k])) / max(1, min(k, len(x))) for x, y in zip(a, b)]))


def wait_indexed(client, collection: str, timeout: float = 3600) -> float:
    started = time.perf_counter()
    while time.perf_counter() - started < timeout:
        info = client.get_collection(collection)
        if str(info.status).lower().endswith('green') and (info.indexed_vectors_count or 0) >= (info.points_count or 0) * 0.99:
            break
        time.sleep(2)
    return time.perf_counter() - started


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('bench', type=Path)
    p.add_argument('runs', type=Path)
    p.add_argument('--index', required=True)
    p.add_argument('--qdrant-url', default='http://localhost:6333')
    p.add_argument('--out', type=Path)
    p.add_argument('--k', type=int, default=10)
    args = p.parse_args(argv)

    index = SearchIndex(args.runs / 'idx' / args.index)
    texts = [q['question'] for q in questions(args.bench)]
    vectors = index.embedder.encode(texts, 'query')
    n, dim = index.vectors.shape
    result = {'qdrant_version': QdrantStage.connect(index, url=args.qdrant_url).client.info().version, 'index': args.index, 'vectors': int(n), 'dim': int(dim), 'embedder': index.meta['embedder'], 'queries': len(texts),
              'k': args.k, 'cpu_count': os.cpu_count(), 'configs': {}}

    index.dense(vectors[0], args.k)                                              # warm up
    exact, lat = timed(lambda v: [i for i, _ in index.dense(v, args.k)], vectors)
    result['configs']['numpy exact'] = {'recall_vs_exact': 1.0, 'latency_ms': lat, 'build_seconds': 0.0,
                                        'matrix_mb': round(index.vectors.nbytes / 2**20, 1), 'engine': 'local'}
    local_bm25, lat_bm25 = timed(lambda q: [i for i, _ in index.lexical(q, args.k)], texts)
    result['bm25'] = {'local': {'latency_ms': lat_bm25, 'memory_mb': round(index.bm25.nbytes / 2**20, 1)}}
    print(f"numpy exact      p50 {lat['p50']:.1f} ms  p95 {lat['p95']:.1f} ms  p99 {lat['p99']:.1f} ms")

    def collection(name, quantization, sparse):
        stage = QdrantStage.connect(index, url=args.qdrant_url, collection=name, timeout=600)
        t = time.perf_counter()
        stage.upload(batch=512, quantization=quantization, recreate=True, sparse=sparse)
        upload = time.perf_counter() - t
        build = upload + wait_indexed(stage.client, stage.collection)
        return stage, round(build, 1), round(upload, 1)

    # Dense vectors only, to isolate the vector index.
    for name, quantization in (('hnsw', None), ('hnsw + int8', 'scalar')):
        stage, build, upload = collection(f'bench_{"q" if quantization else "f"}', quantization, sparse=False)
        stage.dense(vectors[0], args.k)
        shared = {'build_seconds': build, 'upload_seconds': upload, 'engine': 'qdrant', 'quantization': quantization}
        for ef in (16, 32, 64, 128, 256):
            got, lat = timed(lambda v: [i for i, _ in stage.dense(v, args.k, ef=ef)], vectors)
            key = f'qdrant {name} ef={ef}'
            result['configs'][key] = {'recall_vs_exact': round(overlap(exact, got, args.k), 4), 'latency_ms': lat, 'hnsw_ef': ef, **shared}
            print(f"{key:28s} recall {result['configs'][key]['recall_vs_exact']:.4f}  p50 {lat['p50']:.1f} ms  p95 {lat['p95']:.1f} ms  p99 {lat['p99']:.1f} ms")
        if quantization is None:
            got, lat = timed(lambda v: [i for i, _ in stage.dense(v, args.k, exact=True)], vectors)
            result['configs']['qdrant exact'] = {'recall_vs_exact': round(overlap(exact, got, args.k), 4), 'latency_ms': lat, **shared}
        stage.client.delete_collection(stage.collection)

    # Dense + sparse in one collection: BM25 agreement with the local index and server-side fusion.
    stage, build, upload = collection('bench_hybrid', None, sparse=True)
    stage.lexical(texts[0], args.k)
    sparse, lat_s = timed(lambda q: [i for i, _ in stage.lexical(q, args.k)], texts)
    fused, lat_h = timed(lambda qv: stage.hybrid(qv[0], qv[1], args.k), list(zip(texts, vectors)))
    result['bm25']['qdrant sparse'] = {'latency_ms': lat_s, 'top1_agreement': float(np.mean([a[:1] == b[:1] for a, b in zip(local_bm25, sparse)])),
                                      'overlap_at_10': round(overlap(local_bm25, sparse, args.k), 4)}
    result['qdrant_dense_plus_sparse'] = {'build_seconds': build, 'server_side_hybrid_latency_ms': lat_h}
    print(f"qdrant sparse bm25  overlap@10 with local {result['bm25']['qdrant sparse']['overlap_at_10']:.4f}  p95 {lat_s['p95']:.1f} ms; "
          f"local bm25 p95 {lat_bm25['p95']:.1f} ms; server-side hybrid p95 {lat_h['p95']:.1f} ms")
    stage.client.delete_collection(stage.collection)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=1))
        print('wrote', args.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
