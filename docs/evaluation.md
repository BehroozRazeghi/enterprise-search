# Evaluation

![Evaluation design](figures/evaluation.png)

## Data

[EnterpriseRAG-Bench](https://github.com/onyx-dot-app/EnterpriseRAG-Bench) (Sun et al., 2026, MIT License) is a
synthetic company, "Redwood Inference", with documents from nine tools and 500 questions. This repository pins
commit `d36685e273713975ee20299bbf1ab64165575b3c`; `results/erb_retrieval.json` records the SHA-256 of
`questions.jsonl`.

| Source | Documents | Median words | P95 words | With escaped newlines |
|---|---|---|---|---|
| Slack | 285,605 | 472 | 787 | 8,467 |
| Gmail | 121,390 | 991 | 1,326 | 913 |
| Linear | 35,308 | 678 | 1,022 | 32 |
| Google Drive | 25,108 | 1,002 | 1,354 | 6,948 |
| HubSpot | 15,017 | 436 | 680 | 110 |
| Fireflies | 10,173 | 1,738 | 2,643 | 542 |
| GitHub | 8,052 | 613 | 921 | 22 |
| Jira | 6,120 | 736 | 1,022 | 2 |
| Confluence | 5,189 | 1,262 | 1,988 | 874 |
| **Total** | **511,962** | | | **17,910** |

Word statistics come from a 1-in-16 sample (`results/erb_corpus.json`). Of the 511,962 files, four repeat a
document id and one is empty, which leaves 511,957 indexed documents. In 17,910 documents (28% of Google Drive)
the text contains the two characters `\n` where line breaks should be; the loader restores them, because otherwise
the tokenizer glues words together ("\nGoal" becomes "ngoal") and paragraph structure is lost.

Questions: 175 basic, 125 semantic (paraphrased, little word overlap), 40 intra-document reasoning, 40 project
related, 30 constrained, 20 conflicting information, 20 completeness, 20 miscellaneous, 10 high level and 20 whose
answer is not in the corpus. The last two types have no gold documents, so retrieval metrics cover 470 questions
and 722 gold documents.

**Corpus tiers.** Some experiments use nested subsets of 10,797 and 50,729 documents. Each contains every gold
document; the rest is drawn per source in proportion to its size, in the order of a hash of the document id.
Smaller corpora are easier, so tier results are compared only within a tier.

## Metrics

For a question with gold documents G and a ranked list of retrieved documents:

| Metric | Definition |
|---|---|
| Recall@k (context recall) | Share of G in the top k |
| Context precision@k | Mean of precision@i over the ranks i ≤ k that hold a gold document |
| MRR@k | 1 / rank of the first gold document, 0 if none in the top k |
| nDCG@k | Binary-gain normalised discounted cumulative gain |

Results are document-level: a document is retrieved if any of its chunks is. Intervals are 95% percentile
bootstrap intervals over questions (2,000 to 10,000 resamples, fixed seed). Comparisons between two systems use a
paired bootstrap over the same questions. Latency percentiles use the nearest-rank definition: P95 is the
smallest value with at least 95% of requests at or below it.

Where a setting had to be chosen (fusion weight, multi-chunk bonus), the questions were split in two halves by a
hash of the question id. The setting was picked on the development half and is reported on the held-out half.

## Retrieval on the full corpus

`results/erb_retrieval.json`, 470 questions, top 10 unless noted.

| System | R@1 | R@5 | R@10 | R@20 | R@50 | MRR@10 | nDCG@10 |
|---|---|---|---|---|---|---|---|
| BM25, section chunks, multi-chunk bonus (default) | 0.434 | 0.636 | 0.708 | 0.751 | 0.813 | 0.603 | 0.603 |
| BM25, whole documents | 0.455 | 0.628 | 0.700 | 0.763 | 0.813 | 0.610 | 0.605 |
| Static embeddings, section chunks | 0.175 | 0.292 | 0.339 | 0.404 | 0.495 | 0.271 | 0.267 |
| Hybrid, semantic weight 0.2 | 0.397 | 0.617 | 0.711 | 0.757 | 0.816 | 0.569 | 0.580 |
| Hybrid, equal weights | 0.331 | 0.536 | 0.626 | 0.720 | 0.798 | 0.490 | 0.494 |

![Retrieval modes](figures/retrieval_modes.png)

Recall@10 by question type:

| Type (questions) | BM25 chunks | BM25 documents | Static embeddings |
|---|---|---|---|
| Intra-document reasoning (40) | 0.975 | 0.950 | 0.525 |
| Conflicting information (20) | 0.925 | 0.825 | 0.400 |
| Constrained (30) | 0.900 | 0.817 | 0.667 |
| Miscellaneous (20) | 0.900 | 0.850 | 0.700 |
| Basic (175) | 0.800 | 0.823 | 0.377 |
| Project related (40) | 0.693 | 0.590 | 0.334 |
| Completeness (20) | 0.516 | 0.509 | 0.156 |
| Semantic (125) | 0.416 | 0.440 | 0.112 |

Paired differences against BM25 on the same index (recall@10; MRR@10):

| System | Recall@10 | MRR@10 |
|---|---|---|
| Hybrid, semantic weight 0.2 | +0.003 [-0.007, +0.015] | -0.033 [-0.054, -0.013] |
| Hybrid, equal weights | -0.081 [-0.113, -0.049] | -0.113 [-0.143, -0.082] |
| Static embeddings alone | -0.368 [-0.411, -0.324] | -0.332 [-0.372, -0.293] |

BM25 on chunks against BM25 on whole documents: recall@10 +0.008 [-0.021, +0.037], MRR@10 -0.008 [-0.035, +0.019].
The two are equivalent on these metrics; chunks are the default because they bound what is sent to the LLM and
give citations a precise location.

**Comparison with the benchmark's own baselines.** The paper reports document recall of 68.4% for BM25 in
OpenSearch and 46.0% for `text-embedding-3-large`, each retrieving ten whole documents. Its evaluation lets three
LLM judges revise the gold set per system, so those numbers are not computed exactly as here. The BM25 figures
agree closely (0.700 here for whole documents), which is the main check that this implementation behaves like a
standard one.

### Fusion weight

`results/fusion_sweep.json`. Document rankings of BM25 and of the static model (200 documents each) were fused
with reciprocal rank fusion, `score(d) = 1 / (60 + rank_bm25) + w / (60 + rank_dense)`.

![Fusion weight](figures/fusion_weight.png)

Recall@10 is flat up to w = 0.3 and falls after that; MRR falls from the first step. The weight with the best
development-half recall is 0.2. On the held-out half it differs from BM25 by +0.003 recall@10 [-0.012, +0.019]
and -0.028 MRR@10 [-0.059, +0.002]. The static model therefore adds nothing measurable, and the default mode is
keyword search. The weight 0.2 is kept as the default for hybrid mode because it is the least harmful setting
found; it should be re-tuned for any other embedding model.

### Several matching chunks per document

`results/chunk_bonus.json`. With one score per document equal to its best chunk, BM25 on chunks reached 0.675
recall@10, below BM25 on whole documents (0.700). Adding a fraction of the next best chunks,
`score(d) = s1 + b * (s2 + ... + s(n+1))`, closes the gap.

| Setting | Recall@10, all | Development half | Held-out half |
|---|---|---|---|
| Best chunk only | 0.675 | 0.689 | 0.660 |
| n = 2, b = 0.2 (picked on the development half) | 0.708 | 0.723 | 0.692 |

Held-out difference: +0.032 recall@10 [-0.005, +0.069] and +0.017 MRR@10 [-0.006, +0.041]. The interval includes
zero, so this is a likely improvement rather than an established one; it is the default because the direction is
the same on both halves and for neighbouring settings. It is applied to keyword scores only.

### Tokenizer

Whole-document BM25 on the full corpus, each feature removed in turn, paired against the default.

| Tokenizer | Recall@10 | MRR@10 | BM25 time, P50 |
|---|---|---|---|
| Default: identifiers whole and in parts, stop words removed, plural stemming | 0.700 | 0.610 | 15 ms |
| Identifiers only in parts | 0.699 | 0.603 | 17 ms |
| No stemming | 0.707 | 0.623 | 13 ms |
| Stop words kept | 0.700 | 0.612 | 37 ms |

None of the quality differences is distinguishable from zero (for example no stemming: +0.007 recall@10
[-0.013, +0.027]). Removing stop words leaves quality unchanged and makes keyword search more than twice as fast.
Stemming does not help here. It stays on as a judgement call: benchmark questions were written from the documents
and reuse their word forms, which real queries do not, but that argument is not tested by this benchmark.

## Chunking

`results/erb_retrieval.json` (runs named `50k-*`) and `results/chunking_build.json`. 50,729-document tier,
recall@10 with 95% intervals of about ±0.03 for BM25 and ±0.04 for the static model.

![Chunking](figures/chunking_tradeoff.png)

| Strategy | Chunks per document | BM25 | Static embeddings | Build, s per 1,000 documents |
|---|---|---|---|---|
| Whole document | 1.0 | 0.841 | 0.475 | 3.9 |
| Fixed, 200 words, 40 overlap | 4.6 | 0.842 | 0.544 | 3.8 |
| Paragraph, up to 200 words | 4.3 | 0.851 | 0.548 | 3.6 |
| Section, up to 200 words | 4.7 | 0.847 | 0.538 | 3.3 |
| Semantic, up to 200 words | 4.5 | 0.844 | 0.550 | 7.0 |
| Parent-document, 60-word children | 15.1 | 0.798 | 0.540 | 4.0 |
| Fixed, 100 words | 8.9 | 0.832 | 0.549 | |
| Fixed, 400 words | 2.4 | 0.832 | 0.496 | |
| Section, 100 words | 9.7 | 0.825 | 0.541 | |
| Section, 400 words | 2.4 | 0.833 | 0.510 | |

Chunks per document are from the 50,729-document tier. Build times were measured separately on the
10,797-document tier with two CPU cores and include static embeddings.

- At 200 words the four strategies differ by at most 0.9 points for BM25 and 1.2 for the static model, well inside
  the intervals. The choice can be made on other grounds: section chunks start at headings and message
  boundaries, which makes passages and citations easier to read.
- Size has a direction. The embedding model gains 7 points from chunking at all (0.475 to 0.544) and loses 3 to 5
  again at 400 words. BM25 is best at 200 words or more and loses 1 to 2 points at 100.
- Semantic chunking embeds every sentence group to find topic shifts. It roughly doubles build time and does not
  change retrieval quality here.
- Parent-document retrieval matches 60-word children and returns the enclosing section. Document recall is the
  wrong metric to show its benefit, which is answer context; on this metric the small children cost BM25 5 points
  while the static model's rank-1 recall is the highest of all strategies (0.319).

![The five strategies on one document](figures/chunking_strategies.png)

## Scaling with corpus size

![Scaling](figures/scaling.png)

The same 470 questions against nested corpora. BM25 falls from 0.90 to 0.71 recall@10 between 10,797 and 511,957
documents; the static model from 0.68 to 0.34. A result measured on a sample of a corpus overstates what the
full corpus will give, and the weaker retriever degrades faster.

## Vector database

`results/vectordb.json`. 239,057 chunk vectors of 256 dimensions (the 50,729-document tier), 500 queries, two CPU
cores, Qdrant 1.21.0 on the same machine.

![Vector database](figures/vector_db.png)

| Engine | Recall@10 against exact | P50 | P95 | P99 |
|---|---|---|---|---|
| NumPy, exact | 1.000 | 22.0 ms | 28.7 ms | 29.5 ms |
| Qdrant, exact | 1.000 | 30.5 ms | 38.7 ms | 41.0 ms |
| Qdrant HNSW, ef = 64 | 0.834 | 2.4 ms | 2.8 ms | 3.6 ms |
| Qdrant HNSW, ef = 128 | 0.906 | 2.7 ms | 3.4 ms | 4.5 ms |
| Qdrant HNSW, ef = 256 | 0.953 | 3.1 ms | 3.7 ms | 4.3 ms |
| Qdrant HNSW + int8 quantization, ef = 256 | 0.929 | 2.8 ms | 3.2 ms | 4.0 ms |

HNSW was built with m = 16 and ef_construct = 100; upload and indexing took 64 seconds. Qdrant timings include the
HTTP round trip.

- Exact search costs one pass over all vectors: 29 ms here and about 220 ms on the full corpus (2.4 million
  vectors). The graph index answers in 3 to 4 ms and gives up 5 to 9% of the true top ten at these settings.
- BM25 stored as Qdrant sparse vectors with the IDF modifier returned the same top ten as the local index for all
  500 queries (P95 3.3 ms against 4.9 ms locally). Server-side fusion of dense and sparse search in one request
  took 5.3 ms at P95.
- Memory was not compared: process memory of the server proved too noisy to report.

The local engine is the default because it has no moving parts and perfect recall at the sizes most single-team
corpora have. Qdrant is the option when latency at millions of vectors, filtered search or several replicas
matter.

## Latency

![Latency](figures/latency.png)

Full corpus, 500 queries run one at a time on two CPU cores, postings and vectors in memory.

| Configuration | P50 | P95 | P99 |
|---|---|---|---|
| BM25 on section chunks (default) | 48.9 ms | 68.0 ms | 80.5 ms |
| BM25 on whole documents | 19.7 ms | 30.1 ms | 35.8 ms |
| Hybrid (BM25 + exact vector search) | 262 ms | 284 ms | 297 ms |

In hybrid mode the exact vector search is 213 ms of the 262. Query embedding with the static model takes 0.4 ms.
With an LLM in the loop, answer generation takes seconds and dominates everything in this table.

Index build, two CPU cores: whole-document BM25 over the full corpus in 6.5 minutes (4.2 GB on disk, of which
3.0 GB is the document store); section chunks with static embeddings in 42 minutes (7.3 GB).

## Extending the benchmark

The following experiments are implemented and covered by tests that use stub models. They were not run for this
release because they need model downloads or API access.

```bash
pip install -e '.[all,neural]'
B=../EnterpriseRAG-Bench; R=runs/erb

# 1. Cross-encoder reranking of BM25 candidates, full corpus (CPU: roughly 5 to 15 minutes)
python benchmarks/erb.py index $B $R --tier full                       # BM25 on section chunks, no vectors
python benchmarks/erb.py retrieve $B $R --index full-section-none --modes bm25
python benchmarks/erb.py retrieve $B $R --index full-section-none --modes bm25 --reranker ce:cross-encoder/ms-marco-MiniLM-L6-v2

# 2. A neural embedding model on the 10,797-document tier (CPU: roughly 15 to 40 minutes)
python benchmarks/erb.py index $B $R --tier 10k --embedder st:BAAI/bge-small-en-v1.5
python benchmarks/erb.py retrieve $B $R --index 10k-section-st
python benchmarks/erb.py retrieve $B $R --index 10k-section-st --k 200 --suffix .k200 --modes bm25,dense
python benchmarks/fusion_sweep.py $B $R --index 10k-section-st --suffix .k200

# 3. Answers with an LLM and an LLM judge (Claude Haiku: under 1 USD for all 500 questions)
python benchmarks/erb_answers.py generate $B $R --index full-section-none --name bm25-haiku --dry-run
python benchmarks/erb_answers.py generate $B $R --index full-section-none --name bm25-haiku --per-type 3    # pilot
python benchmarks/erb_answers.py generate $B $R --index full-section-none --name bm25-haiku
python benchmarks/erb_answers.py judge    $B $R --name bm25-haiku
python benchmarks/erb_answers.py report   $B $R --out results/erb_answers.json

python benchmarks/erb.py score $B $R --out results/erb_retrieval.json
```

Answer metrics (`evals/judge.py`):

| Metric | Definition |
|---|---|
| Correctness | The answer agrees with the gold answer on what the question asks (LLM judge, yes or no) |
| Completeness | Share of the gold answer facts contained in the answer (LLM judge) |
| Score | Completeness if correct, otherwise 0; the benchmark's leaderboard formula |
| Faithfulness | Share of the answer's claims supported by the retrieved passages (LLM judge) |
| Citation validity | Citations whose quote is found in the cited passage (deterministic) |
| Refusal | Share of the 20 unanswerable questions refused, and of answerable questions refused by mistake |

Correctness and completeness follow the definitions of the benchmark's harness, but all facts of a question are
judged in one call and there is no three-judge revision of the gold documents. Scores from this judge are
comparable between runs of this project, not with the public leaderboard. `erb_answers.py export` writes the file
format the upstream harness reads.

## Reproducing

```bash
B=../EnterpriseRAG-Bench; R=runs/erb
python benchmarks/erb.py prepare $B $R
python benchmarks/erb.py profile $B $R --out results/erb_corpus.json

# Full corpus
python benchmarks/erb.py index $B $R --tier full --chunking document
python benchmarks/erb.py index $B $R --tier full --embedder static
python benchmarks/erb.py retrieve $B $R --index full-document-none --modes bm25
python benchmarks/erb.py retrieve $B $R --index full-section-static
python benchmarks/erb.py retrieve $B $R --index full-section-static --modes hybrid --weight-dense 1
python benchmarks/erb.py retrieve $B $R --index full-section-static --modes bm25,dense --k 200 --suffix .k200
python benchmarks/fusion_sweep.py $B $R --index full-section-static --suffix .k200 --out results/fusion_sweep.json
python benchmarks/chunk_bonus.py  $B $R --index full-section-static --out results/chunk_bonus.json

# Tokenizer ablations (whole documents)
for flag in compounds stem stopwords; do
  python benchmarks/erb.py index $B $R --tier full --chunking document --no-$flag --name full-document-no$flag
  python benchmarks/erb.py retrieve $B $R --index full-document-no$flag --modes bm25
done

# Chunking, 50k tier
for c in document fixed paragraph section semantic parent; do
  python benchmarks/erb.py index $B $R --tier 50k --chunking $c --embedder static
  python benchmarks/erb.py retrieve $B $R --index 50k-$c-static --modes bm25,dense
done
for s in 100 400; do
  python benchmarks/erb.py index $B $R --tier 50k --chunking fixed --size $s --overlap $((s / 5)) --embedder static
  python benchmarks/erb.py index $B $R --tier 50k --chunking section --size $s --embedder static
  python benchmarks/erb.py retrieve $B $R --index 50k-fixed$s-static --modes bm25,dense
  python benchmarks/erb.py retrieve $B $R --index 50k-section$s-static --modes bm25,dense
done

# Scaling
python benchmarks/erb.py index $B $R --tier 10k --embedder static
python benchmarks/erb.py retrieve $B $R --index 10k-section-static --modes bm25,dense

# Vector database (Qdrant server on localhost:6333)
python benchmarks/vectordb.py $B $R --index 50k-section-static --out results/vectordb.json

python benchmarks/erb.py score $B $R --out results/erb_retrieval.json
python scripts/make_figures.py
```

`results/chunking_build.json` holds the build times of the six strategies on the 10k tier, measured with nothing
else running. Timings depend on the machine; the quality numbers are deterministic.
