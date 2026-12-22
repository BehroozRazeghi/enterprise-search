# Case study: design decisions and what the measurements changed

This project started from the usual blueprint for search over company documents: chunk, embed, store vectors,
retrieve with hybrid search, rerank, generate with citations. The blueprint is implemented in full. What follows
is which parts survived contact with a 511,957-document benchmark, and why the defaults are what they are.
Numbers are from [evaluation.md](evaluation.md).

## The benchmark

EnterpriseRAG-Bench was chosen because it looks like the target: nine source systems with very different
shapes (285,605 chat threads of about 470 words, 5,189 wiki pages of about 1,260), internal code names and ticket
keys, near-duplicates with conflicting facts, and questions typed by how they are hard: paraphrased, spread over
a project, contradicted elsewhere, or unanswerable.

Two properties shaped the work. The corpus is large enough that sampling changes the answer: BM25 recall@10 is
0.90 on a 10,797-document sample and 0.71 on the full corpus, so all headline results use every document. And
the benchmark's paper publishes baselines, which gave an external check: its OpenSearch BM25 reaches 68.4%
document recall, this implementation 0.700 for the same setup.

## Chunking decisions

**What a chunk is.** A chunk is a pair of character offsets into the document, not a copy of text. That keeps the
index small, makes every strategy testable with one invariant (chunks are exact substrings and cover every word),
and lets a citation point to an exact range that the UI can highlight.

**Which strategy.** Five were implemented and compared on a 50,729-document subset. At the same size they are
indistinguishable: 0.842 to 0.851 recall@10 for BM25, 0.538 to 0.550 for the embedding model, against intervals
of ±0.03 or more. Semantic chunking, the most elaborate, doubles build time and changes nothing. The default is
section chunking for a reason the metric does not see: chunks that start at a heading or a message boundary are
better passages to read and to cite.

**Which size.** Size does matter, in opposite directions. The embedding model wants small chunks (0.475 for whole
documents, 0.544 at 200 words, no further gain at 100). BM25 wants large ones (0.832 at 100 words, 0.842 at 200,
0.841 for whole documents). 200 words is where neither loses.

**What chunking broke, and the fix.** On the full corpus, BM25 over chunks scored 0.675 against 0.700 over whole
documents: a document was being ranked by its single best chunk, which discards the evidence that several of its
passages match. Scoring a document as its best chunk plus 0.2 times the next two restored 0.708. The setting was
chosen on half of the questions; on the other half the gain is 3.2 points with an interval from -0.5 to +6.9, so it
is reported as likely rather than proven.

**A data problem found on the way.** In 17,910 documents, including 28% of the Google Drive files, line breaks
were stored as the two characters `\n`. Section and paragraph chunking saw one giant paragraph, and the
tokenizer produced words like "ngoal". The loader now repairs these. It was found by looking at chunk boundaries
in sample documents, not by a metric.

## Embedding model

The embedding interface has three back ends: a static model that runs on a CPU at thousands of passages per
second, Sentence Transformers for neural bi-encoders, and OpenAI-compatible APIs. Only the static model
(WordLlama, 256 dimensions) could be run at full scale on the two-core build machine, which had no access to
model hubs. Embedding 2.4 million chunks with it took about half an hour.

Its result is clear: 0.339 recall@10 against 0.708 for BM25, and worse than BM25 in every question type,
including the paraphrased questions it was supposed to help with (0.11 against 0.42). The paper's vector baseline
with a large commercial embedding model also trails its BM25 baseline (46.0% against 68.4%), so the direction is
not specific to a weak model: this corpus rewards exact vocabulary.

Decision: no embedding model by default. The index is BM25-only unless `--embedder` is given, which also makes
NumPy the only required dependency. A neural model on a subset is the first experiment listed under
[extending the benchmark](evaluation.md#extending-the-benchmark); the fusion sweep is ready to say what weight,
if any, it deserves.

## Hybrid search

Reciprocal rank fusion is implemented per document with a weight for the semantic side. With equal weights, the
textbook setting, recall@10 falls by 8.1 points and MRR by 11.3: a weak ranker given an equal vote pulls good
results down. Sweeping the weight shows recall flat up to 0.3 and MRR falling from the first step. The weight
picked on the development half (0.2) changes held-out recall by +0.003 and MRR by -0.028.

Decision: the default mode is keyword search. Hybrid mode exists, uses weight 0.2, and should be re-tuned for
every embedding model rather than assumed to help.

## Vector database

Two engines implement the same three-method interface. The local engine keeps vectors in one NumPy matrix and
searches it exactly. The Qdrant engine stores a dense vector and a BM25 sparse vector per chunk, with payload
filters for sources and permissions.

At 239,057 vectors exact search takes 29 ms at P95 and Qdrant's HNSW index 3 to 4 ms, at 91 to 95% of the exact
top ten depending on the search breadth. At 2.4 million vectors exact search takes about 220 ms, which is where
the graph index becomes worth its build time and its recall loss. BM25 as Qdrant sparse vectors returned the same
top ten as the local index for all 500 queries, so moving to Qdrant does not change keyword results.

Decision: local files by default, Qdrant as a flag. A vector database earns its place through latency at scale,
filtered search and replication, none of which a single-team corpus needs on day one.

## Citations

The answer step asks the model for three things in one JSON object: the answer with `[S1]`-style markers, a
verbatim quote for each cited source, and whether the sources answer the question fully, partly, or not at all.
Then code checks every quote against the passage it names, ignoring only case, quote style and whitespace.
Citations that fail are dropped and counted. If none survives, the model gets one repair round with the list of
failures, and if that fails too the answer is withheld.

This design makes the model's job checkable. It cannot cite a source it was not shown, and a fabricated quote is
caught by a string search. What the check does not establish is that the sentence built on a real quote is
correct; that is what the faithfulness judge estimates. Refusal is part of the schema, not an error path, because
20 of the benchmark's questions have no answer in the corpus.

Document permissions are enforced before ranking for the same reason citations are verified in code: a filter
applied after retrieval would already have shown restricted text to the reranker and the LLM.

## Use of evaluation

- **Each stage has its own metric.** Retrieval is scored against gold documents (recall, precision, MRR, nDCG);
  generation against gold answers and against its own sources (correctness, completeness, faithfulness,
  citation validity, refusal); the system by P50, P95 and P99 latency per stage.
- **Every number has an interval or a paired test.** With 470 questions, a recall@10 difference under about three
  points is noise. Several plausible improvements were inside that band and are reported as such.
- **Settings are chosen on one half of the questions and reported on the other.**
- **Negative results are kept.** Static embeddings, equal-weight fusion, semantic chunking, plural stemming and
  the identifier-aware tokenizer did not improve retrieval on this benchmark. Stop-word removal did not change
  quality either, but more than halved keyword search time.
- **A reference implementation was reproduced first.** Matching the paper's BM25 baseline came before any
  claim about beating it.

## What is not known yet

Answer quality has not been measured: the generation, citation and judging code is tested with stub models, and
the benchmark run needs an LLM account. Neural embedding models and rerankers are in the same position. Recall@50
is 0.81 against 0.71 at ten, so a reranker has room to help, and paraphrased questions (0.42) are where a neural
retriever has to show its value. The commands for all three experiments are in
[evaluation.md](evaluation.md#extending-the-benchmark).
