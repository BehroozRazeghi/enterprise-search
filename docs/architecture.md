# Architecture

![Pipeline](figures/architecture.png)

## Modules

| Module | Role |
|---|---|
| `ingest.py` | Loaders: text, Markdown, HTML, PDF, DOCX, JSON/JSONL records, EnterpriseRAG-Bench documents |
| `chunking.py` | Five strategies that return character spans: fixed, paragraph, section, semantic, parent-document |
| `text.py` | Tokenizer for BM25, sentence splitting, quote matching |
| `bm25.py` | Inverted index in three NumPy arrays; scores precomputed at build time |
| `embeddings.py` | Static, Sentence Transformers and OpenAI-compatible embedders behind one interface |
| `index.py` | Index folder: documents in SQLite, chunk table, BM25, vectors; in-place updates |
| `qdrant_store.py` | Qdrant as first-stage engine: dense HNSW and BM25 sparse vectors with payload filters |
| `retrieval.py` | Keyword and semantic search, reciprocal rank fusion per document, reranking, timings |
| `rerank.py` | Cross-encoder, Cohere Rerank and LLM graders |
| `answer.py` | Prompt, structured output, citation verification, repair round, refusal |
| `llm.py` | Anthropic and OpenAI-compatible clients with JSON-schema output |
| `evals/` | Retrieval metrics, bootstrap intervals, latency percentiles, LLM judge |
| `tracing.py` | Stage timings, percentiles, optional OpenTelemetry export |
| `service.py`, `api.py`, `cli.py`, `web/` | The `esearch` command, the HTTP API and the web UI |
| `dp.py`, `private.py` | Differentially private topic counts ([privacy](privacy.md)) |

## Index time

1. **Load.** Every input becomes a `Document` with a stable id, a source (the system it came from), a title, text, a
   URI for citations and an optional ACL. A content hash makes re-indexing incremental: unchanged documents are
   skipped, changed ones are replaced.
2. **Chunk.** A chunk is a pair of character offsets into its document. Chunk text is never stored twice, and a
   citation can always be mapped back to an exact range of the original. Parent-document chunks carry a second,
   wider span that is returned as context when the small chunk matches.
3. **Lexical index.** "Title + chunk" is tokenized: lower-cased, stop words removed, plurals folded, and
   identifiers such as `ENG-4821` or `stream.timebox_finalized` indexed both whole and as parts. BM25 scores are
   computed once and stored per term, so a query is a sum of a few posting lists.
4. **Vectors.** The same "title + chunk" text is embedded and L2-normalised. Prefixing the title gives every chunk
   the context of its document.

Chunking and tokenizing run in a process pool. For large corpora postings are spilled to disk in batches and merged
with a counting sort, which keeps peak memory near the size of the finished index.

## Query time

1. **Pre-filter.** Source filters and document ACLs become a mask over chunks before any ranking.
2. **Two searches.** BM25 finds exact words; cosine similarity over the vectors finds paraphrases. Each returns its
   top chunks (200 by default).
3. **Fusion per document.** Each list is reduced to the best chunk per document, then combined with weighted
   reciprocal rank fusion: `score(d) = Σ w_r / (60 + rank_r(d))`. Fusing documents rather than chunks lets a
   document found by both searches through different passages collect both votes.
4. **Rerank (optional).** A cross-encoder, the Cohere Rerank API or an LLM grader re-scores the top 30 documents by
   reading the question and the passage together.
5. **Answer.** The top passages are numbered `S1..Sn` and sent to the LLM with a JSON schema: an answer with `[S#]`
   markers, one verbatim quote per cited source, and whether the sources answer the question fully, partly or not at
   all.
6. **Verify.** Code, not the model, decides what is shown as a citation: the quote must occur in the passage of the
   source it names, ignoring case and whitespace. Failed citations are removed; if none survives, the model gets one
   repair round and otherwise the answer is withheld. "Not in the documents" is a first-class outcome.

Every stage is timed. The timings are returned with each response, summarised as P50, P95 and P99 by `GET /metrics`,
and can be exported as OpenTelemetry spans.

## Two engines, one interface

`Retriever` takes its candidates from a *stage* with three methods: `prepare(sources, principals)`, `lexical(query, k)`
and `dense(vector, k)`.

| | Local stage (default) | Qdrant stage |
|---|---|---|
| Keyword search | BM25 arrays in memory | Sparse vectors with Qdrant's IDF modifier; same ranking |
| Vector search | Exact: one matrix-vector product | HNSW graph, optional int8 quantization |
| Filters | Boolean mask | Payload filter |
| Updates | Re-embed new chunks, rebuild BM25 | Upsert points |
| Fits | One machine, up to a few hundred thousand chunks | Millions of chunks, several replicas |

The measurements behind that table are in [evaluation.md](evaluation.md#vector-database).
