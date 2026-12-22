# Changelog

## 1.0.0

First public release. The package was rebuilt around a persistent index and measured on the full
EnterpriseRAG-Bench corpus.

- **Ingestion.** Loaders for text, Markdown, HTML, PDF, DOCX, JSON/JSONL records and EnterpriseRAG-Bench documents;
  stable document ids, content hashes and in-place index updates.
- **Chunking.** Five strategies (fixed, paragraph, section, semantic, parent-document) that return character spans.
- **Index.** Documents in SQLite, BM25 postings and vectors in NumPy files; identifier-aware tokenizer; parallel
  build with bounded memory. Optional Qdrant back end with dense HNSW and BM25 sparse vectors.
- **Retrieval.** Keyword, semantic and hybrid search with weighted reciprocal rank fusion per document, source
  filters, document ACLs applied before ranking, and cross-encoder, Cohere or LLM reranking.
- **Answers.** Structured LLM output with `[S#]` markers and verbatim quotes; citations are verified against the
  cited passage, with one repair round and explicit refusal. Anthropic and OpenAI-compatible back ends.
- **Evaluation.** Retrieval metrics with bootstrap intervals, an LLM judge for correctness, completeness and
  faithfulness, refusal and citation statistics, and P50/P95/P99 latency per stage. Harness for
  EnterpriseRAG-Bench with nested corpus tiers, a fusion-weight sweep and a vector database comparison.
- **Product.** `esearch` CLI, FastAPI service with a web UI, OpenTelemetry export, Dockerfile and CI.
- **Privacy.** Differentially private topic counts with an exact discrete Laplace sampler; ε is now set directly.

## 0.8.0 and earlier (unreleased development versions)

- 0.3–0.8: in-memory BM25 and TF-IDF index with rank fusion, optional dense retrieval and Qdrant collection,
  loopback-only generation with quotation checks, benchmark runner with provenance capture, and a held-out
  package-description retrieval experiment in which BM25 was the strongest retriever.
- 0.1–0.2: initial local reference implementation.
