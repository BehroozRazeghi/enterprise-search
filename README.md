# Enterprise Search

Search and question answering over company documents: chunking, keyword and semantic retrieval, rank fusion,
reranking, and answers whose citations are checked against the source text. Every design choice in the pipeline
is measured on [EnterpriseRAG-Bench](https://github.com/onyx-dot-app/EnterpriseRAG-Bench), a corpus of 511,957
documents from nine workplace tools.

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-Apache--2.0-green)
![Tests](https://img.shields.io/badge/tests-46%20passing-brightgreen)

![Pipeline](docs/figures/architecture.png)

## Features

- **Ingestion** of text, Markdown, HTML, PDF, DOCX and exported JSON/JSONL records (chat threads, tickets, e-mail,
  wiki pages), with stable document ids and incremental re-indexing.
- **Five chunking strategies** (fixed, paragraph, section, semantic, parent-document). Chunks are character spans,
  so every citation maps to an exact range of the original document.
- **Keyword search** with BM25 over an identifier-aware tokenizer (`ENG-4821` and `stream.timebox_finalized` are
  searchable whole and in parts). NumPy is the only required dependency.
- **Semantic and hybrid search** with pluggable embedding models (static CPU embeddings, Sentence Transformers,
  OpenAI-compatible APIs) and weighted reciprocal rank fusion.
- **Two engines behind one interface**: exact search on local files, or [Qdrant](https://qdrant.tech) with dense
  HNSW and BM25 sparse vectors in one collection.
- **Reranking** with a local cross-encoder, Cohere Rerank, or an LLM grader.
- **Answers with verified citations**: the model must quote its sources, each quote is checked against the cited
  passage, and "not in the documents" is a normal outcome. Claude and any OpenAI-compatible model are supported.
- **Document permissions** applied before ranking, so restricted text never reaches the reranker or the LLM.
- **Evaluation built in**: recall, precision, MRR and nDCG with bootstrap intervals; an LLM judge for correctness,
  completeness and faithfulness; refusal and citation statistics; P50/P95/P99 latency per stage.
- **Ways to run it**: the `esearch` command, a FastAPI service with a web UI, Docker, OpenTelemetry traces.

## Results

EnterpriseRAG-Bench simulates one company: 511,957 documents (Slack, Gmail, Linear, Google Drive, HubSpot,
Fireflies, GitHub, Jira, Confluence) and 500 questions in ten types. 470 questions name the documents that answer
them, 722 gold documents in total. All numbers below use the complete corpus at commit `d36685e` unless a subset is
named.

| First-stage retrieval, 470 questions | Recall@1 | Recall@10 | Recall@50 | MRR@10 | P95 latency |
|---|---|---|---|---|---|
| **Keyword (BM25), 200-word section chunks** (default) | 0.434 | **0.708** | 0.813 | 0.603 | 68 ms |
| Keyword (BM25), whole documents | 0.455 | 0.700 | 0.813 | 0.610 | 30 ms |
| Semantic, static embeddings (WordLlama, 256 dimensions) | 0.175 | 0.339 | 0.495 | 0.271 | 234 ms |
| Hybrid, equal weights | 0.331 | 0.626 | 0.798 | 0.490 | 291 ms |
| Hybrid, semantic weight 0.2 | 0.397 | 0.711 | 0.816 | 0.569 | 284 ms |

Recall@10 is the share of a question's gold documents in the top ten. Its 95% bootstrap interval is about ±0.04
(BM25 on chunks: 0.667 to 0.746). For reference, the benchmark's
[paper](https://arxiv.org/abs/2605.05253) reports 68.4% document recall for its OpenSearch BM25 baseline and 46.0%
for OpenAI `text-embedding-3-large`, both at ten documents; its evaluation can revise the gold set, so those
figures are close in definition but not identical.

![Retrieval modes](docs/figures/retrieval_modes.png)

What the measurements say:

1. **Keyword search carries this benchmark.** Company documents are full of project code names, ticket keys and
   metric names, and questions repeat them. BM25 finds 71% of the gold documents in the top ten; a static embedding
   model finds 34%.
2. **Fusion is not free.** Standard equal-weight rank fusion with the static model lowers recall@10 by 8.1 points
   (95% interval 4.9 to 11.3). With a small weight it matches BM25 on recall and still loses 3.3 points of MRR.
   The default mode is therefore keyword search, and semantic search is opt-in per index.
3. **Chunk size matters more than chunking strategy.** At 200 words, fixed, paragraph, section and semantic chunks
   are within about one point of each other. Smaller chunks help the embedding model and hurt BM25; semantic chunking
   costs twice the build time for no gain.
4. **Several matching passages should count.** Scoring a document by its best chunk plus 0.2 times its next two
   raises BM25 recall@10 from 0.675 to 0.708. On held-out questions the gain is 3.2 points, with a 95% interval
   from -0.5 to +6.9.
5. **Paraphrased questions are the open problem.** On the 125 "semantic" questions BM25 reaches 0.42 and the
   static model 0.11. This is where a neural embedding model or a reranker has to earn its place.

![Chunking](docs/figures/chunking_tradeoff.png)

Not measured in this release: neural embedding models, cross-encoder and LLM reranking, and answer quality
(correctness, completeness, faithfulness). The code paths are implemented and tested, and
[docs/evaluation.md](docs/evaluation.md#extending-the-benchmark) gives the commands, expected run time and cost.
More results (scaling with corpus size, the vector database comparison, latency by stage, tokenizer ablations) are
in [docs/evaluation.md](docs/evaluation.md); the reasoning behind each decision is in
[docs/case-study.md](docs/case-study.md).

## Quick start

Python 3.10 or newer.

```bash
git clone https://github.com/BehroozRazeghi/enterprise-search.git
cd enterprise-search
python -m venv .venv && source .venv/bin/activate
pip install -e '.[api,llm]'

esearch index examples/corpus
esearch search "who approves a rollback" -k 2
```

```text
Indexed 13 documents as 13 chunks in 0.0s (added 13, updated 0, unchanged 0)
  chunking: section (200 words)   embeddings: none (BM25 only)   folder: .esearch

1. Incident response runbook  [wiki]  wiki/incident-runbook.md
   bm25 1.9903, bm25_rank 1
   # Incident response runbook Owner: Platform SRE. Applies to all production services of the
   Larkspur routing platform. ## Severity levels SEV1: customer-facing outage or data loss. ...

2. Travel and expense policy  [wiki]  wiki/expense-policy.md
   bm25 0.5365, bm25_rank 2
   # Travel and expense policy Owner: Finance. Effective 2026-02-01. This version replaces the 2024
   policy. ...

2 results, bm25, 0 ms
```

The example corpus is a small fictional company (wiki pages, tickets, chat threads, e-mail) written for this
repository. Point `esearch index` at your own folders to index them; running it again picks up new and changed
files.

### Ask a question

```bash
ant auth login                      # or: export ANTHROPIC_API_KEY=...   (once)
esearch ask "How many unused leave days can I carry over?"
```

With an LLM configured, the answer is written from the retrieved passages and each `[S1]` marker is backed by a
quote that was found in the cited document. Without one, `esearch ask` still works and shows the best-matching
sentences:

```text
Most relevant passages (no LLM configured, so this is not a written answer):
- lena: how many leave days can I carry over into next year? [S1]
- Up to 5 unused days carry over into the next year and must be taken by 31 March. [S2]
- Meals while travelling are reimbursed up to 60 EUR per day. [S3]

Sources
  [S1] #ask-people-ops  (chat.jsonl#2)
       "lena: how many leave days can I carry over into next year?"
  [S2] Leave and time off policy  (wiki/leave-policy.md)
       "Up to 5 unused days carry over into the next year and must be taken by 31 March."
  ...
```

Any OpenAI-compatible server works too, which keeps documents on your machine:
`esearch ask "..." --llm openai --base-url http://localhost:11434/v1 --model llama3.1`.

### Web UI and API

```bash
esearch serve                       # http://127.0.0.1:8000, API docs at /docs
```

![Web UI](docs/figures/web-ui.png)

The UI shows the answer with its citations, where each passage ranked in keyword and semantic search, and how
the response time splits across stages. See [docs/api.md](docs/api.md) for the endpoints and
[docs/deployment.md](docs/deployment.md) for Docker, Cloud Run, Qdrant and tracing.

### Measure it on your own questions

```bash
esearch eval examples/questions.jsonl     # one JSON object per line: "question", "expected_doc_ids"
```

```json
{"questions": 9, "recall@1": 0.7778, "recall@5": 1.0, "recall@10": 1.0, "mrr@10": 0.9444, "ndcg@10": 0.959, "...": "..."}
```

## Optional components

| Add | Command | Needs |
|---|---|---|
| Semantic and hybrid search, CPU only | `esearch index docs --embedder static`, then `--mode hybrid` | `pip install -e '.[static]'` |
| A neural embedding model | `esearch index docs --embedder st:BAAI/bge-small-en-v1.5` | `pip install -e '.[neural]'` |
| OpenAI or compatible embeddings | `--embedder openai:text-embedding-3-large` | `OPENAI_API_KEY` or `ESEARCH_EMBEDDING_BASE_URL` |
| Reranking | `--rerank ce` (local cross-encoder), `--rerank cohere`, `--rerank llm` | `.[neural]`, `COHERE_API_KEY`, or LLM credentials |
| Qdrant | `esearch qdrant-upload --qdrant-url http://localhost:6333`, then `--qdrant-url ...` | `pip install -e '.[qdrant]'` and a Qdrant server |
| PDF and DOCX files | nothing to change | `pip install -e '.[files]'` |
| Search as a group member | `esearch search "..." --as finance` | documents with an `acl` field |

An index is built with one chunking strategy and one embedding model; `esearch index --index other-folder ...`
keeps several side by side. `--dense-weight` sets how much semantic search counts in hybrid mode (keyword
search is 1, the default is 0.2). Tune it for your embedding model with `benchmarks/fusion_sweep.py` or
`esearch eval`.

## Choosing a configuration

| Decision | Default | What the measurements showed |
|---|---|---|
| Chunking | `section`, 200 words | Strategy barely matters at equal size; section chunks start at headings and read well as citations. 100-word chunks cost BM25 1 to 2 points, 400-word chunks cost the embedding model 3 to 5. |
| Retrieval mode | `bm25` | BM25 0.708 recall@10; static embeddings 0.339; weighted hybrid 0.711 with lower MRR. |
| Embedding model | none | Static embeddings add nothing on this corpus. A neural model is the next thing to measure. |
| Vector database | local files | Exact search is simplest and has perfect recall: 29 ms P95 at 239,057 vectors, about 220 ms at 2.4 million. Qdrant HNSW answers in 3 to 4 ms at 91 to 95% recall of the exact top ten. |
| Reranker | none | Recall@50 is 0.81 against 0.71 at ten, so a reranker has up to 10 points to gain. Not measured yet. |
| Citations | required and verified | A drafted answer whose quotes cannot be found in the sources is withheld. |

## How it works

At index time each document is split into chunks, and "title + chunk" is tokenized for BM25 and, if an embedding
model is configured, embedded. At query time source filters and document ACLs are applied first; keyword and
semantic search each return their best chunks; chunks are grouped into documents and the two rankings are fused;
an optional reranker re-scores the top 30; the top passages go to the LLM with a JSON schema that asks for an
answer, `[S#]` markers and one verbatim quote per source. Code then verifies every quote against the passage it
cites, gives the model one chance to repair failures, and otherwise withholds the answer.

[docs/architecture.md](docs/architecture.md) describes the modules and the two engines.
[docs/privacy.md](docs/privacy.md) covers access control and the differentially private topic counts
(`esearch private-stats`).

![Chunking strategies](docs/figures/chunking_strategies.png)

## Reproducing the results

```bash
pip install -e '.[static,qdrant,figures,test]'
git clone https://github.com/onyx-dot-app/EnterpriseRAG-Bench.git ../EnterpriseRAG-Bench     # 3.8 GB
git -C ../EnterpriseRAG-Bench checkout d36685e273713975ee20299bbf1ab64165575b3c
B=../EnterpriseRAG-Bench; R=runs/erb

python benchmarks/erb.py prepare $B $R                                   # nested 10k and 50k subsets
python benchmarks/erb.py index $B $R --tier full --chunking document     # BM25 on whole documents, about 7 minutes
python benchmarks/erb.py index $B $R --tier full --embedder static       # section chunks + vectors, about 45 minutes
python benchmarks/erb.py retrieve $B $R --index full-document-none --modes bm25
python benchmarks/erb.py retrieve $B $R --index full-section-static
python benchmarks/erb.py retrieve $B $R --index full-section-static --modes hybrid --weight-dense 1
python benchmarks/erb.py score $B $R --out results/erb_retrieval.json
python scripts/make_figures.py
```

Build times are for two CPU cores. The full index needs about 8 GB of disk and 6 GB of memory to query.
[docs/evaluation.md](docs/evaluation.md#reproducing) lists the commands for the chunking, fusion, multi-chunk and
vector database experiments. Run folders contain benchmark text and are git-ignored; `results/` holds aggregate
numbers only, because the benchmark asks that its data stays out of training corpora.

```bash
python -m pytest -q                 # 46 tests, no network, no model download, no API key
```

## Project layout

```text
src/enterprise_search/   package: ingest, chunking, bm25, embeddings, index, retrieval, rerank, answer, evals, api, cli, web
benchmarks/              EnterpriseRAG-Bench harness and experiments
results/                 aggregate results behind every number and chart in this README
examples/                fictional corpus, labelled questions, topic list
docs/                    architecture, evaluation, case study, API, deployment, privacy
tests/                   unit and end-to-end tests
```

## Limitations

- Answer quality, neural embedding models and rerankers are implemented but not benchmarked in this release.
  The retrieval numbers describe the first stage only.
- One synthetic, English-language company. The benchmark's questions were written from its documents, which
  favours keyword overlap; real user queries are shorter and less precise.
- The local engine loads postings and vectors into memory and searches vectors exactly. It is comfortable up to a
  few hundred thousand chunks; use the Qdrant engine beyond that.
- Updating an index re-embeds only new chunks but rebuilds the BM25 statistics, which takes minutes on a
  500,000-document corpus. Replaced documents leave tombstones until the index is rebuilt.
- Loaders read files and exports. There are no live connectors with incremental sync, and ACLs are copied at
  indexing time.
- A verified citation proves that the quoted words are in the cited document. It does not prove that the
  sentence built on them is correct.
- The API is single-tenant and has not had a security review. Read [SECURITY.md](SECURITY.md) before indexing
  real documents.

## License

[Apache-2.0](LICENSE). EnterpriseRAG-Bench is MIT-licensed and is not redistributed here. Third-party components
are listed in [docs/dependency-licenses.md](docs/dependency-licenses.md).
