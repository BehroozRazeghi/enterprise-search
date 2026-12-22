# HTTP API

```bash
pip install 'enterprise-search[api,static]'
esearch index ./docs
esearch serve                         # http://127.0.0.1:8000, interactive docs at /docs
```

| Method and path | Purpose |
|---|---|
| `GET /` | Web UI |
| `GET /health` | Liveness, index summary, available modes, configured LLM |
| `POST /search` | Ranked passages |
| `POST /ask` | Answer with verified citations, or a refusal, plus the passages used |
| `GET /documents/{id}` | Full text of a document, to show a citation in context |
| `POST /documents` | Add or replace documents and update the index |
| `GET /stats` | Documents per source, chunking, embedder, index size |
| `GET /metrics` | P50, P95 and P99 latency per pipeline stage over recent requests |

## Search

```bash
curl -s http://127.0.0.1:8000/search -H 'Content-Type: application/json' \
  -d '{"query": "rollback approval", "k": 3, "mode": "hybrid", "sources": ["wiki"]}'
```

`mode` is `hybrid`, `bm25` or `dense`; `sources` and `rerank` are optional. Each hit carries the document id, title,
source, URI, the passage with its character offsets, and the per-stage scores (`bm25_rank`, `dense_rank`, `rrf`,
`rerank`). `timings_ms` breaks the request down by stage.

## Ask

```bash
curl -s http://127.0.0.1:8000/ask -H 'Content-Type: application/json' \
  -d '{"question": "Who approves a rollback during a SEV2?"}'
```

The response has `text`, `refused`, `citations` (marker, document, verbatim quote and its offsets in the document),
`dropped_citations` (citations the model returned that failed verification), `hits`, token `usage` and `timings_ms`.
Without LLM credentials the endpoint returns the best-matching sentences instead of a written answer and says so.

## Adding documents

```bash
curl -s http://127.0.0.1:8000/documents -H "Authorization: Bearer $ESEARCH_API_KEY" -H 'Content-Type: application/json' \
  -d '{"documents": [{"id": "wiki-parking", "title": "Parking", "source": "wiki", "text": "Permits are issued by Facilities.", "acl": []}]}'
```

A document with a known `id` replaces the stored version. New chunks are embedded and the BM25 statistics are
rebuilt; the response reports how many documents were added, updated and unchanged.

## Configuration

| Variable | Effect |
|---|---|
| `ESEARCH_INDEX` | Index folder (default `.esearch`) |
| `ESEARCH_API_KEY` | Require `Authorization: Bearer <key>` on every route except `/` and `/health`; needed for uploads |
| `ESEARCH_TRUST_PRINCIPALS_HEADER=1` | Read the caller's groups from `X-Principals` (set by your authenticating proxy) |
| `ESEARCH_RERANKER` | `ce:<model>`, `cohere[:model]` or `llm[:model]` |
| `ESEARCH_LLM` | `auto`, `anthropic`, `openai` or `none` |
| `ESEARCH_QDRANT_URL` | Use a Qdrant collection for first-stage search |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | Export a span per search and per answer (see [deployment](deployment.md)) |

Errors: `401` missing or wrong key, `403` uploads without a key, `404` unknown document (also returned for documents
the caller may not read), `422` invalid request, `502` the LLM provider failed, `503` no index at `ESEARCH_INDEX`.
