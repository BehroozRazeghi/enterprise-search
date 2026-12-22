# Deployment

## Local

```bash
pip install 'enterprise-search[all]'
esearch index ./docs                # writes ./.esearch
ant auth login                      # optional; or export ANTHROPIC_API_KEY=...; search works without an LLM
esearch serve --port 8000           # binds 127.0.0.1 by default
```

## Docker

```bash
docker build -t enterprise-search .
docker run --rm -v "$PWD/.esearch:/index" -v "$PWD/docs:/docs:ro" enterprise-search esearch index /docs --index /index
docker run --rm -p 127.0.0.1:8000:8000 -v "$PWD/.esearch:/index" -e ANTHROPIC_API_KEY -e ESEARCH_API_KEY=change-me enterprise-search
curl http://127.0.0.1:8000/health
```

The image installs the API, static embeddings, the LLM SDKs, the Qdrant client and PDF/DOCX support, runs as UID
65534 and listens on `$PORT` (8000 by default). The index is a volume: build it once, mount it read-write if you use
`POST /documents`.

## Qdrant for larger corpora

The built-in engine searches every vector exactly, which is the simplest and most accurate choice up to a few
hundred thousand chunks ([measurements](evaluation.md#vector-database)). Beyond that, or when several replicas
should share one index, move first-stage search to Qdrant:

```bash
docker run -d -p 6333:6333 -v "$PWD/qdrant_storage:/qdrant/storage" qdrant/qdrant
esearch qdrant-upload --qdrant-url http://localhost:6333            # dense + BM25 sparse vectors, with payload filters
esearch serve --qdrant-url http://localhost:6333
```

The local index remains the document store (text, offsets, ACLs); Qdrant answers the keyword and vector queries.
After re-indexing, run `qdrant-upload --recreate`.

## Google Cloud Run

```bash
PROJECT=my-project REGION=us-central1
gcloud artifacts repositories create esearch --repository-format=docker --location=$REGION
gcloud builds submit --tag $REGION-docker.pkg.dev/$PROJECT/esearch/app:1.0.0
printf '%s' "$ANTHROPIC_API_KEY" | gcloud secrets create anthropic-api-key --data-file=-
gcloud run deploy esearch \
  --image $REGION-docker.pkg.dev/$PROJECT/esearch/app:1.0.0 --region $REGION \
  --no-allow-unauthenticated --memory 4Gi --cpu 2 --concurrency 8 \
  --add-volume name=index,type=cloud-storage,bucket=$PROJECT-esearch-index,readonly=true \
  --add-volume-mount volume=index,mount-path=/index \
  --set-secrets ANTHROPIC_API_KEY=anthropic-api-key:latest
```

Notes:
- `--no-allow-unauthenticated` keeps the service behind Cloud Run IAM. For anything else set `ESEARCH_API_KEY`.
- Build the index offline and copy the folder to the bucket. Instances load BM25 postings and vectors into memory at
  start: size memory at about the size of `bm25_*.npy` plus `vectors.npy`, plus 1 GiB. A read-only volume means
  `POST /documents` is not available; re-index and redeploy instead, or use Qdrant.
- Sending requests to an LLM dominates latency; retrieval itself is tens of milliseconds
  ([measurements](evaluation.md#latency)).

## Tracing with Arize Phoenix

```bash
pip install 'enterprise-search[tracing]' arize-phoenix
phoenix serve                                                      # UI and OTLP collector on http://localhost:6006
OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:6006 esearch serve
```

Each search and each answer becomes a span with per-stage timings, the retrieval mode, the number of hits, token
usage, and whether the answer was refused or had citations removed. Any OTLP/HTTP collector works the same way.
Query and document text are left out unless `ESEARCH_TRACE_CONTENT=1`. Without a collector, `GET /metrics` reports
P50, P95 and P99 per stage from an in-memory window of recent requests.

## Before indexing real documents

Read [SECURITY.md](../SECURITY.md): where the index is stored, who can query it, how document permissions are
enforced, and which providers receive text.
