# SPDX-License-Identifier: Apache-2.0
# Web UI and API with BM25 + static embeddings. Mount an index folder at /index:
#   docker build -t enterprise-search .
#   docker run --rm -p 127.0.0.1:8000:8000 -v "$PWD/.esearch:/index" enterprise-search
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 ESEARCH_INDEX=/index HOME=/tmp
WORKDIR /app
COPY pyproject.toml README.md LICENSE NOTICE ./
COPY src src
RUN pip install '.[api,static,llm,qdrant,files]'
USER 65534
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health').status == 200 else 1)"
# Cloud Run sets PORT; default to 8000 elsewhere.
CMD ["sh", "-c", "exec uvicorn enterprise_search.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
