# SPDX-License-Identifier: Apache-2.0
"""HTTP API and web UI.

    GET  /                 web UI
    GET  /health           liveness and index summary
    GET  /stats            index statistics
    GET  /metrics          P50 / P95 / P99 latency per pipeline stage over recent requests
    POST /search           ranked passages
    POST /ask              cited answer (or refusal) plus the passages it was written from
    GET  /documents/{id}   full text of one document, for showing a citation in context
    POST /documents        add or replace documents (JSON records) and update the index

Security model: set ``ESEARCH_API_KEY`` to require ``Authorization: Bearer <key>``. Documents with an ACL
are returned only to principals named in the ``X-Principals`` header, and that header is honoured only when
``ESEARCH_TRUST_PRINCIPALS_HEADER=1``, i.e. when an authenticating reverse proxy sets it. Otherwise every
request is treated as anonymous and sees documents without an ACL only.
"""
from __future__ import annotations

import hmac
import os
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field

from . import __version__
from .ingest import record_to_document
from .service import DEFAULT_INDEX, SearchService

WEB = Path(__file__).parent / 'web' / 'index.html'


class _Strict(BaseModel):
    model_config = ConfigDict(extra='forbid')


class SearchRequest(_Strict):
    query: str = Field(min_length=1, max_length=2000)
    k: int = Field(default=10, ge=1, le=50)
    mode: Literal['hybrid', 'bm25', 'dense'] | None = None
    sources: list[str] | None = Field(default=None, max_length=50)
    rerank: bool | None = None


class AskRequest(_Strict):
    question: str = Field(min_length=1, max_length=2000)
    k: int = Field(default=8, ge=1, le=20)
    mode: Literal['hybrid', 'bm25', 'dense'] | None = None
    sources: list[str] | None = Field(default=None, max_length=50)
    rerank: bool | None = None


class Record(_Strict):
    id: str | None = Field(default=None, max_length=200)
    title: str = Field(default='', max_length=500)
    text: str = Field(min_length=1, max_length=2_000_000)
    source: str = Field(default='uploads', max_length=100)
    uri: str = Field(default='', max_length=1000)
    acl: list[str] = Field(default_factory=list, max_length=100)


class AddRequest(_Strict):
    documents: list[Record] = Field(min_length=1, max_length=500)


def create_app(service: SearchService | None = None) -> FastAPI:
    app = FastAPI(title='Enterprise Search', version=__version__)
    state: dict = {'service': service}

    def svc() -> SearchService:
        if state['service'] is None:
            try:
                state['service'] = SearchService(os.environ.get('ESEARCH_INDEX', DEFAULT_INDEX),
                                                 reranker=os.environ.get('ESEARCH_RERANKER'), llm=os.environ.get('ESEARCH_LLM', 'auto'),
                                                 qdrant_url=os.environ.get('ESEARCH_QDRANT_URL'))
            except FileNotFoundError as exc:
                raise HTTPException(503, str(exc)) from None
        return state['service']

    def authorize(authorization: str | None = Header(default=None)) -> None:
        key = os.environ.get('ESEARCH_API_KEY')
        if key and not hmac.compare_digest(authorization or '', f'Bearer {key}'):
            raise HTTPException(401, 'Missing or invalid API key')

    def principals(x_principals: str | None = Header(default=None)) -> list[str]:
        if os.environ.get('ESEARCH_TRUST_PRINCIPALS_HEADER') == '1' and x_principals:
            return [p.strip() for p in x_principals.split(',') if p.strip()]
        return []

    @app.get('/', response_class=HTMLResponse, include_in_schema=False)
    def home() -> str:
        return WEB.read_text(encoding='utf-8')

    @app.get('/health')
    def health() -> dict:
        try:
            return {'status': 'ok', 'version': __version__, **svc().describe()}
        except HTTPException as exc:
            return {'status': 'no_index', 'version': __version__, 'detail': exc.detail}

    @app.get('/stats', dependencies=[Depends(authorize)])
    def stats() -> dict:
        return svc().index.stats()

    @app.get('/metrics', dependencies=[Depends(authorize)])
    def metrics() -> dict:
        return svc().tracer.summary()

    @app.post('/search', dependencies=[Depends(authorize)])
    def search(body: SearchRequest, who: list[str] = Depends(principals)) -> dict:
        try:
            return svc().search(body.query, k=body.k, mode=body.mode, sources=body.sources, rerank=body.rerank, principals=who).as_dict()
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(422, str(exc)) from None

    @app.post('/ask', dependencies=[Depends(authorize)])
    def ask(body: AskRequest, who: list[str] = Depends(principals)) -> dict:
        try:
            return svc().ask(body.question, k=body.k, mode=body.mode, sources=body.sources, rerank=body.rerank, principals=who).as_dict()
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(422, str(exc)) from None
        except Exception as exc:                       # provider errors: report without leaking internals
            raise HTTPException(502, f'Answer generation failed: {type(exc).__name__}') from None

    @app.get('/documents/{doc_id}', dependencies=[Depends(authorize)])
    def document(doc_id: str, who: list[str] = Depends(principals)) -> dict:
        service = svc()
        doc = service.index.document(doc_id)
        if doc is None:
            raise HTTPException(404, 'Unknown document')
        row = service.index._db.execute('SELECT row FROM documents WHERE id = ? AND deleted = 0', (doc_id,)).fetchone()[0]
        acl = service.index._doc_acl.get(row)
        if acl and not (acl & set(who)):
            raise HTTPException(404, 'Unknown document')    # same answer as "does not exist"
        return doc

    @app.post('/documents', dependencies=[Depends(authorize)])
    def add(body: AddRequest) -> dict:
        if not os.environ.get('ESEARCH_API_KEY') and os.environ.get('ESEARCH_ALLOW_ANONYMOUS_WRITES') != '1':
            raise HTTPException(403, 'Set ESEARCH_API_KEY (or ESEARCH_ALLOW_ANONYMOUS_WRITES=1 on a trusted machine) to enable uploads')
        docs = [record_to_document(r.model_dump(), uri=r.uri or f'upload:{r.title or n}') for n, r in enumerate(body.documents)]
        try:
            return svc().add_documents(docs)
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from None

    return app


app = create_app()
