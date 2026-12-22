# SPDX-License-Identifier: Apache-2.0
"""Per-request stage timings, kept in memory for latency percentiles and optionally exported as
OpenTelemetry spans (for Arize Phoenix or any OTLP collector).

Export is on only when ``OTEL_EXPORTER_OTLP_ENDPOINT`` is set and the ``tracing`` extra is installed, e.g.

    OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:6006 esearch serve      # Phoenix running locally

Spans carry timings, mode, counts and token usage. Query text and document text are not exported unless
``ESEARCH_TRACE_CONTENT=1``, because traces often leave the trust boundary of the search index.
"""
from __future__ import annotations

import os
import threading
import time
from collections import deque

from .evals.metrics import latency_summary


class Tracer:
    def __init__(self, capacity: int = 5000, exporter=None):
        self._events: deque = deque(maxlen=capacity)
        self._lock = threading.Lock()
        self._otel = None
        self.include_content = os.environ.get('ESEARCH_TRACE_CONTENT') == '1'
        if exporter is not None or os.environ.get('OTEL_EXPORTER_OTLP_ENDPOINT'):
            self._otel = self._setup_otel(exporter)

    @staticmethod
    def _setup_otel(exporter):
        try:
            from opentelemetry.sdk.resources import Resource
            from opentelemetry.sdk.trace import TracerProvider
            from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor
        except ImportError:
            return None
        provider = TracerProvider(resource=Resource.create({'service.name': 'enterprise-search'}))
        if exporter is None:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
            endpoint = os.environ['OTEL_EXPORTER_OTLP_ENDPOINT'].rstrip('/')
            provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=f'{endpoint}/v1/traces')))
        else:
            provider.add_span_processor(SimpleSpanProcessor(exporter))
        return provider.get_tracer('enterprise_search')

    def record(self, name: str, timings_ms: dict, attributes: dict | None = None, content: dict | None = None) -> None:
        with self._lock:
            self._events.append((name, time.time(), dict(timings_ms)))
        if self._otel is None:
            return
        total_ns = int(max(timings_ms.get('total', timings_ms.get('generate', 0.0)), 0.0) * 1e6)
        end = time.time_ns()
        span = self._otel.start_span(f'enterprise_search.{name}', start_time=end - total_ns)
        for key, value in timings_ms.items():
            span.set_attribute(f'timing_ms.{key}', float(value))
        for key, value in (attributes or {}).items():
            if value is not None:
                span.set_attribute(key, value)
        if self.include_content:
            for key, value in (content or {}).items():
                span.set_attribute(key, str(value)[:4000])
        span.end(end_time=end)

    def summary(self) -> dict:
        """P50 / P95 / P99 per stage over the retained requests."""
        with self._lock:
            events = list(self._events)
        out: dict = {}
        for name in sorted({e[0] for e in events}):
            stages: dict[str, list[float]] = {}
            for event in events:
                if event[0] == name:
                    for stage, ms in event[2].items():
                        stages.setdefault(stage, []).append(ms)
            out[name] = {stage: {k: round(v, 3) for k, v in latency_summary(values).items()} for stage, values in stages.items()}
        return out
