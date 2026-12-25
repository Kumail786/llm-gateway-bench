"""OpenTelemetry traces and metrics with the GenAI semantic conventions.

Spans
- one SERVER span per gateway request, named "chat {logical_model}";
- one CLIENT span per upstream attempt, named "chat {upstream_model}".

Attributes follow the GenAI semantic conventions (gen_ai.operation.name,
gen_ai.provider.name, gen_ai.request.model, gen_ai.response.model,
gen_ai.request.max_tokens, gen_ai.request.temperature,
gen_ai.usage.input_tokens, gen_ai.usage.output_tokens,
gen_ai.response.finish_reasons, error.type). The conventions are still marked
"Development"; we also set the older gen_ai.system for backends that expect it.
Gateway-specific facts use the `gateway.` prefix.

Metrics
- gen_ai.client.operation.duration (s) and gen_ai.client.token.usage ({token})
  for upstream calls, as the conventions define them;
- gateway.time_to_first_token (s), gateway.requests, gateway.cache.lookups,
  gateway.upstream.attempts, gateway.ratelimit.rejections, gateway.cost (USD).

Exporters: none, console, otlp (OTLP/HTTP, set OTEL_EXPORTER_OTLP_ENDPOINT),
counting (counts spans and drops them; used in load tests so the SDK cost
is measured without flooding a terminal), or memory (tests).
"""

from __future__ import annotations

import threading
from collections.abc import Sequence

from opentelemetry import metrics, trace
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import (
    ConsoleMetricExporter,
    InMemoryMetricReader,
    PeriodicExportingMetricReader,
)
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SpanExporter,
    SpanExportResult,
)

from .config import TelemetryConfig

TOKEN_BUCKETS = [1, 4, 16, 64, 256, 1024, 4096, 16384, 65536, 262144, 1048576]
DURATION_BUCKETS = [0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 1.28, 2.56, 5.12, 10.24, 20.48,
                    40.96, 81.92]


class CountingSpanExporter(SpanExporter):
    def __init__(self) -> None:
        self.count = 0
        self._lock = threading.Lock()

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        with self._lock:
            self.count += len(spans)
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        pass


class Telemetry:
    def __init__(self, cfg: TelemetryConfig) -> None:
        self.cfg = cfg
        self.enabled = cfg.exporter != "none"
        self.prometheus = cfg.prometheus
        self.counting: CountingSpanExporter | None = None
        self.memory = None
        self.metric_reader = None
        self._tp: TracerProvider | None = None
        self._mp: MeterProvider | None = None
        if self.enabled:
            res = Resource.create({"service.name": cfg.service_name})
            tp = TracerProvider(resource=res)
            if cfg.exporter == "console":
                exporter: SpanExporter = ConsoleSpanExporter()
                reader = PeriodicExportingMetricReader(
                    ConsoleMetricExporter(), export_interval_millis=int(cfg.metric_interval_s * 1000))
            elif cfg.exporter == "otlp":
                from opentelemetry.exporter.otlp.proto.http.metric_exporter import (
                    OTLPMetricExporter,
                )
                from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

                exporter = OTLPSpanExporter()
                reader = PeriodicExportingMetricReader(
                    OTLPMetricExporter(), export_interval_millis=int(cfg.metric_interval_s * 1000))
            elif cfg.exporter == "memory":
                from opentelemetry.sdk.trace.export import SimpleSpanProcessor
                from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
                    InMemorySpanExporter,
                )

                self.memory = InMemorySpanExporter()
                self.metric_reader = InMemoryMetricReader()
                tp.add_span_processor(SimpleSpanProcessor(self.memory))
                exporter = None
                reader = self.metric_reader
            else:
                self.counting = CountingSpanExporter()
                exporter = self.counting
                reader = InMemoryMetricReader()
            if exporter is not None:
                tp.add_span_processor(BatchSpanProcessor(exporter, max_queue_size=65536))
            self._tp = tp
            readers = [reader]
            if cfg.prometheus:
                from opentelemetry.exporter.prometheus import PrometheusMetricReader

                readers.append(PrometheusMetricReader())
            self._mp = MeterProvider(resource=res, metric_readers=readers)
            self.tracer = tp.get_tracer("gateway")
            meter = self._mp.get_meter("gateway")
        elif cfg.prometheus:
            from opentelemetry.exporter.prometheus import PrometheusMetricReader

            self.tracer = trace.NoOpTracer()
            self._mp = MeterProvider(resource=Resource.create({"service.name": cfg.service_name}),
                                     metric_readers=[PrometheusMetricReader()])
            meter = self._mp.get_meter("gateway")
        else:
            self.tracer = trace.NoOpTracer()
            meter = metrics.NoOpMeter("gateway")

        self.op_duration = meter.create_histogram(
            "gen_ai.client.operation.duration", unit="s",
            description="GenAI operation duration", explicit_bucket_boundaries_advisory=DURATION_BUCKETS)
        self.token_usage = meter.create_histogram(
            "gen_ai.client.token.usage", unit="{token}",
            description="Measures number of input and output tokens used",
            explicit_bucket_boundaries_advisory=TOKEN_BUCKETS)
        self.ttft = meter.create_histogram(
            "gateway.time_to_first_token", unit="s",
            description="Gateway request start to first token sent to the client",
            explicit_bucket_boundaries_advisory=DURATION_BUCKETS)
        self.requests = meter.create_counter("gateway.requests", unit="{request}")
        self.cache_lookups = meter.create_counter("gateway.cache.lookups", unit="{lookup}")
        self.attempts = meter.create_counter("gateway.upstream.attempts", unit="{attempt}")
        self.rejections = meter.create_counter("gateway.ratelimit.rejections", unit="{request}")
        self.cost = meter.create_counter("gateway.cost", unit="USD")

    def shutdown(self) -> None:
        if self._tp:
            self._tp.shutdown()
        if self._mp:
            self._mp.shutdown()
