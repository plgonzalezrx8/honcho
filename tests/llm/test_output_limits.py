"""Compare keyed OpenAI requests with the trace exported for each attempt."""

import json
from collections.abc import AsyncIterator
from typing import Any, TypedDict

import httpx
import pytest
from openai import AsyncOpenAI

from src.config import (
    ConfiguredModelSettings,
    FallbackModelSettings,
    ModelConfig,
    settings,
)
from src.llm import api, capture, registry
from src.llm.types import LLMTelemetryContext
from src.telemetry import events, trace_exporter
from src.telemetry.events import BaseEvent
from src.telemetry.events.trace import LLMCallTracedEvent
from src.utils.summarizer import create_long_summary, create_short_summary

type RequestsAndTraces = tuple[list[dict[str, Any]], list[LLMCallTracedEvent]]


class CallLimit(TypedDict, total=False):
    max_tokens: int


@pytest.fixture
async def requests_and_traces(
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[RequestsAndTraces]:
    bodies: list[dict[str, Any]] = []
    traces: list[LLMCallTracedEvent] = []

    def record(event: BaseEvent) -> None:
        if isinstance(event, LLMCallTracedEvent):
            traces.append(event)

    def handle(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append(body)
        if body["model"] == "primary":
            return httpx.Response(503, json={"error": {"message": "unavailable"}})
        message = {"role": "assistant", "content": "ok"}
        choice = {"index": 0, "finish_reason": "stop"}
        payload = {"id": "chatcmpl-test", "created": 1, "model": body["model"]}
        if body.get("stream"):
            chunk = {
                **payload,
                "object": "chat.completion.chunk",
                "choices": [{**choice, "delta": message}],
            }
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n",
            )
        return httpx.Response(
            200,
            json={
                **payload,
                "object": "chat.completion",
                "choices": [{**choice, "message": message}],
            },
        )

    monkeypatch.setattr(capture, "_EXPORTERS", [trace_exporter.TraceExporter()])
    monkeypatch.setattr(settings.TELEMETRY, "TRACE_PAYLOADS_ENABLED", True)
    monkeypatch.setattr(settings.TELEMETRY, "TRACE_PURPOSES", [])
    monkeypatch.setattr(trace_exporter, "emit_trace", record)
    monkeypatch.setattr(events, "emit", record)
    async with AsyncOpenAI(
        api_key="synthetic",
        base_url="http://127.0.0.1:1460/v1",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)),
    ) as client:
        monkeypatch.setitem(registry.CLIENTS, "openai", client)
        yield bodies, traces


@pytest.mark.parametrize(
    ("kwargs", "primary", "fallback"),
    [
        ({}, 64, 32),
        ({"max_tokens": 16}, 16, 16),
        ({"max_tokens": 128}, 128, 128),
        ({"max_tokens": 0}, 64, 32),
        ({"max_tokens": -1}, 64, 32),
    ],
)
async def test_output_limit_on_failed_primary_and_successful_fallback(
    requests_and_traces: RequestsAndTraces,
    kwargs: CallLimit,
    primary: int,
    fallback: int,
) -> None:
    bodies, traces = requests_and_traces
    config = ConfiguredModelSettings(
        transport="openai",
        model="primary",
        max_output_tokens=64,
        fallback=FallbackModelSettings(
            transport="openai", model="gpt-5-mini", max_output_tokens=32
        ),
    )
    result = await api.honcho_llm_call(
        model_config=config,
        prompt="ask",
        retry_attempts=2,
        telemetry=LLMTelemetryContext(call_purpose="dialectic.answer"),
        **kwargs,
    )
    assert result.content == "ok"
    first, second = bodies
    assert (first["model"], first["max_tokens"]) == ("primary", primary)
    assert "max_completion_tokens" not in first
    assert (second["model"], second["max_completion_tokens"]) == (
        "gpt-5-mini",
        fallback,
    )
    assert "max_tokens" not in second
    assert [
        (t.model, t.was_fallback, t.effective_max_output_tokens) for t in traces
    ] == [
        ("primary", False, primary),
        ("gpt-5-mini", True, fallback),
    ]


async def test_stream_limit_and_default_match_exported_trace(
    requests_and_traces: RequestsAndTraces,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bodies, traces = requests_and_traces
    monkeypatch.setattr(settings.LLM, "DEFAULT_MAX_TOKENS", 777)
    for configured, limit in [(64, 128), (64, None), (None, None)]:
        stream = await api.honcho_llm_call(
            model_config=ModelConfig(
                transport="openai", model="synthetic", max_output_tokens=configured
            ),
            prompt="ask",
            max_tokens=limit,
            stream=True,
            telemetry=LLMTelemetryContext(call_purpose="dialectic.answer"),
        )
        assert "".join([chunk.content async for chunk in stream]) == "ok"
    assert [body["max_tokens"] for body in bodies] == [128, 64, 777]
    assert [t.effective_max_output_tokens for t in traces] == [128, 64, 777]


async def test_summary_limits_override_model_setting(
    requests_and_traces: RequestsAndTraces,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bodies, traces = requests_and_traces
    monkeypatch.setattr(
        settings.SUMMARY,
        "MODEL_CONFIG",
        ConfiguredModelSettings(
            transport="openai", model="synthetic", max_output_tokens=8192
        ),
    )
    await create_short_summary("messages", 500)
    await create_long_summary("messages")
    assert [body["max_tokens"] for body in bodies] == [1500, 6000]
    assert [t.effective_max_output_tokens for t in traces] == [1500, 6000]
