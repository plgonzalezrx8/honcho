from __future__ import annotations

import json
from functools import partial
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import openai
import pytest
from tenacity import wait_none

from src.config import (
    ConfiguredModelSettings,
    FallbackModelSettings,
    ModelConfig,
    settings,
)
from src.exceptions import ValidationException
from src.llm import api, executor, registry, runtime, tool_loop
from src.llm.backend import CompletionResult, ToolCallResult
from src.llm.backends.codex import CodexResponsesBackend
from src.llm.backends.openai import OpenAIBackend
from src.llm.messages import ToolMessage


@pytest.mark.asyncio
@pytest.mark.parametrize(("limit", "expected"), [(100, 100), (None, 42)])
async def test_inner_call_resolves_codex_client_from_effective_config(
    monkeypatch: pytest.MonkeyPatch,
    limit: int | None,
    expected: int,
) -> None:
    codex_client = object()
    codex_backend = object()

    async def fake_client_for_config(
        provider: str,
        config: ModelConfig,
    ) -> object:
        assert provider == "openai"
        assert config.auth_mode == "codex_oauth"
        return codex_client

    def fake_backend_for_provider(
        provider: str,
        client: object,
        config: ModelConfig,
    ) -> object:
        assert provider == "openai"
        assert client is codex_client
        assert config.auth_mode == "codex_oauth"
        return codex_backend

    async def fake_execute_completion(*args: Any, **kwargs: Any) -> CompletionResult:
        assert args[0] is codex_backend
        assert kwargs["max_tokens"] == expected
        return CompletionResult(content="ok", input_tokens=1, output_tokens=1)

    monkeypatch.setattr(executor, "aclient_for_model_config", fake_client_for_config)
    monkeypatch.setattr(executor, "backend_for_provider", fake_backend_for_provider)
    monkeypatch.setattr(executor, "execute_completion", fake_execute_completion)
    monkeypatch.setattr(registry, "CLIENTS", {})

    response = await executor.honcho_llm_call_inner(
        "openai",
        "gpt-5.5",
        "hello",
        max_tokens=limit,
        selected_config=ModelConfig(
            model="gpt-5.5",
            transport="openai",
            auth_mode="codex_oauth",
            max_output_tokens=42,
        ),
    )

    assert response.content == "ok"


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", [None, "https://proxy.invalid/v1"])
async def test_codex_reasoning_only_replays_to_codex(
    monkeypatch: pytest.MonkeyPatch,
    endpoint: str | None,
) -> None:
    wire: list[list[dict[str, Any]]] = []
    reasoning: list[dict[str, Any]] = [
        {"type": "reasoning", "encrypted_content": "opaque-synthetic"}
    ]

    async def fake_execute_completion(*_args: Any, **kwargs: Any) -> CompletionResult:
        wire.append(kwargs["messages"])
        return CompletionResult(
            tool_calls=[ToolCallResult(id="call_1", name="lookup", input={})],
            reasoning_details=reasoning,
        )

    monkeypatch.setattr(executor, "execute_completion", fake_execute_completion)
    client = MagicMock()
    codex = ModelConfig(
        transport="openai", model="gpt-5.5", auth_mode="codex_oauth", base_url=endpoint
    )
    first = await executor.honcho_llm_call_inner(
        "openai",
        "gpt-5.5",
        "ask",
        max_tokens=42,
        selected_config=codex,
        client_override=client,
    )
    assert first.message is not None
    for config in (
        codex,
        ModelConfig(transport="openai", model="gpt-5.5", base_url=endpoint),
    ):
        await executor.honcho_llm_call_inner(
            "openai",
            "gpt-5.5",
            "ask",
            max_tokens=42,
            selected_config=config,
            client_override=client,
            messages=[
                first.message,
                ToolMessage(name="lookup", tool_call_id="call_1", content="ok"),
            ],
        )

    assert wire[-2][0]["reasoning_details"] == reasoning
    assert "reasoning_details" not in wire[-1][0]
    assert wire[-1][1]["tool_call_id"] == "call_1"


@pytest.mark.parametrize("attempt", [1, 2])
@pytest.mark.parametrize("limit", [None, 8, 100])
async def test_call_limit_overrides_selected_model_output_limit(
    monkeypatch: pytest.MonkeyPatch, attempt: int, limit: int | None
) -> None:
    primary = runtime.resolve_runtime_model_config(
        ConfiguredModelSettings.model_validate(
            {
                "model": "primary",
                "transport": "openai",
                "max_output_tokens": 42,
                "fallback": {
                    "model": "fallback",
                    "transport": "openai",
                    "max_output_tokens": 17,
                },
            }
        )
    )
    selected = runtime.select_model_config_for_attempt(
        primary, attempt=attempt, retry_attempts=2
    )
    complete = AsyncMock(
        return_value=CompletionResult(content="ok", input_tokens=1, output_tokens=1)
    )
    monkeypatch.setattr(executor, "execute_completion", complete)
    await executor.honcho_llm_call_inner(
        "openai",
        selected.model,
        "ask",
        max_tokens=limit,
        selected_config=selected,
        client_override=MagicMock(),
    )
    assert complete.await_args is not None
    configured = 42 if attempt == 1 else 17
    assert complete.await_args.kwargs["max_tokens"] == (
        configured if limit is None else limit
    )


def _configured_pair(primary: str, fallback: str | None) -> ConfiguredModelSettings:
    return ConfiguredModelSettings(
        transport="openai",
        model=primary,
        fallback=FallbackModelSettings(transport="openai", model=fallback)
        if fallback
        else None,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("primary", "fallback", "attempt", "expected"),
    [
        ("codex/generation", "keyed", 2, "generation"),
        ("codex/generation", "keyed", 3, "keyed"),
        ("keyed", "codex/generation", 2, "keyed"),
        ("keyed", "codex/generation", 3, "generation"),
        ("codex/generation", None, 3, "generation"),
    ],
    ids=["codex-first", "key-last", "key-first", "codex-last", "no-fallback"],
)
async def test_codex_attempt_dispatch(
    monkeypatch: pytest.MonkeyPatch,
    asynchronous: bool,
    primary: str,
    fallback: str | None,
    attempt: int,
    expected: str,
) -> None:
    configured = _configured_pair(primary, fallback)
    resolver = MagicMock()
    resolver.return_value.access_token = "synthetic-oauth"
    resolver.return_value.base_url = "https://example.invalid"
    resolver.return_value.default_headers = {}
    codex_client = MagicMock()
    keyed_client = MagicMock()
    monkeypatch.setattr(registry, "CLIENTS", {"openai": keyed_client})
    monkeypatch.setattr(registry, "resolve_codex_oauth_credentials", resolver)
    monkeypatch.setattr(registry, "get_codex_oauth_client", codex_client)

    planner = runtime.aplan_attempt if asynchronous else runtime.plan_attempt
    plan = await tool_loop._resolve_attempt_plan(  # pyright: ignore[reportPrivateUsage]
        partial(
            planner,
            runtime_model_config=runtime.resolve_runtime_model_config(configured),
            attempt=attempt,
            retry_attempts=3,
            call_thinking_budget_tokens=None,
            call_reasoning_effort=None,
        )
    )
    assert plan.is_fallback is (attempt == 3 and fallback is not None)
    assert plan.model == plan.selected_config.model == expected
    assert plan.provider == "openai"
    backend = runtime.resolve_backend_for_plan(plan)
    if expected == "generation":
        resolver.assert_called_once()
        codex_client.assert_called_once_with(
            "https://example.invalid", "synthetic-oauth", ()
        )
        assert plan.client is codex_client.return_value
        assert isinstance(backend, CodexResponsesBackend)
    else:
        resolver.assert_not_called()
        codex_client.assert_not_called()
        assert plan.client is keyed_client
        assert isinstance(backend, OpenAIBackend)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fallback", [None, "keyed"], ids=["no-fallback", "explicit-fallback"]
)
async def test_codex_rejection_requires_explicit_fallback(
    monkeypatch: pytest.MonkeyPatch, fallback: str | None
) -> None:
    monkeypatch.setattr(settings.LLM, "OPENAI_API_KEY", "synthetic-embedding-key")
    monkeypatch.setattr(registry, "CLIENTS", {"openai": MagicMock()})
    monkeypatch.setattr(api, "wait_exponential", MagicMock(return_value=wait_none()))
    resolver = MagicMock(side_effect=ValidationException("synthetic rejection"))
    monkeypatch.setattr(registry, "resolve_codex_oauth_credentials", resolver)
    complete = AsyncMock(
        return_value=CompletionResult(content="ok", input_tokens=1, output_tokens=1)
    )
    monkeypatch.setattr(executor, "execute_completion", complete)
    configured = _configured_pair("codex/generation", fallback)
    request = api.honcho_llm_call(
        model_config=configured, prompt="test", max_tokens=8, retry_attempts=2
    )
    if fallback is None:
        with pytest.raises(ValidationException, match="synthetic rejection"):
            await request
        assert resolver.call_count == 2
        complete.assert_not_awaited()
    else:
        await request
        resolver.assert_called_once()
        complete.assert_awaited_once()
        assert complete.await_args is not None
        backend, config = complete.await_args.args
        assert isinstance(backend, OpenAIBackend)
        assert config.model == fallback
        assert config.auth_mode == "api_key"


@pytest.mark.parametrize("attempts", [1, 3])
async def test_disabled_retries_select_only_the_initial_attempt(
    monkeypatch: pytest.MonkeyPatch, attempts: int
) -> None:
    monkeypatch.setattr(registry, "CLIENTS", {"openai": MagicMock()})
    resolver = MagicMock(side_effect=ValidationException("no credentials"))
    monkeypatch.setattr(registry, "resolve_codex_oauth_credentials", resolver)
    complete = AsyncMock(
        return_value=CompletionResult(content="ok", input_tokens=1, output_tokens=1)
    )
    monkeypatch.setattr(executor, "execute_completion", complete)
    request = api.honcho_llm_call(
        model_config=_configured_pair("codex/primary", "keyed"),
        prompt="test",
        max_tokens=8,
        enable_retry=False,
        retry_attempts=attempts,
    )
    if attempts == 1:
        await request
        resolver.assert_not_called()
        complete.assert_awaited_once()
    else:
        with pytest.raises(ValidationException, match="no credentials"):
            await request
        resolver.assert_called_once()
        complete.assert_not_awaited()


@pytest.mark.parametrize("codex_first", [True, False])
async def test_sdk_requests_keep_oauth_and_keyed_routes_separate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, codex_first: bool
) -> None:
    # Intercept the SDK at the HTTP boundary, before any socket is opened.
    requests: list[httpx.Request] = []

    async def reject(
        _client: httpx.AsyncClient, request: httpx.Request, **_kwargs: Any
    ) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            400, request=request, json={"error": {"message": "fixture"}}
        )

    monkeypatch.setattr(httpx.AsyncClient, "send", reject)
    monkeypatch.setattr(api, "wait_exponential", MagicMock(return_value=wait_none()))
    monkeypatch.setattr(settings.LLM, "OPENAI_API_KEY", "global-fixture")
    monkeypatch.setenv("FORK_KEY", "named-fixture")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    auth = tmp_path / "auth.json"
    auth.write_text(json.dumps({"tokens": {"access_token": "oauth-fixture"}}))
    codex = {"model": "codex/text", "overrides": {"codex_auth_path": str(auth)}}
    keyed = {
        "model": "keyed",
        "transport": "openai",
        "overrides": {"api_key": "explicit-fixture", "api_key_env": "FORK_KEY"}
        if codex_first
        else {"base_url": "https://proxy.invalid/v1"},
    }
    primary, fallback = (codex, keyed) if codex_first else (keyed, codex)
    config = ConfiguredModelSettings.model_validate({**primary, "fallback": fallback})
    with pytest.raises(openai.BadRequestError):
        await api.honcho_llm_call(model_config=config, prompt="test", max_tokens=16)
    first, second, last = requests
    assert first.url == second.url
    oauth_request, keyed_request = (first, last) if codex_first else (last, first)
    assert str(oauth_request.url) == "https://chatgpt.com/backend-api/codex/responses"
    assert oauth_request.headers["authorization"] == "Bearer oauth-fixture"
    assert oauth_request.headers["originator"] == "codex_cli_rs"
    assert json.loads(oauth_request.content)["store"] is False
    key = "explicit-fixture" if codex_first else "global-fixture"
    host = "api.openai.com" if codex_first else "proxy.invalid"
    assert str(keyed_request.url) == f"https://{host}/v1/chat/completions"
    assert keyed_request.headers["authorization"] == f"Bearer {key}"
    assert "originator" not in keyed_request.headers
    assert json.loads(keyed_request.content)["model"] == "keyed"
