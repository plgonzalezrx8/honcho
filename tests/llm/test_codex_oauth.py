from __future__ import annotations

import asyncio
import base64
import json
import time
from pathlib import Path
from threading import Event
from unittest.mock import patch

import httpx
import pytest
from fastapi import Request

from src.config import ModelConfig
from src.exceptions import ValidationException
from src.llm import codex_oauth, registry
from src.main import honcho_exception_handler


def _fake_jwt(claims: dict[str, object]) -> str:
    def encode(part: dict[str, object]) -> str:
        raw = json.dumps(part).encode()
        return base64.urlsafe_b64encode(raw).decode().rstrip("=")

    return f"{encode({'alg': 'none'})}.{encode(claims)}.sig"


def test_resolve_codex_oauth_credentials_reads_codex_home(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    auth_dir = tmp_path / "codex"
    auth_dir.mkdir()
    access_token = _fake_jwt(
        {
            "exp": int(time.time()) + 3600,
            "https://api.openai.com/auth": {
                "chatgpt_account_id": "acct_test",
            },
        }
    )
    (auth_dir / "auth.json").write_text(
        json.dumps(
            {
                "tokens": {
                    "access_token": access_token,
                    "refresh_token": "refresh-token",
                }
            }
        )
    )
    monkeypatch.setenv("CODEX_HOME", str(auth_dir))

    credentials = codex_oauth.resolve_codex_oauth_credentials()

    assert credentials.access_token == access_token
    assert credentials.base_url == codex_oauth.DEFAULT_CODEX_BASE_URL
    assert credentials.auth_path == auth_dir / "auth.json"
    assert credentials.default_headers["originator"] == "codex_cli_rs"
    assert credentials.default_headers["ChatGPT-Account-ID"] == "acct_test"


def test_resolve_codex_auth_path_respects_extensionless_file(
    tmp_path: Path,
) -> None:
    auth_file = tmp_path / "codex-token"
    auth_file.write_text("{}")

    assert codex_oauth.resolve_codex_auth_path(str(auth_file)) == auth_file


def test_resolve_codex_auth_path_accepts_configured_directory(
    tmp_path: Path,
) -> None:
    auth_dir = tmp_path / "codex"
    auth_dir.mkdir()

    assert codex_oauth.resolve_codex_auth_path(str(auth_dir)) == (
        auth_dir / "auth.json"
    )


def test_resolve_codex_oauth_credentials_refreshes_and_persists(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    auth_path = tmp_path / "auth.json"
    expired_token = _fake_jwt({"exp": int(time.time()) - 60})
    auth_path.write_text(
        json.dumps(
            {
                "tokens": {
                    "access_token": expired_token,
                    "refresh_token": "old-refresh",
                }
            }
        )
    )

    refreshed_token = _fake_jwt({"exp": int(time.time()) + 3600})

    def fake_refresh(refresh_token: str, *, timeout_seconds: float) -> dict[str, str]:
        assert refresh_token == "old-refresh"
        assert timeout_seconds == 3.0
        return {
            "access_token": refreshed_token,
            "refresh_token": "new-refresh",
        }

    monkeypatch.setattr(codex_oauth, "refresh_codex_access_token", fake_refresh)

    credentials = codex_oauth.resolve_codex_oauth_credentials(
        auth_path=str(auth_path),
        refresh_timeout_seconds=3.0,
    )

    saved = json.loads(auth_path.read_text())
    assert credentials.access_token == refreshed_token
    assert saved["tokens"]["access_token"] == refreshed_token
    assert saved["tokens"]["refresh_token"] == "new-refresh"


_PROVIDER_SECRET = "synthetic-refresh-sentinel"


@pytest.fixture
def expired_auth(tmp_path: Path) -> Path:
    path = tmp_path / "auth.json"
    path.write_text(
        json.dumps(
            {
                "tokens": {
                    "access_token": _fake_jwt({"exp": 0}),
                    "refresh_token": _PROVIDER_SECRET,
                }
            }
        )
    )
    return path


def _rejected(body: dict[str, object]) -> httpx.Response:
    return httpx.Response(400, json=body)


@pytest.mark.parametrize(
    "provider_reply",
    [
        pytest.param(
            _rejected({"error_description": _PROVIDER_SECRET}), id="description"
        ),
        pytest.param(_rejected({"message": _PROVIDER_SECRET}), id="message"),
        pytest.param(_rejected({"error": _PROVIDER_SECRET}), id="error"),
        pytest.param(
            _rejected({"error": {"message": _PROVIDER_SECRET}}), id="nested-message"
        ),
        pytest.param(
            _rejected({"error": {"code": _PROVIDER_SECRET}}), id="nested-code"
        ),
        pytest.param(
            _rejected({"error": {"type": _PROVIDER_SECRET}}), id="nested-type"
        ),
        pytest.param(httpx.ReadError(_PROVIDER_SECRET), id="transport"),
        pytest.param(
            httpx.Response(200, json={"access_token": "new", "refresh_token": " "}),
            id="invalid-rotation",
        ),
        pytest.param(httpx.Response(200, text=_PROVIDER_SECRET), id="invalid-json"),
        pytest.param(
            httpx.Response(200, json={"message": _PROVIDER_SECRET}), id="missing-token"
        ),
        pytest.param(
            httpx.Response(
                200,
                json={
                    "error": {"message": _PROVIDER_SECRET},
                    "access_token": "must-not-save",
                },
            ),
            id="error-with-token",
        ),
    ],
)
async def test_rejected_refresh_does_not_expose_provider_detail(
    expired_auth: Path,
    caplog: pytest.LogCaptureFixture,
    provider_reply: httpx.Response | httpx.RequestError,
) -> None:
    original = expired_auth.read_bytes()
    with (
        patch.object(httpx.Client, "post", side_effect=[provider_reply]),
        pytest.raises(ValidationException) as exc,
    ):
        codex_oauth.resolve_codex_oauth_credentials(auth_path=str(expired_auth))

    response = await honcho_exception_handler(Request({"type": "http"}), exc.value)
    assert response.status_code == 422
    assert expired_auth.read_bytes() == original
    assert "ValidationException" in caplog.text
    assert _PROVIDER_SECRET not in str(exc.value)
    # Chained transport/decoder exceptions can retain the entire request or body.
    assert exc.value.__cause__ is None
    assert exc.value.__context__ is None
    assert _PROVIDER_SECRET not in caplog.text
    assert _PROVIDER_SECRET.encode() not in bytes(response.body)
    if isinstance(provider_reply, httpx.Response) and provider_reply.status_code == 400:
        assert json.loads(bytes(response.body)) == {
            "detail": "Codex OAuth token refresh failed with status 400."
        }


@pytest.mark.parametrize("rotate", [False, True], ids=["retain", "rotate"])
def test_refresh_merges_tokens_without_losing_codex_metadata(
    expired_auth: Path, rotate: bool
) -> None:
    original_inode = expired_auth.stat().st_ino
    payload = json.loads(expired_auth.read_text())
    metadata = {
        "account_id": "acct_test",
        "id_token": "existing-id-token",
        "extra": {"flags": [1, 2]},
    }
    payload["tokens"].update(metadata)
    payload["profile"] = {"name": "fixture"}
    expired_auth.write_text(json.dumps(payload))
    fresh = _fake_jwt({"exp": int(time.time()) + 3600})
    reply = {"access_token": fresh, "unrelated": "do-not-persist"}
    if rotate:
        reply["refresh_token"] = "rotated"

    with patch.object(
        httpx.Client, "post", return_value=httpx.Response(200, json=reply)
    ):
        credentials = codex_oauth.resolve_codex_oauth_credentials(
            auth_path=str(expired_auth)
        )

    saved = json.loads(expired_auth.read_text())
    assert credentials.access_token == fresh
    assert expired_auth.stat().st_ino == original_inode  # Single-file bind mounts.
    assert saved["profile"] == payload["profile"]
    assert isinstance(saved["last_refresh"], int)
    assert saved["tokens"] == {
        **metadata,
        "access_token": fresh,
        "refresh_token": "rotated" if rotate else _PROVIDER_SECRET,
    }


async def test_concurrent_codex_clients_share_one_refresh(
    expired_auth: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fcntl = pytest.importorskip("fcntl")
    flock = fcntl.flock
    contended = Event()
    fresh = _fake_jwt({"exp": int(time.time()) + 3600})
    config = ModelConfig(
        model="gpt-5.5",
        transport="openai",
        auth_mode="codex_oauth",
        codex_auth_path=str(expired_auth),
    )

    def observe_lock(fd: int, operation: int) -> None:
        if operation == fcntl.LOCK_EX:
            try:
                flock(fd, operation | fcntl.LOCK_NB)
                return
            except BlockingIOError:
                contended.set()
        flock(fd, operation)

    def refresh(*_args: object, **_kwargs: object) -> dict[str, str]:
        # Do not finish until another real file descriptor hits the held lock.
        assert contended.wait(timeout=5)
        return {"access_token": fresh, "refresh_token": "rotated"}

    monkeypatch.setattr(fcntl, "flock", observe_lock)
    with (
        patch.object(
            codex_oauth, "refresh_codex_access_token", side_effect=refresh
        ) as rotate,
        patch.object(registry, "get_codex_oauth_client") as client,
    ):
        await asyncio.gather(
            registry.aclient_for_model_config("openai", config),
            registry.aclient_for_model_config("openai", config),
        )

    rotate.assert_called_once_with(
        _PROVIDER_SECRET, timeout_seconds=config.codex_refresh_timeout_seconds
    )
    assert [call.args[1] for call in client.call_args_list] == [fresh, fresh]
    assert json.loads(expired_auth.read_text())["tokens"] == {
        "access_token": fresh,
        "refresh_token": "rotated",
    }


def test_refresh_failure_releases_shared_lock(expired_auth: Path) -> None:
    fcntl = pytest.importorskip("fcntl")
    original = expired_auth.read_bytes()
    with (
        patch.object(httpx.Client, "post", return_value=httpx.Response(401)),
        pytest.raises(ValidationException, match="status 401"),
    ):
        codex_oauth.resolve_codex_oauth_credentials(auth_path=str(expired_auth))

    with expired_auth.with_name("auth.json.lock").open("r+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert expired_auth.read_bytes() == original


def test_refresh_form_and_timeout_floor() -> None:
    with patch.object(
        httpx.Client,
        "send",
        return_value=httpx.Response(200, json={"access_token": "new"}),
    ) as send:
        rotated = codex_oauth.refresh_codex_access_token("fixture", timeout_seconds=1)
    request: httpx.Request = send.call_args.args[0]
    assert request.method == "POST"
    assert str(request.url) == "https://auth.openai.com/oauth/token"
    assert request.headers["content-type"] == "application/x-www-form-urlencoded"
    assert request.content.decode() == (
        "grant_type=refresh_token&refresh_token=fixture&client_id="
        + codex_oauth.CODEX_OAUTH_CLIENT_ID
    )
    assert set(request.extensions["timeout"].values()) == {5.0}
    assert rotated == {"access_token": "new", "refresh_token": "fixture"}


def test_expiry_requires_numeric_claim_and_refresh_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    path = tmp_path / "custom.json"
    with pytest.raises(ValidationException, match="Missing Codex OAuth credentials"):
        codex_oauth.resolve_codex_oauth_credentials(auth_path=str(path))
    for exp in (None, "0"):
        token = _fake_jwt({"exp": exp, "chatgpt_account_id": "fixture"})
        path.write_text(json.dumps({"tokens": {"access_token": token}}))
        creds = codex_oauth.resolve_codex_oauth_credentials(auth_path=str(path))
        assert creds.access_token == token
        assert creds.default_headers["ChatGPT-Account-ID"] == "fixture"
    path.write_text(json.dumps({"tokens": {"access_token": _fake_jwt({"exp": 0})}}))
    with pytest.raises(ValidationException, match="no refresh_token"):
        codex_oauth.resolve_codex_oauth_credentials(auth_path=str(path))
