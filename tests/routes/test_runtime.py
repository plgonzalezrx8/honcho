from secrets import token_hex

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.config import (
    ConfiguredEmbeddingModelSettings,
    ConfiguredModelSettings,
    FallbackModelSettings,
    ModelOverrideSettings,
    resolve_embedding_model_config,
    settings,
)
from src.deriver.deriver import (
    _get_deriver_model_config,  # pyright: ignore[reportPrivateUsage]
)
from src.dialectic.core import (
    _get_dialectic_level_model_config,  # pyright: ignore[reportPrivateUsage]
)
from src.dreamer.specialists import DeductionSpecialist, InductionSpecialist
from src.exceptions import AuthenticationException
from src.llm.codex_oauth import DEFAULT_CODEX_BASE_URL
from src.main import app as honcho_app
from src.routers.runtime import router
from src.security import JWTParams, create_jwt
from src.utils.summarizer import (
    _get_summary_model_config,  # pyright: ignore[reportPrivateUsage]
)


def _runtime_client() -> TestClient:
    app = FastAPI()
    app.include_router(router, prefix="/v3")
    return TestClient(app)


def test_llm_runtime_exposes_current_model_provider_and_auth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings.AUTH, "USE_AUTH", False)
    monkeypatch.setattr(
        settings.DIALECTIC.LEVELS["low"],
        "MODEL_CONFIG",
        ConfiguredModelSettings(
            transport="openai",
            model="anthropic/claude-3.5-sonnet",
            overrides=ModelOverrideSettings(
                api_key="test-key",
                base_url="https://openrouter.ai/api/v1",
            ),
        ),
    )

    response = _runtime_client().get("/v3/runtime/llm")

    assert response.status_code == 200
    body = response.json()
    assert body["current_source"] == "dialectic.low"
    assert body["current"] == {
        "model": "anthropic/claude-3.5-sonnet",
        "provider": "openrouter",
        "transport": "openai",
        "auth_mechanism": "api_key",
        "base_url": "https://openrouter.ai/api/v1",
        "fallback": None,
    }
    assert body["models"]["dialectic.low"] == body["current"]
    assert "deriver" in body["models"]


def test_embedding_runtime_exposes_model_provider_auth_and_dimensions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings.AUTH, "USE_AUTH", False)
    monkeypatch.setattr(settings.LLM, "GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setattr(
        settings.EMBEDDING,
        "MODEL_CONFIG",
        ConfiguredEmbeddingModelSettings(transport="gemini"),
    )
    monkeypatch.setattr(settings.EMBEDDING, "VECTOR_DIMENSIONS", 768)

    response = _runtime_client().get("/v3/runtime/embeddings")

    assert response.status_code == 200
    assert response.json() == {
        "model": "gemini-embedding-001",
        "provider": "gemini",
        "transport": "gemini",
        "auth_mechanism": "api_key",
        "base_url": None,
        "fallback": None,
        "vector_dimensions": 768,
        "dimensions_mode": "auto",
    }


def test_runtime_endpoints_use_global_provider_credentials_and_base_urls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings.AUTH, "USE_AUTH", False)
    monkeypatch.setattr(settings.LLM, "OPENAI_API_KEY", "test-openai-key")
    monkeypatch.setattr(settings.LLM, "OPENAI_BASE_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setattr(
        settings.DIALECTIC.LEVELS["low"],
        "MODEL_CONFIG",
        ConfiguredModelSettings(
            transport="openai",
            model="anthropic/claude-3.5-sonnet",
        ),
    )
    monkeypatch.setattr(
        settings.EMBEDDING,
        "MODEL_CONFIG",
        ConfiguredEmbeddingModelSettings(
            transport="openai",
            model="text-embedding-3-small",
        ),
    )
    monkeypatch.setattr(settings.EMBEDDING, "VECTOR_DIMENSIONS", 1536)

    llm_response = _runtime_client().get("/v3/runtime/llm")
    embeddings_response = _runtime_client().get("/v3/runtime/embeddings")
    auth_response = _runtime_client().get("/v3/runtime/auth")

    assert llm_response.status_code == 200
    assert llm_response.json()["current"] == {
        "model": "anthropic/claude-3.5-sonnet",
        "provider": "openrouter",
        "transport": "openai",
        "auth_mechanism": "api_key",
        "base_url": "https://openrouter.ai/api/v1",
        "fallback": None,
    }

    assert embeddings_response.status_code == 200
    assert embeddings_response.json() == {
        "model": "text-embedding-3-small",
        "provider": "openai",
        "transport": "openai",
        "auth_mechanism": "api_key",
        "base_url": None,
        "fallback": None,
        "vector_dimensions": 1536,
        "dimensions_mode": "auto",
    }

    assert auth_response.status_code == 200
    assert auth_response.json() == {
        "llm_source": "dialectic.low",
        "llm": llm_response.json()["current"],
        "embeddings": {
            "model": "text-embedding-3-small",
            "provider": "openai",
            "transport": "openai",
            "auth_mechanism": "api_key",
            "base_url": None,
            "fallback": None,
        },
    }


def test_runtime_auth_exposes_current_llm_and_embedding_auth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings.AUTH, "USE_AUTH", False)
    monkeypatch.setattr(
        settings.DIALECTIC.LEVELS["low"],
        "MODEL_CONFIG",
        ConfiguredModelSettings(
            transport="openai",
            model="gpt-5.4-mini",
            overrides=ModelOverrideSettings(api_key="test-openai-key"),
        ),
    )
    monkeypatch.setattr(
        settings.EMBEDDING,
        "MODEL_CONFIG",
        ConfiguredEmbeddingModelSettings(
            transport="openai",
            model="text-embedding-3-small",
        ),
    )
    monkeypatch.setattr(settings.LLM, "OPENAI_API_KEY", "test-openai-key")

    response = _runtime_client().get("/v3/runtime/auth")

    assert response.status_code == 200
    body = response.json()
    assert body["llm_source"] == "dialectic.low"
    assert body["llm"]["provider"] == "openai"
    assert body["llm"]["auth_mechanism"] == "api_key"
    assert body["embeddings"]["provider"] == "openai"
    assert body["embeddings"]["auth_mechanism"] == "api_key"


def test_runtime_reports_codex_oauth_base_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings.AUTH, "USE_AUTH", False)
    monkeypatch.setattr(settings.LLM, "OPENAI_BASE_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setattr(
        settings.DIALECTIC.LEVELS["low"],
        "MODEL_CONFIG",
        ConfiguredModelSettings(
            transport="openai",
            model="gpt-5.4-codex",
            overrides=ModelOverrideSettings(auth_mode="codex_oauth"),
        ),
    )

    response = _runtime_client().get("/v3/runtime/llm")

    assert response.status_code == 200
    assert response.json()["current"] == {
        "model": "gpt-5.4-codex",
        "provider": "codex_oauth",
        "transport": "openai",
        "auth_mechanism": "codex_oauth",
        "base_url": DEFAULT_CODEX_BASE_URL,
        "fallback": None,
    }


def test_runtime_reports_missing_api_key_auth_as_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings.AUTH, "USE_AUTH", False)
    monkeypatch.setattr(settings.LLM, "OPENAI_API_KEY", None)
    monkeypatch.setattr(
        settings.DIALECTIC.LEVELS["low"],
        "MODEL_CONFIG",
        ConfiguredModelSettings(
            transport="openai",
            model="gpt-5.4-mini",
        ),
    )

    response = _runtime_client().get("/v3/runtime/llm")

    assert response.status_code == 200
    assert response.json()["current"]["auth_mechanism"] == "none"


def test_llm_runtime_exposes_fallback_model_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings.AUTH, "USE_AUTH", False)
    monkeypatch.setattr(settings.LLM, "OPENAI_API_KEY", "test-openai-key")
    monkeypatch.setattr(settings.LLM, "GEMINI_API_KEY", None)
    monkeypatch.setattr(
        settings.DIALECTIC.LEVELS["low"],
        "MODEL_CONFIG",
        ConfiguredModelSettings(
            transport="openai",
            model="gpt-5.4-mini",
            fallback=FallbackModelSettings(
                transport="gemini",
                model="gemini-2.5-flash",
            ),
        ),
    )

    response = _runtime_client().get("/v3/runtime/llm")

    assert response.status_code == 200
    assert response.json()["current"]["fallback"] == {
        "model": "gemini-2.5-flash",
        "provider": "gemini",
        "transport": "gemini",
        "auth_mechanism": "none",
        "base_url": None,
        "fallback": None,
    }


@pytest.mark.parametrize("endpoint", ["llm", "embeddings", "auth"])
@pytest.mark.parametrize(
    "base_url",
    [
        "https://private-user:private-password@openrouter.ai/api/v1",
        "https://openrouter.ai/api/v1?key=private-query",
        "https://openrouter.ai/api/v1#private-fragment",
        "https://private-user:private-pw@openrouter.ai/v1?key=private-q#private-f",
        "https://[private-invalid/v1",
    ],
    ids=["userinfo", "query", "fragment", "combined", "malformed"],
)
def test_runtime_omits_unsafe_base_urls(
    monkeypatch: pytest.MonkeyPatch, endpoint: str, base_url: str
) -> None:
    monkeypatch.setattr(settings.AUTH, "USE_AUTH", False)
    monkeypatch.setattr(settings.LLM, "OPENAI_BASE_URL", base_url)
    overrides = ModelOverrideSettings(base_url=base_url, api_key="private-key")
    monkeypatch.setattr(
        settings.DIALECTIC.LEVELS["low"],
        "MODEL_CONFIG",
        ConfiguredModelSettings(
            transport="openai",
            model="primary",
            fallback=FallbackModelSettings(
                transport="openai", model="backup", overrides=overrides
            ),
        ),
    )
    monkeypatch.setattr(
        settings.EMBEDDING,
        "MODEL_CONFIG",
        ConfiguredEmbeddingModelSettings(
            transport="openai", model="embedding", overrides=overrides
        ),
    )

    response = _runtime_client().get(f"/v3/runtime/{endpoint}")

    assert response.status_code == 200
    assert "private-" not in response.text
    body = response.json()
    if endpoint != "embeddings":
        llm = body["current"] if endpoint == "llm" else body["llm"]
        assert llm["model"] == "primary"
        assert llm["base_url"] is None
        assert llm["fallback"]["model"] == "backup"
        assert llm["fallback"]["base_url"] is None
        assert llm["fallback"]["auth_mechanism"] == "api_key"
    if endpoint != "llm":
        embeddings = body if endpoint == "embeddings" else body["embeddings"]
        assert embeddings["model"] == "embedding"
        assert embeddings["base_url"] is None
        assert embeddings["auth_mechanism"] == "api_key"


@pytest.mark.parametrize("endpoint", ["llm", "embeddings", "auth"])
def test_runtime_requires_admin(monkeypatch: pytest.MonkeyPatch, endpoint: str) -> None:
    def non_admin(_token: str) -> JWTParams:
        return JWTParams(w="workspace", tn="tenant")

    monkeypatch.setattr(settings.AUTH, "USE_AUTH", True)
    monkeypatch.setattr("src.security.verify_jwt", non_admin)
    with pytest.raises(AuthenticationException, match="requires admin privileges"):
        _runtime_client().get(
            f"/v3/runtime/{endpoint}", headers={"Authorization": "Bearer mock"}
        )


def test_runtime_openapi_schema_renders_recursive_fallback() -> None:
    response = _runtime_client().get("/openapi.json")

    assert response.status_code == 200
    assert "RuntimeModelInfo" in response.json()["components"]["schemas"]


@pytest.mark.parametrize("endpoint", ["llm", "embeddings", "auth"])
@pytest.mark.parametrize(
    ("identity", "detail"),
    [
        ("admin", None),
        ("nonadmin", "Resource requires admin privileges"),
        ("missing", "No access token provided"),
        ("invalid", "Invalid JWT"),
    ],
    ids=["admin", "nonadmin", "missing", "invalid"],
)
def test_runtime_jwt_access(
    monkeypatch: pytest.MonkeyPatch, endpoint: str, identity: str, detail: str | None
) -> None:
    monkeypatch.setattr(settings, "MULTI_TENANT", False)
    secret = token_hex(32)
    monkeypatch.setattr(settings.AUTH, "JWT_SECRET", secret)
    monkeypatch.setattr(settings.AUTH, "USE_AUTH", True)
    headers: dict[str, str] = {}
    if identity != "missing":
        params = JWTParams(w="test") if identity == "nonadmin" else JWTParams(ad=True)
        headers["Authorization"] = f"Bearer {create_jwt(params)}"
        if identity == "invalid":
            # A syntactically valid admin token signed by the wrong key.
            monkeypatch.setattr(settings.AUTH, "JWT_SECRET", token_hex(32))

    response = TestClient(honcho_app).get(f"/v3/runtime/{endpoint}", headers=headers)
    assert response.status_code == (200 if detail is None else 401)
    if detail is None:
        fields = {"llm": "current", "embeddings": "model", "auth": "llm_source"}
        assert fields[endpoint] in response.json()
    else:
        assert response.json() == {"detail": detail}
    assert secret not in response.text
    if headers:
        assert headers["Authorization"].removeprefix("Bearer ") not in response.text


def test_runtime_routes_distinct_roles_and_keyed_embeddings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings.AUTH, "USE_AUTH", False)
    monkeypatch.setattr(settings.LLM, "OPENAI_API_KEY", "synthetic-embedding-key")
    monkeypatch.setattr(
        settings.EMBEDDING, "MODEL_CONFIG", ConfiguredEmbeddingModelSettings()
    )

    def configure(target: object, field: str, role: str) -> None:
        config = ConfiguredModelSettings(transport="openai", model=f"codex/{role}")
        monkeypatch.setattr(target, field, config)

    assert set(settings.DIALECTIC.LEVELS) == {"minimal", "low", "medium", "high", "max"}
    for level, level_settings in settings.DIALECTIC.LEVELS.items():
        configure(level_settings, "MODEL_CONFIG", f"dialectic.{level}")
    configure(settings.DERIVER, "MODEL_CONFIG", "deriver")
    configure(settings.SUMMARY, "MODEL_CONFIG", "summary")
    configure(settings.DREAM, "DEDUCTION_MODEL_CONFIG", "dream.deduction")
    configure(settings.DREAM, "INDUCTION_MODEL_CONFIG", "dream.induction")

    roles = {
        f"dialectic.{level}": _get_dialectic_level_model_config(level)
        for level in settings.DIALECTIC.LEVELS
    } | {
        "deriver": _get_deriver_model_config(),
        "summary": _get_summary_model_config(),
        "dream.deduction": DeductionSpecialist().get_model_config(),
        "dream.induction": InductionSpecialist().get_model_config(),
    }
    client = _runtime_client()
    models = client.get("/v3/runtime/llm").json()["models"]
    assert models.keys() == roles.keys()
    for role, configured in roles.items():
        assert models[role]["model"] == configured.model == role
        assert models[role]["auth_mechanism"] == "codex_oauth"
        assert models[role]["fallback"] is None

    response = client.get("/v3/runtime/auth")
    auth = response.json()
    assert auth["llm_source"] == "dialectic.low"
    assert auth["llm"] == models["dialectic.low"]
    embedding = resolve_embedding_model_config(settings.EMBEDDING.MODEL_CONFIG)
    assert embedding.api_key == "synthetic-embedding-key"
    assert auth["embeddings"]["model"] == embedding.model
    assert auth["embeddings"]["auth_mechanism"] == "api_key"
    assert embedding.api_key not in response.text
