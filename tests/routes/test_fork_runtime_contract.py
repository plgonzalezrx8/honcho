"""Public routes used by clients of the self-hosted fork."""

from src.main import app


def test_fork_runtime_operations_survive_sync() -> None:
    paths = app.openapi()["paths"]
    expected = {f"/v3/runtime/{name}" for name in ("llm", "embeddings", "auth")}
    missing = sorted(path for path in expected if "get" not in paths.get(path, {}))
    assert not missing, f"missing runtime GET operations: {missing}"
    for path in sorted(expected):
        assert "200" in paths[path]["get"]["responses"], path
