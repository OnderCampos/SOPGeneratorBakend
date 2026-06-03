import os
from pathlib import Path
import sys

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("AZURE_OPENAI_API_KEY", "test-key")
os.environ.setdefault("AZURE_OPENAI_ENDPOINT", "https://example.openai.azure.com/")
os.environ.setdefault("AZURE_DEPLOYMENT", "test-deployment")
os.environ.setdefault("API_VERSION", "2024-10-21")

from app.core.config import get_settings
from app.main import create_app


def test_preflight_request_is_accepted_for_allowed_origin(monkeypatch) -> None:
    origin = "https://happy-bay-00652b30f.7.azurestaticapps.net"
    monkeypatch.setenv("CORS_ALLOWED_ORIGINS", origin)
    get_settings.cache_clear()

    client = TestClient(create_app())
    response = client.options(
        "/api/v1/sops/generate",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
        },
    )

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == origin
    assert "POST" in response.headers["access-control-allow-methods"]

    get_settings.cache_clear()
