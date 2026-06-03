import asyncio
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.api.routes.sop import _await_with_optional_timeout
from app.core.config import Settings


def _settings(**overrides) -> Settings:
    values = {
        "AZURE_OPENAI_API_KEY": "test-key",
        "AZURE_OPENAI_ENDPOINT": "https://example.openai.azure.com",
        "AZURE_DEPLOYMENT": "test-deployment",
        "API_VERSION": "2024-02-15-preview",
    }
    values.update(overrides)
    return Settings.model_validate(values)


def test_zero_generation_timeout_disables_stage_timeouts() -> None:
    settings = _settings(SOP_GENERATION_TIMEOUT_SECONDS=0)

    assert settings.sop_analysis_timeout_seconds is None
    assert settings.sop_document_timeout_seconds is None


def test_zero_stage_override_disables_only_that_stage() -> None:
    settings = _settings(
        SOP_GENERATION_TIMEOUT_SECONDS=300,
        SOP_ANALYSIS_TIMEOUT_SECONDS=0,
    )

    assert settings.sop_analysis_timeout_seconds is None
    assert settings.sop_document_timeout_seconds == 480


def test_await_with_optional_timeout_waits_without_deadline() -> None:
    result = asyncio.run(
        _await_with_optional_timeout(asyncio.sleep(0.01, result="done"), None)
    )

    assert result == "done"


def test_await_with_optional_timeout_honors_deadline() -> None:
    with pytest.raises(asyncio.TimeoutError):
        asyncio.run(
            _await_with_optional_timeout(asyncio.sleep(0.05, result="late"), 0.01)
        )
