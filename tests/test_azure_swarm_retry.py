import sys
from pathlib import Path
import pytest
from unittest.mock import MagicMock, patch
from types import SimpleNamespace
import openai

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.swarm.azure_swarm_adapter import AzureSwarmClient


def test_retry_on_rate_limit_error() -> None:
    # Mock chat_model
    chat_model = MagicMock()
    
    # We want it to raise RateLimitError twice, and then return a success AIMessage
    # Create mock response message
    success_response = MagicMock()
    success_response.content = "Success"
    success_response.tool_calls = []
    success_response.usage_metadata = {}
    success_response.response_metadata = {}

    rate_limit_err = openai.RateLimitError(
        message="Rate limit exceeded",
        response=MagicMock(status_code=429),
        body={}
    )
    
    # Side effect: exception, exception, success response
    chat_model.invoke.side_effect = [
        rate_limit_err,
        rate_limit_err,
        success_response
    ]

    client = AzureSwarmClient(chat_model=chat_model)
    
    # Mock time.sleep to avoid waiting during test execution
    with patch("time.sleep") as mock_sleep:
        res = client.chat.completions.create(
            model="Innovation-gpt4o-mini",
            messages=[{"role": "user", "content": "hello"}]
        )
        
        # Verify the success result
        assert res.choices[0].message.content == "Success"
        # Assert sleep was called exactly 2 times
        assert mock_sleep.call_count == 2
        # Assert chat_model.invoke was called exactly 3 times
        assert chat_model.invoke.call_count == 3


def test_retry_exhausted_raises_rate_limit_error() -> None:
    chat_model = MagicMock()
    
    rate_limit_err = openai.RateLimitError(
        message="Rate limit exceeded",
        response=MagicMock(status_code=429),
        body={}
    )
    
    # 8 rate limit errors (since max_retries = 7, total attempts = 8)
    chat_model.invoke.side_effect = [rate_limit_err] * 8

    client = AzureSwarmClient(chat_model=chat_model)
    
    with patch("time.sleep") as mock_sleep:
        with pytest.raises(openai.RateLimitError):
            client.chat.completions.create(
                model="Innovation-gpt4o-mini",
                messages=[{"role": "user", "content": "hello"}]
            )
        
        # Should attempt 8 times total (1 initial + 7 retries)
        assert chat_model.invoke.call_count == 8
        # Should sleep 7 times
        assert mock_sleep.call_count == 7
