import pytest
from unittest.mock import AsyncMock, MagicMock, patch
import anthropic
from src.llm_client import LLMClient


@pytest.fixture
def mock_anthropic():
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.content = [MagicMock(text='{"name": "test"}')]
    mock_response.usage.input_tokens = 100
    mock_response.usage.output_tokens = 50
    mock_response.model = "claude-sonnet-4-20250514"
    mock_client.messages.create = AsyncMock(return_value=mock_response)
    return mock_client


async def test_llm_client_call_returns_text(mock_anthropic):
    with patch("src.llm_client.AsyncAnthropic", return_value=mock_anthropic):
        client = LLMClient(api_key="test-key", model="claude-sonnet-4-20250514")
        result = await client.call(
            system_prompt="You are a helpful assistant.",
            user_prompt="Hello",
        )
        assert result.text == '{"name": "test"}'
        assert result.input_tokens == 100
        assert result.output_tokens == 50
        assert result.model == "claude-sonnet-4-20250514"


async def test_llm_client_call_passes_correct_params(mock_anthropic):
    with patch("src.llm_client.AsyncAnthropic", return_value=mock_anthropic):
        client = LLMClient(api_key="test-key", model="claude-sonnet-4-20250514")
        await client.call(
            system_prompt="System",
            user_prompt="User",
            max_tokens=2000,
        )
        mock_anthropic.messages.create.assert_called_once_with(
            model="claude-sonnet-4-20250514",
            max_tokens=2000,
            system="System",
            messages=[{"role": "user", "content": "User"}],
        )


async def test_llm_client_default_max_tokens(mock_anthropic):
    with patch("src.llm_client.AsyncAnthropic", return_value=mock_anthropic):
        client = LLMClient(api_key="test-key", model="claude-sonnet-4-20250514")
        await client.call(system_prompt="System", user_prompt="User")
        mock_anthropic.messages.create.assert_called_once_with(
            model="claude-sonnet-4-20250514",
            max_tokens=4096,
            system="System",
            messages=[{"role": "user", "content": "User"}],
        )


async def test_llm_client_raises_on_empty_content():
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.content = []
    mock_client.messages.create = AsyncMock(return_value=mock_response)
    with patch("src.llm_client.AsyncAnthropic", return_value=mock_client):
        client = LLMClient(api_key="test-key", model="claude-sonnet-4-20250514")
        with pytest.raises(RuntimeError, match="empty content"):
            await client.call(system_prompt="System", user_prompt="User")


async def test_llm_client_raises_on_api_error():
    mock_client = MagicMock()
    mock_client.messages.create = AsyncMock(
        side_effect=anthropic.APIConnectionError(request=MagicMock())
    )
    with patch("src.llm_client.AsyncAnthropic", return_value=mock_client):
        client = LLMClient(api_key="test-key", model="claude-sonnet-4-20250514")
        with pytest.raises(RuntimeError, match="LLM API call failed"):
            await client.call(system_prompt="System", user_prompt="User")
