import os
import pytest
from unittest.mock import patch


def test_config_loads_api_keys():
    with patch.dict(os.environ, {
        "ANTHROPIC_API_KEY": "test-anthropic-key",
        "TAVILY_API_KEY": "test-tavily-key",
    }):
        # Re-import to pick up patched env
        from src.config import Config
        config = Config()
        assert config.anthropic_api_key == "test-anthropic-key"
        assert config.tavily_api_key == "test-tavily-key"


def test_config_missing_key_raises():
    with patch.dict(os.environ, {}, clear=True):
        from src.config import Config
        with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
            Config()


def test_config_default_model():
    with patch.dict(os.environ, {
        "ANTHROPIC_API_KEY": "test",
        "TAVILY_API_KEY": "test",
    }):
        from src.config import Config
        config = Config()
        assert config.default_model == "claude-sonnet-4-20250514"
