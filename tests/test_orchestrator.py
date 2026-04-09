import json
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from src.orchestrator import Orchestrator
from src.llm_client import LLMResponse


@pytest.fixture
def mock_deps(tmp_path):
    """Create all mocked dependencies for the orchestrator."""
    llm = MagicMock()
    search = MagicMock()
    checkpoint_mgr = MagicMock()
    logger = MagicMock()

    checkpoint_mgr.create_session.return_value = "test-session-id"
    checkpoint_mgr.save_checkpoint = MagicMock()
    checkpoint_mgr.load_session.return_value = None

    return {
        "llm_client": llm,
        "search_client": search,
        "checkpoint_mgr": checkpoint_mgr,
        "logger": logger,
    }


async def test_clarify_idea_clear(mock_deps):
    mock_deps["llm_client"].call = AsyncMock(return_value=LLMResponse(
        text=json.dumps({
            "is_clear": True,
            "interpretations": [],
            "reasoning": "The idea is specific enough",
        }),
        input_tokens=200,
        output_tokens=100,
        model="claude-sonnet-4-20250514",
    ))

    orch = Orchestrator(**mock_deps)
    result = await orch.clarify_idea("A Slack bot that summarizes threads")
    assert result["is_clear"] is True


async def test_clarify_idea_ambiguous(mock_deps):
    mock_deps["llm_client"].call = AsyncMock(return_value=LLMResponse(
        text=json.dumps({
            "is_clear": False,
            "interpretations": [
                {"label": "Translation tool", "description": "A tool that translates comics"},
                {"label": "Reading app", "description": "An app for reading comics"},
            ],
            "reasoning": "Ambiguous — could be translation or reading",
        }),
        input_tokens=200,
        output_tokens=150,
        model="claude-sonnet-4-20250514",
    ))

    orch = Orchestrator(**mock_deps)
    result = await orch.clarify_idea("Screenshot reading for K-comics")
    assert result["is_clear"] is False
    assert len(result["interpretations"]) == 2


async def test_generate_research_plan(mock_deps):
    mock_deps["llm_client"].call = AsyncMock(return_value=LLMResponse(
        text=json.dumps({
            "competitors": [
                {"name": "Webtoon", "category": "direct", "why_included": "Largest platform"},
            ],
            "search_keywords": {
                "market_trends": ["K-comics market"],
                "user_pain_points": ["manhwa translation reddit"],
                "market_sizing": ["digital comics market size"],
                "regulatory": ["comic copyright"],
            },
            "research_scope": {
                "geography": "United States",
                "segments_to_explore": ["power readers"],
                "regulatory_areas": ["copyright"],
                "time_horizon": "2023-2026",
            },
        }),
        input_tokens=300,
        output_tokens=200,
        model="claude-sonnet-4-20250514",
    ))

    orch = Orchestrator(**mock_deps)
    plan = await orch.generate_research_plan("K-comics translation tool")
    assert len(plan["competitors"]) == 1
    assert plan["competitors"][0]["name"] == "Webtoon"


async def test_orchestrator_logs_error_on_bad_clarification(mock_deps):
    mock_deps["llm_client"].call = AsyncMock(return_value=LLMResponse(
        text="not valid json",
        input_tokens=100,
        output_tokens=50,
        model="claude-sonnet-4-20250514",
    ))
    orch = Orchestrator(**mock_deps)
    with pytest.raises(RuntimeError, match="not valid JSON"):
        await orch.clarify_idea("Some idea")
    mock_deps["logger"].log_error.assert_called_once()
