import json
import pytest
from unittest.mock import AsyncMock, MagicMock
from src.agents.market import MarketAgent
from src.llm_client import LLMResponse
from src.search import SearchResult
from src.models import GapEvidenceOutput
from src.prompts.market import SYSTEM_PROMPT as MARKET_SYSTEM
from src.prompts.competitor import SYSTEM_PROMPT, USER_PROMPT_TEMPLATE
from src.prompts.research_plan import SYSTEM_PROMPT as PLAN_SYSTEM, USER_PROMPT_TEMPLATE as PLAN_USER


def make_search_result(url="https://example.com", title="Test", content="content", score=0.9):
    return SearchResult(url=url, title=title, content=content, score=score)


GAP_EVIDENCE_RESPONSE = json.dumps({
    "user_pain_points": [
        {
            "pain_point": "No offline mode",
            "severity": "high",
            "frequency": "common",
            "existing_solutions": "None found",
            "source_description": "App Store reviews",
            "source_url": "https://apps.apple.com/test",
            "source_count": 8,
        }
    ],
    "source_urls": ["https://apps.apple.com/test"],
})


@pytest.mark.asyncio
async def test_market_agent_returns_gap_evidence_output():
    llm = MagicMock()
    llm.call = AsyncMock(return_value=LLMResponse(
        text=GAP_EVIDENCE_RESPONSE,
        model="claude-test",
        input_tokens=100,
        output_tokens=50,
    ))
    search = MagicMock()
    search.search = AsyncMock(return_value=[make_search_result()])
    search.fetch_page = AsyncMock(return_value="page content")

    agent = MarketAgent(llm_client=llm, search_client=search)
    result = await agent.research(
        clarified_idea="A tool to validate side project ideas",
        search_keywords={
            "user_complaints": ["validate idea site:reddit.com"],
            "gap_evidence": ["idea validation frustrations"],
        },
    )

    assert isinstance(result, GapEvidenceOutput)
    assert len(result.user_pain_points) == 1
    assert result.user_pain_points[0].pain_point == "No offline mode"


@pytest.mark.asyncio
async def test_market_agent_returns_none_on_parse_error():
    llm = MagicMock()
    llm.call = AsyncMock(return_value=LLMResponse(
        text="not valid json",
        model="claude-test",
        input_tokens=100,
        output_tokens=10,
    ))
    search = MagicMock()
    search.search = AsyncMock(return_value=[])
    search.fetch_page = AsyncMock(return_value=None)

    agent = MarketAgent(llm_client=llm, search_client=search)
    result = await agent.research(
        clarified_idea="test",
        search_keywords={"user_complaints": ["test"], "gap_evidence": []},
    )
    assert result is None


def test_market_system_prompt_is_gap_focused():
    assert "gap" in MARKET_SYSTEM.lower()
    assert "market sizing" not in MARKET_SYSTEM.lower()
    assert "regulatory" not in MARKET_SYSTEM.lower()


def test_competitor_prompt_contains_solution_completeness_note():
    assert "solution_completeness_note" in USER_PROMPT_TEMPLATE


def test_competitor_prompt_does_not_contain_use_case_fit():
    assert "use_case_fit" not in USER_PROMPT_TEMPLATE
    assert "use_case_fit" not in SYSTEM_PROMPT


def test_competitor_system_prompt_mentions_solution_completeness():
    assert "solution completeness" in SYSTEM_PROMPT.lower()


def test_research_plan_prompt_has_user_complaints_category():
    assert "user_complaints" in PLAN_USER


def test_research_plan_prompt_has_gap_evidence_category():
    assert "gap_evidence" in PLAN_USER


def test_research_plan_prompt_no_market_sizing():
    assert "market_sizing" not in PLAN_USER
    assert "market_sizing" not in PLAN_SYSTEM


def test_research_plan_prompt_no_research_scope():
    assert "research_scope" not in PLAN_USER


def test_research_plan_prompt_no_intake_context():
    assert "intake_context" not in PLAN_USER
