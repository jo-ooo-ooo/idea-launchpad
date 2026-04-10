import json
import pytest
from unittest.mock import AsyncMock, MagicMock
from src.agents.market import MarketAgent
from src.models import MarketResearchOutput
from src.llm_client import LLMResponse
from src.search import SearchResult
from src.logger import RunLogger


MOCK_MARKET_JSON = json.dumps({
    "user_pain_points": [
        {
            "pain_point": "Can't read untranslated Korean comics",
            "source_description": "Reddit r/manhwa",
            "source_url": "https://reddit.com/r/manhwa/abc",
        }
    ],
    "market_context": {
        "technology_shifts": ["OCR + LLM translation rapidly improving"],
        "regulatory_changes": [],
        "cultural_behavioral_trends": ["K-content global popularity surge"],
        "platform_ecosystem_changes": ["Webtoon expanding catalog"],
        "macro_conditions": [],
    },
    "market_sizing": {
        "tam": "$15B global digital comics market (Statista 2025)",
        "sam": "$3B English-speaking manga/manhwa segment",
        "som": "$150M US K-comics readers",
        "target_geography": "United States",
    },
    "user_segments": [
        {
            "segment_name": "Power readers",
            "description": "Read 10+ series weekly",
            "estimated_relative_size": "small",
            "primary_pain_point": "Not enough translated content",
            "distinguishing_behavior": "Use multiple platforms",
        }
    ],
    "regulatory_landscape": {
        "key_regulations": ["DMCA"],
        "risks": ["Copyright claims"],
        "uncertainty_flags": ["AI translation legal status"],
    },
    "source_urls": ["https://reddit.com/r/manhwa/abc"],
})


@pytest.fixture
def mock_search_client():
    client = MagicMock()
    client.search = AsyncMock(return_value=[
        SearchResult(title="Test", url="https://example.com", content="Market data...", score=0.9),
    ])
    client.fetch_page = AsyncMock(return_value="Page content...")
    return client


@pytest.fixture
def mock_llm_client():
    client = MagicMock()
    client.call = AsyncMock(return_value=LLMResponse(
        text=MOCK_MARKET_JSON,
        input_tokens=800,
        output_tokens=600,
        model="claude-sonnet-4-20250514",
    ))
    return client


async def test_market_agent_research(mock_search_client, mock_llm_client):
    agent = MarketAgent(llm_client=mock_llm_client, search_client=mock_search_client)
    output = await agent.research(
        clarified_idea="Screenshot-based Korean comic translation tool for English readers",
        search_keywords={
            "market_trends": ["K-comics market size"],
            "user_pain_points": ["manhwa translation site:reddit.com"],
            "market_sizing": ["digital comics market size"],
            "regulatory": ["comic translation copyright"],
        },
        research_scope={
            "geography": "United States",
            "segments_to_explore": ["power readers", "casual readers"],
            "regulatory_areas": ["copyright"],
            "time_horizon": "2023-2026",
        },
    )
    assert isinstance(output, MarketResearchOutput)
    assert len(output.user_pain_points) > 0
    assert len(output.user_segments) > 0


async def test_market_agent_handles_invalid_llm_response(mock_search_client):
    bad_llm = MagicMock()
    bad_llm.call = AsyncMock(return_value=LLMResponse(
        text="not json",
        input_tokens=100,
        output_tokens=50,
        model="claude-sonnet-4-20250514",
    ))
    agent = MarketAgent(llm_client=bad_llm, search_client=mock_search_client)
    output = await agent.research(
        clarified_idea="Test idea",
        search_keywords={"market_trends": ["test"], "user_pain_points": [], "market_sizing": [], "regulatory": []},
        research_scope={"geography": "US", "segments_to_explore": [], "regulatory_areas": [], "time_horizon": "2025"},
    )
    assert output is None


async def test_market_agent_logs_error_on_invalid_response(tmp_path):
    bad_llm = MagicMock()
    bad_llm.call = AsyncMock(return_value=LLMResponse(
        text="not valid json",
        input_tokens=100,
        output_tokens=50,
        model="claude-sonnet-4-20250514",
    ))
    mock_search = MagicMock()
    mock_search.search = AsyncMock(return_value=[])
    mock_search.fetch_page = AsyncMock(return_value="")
    logger = RunLogger(log_dir=str(tmp_path / "logs"), session_id="test")
    agent = MarketAgent(llm_client=bad_llm, search_client=mock_search, logger=logger)
    result = await agent.research(
        clarified_idea="Test idea",
        search_keywords={"market_trends": ["test keyword"]},
        research_scope={"geography": "US", "segments_to_explore": [], "regulatory_areas": [], "time_horizon": "2024"},
    )
    assert result is None
    log_path = tmp_path / "logs" / "test.jsonl"
    entries = [json.loads(line) for line in log_path.read_text().strip().split("\n")]
    assert entries[0]["type"] == "error"
    assert entries[0]["agent_name"] == "market"


async def test_research_with_segment_focus(mock_search_client):
    llm = MagicMock()
    llm.call = AsyncMock(return_value=LLMResponse(
        text=MOCK_MARKET_JSON,
        input_tokens=1000,
        output_tokens=500,
        model="claude-sonnet-4-20250514",
    ))
    agent = MarketAgent(llm_client=llm, search_client=mock_search_client)
    result = await agent.research(
        clarified_idea="German language app",
        search_keywords={"market_trends": ["language learning market"]},
        research_scope={"geography": "Germany", "segments_to_explore": ["corporate"], "regulatory_areas": [], "time_horizon": "2024-2026"},
        segment_focus="Corporate/Business Professionals",
        focus_questions=["What are corporate German learners' specific needs?"],
    )
    assert result is not None
    assert isinstance(result, MarketResearchOutput)
    # Verify the segment focus was included in the prompt sent to the LLM
    call_args = llm.call.call_args
    user_prompt = call_args.kwargs.get("user_prompt") or (call_args.args[1] if call_args.args else None)
    assert user_prompt is not None
    assert "Corporate/Business Professionals" in user_prompt
    assert "What are corporate German learners" in user_prompt


async def test_research_with_segment_focus_no_questions(mock_search_client):
    llm = MagicMock()
    llm.call = AsyncMock(return_value=LLMResponse(
        text=MOCK_MARKET_JSON,
        input_tokens=1000,
        output_tokens=500,
        model="claude-sonnet-4-20250514",
    ))
    agent = MarketAgent(llm_client=llm, search_client=mock_search_client)
    result = await agent.research(
        clarified_idea="German language app",
        search_keywords={"market_trends": ["language learning market"]},
        research_scope={"geography": "Germany", "segments_to_explore": ["corporate"], "regulatory_areas": [], "time_horizon": "2024-2026"},
        segment_focus="Corporate/Business Professionals",
    )
    assert result is not None
    assert isinstance(result, MarketResearchOutput)
    call_args = llm.call.call_args
    user_prompt = call_args.kwargs["user_prompt"]
    assert "Corporate/Business Professionals" in user_prompt
    # focus_questions not set — should NOT appear
    assert "Key questions to answer" not in user_prompt
