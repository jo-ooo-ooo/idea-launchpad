import json
import pytest
from unittest.mock import AsyncMock, MagicMock
from src.agents.competitor import CompetitorAgent
from src.models import CompetitorResearchOutput, CompetitorEntry
from src.llm_client import LLMResponse
from src.search import SearchResult
from src.logger import RunLogger


MOCK_COMPETITOR_JSON = json.dumps({
    "name": "Webtoon",
    "category": "direct",
    "description": "Digital comics platform with translated Korean content",
    "monetization_model": "Freemium with daily pass and coin system",
    "key_features": ["Daily free episodes", "Coin unlocks", "Community comments"],
    "main_user_flow": "Browse → read free daily → unlock with coins",
    "app_store_rating": {"score": 4.6, "review_count": 500000},
    "user_pain_points_satisfied": ["Large catalog", "Free daily access"],
    "user_pain_points_unsatisfied": ["Translation delays", "Coin prices too high"],
    "estimated_users": "82M+ monthly active users",
    "pricing_tiers": [
        {"tier": "Free", "price": "$0", "key_features": "Daily free episodes with ads"},
        {"tier": "Daily Pass+", "price": "$4.99/mo", "key_features": "Skip daily wait, no ads"},
    ],
    "solution_completeness_note": "Moderate completeness — large catalog but no user-upload or translation tools; users report missing reading-progress sync",
    "source_urls": ["https://example.com/webtoon-review"],
})


@pytest.fixture
def mock_search_client():
    client = MagicMock()
    client.search = AsyncMock(return_value=[
        SearchResult(
            title="Webtoon Review",
            url="https://example.com/webtoon-review",
            content="Webtoon is a digital comics platform...",
            score=0.9,
        ),
    ])
    client.fetch_page = AsyncMock(return_value="Detailed Webtoon content here...")
    return client


@pytest.fixture
def mock_llm_client():
    client = MagicMock()
    client.call = AsyncMock(return_value=LLMResponse(
        text=MOCK_COMPETITOR_JSON,
        input_tokens=500,
        output_tokens=300,
        model="claude-sonnet-4-20250514",
    ))
    return client


async def test_competitor_agent_researches_single(mock_search_client, mock_llm_client):
    agent = CompetitorAgent(llm_client=mock_llm_client, search_client=mock_search_client)
    entry, input_tokens, output_tokens, search_count = await agent.research_competitor(
        name="Webtoon", category="direct", idea_context="Screenshot reading tool for K-comics",
    )
    assert entry.name == "Webtoon"
    assert entry.category == "direct"
    assert len(entry.source_urls) > 0
    assert input_tokens == 500
    assert output_tokens == 300
    assert search_count == 4


async def test_competitor_agent_research_all(mock_search_client, mock_llm_client):
    agent = CompetitorAgent(llm_client=mock_llm_client, search_client=mock_search_client)
    output, total_input, total_output, total_searches = await agent.research_all(
        competitors=[{"name": "Webtoon", "category": "direct"}],
        idea_context="Screenshot reading tool for K-comics",
    )
    assert isinstance(output, CompetitorResearchOutput)
    assert len(output.competitors) == 1
    assert total_input == 500
    assert total_output == 300
    assert total_searches == 4


async def test_competitor_agent_handles_invalid_llm_response(mock_search_client):
    bad_llm = MagicMock()
    bad_llm.call = AsyncMock(return_value=LLMResponse(
        text="not valid json at all", input_tokens=100, output_tokens=50,
        model="claude-sonnet-4-20250514",
    ))
    agent = CompetitorAgent(llm_client=bad_llm, search_client=mock_search_client)
    entry, input_tokens, output_tokens, search_count = await agent.research_competitor(
        name="Webtoon", category="direct", idea_context="Test",
    )
    assert entry is None
    assert input_tokens == 100
    assert output_tokens == 50
    assert search_count == 4


async def test_competitor_agent_logs_error_on_invalid_response(mock_search_client, tmp_path):
    bad_llm = MagicMock()
    bad_llm.call = AsyncMock(return_value=LLMResponse(
        text="not valid json at all", input_tokens=100, output_tokens=50,
        model="claude-sonnet-4-20250514",
    ))
    logger = RunLogger(log_dir=str(tmp_path / "logs"), session_id="test")
    agent = CompetitorAgent(llm_client=bad_llm, search_client=mock_search_client, logger=logger)
    entry, _, _, _ = await agent.research_competitor(
        name="Webtoon", category="direct", idea_context="Test",
    )
    assert entry is None
    log_path = tmp_path / "logs" / "test.jsonl"
    entries = [json.loads(line) for line in log_path.read_text().strip().split("\n")]
    assert entries[0]["type"] == "error"
    assert entries[0]["agent_name"] == "competitor"
    assert "not valid json" in entries[0]["raw_response"]


async def test_competitor_agent_sends_pricing_query(mock_search_client, mock_llm_client):
    agent = CompetitorAgent(
        llm_client=mock_llm_client,
        search_client=mock_search_client,
    )
    await agent.research_competitor(
        name="Babbel",
        category="direct",
        idea_context="German language app",
    )
    # Should have 4 search calls: 3 original + 1 pricing query
    assert mock_search_client.search.call_count == 4
    # The 4th call should be the pricing query
    fourth_call_query = mock_search_client.search.call_args_list[3][0][0]
    assert "pricing" in fourth_call_query.lower()
    assert "Babbel" in fourth_call_query
