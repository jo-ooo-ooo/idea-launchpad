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
            "severity": "high",
            "frequency": "common",
            "existing_solutions": "Wait for fan translations or use machine translation",
            "source_description": "Reddit r/manhwa",
            "source_url": "https://reddit.com/r/manhwa/abc",
            "source_count": 4,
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
        "tam_source": "Statista Digital Comics Market Report, January 2025",
        "sam": "$3B English-speaking manga/manhwa segment",
        "sam_methodology": "TAM $15B × 20% English-speaking readership share (estimated from MAL user demographics)",
        "som": "$150M US K-comics readers willing to pay for tools",
        "som_methodology": "SAM $3B × 5% tool-user conversion based on comparable translation tool adoption",
        "target_geography": "United States",
        "confidence_note": "TAM is sourced from Statista; SAM and SOM are estimated",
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
    "unit_economics": {
        "benchmark_cac": "$3-8 for comic/reading apps (Adjust 2024)",
        "benchmark_conversion_rate": "3-7% for freemium reading apps",
        "benchmark_retention": "D1: 35%, D7: 15%, D30: 8% for reading apps",
        "benchmark_arpu": "$5-10/month for reading subscription apps",
        "pricing_analysis": "Webtoon charges $4.99/mo; market supports $5-10/mo range",
        "confidence_note": "Benchmarks from reading/comic apps; translation tool specific data not available",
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
    output, input_tokens, output_tokens, search_count = await agent.research(
        clarified_idea="Screenshot-based Korean comic translation tool for English readers",
        search_keywords={
            "user_complaints": ["manhwa translation site:reddit.com"],
            "gap_evidence": ["K-comics user complaints"],
        },
    )
    assert isinstance(output, MarketResearchOutput)
    assert len(output.user_pain_points) > 0
    assert input_tokens == 800
    assert output_tokens == 600
    assert search_count == 2  # 1 user_complaints keyword + 1 gap_evidence keyword


async def test_market_agent_handles_invalid_llm_response(mock_search_client):
    bad_llm = MagicMock()
    bad_llm.call = AsyncMock(return_value=LLMResponse(
        text="not json",
        input_tokens=100,
        output_tokens=50,
        model="claude-sonnet-4-20250514",
    ))
    agent = MarketAgent(llm_client=bad_llm, search_client=mock_search_client)
    output, input_tokens, output_tokens, search_count = await agent.research(
        clarified_idea="Test idea",
        search_keywords={"user_complaints": ["test"], "gap_evidence": []},
    )
    assert output is None
    assert input_tokens == 100
    assert output_tokens == 50
    assert search_count == 1  # 1 keyword in user_complaints, 0 in gap_evidence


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
    result, _, _, _ = await agent.research(
        clarified_idea="Test idea",
        search_keywords={"user_complaints": ["test keyword"]},
    )
    assert result is None
    log_path = tmp_path / "logs" / "test.jsonl"
    entries = [json.loads(line) for line in log_path.read_text().strip().split("\n")]
    assert entries[0]["type"] == "error"
    assert entries[0]["agent_name"] == "market"
