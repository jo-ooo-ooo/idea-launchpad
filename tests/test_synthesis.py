import json
import pytest
from unittest.mock import AsyncMock, MagicMock
from src.agents.synthesis import SynthesisAgent
from src.models import (
    CompetitorResearchOutput,
    CompetitorEntry,
    MarketResearchOutput,
    UserPainPoint,
    MarketContext,
    MarketSizing,
    UserSegment,
    RegulatoryLandscape,
    SynthesisOutput,
    Recommendation,
    PricingTier,
    UnitEconomics,
)
from src.llm_client import LLMResponse
from src.logger import RunLogger
from src.search import SearchResult


MOCK_SYNTHESIS_JSON = json.dumps({
    "executive_summary": "Strong opportunity in K-comics translation. Large growing market with clear unmet need and low direct competition. Key risk is copyright enforcement.",
    "opportunity_scores": [
        {
            "dimension_name": "Market size",
            "evidence": "TAM $15B from Statista, SAM $3B",
            "reasoning": "Large addressable market with growth",
            "score": 4,
            "confidence": "high",
            "data_gaps": [],
        },
        {
            "dimension_name": "Market growth",
            "evidence": "K-content growing 25% YoY",
            "reasoning": "Strong growth trajectory",
            "score": 5,
            "confidence": "medium",
            "data_gaps": ["No primary growth data"],
        },
        {
            "dimension_name": "Competition intensity",
            "evidence": "Webtoon dominates, few translation tools",
            "reasoning": "Low direct competition for translation",
            "score": 4,
            "confidence": "high",
            "data_gaps": [],
        },
        {
            "dimension_name": "Unmet pain points (opportunity gap)",
            "evidence": "Reddit users complain about translation quality",
            "reasoning": "Clear unmet need",
            "score": 4,
            "confidence": "medium",
            "data_gaps": ["Limited to Reddit data"],
        },
        {
            "dimension_name": "Unit economics viability",
            "evidence": "Comparable reading apps see 3-7% conversion, $5-10 ARPU",
            "reasoning": "Unit economics appear viable at $7/mo price point",
            "score": 3,
            "confidence": "low",
            "data_gaps": ["No exact translation tool benchmarks"],
        },
        {
            "dimension_name": "Market timing (why now)",
            "evidence": "OCR + LLM improving, K-content surging",
            "reasoning": "Technology and culture converging",
            "score": 5,
            "confidence": "high",
            "data_gaps": [],
        },
    ],
    "competitive_landscape": {
        "positioning_summary": "White space in real-time screenshot translation",
        "competitive_density": "sparse",
        "key_differentiator_needed": "Speed and accuracy of OCR-based translation",
        "competitor_categories": [
            {
                "category": "Digital comics platforms",
                "names": ["Webtoon", "Tapas"],
                "threat_level": "medium",
                "summary": "Large platforms focused on licensed translations, not user tools",
            }
        ],
    },
    "pain_point_priorities": [
        {
            "pain_point": "Can't read untranslated Korean comics",
            "severity": "high",
            "gap_assessment": "No tools exist for real-time screenshot translation",
            "opportunity_size": "Core value proposition for power readers",
        }
    ],
    "segment_analysis": [
        {
            "segment_name": "Power readers",
            "size": "small",
            "willingness_to_pay": "high",
            "accessibility": "easy",
            "product_fit": "strong",
            "priority": "high",
            "rationale": "High WTP, reachable via Reddit/Discord, product directly solves pain",
            "kill_reason": None,
        }
    ],
    "key_risks": [
        {
            "risk": "Korean publishers enforce copyright on translated content",
            "likelihood": "medium",
            "impact": "high",
            "mitigation": "Partner with publishers; position as reading aid not piracy tool",
        }
    ],
    "insufficient_data_flags": ["Pricing sensitivity"],
    "recommendation": "go",
    "recommendation_narrative": "Strong market timing with clear unmet need",
})


@pytest.fixture
def sample_competitor_output():
    return CompetitorResearchOutput(competitors=[
        CompetitorEntry(
            name="Webtoon",
            category="direct",
            description="Digital comics platform",
            monetization_model="Freemium",
            key_features=["Daily free episodes"],
            main_user_flow="Browse → read → unlock",
            app_store_rating=None,
            user_pain_points_satisfied=["Large catalog"],
            user_pain_points_unsatisfied=["Translation delays"],
            estimated_users="82M+ MAU",
            pricing_tiers=[
                PricingTier(tier="Free", price="$0", key_features="Daily free episodes"),
                PricingTier(tier="Daily Pass+", price="$4.99/mo", key_features="Skip wait, no ads"),
            ],
            solution_completeness_note="Partially solves the problem — covers discovery but lacks gap analysis tools",
            source_urls=["https://example.com"],
        )
    ])


@pytest.fixture
def sample_market_output():
    return MarketResearchOutput(
        user_pain_points=[UserPainPoint(
            pain_point="Can't read untranslated comics",
            severity="high",
            frequency="common",
            existing_solutions="Wait for fan translations",
            source_description="Reddit",
            source_url="https://reddit.com/test",
            source_count=4,
        )],
        market_context=MarketContext(
            technology_shifts=["OCR improving"],
            regulatory_changes=[],
            cultural_behavioral_trends=["K-content growing"],
            platform_ecosystem_changes=[],
            macro_conditions=[],
        ),
        market_sizing=MarketSizing(
            tam="$15B",
            tam_source="Statista 2025",
            sam="$3B",
            sam_methodology="TAM × 20% English share",
            som="$150M",
            som_methodology="SAM × 5% capture",
            target_geography="US",
            confidence_note="TAM sourced, rest estimated",
        ),
        user_segments=[UserSegment(
            segment_name="Power readers",
            description="Read 10+ series",
            estimated_relative_size="small",
            primary_pain_point="Not enough content",
            distinguishing_behavior="Multi-platform",
        )],
        regulatory_landscape=RegulatoryLandscape(
            key_regulations=["DMCA"],
            risks=["Copyright"],
            uncertainty_flags=["AI translation"],
        ),
        unit_economics=UnitEconomics(
            benchmark_cac="$3-8",
            benchmark_conversion_rate="3-7%",
            benchmark_retention="D30: 8%",
            benchmark_arpu="$5-10/mo",
            pricing_analysis="Market supports $5-10/mo",
            confidence_note="Reading app benchmarks",
        ),
        source_urls=["https://reddit.com/test"],
    )


@pytest.fixture
def mock_llm_client():
    client = MagicMock()
    client.call = AsyncMock(return_value=LLMResponse(
        text=MOCK_SYNTHESIS_JSON,
        input_tokens=2000,
        output_tokens=1500,
        model="claude-sonnet-4-20250514",
    ))
    return client


async def test_synthesis_agent_produces_output(
    mock_llm_client, sample_competitor_output, sample_market_output
):
    agent = SynthesisAgent(llm_client=mock_llm_client)
    output, input_tokens, output_tokens = await agent.synthesize(
        clarified_idea="K-comics translation tool",
        competitor_output=sample_competitor_output,
        market_output=sample_market_output,
    )
    assert isinstance(output, SynthesisOutput)
    assert len(output.opportunity_scores) == 6
    assert output.recommendation == Recommendation.GO
    assert input_tokens == 2000
    assert output_tokens == 1500


async def test_synthesis_agent_handles_invalid_response(
    sample_competitor_output, sample_market_output
):
    bad_llm = MagicMock()
    bad_llm.call = AsyncMock(return_value=LLMResponse(
        text="not json", input_tokens=100, output_tokens=50, model="test",
    ))
    agent = SynthesisAgent(llm_client=bad_llm)
    output, input_tokens, output_tokens = await agent.synthesize(
        clarified_idea="Test",
        competitor_output=sample_competitor_output,
        market_output=sample_market_output,
    )
    assert output is None


async def test_synthesis_agent_logs_error_on_invalid_response(tmp_path):
    bad_llm = MagicMock()
    bad_llm.call = AsyncMock(return_value=LLMResponse(
        text="not valid json",
        input_tokens=100,
        output_tokens=50,
        model="claude-sonnet-4-20250514",
    ))
    logger = RunLogger(log_dir=str(tmp_path / "logs"), session_id="test")
    agent = SynthesisAgent(llm_client=bad_llm, logger=logger)
    result, _, _ = await agent.synthesize(
        clarified_idea="Test idea",
        competitor_output=CompetitorResearchOutput(competitors=[]),
        market_output=MarketResearchOutput(
            user_pain_points=[],
            market_context=MarketContext(
                technology_shifts=[],
                regulatory_changes=[],
                cultural_behavioral_trends=[],
                platform_ecosystem_changes=[],
                macro_conditions=[],
            ),
            market_sizing=MarketSizing(
                tam="$0",
                tam_source="N/A",
                sam="$0",
                sam_methodology="N/A",
                som="$0",
                som_methodology="N/A",
                target_geography="US",
                confidence_note="N/A",
            ),
            user_segments=[],
            regulatory_landscape=RegulatoryLandscape(
                key_regulations=[], risks=[], uncertainty_flags=[],
            ),
            unit_economics=UnitEconomics(
                benchmark_cac="N/A",
                benchmark_conversion_rate="N/A",
                benchmark_retention="N/A",
                benchmark_arpu="N/A",
                pricing_analysis="N/A",
                confidence_note="N/A",
            ),
            source_urls=[],
        ),
    )
    assert result is None
    log_path = tmp_path / "logs" / "test.jsonl"
    entries = [json.loads(line) for line in log_path.read_text().strip().split("\n")]
    assert entries[0]["type"] == "error"
    assert entries[0]["agent_name"] == "synthesis"


MOCK_ANSWER_JSON = json.dumps({
    "answer": "The corporate segment represents ~50% of revenue.",
    "needs_more_data": False,
    "search_queries": [],
})

MOCK_ANSWER_NEEDS_SEARCH_JSON = json.dumps({
    "answer": "Insufficient data available.",
    "needs_more_data": True,
    "search_queries": ["German language learning market size 2024", "Babbel revenue 2024"],
})

MOCK_ANSWER_WITH_SEARCH_JSON = json.dumps({
    "answer": "Based on additional research, the market is worth $2.5B.",
})


async def test_answer_question_returns_answer(sample_competitor_output, sample_market_output):
    llm = MagicMock()
    llm.call = AsyncMock(return_value=LLMResponse(
        text=MOCK_ANSWER_JSON,
        input_tokens=500,
        output_tokens=100,
        model="claude-sonnet-4-20250514",
    ))
    agent = SynthesisAgent(llm_client=llm)
    result = await agent.answer_question(
        question="Which segment is most valuable?",
        clarified_idea="German language app",
        competitor_output=sample_competitor_output,
        market_output=sample_market_output,
    )
    assert result["answer"] == "The corporate segment represents ~50% of revenue."
    assert result["needs_more_data"] is False
    assert result["search_queries"] == []
    assert result["input_tokens"] == 500
    assert result["output_tokens"] == 100


async def test_answer_question_needs_more_data(sample_competitor_output, sample_market_output):
    llm = MagicMock()
    llm.call = AsyncMock(return_value=LLMResponse(
        text=MOCK_ANSWER_NEEDS_SEARCH_JSON,
        input_tokens=500,
        output_tokens=100,
        model="claude-sonnet-4-20250514",
    ))
    agent = SynthesisAgent(llm_client=llm)
    result = await agent.answer_question(
        question="What is the exact market size?",
        clarified_idea="German language app",
        competitor_output=sample_competitor_output,
        market_output=sample_market_output,
    )
    assert result["needs_more_data"] is True
    assert len(result["search_queries"]) == 2


async def test_answer_with_search_returns_answer(sample_competitor_output, sample_market_output):
    llm = MagicMock()
    llm.call = AsyncMock(return_value=LLMResponse(
        text=MOCK_ANSWER_WITH_SEARCH_JSON,
        input_tokens=700,
        output_tokens=150,
        model="claude-sonnet-4-20250514",
    ))
    agent = SynthesisAgent(llm_client=llm)
    search_results = [
        SearchResult(title="Market report", url="https://example.com", content="Market is $2.5B", score=0.9)
    ]
    result = await agent.answer_with_search(
        question="What is the exact market size?",
        clarified_idea="German language app",
        competitor_output=sample_competitor_output,
        market_output=sample_market_output,
        search_results=search_results,
    )
    assert result["answer"] == "Based on additional research, the market is worth $2.5B."
    assert result["input_tokens"] == 700
    assert result["output_tokens"] == 150


async def test_synthesis_agent_passes_intake_context(mock_llm_client, sample_competitor_output, sample_market_output):
    agent = SynthesisAgent(llm_client=mock_llm_client)
    await agent.synthesize(
        clarified_idea="K-comics translation tool",
        competitor_output=sample_competitor_output,
        market_output=sample_market_output,
        intake_context="B2C only, mobile-first",
    )
    call_args = mock_llm_client.call.call_args
    assert "User-provided context:" in call_args.kwargs["user_prompt"]
    assert "B2C only" in call_args.kwargs["user_prompt"]


async def test_synthesis_agent_omits_intake_label_when_empty(mock_llm_client, sample_competitor_output, sample_market_output):
    agent = SynthesisAgent(llm_client=mock_llm_client)
    await agent.synthesize(
        clarified_idea="K-comics translation tool",
        competitor_output=sample_competitor_output,
        market_output=sample_market_output,
        intake_context="",
    )
    call_args = mock_llm_client.call.call_args
    assert "User-provided context:" not in call_args.kwargs["user_prompt"]
