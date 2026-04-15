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


from src.models import (
    CompetitorResearchOutput, CompetitorEntry, PricingTier,
    MarketResearchOutput, UserPainPoint, MarketContext, MarketSizing,
    UserSegment, RegulatoryLandscape, UnitEconomics, SynthesisOutput, DimensionScore,
    Recommendation, ConfidenceLevel,
)


@pytest.fixture
def sample_competitor_output():
    return CompetitorResearchOutput(competitors=[
        CompetitorEntry(
            name="Babbel",
            category="direct",
            description="Language app",
            monetization_model="Subscription",
            key_features=["German lessons"],
            main_user_flow="Browse → lesson → practice",
            app_store_rating=None,
            user_pain_points_satisfied=["Grammar"],
            user_pain_points_unsatisfied=["Speaking"],
            estimated_users="10M+ downloads",
            pricing_tiers=[],
            solution_completeness_note="Partially covers the use case — handles browsing but not research or synthesis",
            source_urls=["https://babbel.com"],
        )
    ])


@pytest.fixture
def sample_market_output():
    return MarketResearchOutput(
        user_pain_points=[UserPainPoint(
            pain_point="Hard to practice speaking",
            severity="high",
            frequency="common",
            existing_solutions="Expensive tutors or language exchange",
            source_description="Reddit",
            source_url="https://reddit.com/test",
            source_count=3,
        )],
        market_context=MarketContext(
            technology_shifts=[],
            regulatory_changes=[],
            cultural_behavioral_trends=[],
            platform_ecosystem_changes=[],
            macro_conditions=[],
        ),
        market_sizing=MarketSizing(
            tam="$5B",
            tam_source="HolonIQ 2025",
            sam="$500M",
            sam_methodology="TAM × 10% DACH share",
            som="$50M",
            som_methodology="SAM × 10% capture",
            target_geography="Germany",
            confidence_note="TAM sourced, rest estimated",
        ),
        user_segments=[UserSegment(
            segment_name="Corporate Professionals",
            description="Business users",
            estimated_relative_size="medium",
            primary_pain_point="Speaking skills",
            distinguishing_behavior="Commuters",
        )],
        regulatory_landscape=RegulatoryLandscape(
            key_regulations=[], risks=[], uncertainty_flags=[],
        ),
        unit_economics=UnitEconomics(
            benchmark_cac="$10-20",
            benchmark_conversion_rate="3-5%",
            benchmark_retention="D30: 15%",
            benchmark_arpu="$10-15/mo",
            pricing_analysis="Market supports $12.99/mo",
            confidence_note="Education app benchmarks",
        ),
        source_urls=["https://reddit.com/test"],
    )


async def test_orchestrator_answer_question_no_search_needed(
    mock_deps, sample_competitor_output, sample_market_output
):
    mock_deps["llm_client"].call = AsyncMock(return_value=LLMResponse(
        text=json.dumps({
            "answer": "The corporate segment is most valuable.",
            "needs_more_data": False,
            "search_queries": [],
        }),
        input_tokens=500,
        output_tokens=100,
        model="claude-sonnet-4-20250514",
    ))
    orch = Orchestrator(**mock_deps)
    answer = await orch.answer_question(
        question="Which segment is most valuable?",
        clarified_idea="German language app",
        competitor_output=sample_competitor_output,
        market_output=sample_market_output,
    )
    assert answer == "The corporate segment is most valuable."
    mock_deps["logger"].log_agent_run.assert_called()


async def test_orchestrator_answer_question_with_search(
    mock_deps, sample_competitor_output, sample_market_output
):
    from src.search import SearchResult
    # First call: needs_more_data=True
    # Second call: definitive answer
    mock_deps["llm_client"].call = AsyncMock(side_effect=[
        LLMResponse(
            text=json.dumps({
                "answer": "Not enough data.",
                "needs_more_data": True,
                "search_queries": ["German language market size 2024"],
            }),
            input_tokens=500, output_tokens=100, model="claude-sonnet-4-20250514",
        ),
        LLMResponse(
            text=json.dumps({"answer": "Market is worth $2.5B based on research."}),
            input_tokens=700, output_tokens=150, model="claude-sonnet-4-20250514",
        ),
    ])
    mock_deps["search_client"].search = AsyncMock(return_value=[
        SearchResult(title="Report", url="https://example.com", content="$2.5B market", score=0.9)
    ])
    orch = Orchestrator(**mock_deps)
    answer = await orch.answer_question(
        question="What is the exact market size?",
        clarified_idea="German language app",
        competitor_output=sample_competitor_output,
        market_output=sample_market_output,
    )
    assert answer == "Market is worth $2.5B based on research."
    assert mock_deps["llm_client"].call.call_count == 2


async def test_orchestrator_deep_dive_segment(
    mock_deps, sample_competitor_output, sample_market_output
):
    synthesis_json = json.dumps({
        "executive_summary": "Strong opportunity in the corporate language learning segment.",
        "opportunity_scores": [{
            "dimension_name": "Market size",
            "evidence": "Large corporate segment",
            "reasoning": "50% of revenue",
            "score": 4,
            "confidence": "high",
            "data_gaps": [],
        }],
        "competitive_landscape": {
            "positioning_summary": "White space in B2B segment",
            "competitive_density": "moderate",
            "key_differentiator_needed": "B2B sales and integrations",
            "competitor_categories": [],
        },
        "pain_point_priorities": [],
        "segment_analysis": [
            {
                "segment_name": "Corporate",
                "size": "medium",
                "willingness_to_pay": "high",
                "accessibility": "easy",
                "product_fit": "strong",
                "priority": "high",
                "rationale": "Top priority segment",
                "kill_reason": None,
            }
        ],
        "key_risks": [],
        "insufficient_data_flags": [],
        "recommendation": "go",
        "recommendation_narrative": "Strong corporate opportunity.",
    })
    market_json = json.dumps({
        "user_pain_points": [{
            "pain_point": "Corporate speaking gap",
            "severity": "high",
            "frequency": "common",
            "existing_solutions": "Expensive tutors",
            "source_description": "Survey",
            "source_url": "https://example.com",
            "source_count": 3,
        }],
        "market_context": {"technology_shifts": [], "regulatory_changes": [], "cultural_behavioral_trends": [], "platform_ecosystem_changes": [], "macro_conditions": []},
        "market_sizing": {
            "tam": "$5B",
            "tam_source": "HolonIQ 2025",
            "sam": "$500M",
            "sam_methodology": "TAM × 10% DACH share",
            "som": "$50M",
            "som_methodology": "SAM × 10% capture",
            "target_geography": "Germany",
            "confidence_note": "TAM sourced, rest estimated",
        },
        "user_segments": [{"segment_name": "Corporate Professionals", "description": "Business", "estimated_relative_size": "medium", "primary_pain_point": "Speaking", "distinguishing_behavior": "Commuting"}],
        "regulatory_landscape": {"key_regulations": [], "risks": [], "uncertainty_flags": []},
        "unit_economics": {
            "benchmark_cac": "$10-20",
            "benchmark_conversion_rate": "3-5%",
            "benchmark_retention": "D30: 15%",
            "benchmark_arpu": "$10-15/mo",
            "pricing_analysis": "Market supports $12.99/mo",
            "confidence_note": "Education app benchmarks",
        },
        "source_urls": ["https://example.com"],
    })
    mock_deps["llm_client"].call = AsyncMock(side_effect=[
        LLMResponse(text=market_json, input_tokens=500, output_tokens=300, model="claude-sonnet-4-20250514"),
        LLMResponse(text=synthesis_json, input_tokens=800, output_tokens=400, model="claude-sonnet-4-20250514"),
    ])
    mock_deps["search_client"].search = AsyncMock(return_value=[])
    mock_deps["search_client"].fetch_page = AsyncMock(return_value="")
    orch = Orchestrator(**mock_deps)
    research_plan = {
        "search_keywords": {"market_trends": ["corporate language learning"]},
        "research_scope": {"geography": "Germany", "segments_to_explore": ["corporate"], "regulatory_areas": [], "time_horizon": "2024-2026"},
    }
    result = await orch.deep_dive_segment(
        segment_name="Corporate/Business Professionals",
        clarified_idea="German language app",
        research_plan=research_plan,
        existing_competitor_output=sample_competitor_output,
        existing_market_output=sample_market_output,
    )
    assert result is not None
    assert isinstance(result, SynthesisOutput)
    assert result.recommendation == Recommendation.GO


async def test_generate_research_plan_with_intake(mock_deps):
    mock_deps["llm_client"].call = AsyncMock(return_value=LLMResponse(
        text=json.dumps({
            "competitors": [
                {"name": "Babbel", "category": "direct", "why_included": "Leading app"},
            ],
            "search_keywords": {
                "market_trends": ["language learning market"],
                "user_pain_points": ["language learning pain reddit"],
                "market_sizing": ["language learning market size"],
                "regulatory": [],
                "unit_economics": ["language app CAC benchmark"],
                "competitor_deep_dive": ["Babbel vs Duolingo review"],
            },
            "research_scope": {
                "geography": "Germany",
                "segments_to_explore": ["Corporate Professionals"],
                "regulatory_areas": [],
                "time_horizon": "2023-2026",
            },
        }),
        input_tokens=300,
        output_tokens=200,
        model="claude-sonnet-4-20250514",
    ))

    intake = {
        "target_geography": "Germany",
        "target_segment": "Corporate professionals",
        "known_competitors": ["Babbel", "Duolingo"],
        "pricing_hypothesis": "freemium with $12.99/mo premium",
        "key_concern": "Market is too crowded",
    }
    orch = Orchestrator(**mock_deps)
    plan = await orch.generate_research_plan("German language app", intake=intake)
    assert len(plan["competitors"]) == 1

    # Verify intake context was included in the prompt
    call_args = mock_deps["llm_client"].call.call_args
    user_prompt = call_args.kwargs.get("user_prompt") or call_args.args[1]
    assert "Germany" in user_prompt
    assert "Babbel" in user_prompt
    assert "Corporate professionals" in user_prompt


async def test_run_synthesis_with_intake(
    mock_deps, sample_competitor_output, sample_market_output
):
    synthesis_json = json.dumps({
        "executive_summary": "Strong opportunity.",
        "opportunity_scores": [{
            "dimension_name": "Market size",
            "evidence": "Large",
            "reasoning": "Big market",
            "score": 4,
            "confidence": "high",
            "data_gaps": [],
        }],
        "competitive_landscape": {
            "positioning_summary": "White space",
            "competitive_density": "moderate",
            "key_differentiator_needed": "Speech AI",
            "competitor_categories": [],
        },
        "pain_point_priorities": [],
        "segment_analysis": [],
        "key_risks": [],
        "insufficient_data_flags": [],
        "recommendation": "go",
        "recommendation_narrative": "Go for it.",
    })
    mock_deps["llm_client"].call = AsyncMock(return_value=LLMResponse(
        text=synthesis_json,
        input_tokens=1000,
        output_tokens=800,
        model="claude-sonnet-4-20250514",
    ))
    intake = {"key_concern": "Too crowded", "target_segment": "Corporate"}
    orch = Orchestrator(**mock_deps)
    result = await orch.run_synthesis(
        clarified_idea="German language app",
        competitor_output=sample_competitor_output,
        market_output=sample_market_output,
        intake=intake,
    )
    assert result is not None
    assert result.executive_summary == "Strong opportunity."

    # Verify intake context was in the prompt
    call_args = mock_deps["llm_client"].call.call_args
    user_prompt = call_args.kwargs.get("user_prompt") or call_args.args[1]
    assert "Too crowded" in user_prompt
    assert "Corporate" in user_prompt
