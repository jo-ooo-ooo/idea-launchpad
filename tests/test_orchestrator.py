import json
import pytest
from unittest.mock import AsyncMock, MagicMock
from src.orchestrator import Orchestrator
from src.llm_client import LLMResponse
from src.search import SearchResult
from src.models import (
    SynthesisOutput, MarketResearchOutput, CompetitorResearchOutput,
    CompetitorEntry, CompetitorCategory,
    UserPainPoint, MarketContext, MarketSizing, UserSegment,
    RegulatoryLandscape, UnitEconomics,
    DimensionScore, CompetitiveLandscapeSummary, CompetitorCategorySummary,
    PainPointPriority, SegmentAssessment, Risk, Recommendation, ConfidenceLevel,
)


def make_llm(responses: list[str]) -> MagicMock:
    """LLM that returns each response in sequence."""
    llm = MagicMock()
    llm.model = "claude-test"
    llm.call = AsyncMock(side_effect=[
        LLMResponse(text=r, model="claude-test", input_tokens=100, output_tokens=50)
        for r in responses
    ])
    return llm


def make_search() -> MagicMock:
    search = MagicMock()
    search.search = AsyncMock(return_value=[
        SearchResult(url="https://example.com", title="Test", content="content", score=0.9)
    ])
    search.fetch_page = AsyncMock(return_value=None)
    return search


RESEARCH_PLAN_RESPONSE = json.dumps({
    "competitors": [
        {"name": "ProductHunt", "category": "direct", "why_included": "Largest platform"},
    ],
    "search_keywords": {
        "market_trends": ["validate idea reddit"],
        "user_pain_points": ["idea validation frustrations"],
        "market_sizing": ["idea validation market size"],
        "regulatory": [],
        "unit_economics": ["idea validation app CAC benchmark"],
        "competitor_deep_dive": ["ProductHunt vs competitors review"],
    },
    "research_scope": {
        "geography": "United States",
        "segments_to_explore": ["solo founders"],
        "regulatory_areas": [],
        "time_horizon": "2022-2025",
    },
})

SYNTHESIS_RESPONSE = json.dumps({
    "executive_summary": "Moderate opportunity with clear gaps in structured validation tooling.",
    "opportunity_scores": [
        {
            "dimension_name": "Problem Severity",
            "evidence": "Many users report frustration with manual validation.",
            "reasoning": "High severity pain point with broad reach.",
            "score": 4,
            "confidence": "high",
            "data_gaps": [],
        }
    ],
    "competitive_landscape": {
        "positioning_summary": "Existing tools cover discovery but not structured gap analysis.",
        "competitive_density": "moderate",
        "key_differentiator_needed": "Structured, automated gap analysis",
        "competitor_categories": [
            {
                "category": "direct",
                "names": ["ProductHunt"],
                "threat_level": "medium",
                "summary": "Discovery-focused, not validation-focused.",
            }
        ],
    },
    "pain_point_priorities": [
        {
            "pain_point": "No structured validation flow",
            "severity": "high",
            "gap_assessment": "Significant gap in market",
            "opportunity_size": "Large",
        }
    ],
    "segment_analysis": [
        {
            "segment_name": "Solo founders",
            "size": "medium",
            "willingness_to_pay": "medium",
            "accessibility": "easy",
            "product_fit": "strong",
            "priority": "high",
            "rationale": "Highly motivated to validate quickly",
            "kill_reason": None,
        }
    ],
    "key_risks": [
        {
            "risk": "Low willingness to pay",
            "likelihood": "medium",
            "impact": "high",
            "mitigation": "Freemium model to reduce barrier",
        }
    ],
    "insufficient_data_flags": [],
    "recommendation": "cautious-go",
    "recommendation_narrative": "There is a real gap, but the market may be too small to sustain a standalone product.",
})


def make_orch(llm_responses: list[str]) -> tuple:
    llm = make_llm(llm_responses)
    search = make_search()
    checkpoint = MagicMock()
    logger = MagicMock()
    logger.log_agent_run = MagicMock()
    logger.log_error = MagicMock()
    orch = Orchestrator(
        llm_client=llm,
        search_client=search,
        checkpoint_mgr=checkpoint,
        logger=logger,
    )
    return orch, llm, search


@pytest.fixture
def mock_deps():
    llm = MagicMock()
    llm.model = "claude-sonnet-4-20250514"
    llm.call = AsyncMock()
    search = make_search()
    checkpoint = MagicMock()
    logger = MagicMock()
    logger.log_agent_run = MagicMock()
    logger.log_error = MagicMock()
    return {
        "llm_client": llm,
        "search_client": search,
        "checkpoint_mgr": checkpoint,
        "logger": logger,
    }


def make_competitor_entry(**overrides) -> CompetitorEntry:
    defaults = dict(
        name="ProductHunt",
        category=CompetitorCategory.DIRECT,
        description="Discovery platform",
        monetization_model="Freemium",
        key_features=[],
        main_user_flow="submit and vote",
        app_store_rating=None,
        user_pain_points_satisfied=[],
        user_pain_points_unsatisfied=["no gap analysis"],
        estimated_users="5M MAU",
        pricing_tiers=[],
        use_case_fit="Covers discovery but not structured validation.",
        source_urls=["https://producthunt.com"],
    )
    defaults.update(overrides)
    return CompetitorEntry(**defaults)


def make_user_pain_point(**overrides) -> UserPainPoint:
    defaults = dict(
        pain_point="No structured validation",
        severity="high",
        frequency="common",
        existing_solutions="Manual search",
        source_description="Reddit",
        source_url="https://reddit.com/test",
        source_count=4,
    )
    defaults.update(overrides)
    return UserPainPoint(**defaults)


def make_market_research_output(**overrides) -> MarketResearchOutput:
    defaults = dict(
        user_pain_points=[make_user_pain_point()],
        market_context=MarketContext(
            technology_shifts=["AI tooling"],
            regulatory_changes=[],
            cultural_behavioral_trends=["remote work"],
            platform_ecosystem_changes=[],
            macro_conditions=[],
        ),
        market_sizing=MarketSizing(
            tam="$5B",
            tam_source="Statista 2024",
            sam="$500M",
            sam_methodology="US indie developers",
            som="$10M",
            som_methodology="1% capture",
            target_geography="United States",
            confidence_note="Rough estimates",
        ),
        user_segments=[
            UserSegment(
                segment_name="Solo founders",
                description="Bootstrapped, move fast",
                estimated_relative_size="medium",
                primary_pain_point="No structured validation",
                distinguishing_behavior="Builds without validating",
            )
        ],
        regulatory_landscape=RegulatoryLandscape(
            key_regulations=[],
            risks=[],
            uncertainty_flags=[],
        ),
        unit_economics=UnitEconomics(
            benchmark_cac="$50",
            benchmark_conversion_rate="3%",
            benchmark_retention="40% D30",
            benchmark_arpu="$15/mo",
            pricing_analysis="Freemium with $15/mo premium",
            confidence_note="Based on comparable SaaS tools",
        ),
        source_urls=["https://reddit.com/test"],
    )
    defaults.update(overrides)
    return MarketResearchOutput(**defaults)


async def test_orchestrator_generate_research_plan_no_intake():
    orch, llm, _ = make_orch([RESEARCH_PLAN_RESPONSE])
    plan = await orch.generate_research_plan("A pre-flight check for side projects")
    assert "competitors" in plan
    assert "search_keywords" in plan


async def test_orchestrator_run_research_returns_competitor_and_market_output():
    orch, _, _ = make_orch([])  # empty — we won't use the LLM mock

    expected_competitor = CompetitorResearchOutput(competitors=[make_competitor_entry()])
    expected_market = make_market_research_output()

    orch.competitor_agent.research_all = AsyncMock(
        return_value=(expected_competitor, 500, 200, 8)
    )
    orch.market_agent.research = AsyncMock(
        return_value=(expected_market, 300, 100, 2)
    )

    research_plan = json.loads(RESEARCH_PLAN_RESPONSE)
    competitor_output, market_output = await orch.run_research("test idea", research_plan)

    assert isinstance(competitor_output, CompetitorResearchOutput)
    assert isinstance(market_output, MarketResearchOutput)
    assert competitor_output.competitors[0].name == "ProductHunt"

    # Both agents should be logged
    log_calls = orch.logger.log_agent_run.call_args_list
    agent_names = [c.kwargs["agent_name"] for c in log_calls]
    assert "competitor" in agent_names
    assert "market" in agent_names

    comp_log = next(c for c in log_calls if c.kwargs["agent_name"] == "competitor")
    assert comp_log.kwargs["input_tokens"] == 500
    assert comp_log.kwargs["output_tokens"] == 200
    assert comp_log.kwargs["search_count"] == 8

    mkt_log = next(c for c in log_calls if c.kwargs["agent_name"] == "market")
    assert mkt_log.kwargs["input_tokens"] == 300
    assert mkt_log.kwargs["search_count"] == 2


async def test_orchestrator_run_research_passes_intake_context():
    orch, _, _ = make_orch([])

    expected_competitor = CompetitorResearchOutput(competitors=[make_competitor_entry()])
    expected_market = make_market_research_output()

    orch.competitor_agent.research_all = AsyncMock(
        return_value=(expected_competitor, 500, 200, 8)
    )
    market_mock = AsyncMock(return_value=(expected_market, 300, 100, 2))
    orch.market_agent.research = market_mock

    research_plan = json.loads(RESEARCH_PLAN_RESPONSE)
    intake = {"target_geography": "Germany", "target_segment": "SMB owners"}
    await orch.run_research("test idea", research_plan, intake=intake)

    call_kwargs = market_mock.call_args.kwargs
    assert "Germany" in call_kwargs["intake_context"]
    assert call_kwargs["research_scope"] == research_plan.get("research_scope")


async def test_orchestrator_run_synthesis():
    orch, _, _ = make_orch([SYNTHESIS_RESPONSE])
    competitor_output = CompetitorResearchOutput(competitors=[make_competitor_entry()])
    market_output = make_market_research_output()

    result = await orch.run_synthesis("test idea", competitor_output, market_output)
    assert isinstance(result, SynthesisOutput)
    assert result.recommendation == Recommendation.CAUTIOUS_GO


async def test_orchestrator_run_synthesis_passes_intake_context():
    orch, _, _ = make_orch([])
    competitor_output = CompetitorResearchOutput(competitors=[make_competitor_entry()])
    market_output = make_market_research_output()

    synth_mock = AsyncMock(return_value=(None, 100, 50))
    orch.synthesis_agent.synthesize = synth_mock

    intake = {"target_geography": "Japan", "key_concern": "Market is saturated"}
    await orch.run_synthesis("test idea", competitor_output, market_output, intake=intake)

    call_kwargs = synth_mock.call_args.kwargs
    assert "Japan" in call_kwargs["intake_context"]
    assert "saturated" in call_kwargs["intake_context"]


def test_build_intake_context_with_all_fields():
    orch, _, _ = make_orch([])
    context = orch._build_intake_context({
        "target_geography": "Germany",
        "target_segment": "Corporate professionals",
        "known_competitors": ["Babbel", "Duolingo"],
        "pricing_hypothesis": "freemium",
        "key_concern": "Market is too crowded",
    })
    assert "Germany" in context
    assert "Babbel" in context
    assert "Corporate professionals" in context
    assert "freemium" in context
    assert "too crowded" in context


def test_build_intake_context_empty():
    orch, _, _ = make_orch([])
    assert orch._build_intake_context(None) == ""
    assert orch._build_intake_context({}) == ""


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

    call_args = mock_deps["llm_client"].call.call_args
    user_prompt = call_args.kwargs.get("user_prompt") or call_args.args[1]
    assert "Germany" in user_prompt
    assert "Babbel" in user_prompt
