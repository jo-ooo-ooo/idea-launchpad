import json
import pytest
from unittest.mock import AsyncMock, MagicMock
from src.agents.market import MarketAgent
from src.llm_client import LLMResponse
from src.search import SearchResult
from src.prompts.market import SYSTEM_PROMPT as MARKET_SYSTEM
from src.prompts.competitor import SYSTEM_PROMPT, USER_PROMPT_TEMPLATE
from src.prompts.research_plan import SYSTEM_PROMPT as PLAN_SYSTEM, USER_PROMPT_TEMPLATE as PLAN_USER
from src.agents.synthesis import SynthesisAgent
from src.agents.build_complexity import BuildComplexityAgent
from src.models import (
    CompetitorEntry, CompetitorCategory, CompetitorResearchOutput,
    UserPainPoint, MarketResearchOutput, SynthesisOutput,
    MarketContext, MarketSizing, RegulatoryLandscape, UnitEconomics,
    DimensionScore, ConfidenceLevel, CompetitiveLandscapeSummary,
    CompetitorCategorySummary, Recommendation,
)
from src.prompts.synthesis import SYSTEM_PROMPT as SYNTH_SYSTEM
from src.prompts.build_complexity import SYSTEM_PROMPT as BUILD_SYSTEM


GAP_SYNTHESIS_RESPONSE = json.dumps({
    "executive_summary": "A gap exists in automated pre-build validation. Users struggle with no API support.",
    "opportunity_scores": [
        {
            "dimension_name": "Unmet pain points",
            "evidence": "Multiple Reddit threads cite lack of API",
            "reasoning": "High severity, no current solution",
            "score": 4,
            "confidence": "high",
            "data_gaps": [],
        }
    ],
    "competitive_landscape": {
        "positioning_summary": "White space in pre-build validation",
        "competitive_density": "sparse",
        "key_differentiator_needed": "Automated gap analysis",
        "competitor_categories": [
            {
                "category": "Direct",
                "names": ["Notion"],
                "threat_level": "low",
                "summary": "Covers collaboration, not validation",
            }
        ],
    },
    "pain_point_priorities": [
        {
            "pain_point": "No API",
            "severity": "high",
            "gap_assessment": "No current solution",
            "opportunity_size": "Large",
        }
    ],
    "segment_analysis": [],
    "key_risks": [],
    "insufficient_data_flags": [],
    "recommendation": "go",
    "recommendation_narrative": "Strong gap signal with limited competition.",
})


def make_competitor_output():
    entry = CompetitorEntry(
        name="Notion",
        category=CompetitorCategory.DIRECT,
        description="All-in-one workspace",
        monetization_model="Freemium",
        key_features=["docs"],
        main_user_flow="Create pages",
        app_store_rating=None,
        user_pain_points_satisfied=["flexible"],
        user_pain_points_unsatisfied=["no API"],
        estimated_users="30M+",
        pricing_tiers=[],
        use_case_fit="Partially covers the use case but lacks API access.",
        source_urls=["https://notion.so"],
    )
    return CompetitorResearchOutput(competitors=[entry])


def _make_market_output():
    return MarketResearchOutput(
        user_pain_points=[
            UserPainPoint(
                pain_point="No API",
                severity="high",
                frequency="common",
                existing_solutions="None",
                source_description="Reddit",
                source_url="https://reddit.com/test",
                source_count=5,
            )
        ],
        market_context=MarketContext(
            technology_shifts=[],
            regulatory_changes=[],
            cultural_behavioral_trends=[],
            platform_ecosystem_changes=[],
            macro_conditions=[],
        ),
        market_sizing=MarketSizing(
            tam="$1B",
            tam_source="Statista",
            sam="$100M",
            sam_methodology="TAM × 10%",
            som="$10M",
            som_methodology="SAM × 10%",
            target_geography="US",
            confidence_note="estimated",
        ),
        user_segments=[],
        regulatory_landscape=RegulatoryLandscape(
            key_regulations=[],
            risks=[],
            uncertainty_flags=[],
        ),
        unit_economics=UnitEconomics(
            benchmark_cac="$5",
            benchmark_conversion_rate="3%",
            benchmark_retention="D30: 10%",
            benchmark_arpu="$10/mo",
            pricing_analysis="Market supports $10/mo",
            confidence_note="estimated",
        ),
        source_urls=["https://reddit.com/test"],
    )


# Keep backward-compatible alias
make_gap_evidence = _make_market_output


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
    "market_context": {
        "technology_shifts": [],
        "regulatory_changes": [],
        "cultural_behavioral_trends": [],
        "platform_ecosystem_changes": [],
        "macro_conditions": [],
    },
    "market_sizing": {
        "tam": "$5B",
        "tam_source": "IDC 2024",
        "sam": "$500M",
        "sam_methodology": "TAM × 10%",
        "som": "$50M",
        "som_methodology": "SAM × 10%",
        "target_geography": "US",
        "confidence_note": "estimated",
    },
    "user_segments": [],
    "regulatory_landscape": {
        "key_regulations": [],
        "risks": [],
        "uncertainty_flags": [],
    },
    "unit_economics": {
        "benchmark_cac": "$10",
        "benchmark_conversion_rate": "5%",
        "benchmark_retention": "D30: 15%",
        "benchmark_arpu": "$12/mo",
        "pricing_analysis": "Market supports $12/mo",
        "confidence_note": "estimated",
    },
    "source_urls": ["https://apps.apple.com/test"],
})


async def test_market_agent_returns_market_research_output():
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
    result, input_tokens, output_tokens, search_count = await agent.research(
        clarified_idea="A tool to validate side project ideas",
        search_keywords={
            "market_trends": ["validate idea trends"],
            "user_pain_points": ["idea validation frustrations site:reddit.com"],
        },
    )

    assert isinstance(result, MarketResearchOutput)
    assert len(result.user_pain_points) == 1
    assert result.user_pain_points[0].pain_point == "No offline mode"
    assert input_tokens == 100
    assert output_tokens == 50
    assert search_count == 2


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
    result, input_tokens, output_tokens, search_count = await agent.research(
        clarified_idea="test",
        search_keywords={"market_trends": ["test"], "user_pain_points": []},
    )
    assert result is None
    assert input_tokens == 100


def test_market_system_prompt_has_market_sizing():
    assert "market sizing" in MARKET_SYSTEM.lower() or "market_sizing" in MARKET_SYSTEM.lower()


def test_market_prompt_has_regulatory():
    from src.prompts.market import USER_PROMPT_TEMPLATE as MARKET_USER
    assert "regulatory" in MARKET_USER.lower()


def test_market_system_prompt_has_unit_economics():
    assert "unit economics" in MARKET_SYSTEM.lower() or "unit_economics" in MARKET_SYSTEM.lower()


def test_competitor_prompt_contains_use_case_fit():
    assert "use_case_fit" in USER_PROMPT_TEMPLATE


def test_competitor_prompt_does_not_contain_solution_completeness_note():
    assert "solution_completeness_note" not in USER_PROMPT_TEMPLATE
    assert "solution_completeness_note" not in SYSTEM_PROMPT


def test_competitor_system_prompt_mentions_use_case_fit():
    assert "use_case_fit" in SYSTEM_PROMPT or "use case" in SYSTEM_PROMPT.lower()


def test_research_plan_prompt_has_market_trends_category():
    assert "market_trends" in PLAN_USER


def test_research_plan_prompt_has_unit_economics_category():
    assert "unit_economics" in PLAN_USER


def test_research_plan_prompt_has_research_scope():
    assert "research_scope" in PLAN_USER


def test_research_plan_prompt_has_competitor_deep_dive():
    assert "competitor_deep_dive" in PLAN_USER


def test_research_plan_prompt_no_old_user_complaints():
    # New plan uses user_pain_points not user_complaints
    assert "user_complaints" not in PLAN_USER
    assert "gap_evidence" not in PLAN_USER


async def test_synthesis_agent_returns_synthesis_output():
    llm = MagicMock()
    llm.call = AsyncMock(return_value=LLMResponse(
        text=GAP_SYNTHESIS_RESPONSE,
        model="claude-test",
        input_tokens=200,
        output_tokens=100,
    ))

    agent = SynthesisAgent(llm_client=llm)
    result, input_tokens, output_tokens = await agent.synthesize(
        clarified_idea="A workspace with API access",
        competitor_output=make_competitor_output(),
        market_output=_make_market_output(),
    )

    assert isinstance(result, SynthesisOutput)
    assert result.recommendation == Recommendation.GO
    assert len(result.opportunity_scores) >= 1
    assert input_tokens == 200
    assert output_tokens == 100


async def test_synthesis_agent_returns_none_on_parse_error():
    llm = MagicMock()
    llm.call = AsyncMock(return_value=LLMResponse(
        text="not valid json",
        model="claude-test",
        input_tokens=100,
        output_tokens=10,
    ))

    agent = SynthesisAgent(llm_client=llm)
    result, _, _ = await agent.synthesize(
        clarified_idea="test",
        competitor_output=make_competitor_output(),
        market_output=_make_market_output(),
    )
    assert result is None


def test_synthesis_agent_has_no_answer_question_method():
    agent = SynthesisAgent(llm_client=MagicMock())
    assert not hasattr(agent, "answer_question")
    assert not hasattr(agent, "answer_with_search")


def test_synthesis_system_prompt_has_recommendation():
    assert "recommendation" in SYNTH_SYSTEM.lower()


def test_synthesis_system_prompt_has_scoring():
    assert "score" in SYNTH_SYSTEM.lower()


BUILD_COMPLEXITY_RESPONSE = json.dumps({
    "minimal_cycle": "User enters idea → gets gap summary in CLI",
    "tools": [
        {"tool": "Lovable", "use_case": "Frontend UI if web needed", "shortcut_level": "replaces"},
        {"tool": "n8n", "use_case": "Search orchestration automation", "shortcut_level": "accelerates"},
    ],
    "services_needed": [
        {"service": "Anthropic API", "why_needed": "LLM calls", "cost_note": "paid"},
        {"service": "Tavily API", "why_needed": "web search", "cost_note": "paid"},
    ],
    "complexity": "month-long",
    "biggest_unknowns": ["How to rank gap evidence quality", "Whether CLI is enough or web UI needed"],
})


def make_synthesis_output():
    return SynthesisOutput(
        executive_summary="Existing tools don't give vibe coders a quick pre-flight check.",
        opportunity_scores=[
            DimensionScore(
                dimension_name="Unmet pain points",
                evidence="Multiple Reddit threads",
                reasoning="High severity, no current solution",
                score=4,
                confidence=ConfidenceLevel.HIGH,
                data_gaps=[],
            )
        ],
        competitive_landscape=CompetitiveLandscapeSummary(
            positioning_summary="White space in pre-build validation",
            competitive_density="sparse",
            key_differentiator_needed="Automated gap analysis",
            competitor_categories=[
                CompetitorCategorySummary(
                    category="Direct",
                    names=["Notion"],
                    threat_level="low",
                    summary="Covers collaboration, not validation",
                )
            ],
        ),
        pain_point_priorities=[],
        segment_analysis=[],
        key_risks=[],
        insufficient_data_flags=[],
        recommendation=Recommendation.GO,
        recommendation_narrative="Strong gap signal with limited competition.",
    )


async def test_build_complexity_agent_returns_output():
    llm = MagicMock()
    llm.call = AsyncMock(return_value=LLMResponse(
        text=BUILD_COMPLEXITY_RESPONSE,
        model="claude-test",
        input_tokens=150,
        output_tokens=80,
    ))
    search = MagicMock()
    search.search = AsyncMock(return_value=[make_search_result()])
    search.fetch_page = AsyncMock(return_value=None)

    agent = BuildComplexityAgent(llm_client=llm, search_client=search)
    result, input_tokens, output_tokens = await agent.assess(
        clarified_idea="A pre-flight check for side project ideas",
        gap_synthesis=make_synthesis_output(),
    )

    assert result is not None
    assert result["complexity"] == "month-long"
    assert len(result["tools"]) == 2
    assert len(result["services_needed"]) == 2
    assert input_tokens == 150


async def test_build_complexity_agent_returns_none_on_parse_error():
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

    agent = BuildComplexityAgent(llm_client=llm, search_client=search)
    result, _, _ = await agent.assess(
        clarified_idea="test",
        gap_synthesis=make_synthesis_output(),
    )
    assert result is None


def test_build_complexity_prompt_defines_weekend_as_full_cycle():
    assert "full user" in BUILD_SYSTEM.lower() or "real-world" in BUILD_SYSTEM.lower()


def test_build_complexity_prompt_defines_needs_a_team():
    assert "needs-a-team" in BUILD_SYSTEM
    assert "specialized" in BUILD_SYSTEM.lower() or "multiple people" in BUILD_SYSTEM.lower()


def test_synthesis_prompt_has_go_nogo_recommendation():
    assert "go" in SYNTH_SYSTEM.lower()
    assert "recommendation" in SYNTH_SYSTEM.lower()
