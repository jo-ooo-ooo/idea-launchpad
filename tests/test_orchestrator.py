import json
import pytest
from unittest.mock import AsyncMock, MagicMock
from src.orchestrator import Orchestrator
from src.llm_client import LLMResponse
from src.search import SearchResult
from src.models import GapSynthesisOutput, SolutionCompleteness, BuildComplexityOutput, BuildComplexity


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
        "user_complaints": ["validate idea reddit"],
        "gap_evidence": ["idea validation frustrations"],
    },
})

COMPETITOR_RESPONSE = json.dumps({
    "name": "ProductHunt",
    "category": "direct",
    "description": "Product discovery platform",
    "monetization_model": "Freemium",
    "key_features": ["launches"],
    "main_user_flow": "Submit and vote",
    "app_store_rating": None,
    "user_pain_points_satisfied": ["exposure"],
    "user_pain_points_unsatisfied": ["no gap analysis"],
    "estimated_users": "5M MAU",
    "pricing_tiers": [],
    "solution_completeness_note": "Covers discovery only, not validation.",
    "source_urls": ["https://producthunt.com"],
})

GAP_EVIDENCE_RESPONSE = json.dumps({
    "user_pain_points": [
        {
            "pain_point": "No structured validation",
            "severity": "high",
            "frequency": "common",
            "existing_solutions": "Manual search",
            "source_description": "Reddit",
            "source_url": "https://reddit.com/test",
            "source_count": 4,
        }
    ],
    "source_urls": ["https://reddit.com/test"],
})

GAP_SYNTHESIS_RESPONSE = json.dumps({
    "gap_summary": "Existing tools cover discovery but not structured gap analysis.",
    "solution_completeness": "partially-covered",
    "top_complaints": ["no gap analysis", "manual work"],
    "gap_confidence": "high",
    "source_count": 5,
})

BUILD_COMPLEXITY_RESPONSE = json.dumps({
    "minimal_cycle": "User enters idea → sees gap summary",
    "tools": [{"tool": "Lovable", "use_case": "Frontend", "shortcut_level": "replaces"}],
    "services_needed": [{"service": "Anthropic API", "why_needed": "LLM calls", "cost_note": "paid"}],
    "complexity": "month-long",
    "biggest_unknowns": ["Search quality"],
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


@pytest.mark.asyncio
async def test_orchestrator_generate_research_plan_no_intake():
    orch, llm, _ = make_orch([RESEARCH_PLAN_RESPONSE])
    plan = await orch.generate_research_plan("A pre-flight check for side projects")
    assert "competitors" in plan
    assert "search_keywords" in plan
    assert "research_scope" not in plan


@pytest.mark.asyncio
async def test_orchestrator_run_research_returns_competitor_and_gap_evidence():
    orch, _, _ = make_orch([])  # empty — we won't use the LLM mock
    from src.models import (
        CompetitorResearchOutput, CompetitorEntry, CompetitorCategory,
        GapEvidenceOutput, UserPainPoint,
    )

    # Mock at agent level — avoids ordering issues with asyncio.gather
    expected_competitor = CompetitorResearchOutput(competitors=[
        CompetitorEntry(
            name="ProductHunt", category=CompetitorCategory.DIRECT,
            description="Discovery platform", monetization_model="Freemium",
            key_features=[], main_user_flow="submit and vote",
            app_store_rating=None, user_pain_points_satisfied=[],
            user_pain_points_unsatisfied=["no gap analysis"],
            estimated_users="5M MAU", pricing_tiers=[],
            solution_completeness_note="Covers discovery only.",
            source_urls=["https://producthunt.com"],
        )
    ])
    expected_gap_evidence = GapEvidenceOutput(
        user_pain_points=[
            UserPainPoint(
                pain_point="No structured validation", severity="high",
                frequency="common", existing_solutions="Manual search",
                source_description="Reddit", source_url="https://reddit.com/test",
                source_count=4,
            )
        ],
        source_urls=["https://reddit.com/test"],
    )

    orch.competitor_agent.research_all = AsyncMock(return_value=expected_competitor)
    orch.market_agent.research = AsyncMock(return_value=expected_gap_evidence)

    research_plan = json.loads(RESEARCH_PLAN_RESPONSE)
    competitor_output, gap_evidence = await orch.run_research("test idea", research_plan)

    assert isinstance(competitor_output, CompetitorResearchOutput)
    assert isinstance(gap_evidence, GapEvidenceOutput)
    assert competitor_output.competitors[0].name == "ProductHunt"
    assert gap_evidence.user_pain_points[0].pain_point == "No structured validation"


@pytest.mark.asyncio
async def test_orchestrator_run_gap_synthesis():
    orch, _, _ = make_orch([GAP_SYNTHESIS_RESPONSE])
    from src.models import CompetitorResearchOutput, CompetitorEntry, CompetitorCategory, GapEvidenceOutput, UserPainPoint
    competitor_output = CompetitorResearchOutput(competitors=[
        CompetitorEntry(
            name="PH", category=CompetitorCategory.DIRECT, description="d",
            monetization_model="m", key_features=[], main_user_flow="f",
            app_store_rating=None, user_pain_points_satisfied=[],
            user_pain_points_unsatisfied=["no gap"], estimated_users="1M",
            pricing_tiers=[], solution_completeness_note="partial",
            source_urls=["https://ph.com"],
        )
    ])
    gap_evidence = GapEvidenceOutput(
        user_pain_points=[UserPainPoint(
            pain_point="no gap analysis", severity="high", frequency="common",
            existing_solutions="none", source_description="Reddit",
            source_url="https://reddit.com/t", source_count=4,
        )],
        source_urls=["https://reddit.com/t"],
    )
    result = await orch.run_gap_synthesis("test idea", competitor_output, gap_evidence)
    assert isinstance(result, GapSynthesisOutput)
    assert result.solution_completeness == SolutionCompleteness.PARTIALLY_COVERED


@pytest.mark.asyncio
async def test_orchestrator_run_build_complexity():
    orch, _, _ = make_orch([BUILD_COMPLEXITY_RESPONSE])
    gap_synthesis = GapSynthesisOutput(
        gap_summary="Existing tools miss gap analysis.",
        solution_completeness=SolutionCompleteness.PARTIALLY_COVERED,
        top_complaints=["no gap analysis"],
        gap_confidence="high",
        source_count=5,
    )
    result = await orch.run_build_complexity("test idea", gap_synthesis)
    assert isinstance(result, BuildComplexityOutput)
    assert result.complexity == BuildComplexity.MONTH_LONG


def test_orchestrator_has_no_intake_methods():
    orch, _, _ = make_orch([])
    assert not hasattr(orch, "_build_intake_context")
    assert not hasattr(orch, "answer_question")
    assert not hasattr(orch, "deep_dive_segment")
    assert not hasattr(orch, "run_synthesis")
