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
from src.agents.synthesis import SynthesisAgent
from src.agents.build_complexity import BuildComplexityAgent
from src.models import (
    CompetitorEntry, CompetitorCategory, CompetitorResearchOutput,
    UserPainPoint, GapEvidenceOutput, GapSynthesisOutput, SolutionCompleteness,
    BuildComplexityOutput, BuildComplexity,
)
from src.prompts.synthesis import SYSTEM_PROMPT as SYNTH_SYSTEM
from src.prompts.build_complexity import SYSTEM_PROMPT as BUILD_SYSTEM


GAP_SYNTHESIS_RESPONSE = json.dumps({
    "gap_summary": "Existing tools cover discovery but not integration. Users consistently complain about the lack of API support.",
    "solution_completeness": "partially-covered",
    "top_complaints": ["no API", "poor mobile UX", "no offline mode"],
    "gap_confidence": "high",
    "source_count": 7,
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
        solution_completeness_note="Partially covers the use case.",
        source_urls=["https://notion.so"],
    )
    return CompetitorResearchOutput(competitors=[entry])


def make_gap_evidence():
    return GapEvidenceOutput(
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
        source_urls=["https://reddit.com/test"],
    )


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
    result, input_tokens, output_tokens, search_count = await agent.research(
        clarified_idea="A tool to validate side project ideas",
        search_keywords={
            "user_complaints": ["validate idea site:reddit.com"],
            "gap_evidence": ["idea validation frustrations"],
        },
    )

    assert isinstance(result, GapEvidenceOutput)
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
        search_keywords={"user_complaints": ["test"], "gap_evidence": []},
    )
    assert result is None
    assert input_tokens == 100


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


async def test_synthesis_agent_returns_gap_synthesis_output():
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
        gap_evidence=make_gap_evidence(),
    )

    assert isinstance(result, GapSynthesisOutput)
    assert result.solution_completeness == SolutionCompleteness.PARTIALLY_COVERED
    assert result.gap_confidence == "high"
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
        gap_evidence=make_gap_evidence(),
    )
    assert result is None


def test_synthesis_agent_has_no_answer_question_method():
    agent = SynthesisAgent(llm_client=MagicMock())
    assert not hasattr(agent, "answer_question")
    assert not hasattr(agent, "answer_with_search")


def test_synthesis_system_prompt_no_recommendation():
    assert "go/no-go" not in SYNTH_SYSTEM.lower()
    assert "recommendation" not in SYNTH_SYSTEM.lower()
    assert "gap" in SYNTH_SYSTEM.lower()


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


def make_gap_synthesis():
    return GapSynthesisOutput(
        gap_summary="Existing tools don't give vibe coders a quick pre-flight check.",
        solution_completeness=SolutionCompleteness.PARTIALLY_COVERED,
        top_complaints=["too complex", "no gap analysis"],
        gap_confidence="high",
        source_count=5,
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
        gap_synthesis=make_gap_synthesis(),
    )

    assert isinstance(result, BuildComplexityOutput)
    assert result.complexity == BuildComplexity.MONTH_LONG
    assert len(result.tools) == 2
    assert len(result.services_needed) == 2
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
        gap_synthesis=make_gap_synthesis(),
    )
    assert result is None


def test_build_complexity_prompt_defines_weekend_as_full_cycle():
    assert "full user" in BUILD_SYSTEM.lower() or "real-world" in BUILD_SYSTEM.lower()


def test_build_complexity_prompt_defines_needs_a_team():
    assert "needs-a-team" in BUILD_SYSTEM
    assert "specialized" in BUILD_SYSTEM.lower() or "multiple people" in BUILD_SYSTEM.lower()


def test_synthesis_prompt_requires_reconciling_strong_coverage():
    assert "well-covered" in SYNTH_SYSTEM or "strong" in SYNTH_SYSTEM.lower()
    # Must instruct the agent to acknowledge where coverage IS strong, not just list complaints
    assert "acknowledge" in SYNTH_SYSTEM.lower() or "reconcil" in SYNTH_SYSTEM.lower()
