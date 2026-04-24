import json
import pytest
from unittest.mock import AsyncMock, MagicMock
from src.orchestrator import Orchestrator
from src.llm_client import LLMResponse
from src.search import SearchResult
from src.models import (
    GapSynthesisOutput, BuildComplexityOutput, SolutionCompleteness, BuildComplexity,
    CompetitorResearchOutput, CompetitorEntry, CompetitorCategory, GapEvidenceOutput, UserPainPoint,
)


CLARIFICATION_RESPONSE = json.dumps({
    "is_clear": True,
    "interpretations": [],
    "reasoning": "The idea is specific enough.",
})

RESEARCH_PLAN_RESPONSE = json.dumps({
    "competitors": [
        {"name": "ProductHunt", "category": "direct", "why_included": "Largest launch platform"},
        {"name": "Indie Hackers", "category": "indirect", "why_included": "Community validation"},
    ],
    "search_keywords": {
        "user_complaints": ["validate side project idea site:reddit.com"],
        "gap_evidence": ["side project idea validation frustrations"],
    },
})

COMPETITOR_RESPONSE_PH = json.dumps({
    "name": "ProductHunt",
    "category": "direct",
    "description": "Product discovery and launch platform",
    "monetization_model": "Freemium",
    "key_features": ["launches", "upvotes", "discussion"],
    "main_user_flow": "Submit product, community upvotes",
    "app_store_rating": None,
    "user_pain_points_satisfied": ["exposure to early adopters"],
    "user_pain_points_unsatisfied": ["no validation before launch", "no gap analysis"],
    "estimated_users": "5M MAU",
    "pricing_tiers": [],
    "solution_completeness_note": "Covers post-build discovery only. No pre-build validation.",
    "source_urls": ["https://producthunt.com"],
})

COMPETITOR_RESPONSE_IH = json.dumps({
    "name": "Indie Hackers",
    "category": "indirect",
    "description": "Community for indie founders",
    "monetization_model": "Free",
    "key_features": ["forum", "revenue sharing"],
    "main_user_flow": "Post question, get community advice",
    "app_store_rating": None,
    "user_pain_points_satisfied": ["community support"],
    "user_pain_points_unsatisfied": ["manual and slow", "opinion-based not data-based"],
    "estimated_users": "1M MAU",
    "pricing_tiers": [],
    "solution_completeness_note": "Community opinions, not structured research.",
    "source_urls": ["https://indiehackers.com"],
})

GAP_EVIDENCE_RESPONSE = json.dumps({
    "user_pain_points": [
        {
            "pain_point": "No automated way to check if an idea already exists",
            "severity": "high",
            "frequency": "common",
            "existing_solutions": "Manual Google search",
            "source_description": "Reddit r/SideProject",
            "source_url": "https://reddit.com/r/sideproject/test",
            "source_count": 12,
        },
        {
            "pain_point": "Hard to find real user complaints about existing products",
            "severity": "medium",
            "frequency": "common",
            "existing_solutions": "App store manual browsing",
            "source_description": "IndieHackers forum",
            "source_url": "https://indiehackers.com/post/test",
            "source_count": 6,
        },
    ],
    "source_urls": [
        "https://reddit.com/r/sideproject/test",
        "https://indiehackers.com/post/test",
    ],
})

GAP_SYNTHESIS_RESPONSE = json.dumps({
    "gap_summary": "Existing platforms cover post-build exposure (ProductHunt) and community opinions (Indie Hackers) but none automate pre-build validation — checking if the idea exists and where the real gaps are.",
    "solution_completeness": "poorly-covered",
    "top_complaints": [
        "No automated competitor discovery",
        "Gap analysis requires manual research",
        "Community feedback is opinion-based, not data-driven",
    ],
    "gap_confidence": "high",
    "source_count": 18,
})

BUILD_COMPLEXITY_RESPONSE = json.dumps({
    "minimal_cycle": "User enters idea → CLI returns gap summary with top complaints and solution completeness rating",
    "tools": [
        {"tool": "Claude API", "use_case": "LLM orchestration and synthesis", "shortcut_level": "replaces"},
        {"tool": "Tavily API", "use_case": "Web search for competitor research and gap evidence", "shortcut_level": "replaces"},
        {"tool": "n8n", "use_case": "Workflow automation if adding webhook triggers", "shortcut_level": "complements"},
    ],
    "services_needed": [
        {"service": "Anthropic API", "why_needed": "Powers all LLM calls", "cost_note": "paid"},
        {"service": "Tavily API", "why_needed": "Powers web search", "cost_note": "paid, free tier available"},
    ],
    "complexity": "month-long",
    "biggest_unknowns": [
        "How to score gap evidence quality across sources",
        "Whether CLI UX is sufficient or a web UI is needed",
    ],
})


def _make_competitor_output():
    return CompetitorResearchOutput(competitors=[
        CompetitorEntry(
            name="ProductHunt", category=CompetitorCategory.DIRECT,
            description="Product discovery and launch platform", monetization_model="Freemium",
            key_features=["launches", "upvotes"], main_user_flow="Submit, get upvotes",
            app_store_rating=None, user_pain_points_satisfied=["exposure"],
            user_pain_points_unsatisfied=["no validation"], estimated_users="5M MAU",
            pricing_tiers=[], solution_completeness_note="Post-build discovery only.",
            source_urls=["https://producthunt.com"],
        ),
        CompetitorEntry(
            name="Indie Hackers", category=CompetitorCategory.INDIRECT,
            description="Community for indie founders", monetization_model="Free",
            key_features=["forum"], main_user_flow="Post question, get advice",
            app_store_rating=None, user_pain_points_satisfied=["community support"],
            user_pain_points_unsatisfied=["manual and slow"], estimated_users="1M MAU",
            pricing_tiers=[], solution_completeness_note="Community opinions, not structured research.",
            source_urls=["https://indiehackers.com"],
        ),
    ])


def _make_gap_evidence():
    return GapEvidenceOutput(
        user_pain_points=[
            UserPainPoint(
                pain_point="No automated way to check if an idea already exists",
                severity="high", frequency="common",
                existing_solutions="Manual Google search",
                source_description="Reddit r/SideProject",
                source_url="https://reddit.com/r/sideproject/test",
                source_count=12,
            ),
            UserPainPoint(
                pain_point="Hard to find real user complaints about existing products",
                severity="medium", frequency="common",
                existing_solutions="App store manual browsing",
                source_description="IndieHackers forum",
                source_url="https://indiehackers.com/post/test",
                source_count=6,
            ),
        ],
        source_urls=["https://reddit.com/r/sideproject/test", "https://indiehackers.com/post/test"],
    )


async def test_full_flow_to_gap_synthesis():
    """Test the flow from clarification through gap synthesis (steps 1-3+synthesis).

    The parallel competitor + gap evidence phase is mocked at agent level to avoid
    asyncio.gather non-determinism with sequential LLM side_effect lists.
    """
    llm = MagicMock()
    llm.model = "claude-test"
    llm.call = AsyncMock(side_effect=[
        LLMResponse(text=CLARIFICATION_RESPONSE, model="claude-test", input_tokens=100, output_tokens=50),
        LLMResponse(text=RESEARCH_PLAN_RESPONSE, model="claude-test", input_tokens=150, output_tokens=80),
        LLMResponse(text=GAP_SYNTHESIS_RESPONSE, model="claude-test", input_tokens=300, output_tokens=120),
    ])

    search = MagicMock()
    search.search = AsyncMock(return_value=[
        SearchResult(url="https://example.com", title="Test", content="content", score=0.9)
    ])
    search.fetch_page = AsyncMock(return_value=None)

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

    # Mock parallel phase at agent level to avoid asyncio.gather ordering issues
    orch.competitor_agent.research_all = AsyncMock(
        return_value=(_make_competitor_output(), 500, 200, 16)
    )
    orch.market_agent.research = AsyncMock(
        return_value=(_make_gap_evidence(), 300, 100, 2)
    )

    clarification = await orch.clarify_idea("A tool to check if your side project idea already exists")
    assert clarification["is_clear"] is True

    research_plan = await orch.generate_research_plan("A tool to check if your side project idea already exists")
    assert len(research_plan["competitors"]) == 2

    competitor_output, gap_evidence = await orch.run_research(
        "A tool to check if your side project idea already exists",
        research_plan,
    )
    assert len(competitor_output.competitors) == 2
    assert gap_evidence is not None
    assert len(gap_evidence.user_pain_points) == 2

    gap_synthesis = await orch.run_gap_synthesis(
        "A tool to check if your side project idea already exists",
        competitor_output,
        gap_evidence,
    )
    assert isinstance(gap_synthesis, GapSynthesisOutput)
    assert gap_synthesis.solution_completeness == SolutionCompleteness.POORLY_COVERED
    assert gap_synthesis.gap_confidence == "high"
    assert len(gap_synthesis.top_complaints) == 3


async def test_full_flow_with_build_complexity():
    """Test the conditional step 5: build complexity assessment."""
    llm = MagicMock()
    llm.model = "claude-test"
    llm.call = AsyncMock(return_value=LLMResponse(
        text=BUILD_COMPLEXITY_RESPONSE,
        model="claude-test",
        input_tokens=250,
        output_tokens=130,
    ))

    search = MagicMock()
    search.search = AsyncMock(side_effect=[
        [SearchResult(url=f"https://example.com/{i}", title=f"Tool {i}", content="content", score=0.8)]
        for i in range(4)
    ])
    search.fetch_page = AsyncMock(return_value=None)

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

    # Mock parallel phase agents (for consistency with test_full_flow_to_gap_synthesis)
    orch.competitor_agent.research_all = AsyncMock(
        return_value=(_make_competitor_output(), 500, 200, 16)
    )
    orch.market_agent.research = AsyncMock(
        return_value=(_make_gap_evidence(), 300, 100, 2)
    )

    gap_synthesis = GapSynthesisOutput(
        gap_summary="Existing platforms don't automate pre-build validation.",
        solution_completeness=SolutionCompleteness.POORLY_COVERED,
        top_complaints=["No automated competitor discovery"],
        gap_confidence="high",
        source_count=18,
    )

    build_complexity = await orch.run_build_complexity(
        "A tool to check if your side project idea already exists",
        gap_synthesis,
    )
    assert isinstance(build_complexity, BuildComplexityOutput)
    assert build_complexity.complexity == BuildComplexity.MONTH_LONG
    assert len(build_complexity.tools) == 3
    assert len(build_complexity.services_needed) == 2


def test_format_report_gap_only():
    from src.main import format_report

    competitor_output = CompetitorResearchOutput(competitors=[
        CompetitorEntry(
            name="ProductHunt",
            category=CompetitorCategory.DIRECT,
            description="Discovery platform",
            monetization_model="Freemium",
            key_features=[],
            main_user_flow="submit and vote",
            app_store_rating=None,
            user_pain_points_satisfied=[],
            user_pain_points_unsatisfied=["no validation"],
            estimated_users="5M",
            pricing_tiers=[],
            solution_completeness_note="Post-build only.",
            source_urls=["https://producthunt.com"],
        )
    ])

    gap_synthesis = GapSynthesisOutput(
        gap_summary="No pre-build validation exists.",
        solution_completeness=SolutionCompleteness.POORLY_COVERED,
        top_complaints=["no automation"],
        gap_confidence="high",
        source_count=5,
    )

    report = format_report(
        clarified_idea="Pre-flight check for side projects",
        gap_synthesis=gap_synthesis,
        competitor_output=competitor_output,
    )

    assert "Ship or Skip" in report
    assert "No pre-build validation" in report
    assert "ProductHunt" in report
    assert "no automation" in report
    assert "Build Reality Check" not in report


from unittest.mock import patch
from src.main import resume_run
from src.checkpoint import CheckpointManager


async def test_resume_skips_research_when_already_saved(tmp_path):
    """resume_run() with saved research data goes straight to synthesis."""
    checkpoint_mgr = CheckpointManager(session_dir=str(tmp_path / "sessions"))
    session_id = checkpoint_mgr.create_session("test idea")
    checkpoint_mgr.save_checkpoint(session_id, "clarification", {
        "original_idea": "test idea",
        "clarified_idea": "test idea clarified",
        "clarification_result": {"is_clear": True},
    })
    checkpoint_mgr.save_checkpoint(session_id, "competitor_research", {
        "output": [{
            "name": "TestCo", "category": "direct", "description": "test",
            "monetization_model": "free", "key_features": [], "main_user_flow": "test",
            "app_store_rating": None, "user_pain_points_satisfied": [],
            "user_pain_points_unsatisfied": [], "estimated_users": "1M",
            "pricing_tiers": [], "solution_completeness_note": "partial",
            "source_urls": [],
        }]
    })
    checkpoint_mgr.save_checkpoint(session_id, "gap_evidence", {
        "output": {
            "user_pain_points": [{
                "pain_point": "no solution", "severity": "high", "frequency": "common",
                "existing_solutions": "none", "source_description": "Reddit",
                "source_url": "https://reddit.com/test", "source_count": 3,
            }],
            "source_urls": ["https://reddit.com/test"],
        }
    })

    gap_synthesis_result = GapSynthesisOutput(
        gap_summary="No pre-build validation exists.",
        solution_completeness=SolutionCompleteness.POORLY_COVERED,
        top_complaints=["no automation"],
        gap_confidence="high",
        source_count=3,
    )

    mock_orch = MagicMock()
    mock_orch.run_gap_synthesis = AsyncMock(return_value=gap_synthesis_result)
    mock_orch.generate_research_plan = AsyncMock()

    mock_config = MagicMock()
    mock_config.session_dir = str(tmp_path / "sessions")
    mock_config.log_dir = str(tmp_path / "logs")
    mock_config.anthropic_api_key = "test"
    mock_config.tavily_api_key = "test"
    mock_config.default_model = "claude-test"
    mock_config.max_search_results = 10

    mock_logger = MagicMock()
    mock_logger.get_session_totals = MagicMock(return_value={
        "total_input_tokens": 0, "total_output_tokens": 0, "total_search_count": 0,
    })

    with patch("src.main.Config", return_value=mock_config), \
         patch("src.main.LLMClient"), \
         patch("src.main.SearchClient"), \
         patch("src.main.CheckpointManager", return_value=checkpoint_mgr), \
         patch("src.main.RunLogger", return_value=mock_logger), \
         patch("src.main.Orchestrator", return_value=mock_orch), \
         patch("builtins.input", return_value="3"):  # "3" = "Save summary and exit"
        await resume_run(session_id)

    # run_gap_synthesis was called — research was NOT re-run
    mock_orch.run_gap_synthesis.assert_called_once()
    mock_orch.generate_research_plan.assert_not_called()


async def test_resume_reruns_research_when_not_saved(tmp_path):
    """resume_run() without saved research re-runs research plan and research."""
    checkpoint_mgr = CheckpointManager(session_dir=str(tmp_path / "sessions"))
    session_id = checkpoint_mgr.create_session("test idea")
    checkpoint_mgr.save_checkpoint(session_id, "clarification", {
        "original_idea": "test idea",
        "clarified_idea": "test idea clarified",
        "clarification_result": {"is_clear": True},
    })

    gap_synthesis_result = GapSynthesisOutput(
        gap_summary="No pre-build validation exists.",
        solution_completeness=SolutionCompleteness.POORLY_COVERED,
        top_complaints=["no automation"],
        gap_confidence="high",
        source_count=3,
    )
    competitor_output = _make_competitor_output()
    gap_evidence = _make_gap_evidence()

    mock_orch = MagicMock()
    mock_orch.generate_research_plan = AsyncMock(return_value={
        "competitors": [{"name": "TestCo", "category": "direct", "why_included": "test"}],
        "search_keywords": {"user_complaints": ["test"], "gap_evidence": ["test"]},
    })
    mock_orch.run_research = AsyncMock(return_value=(competitor_output, gap_evidence))
    mock_orch.run_gap_synthesis = AsyncMock(return_value=gap_synthesis_result)

    mock_config = MagicMock()
    mock_config.session_dir = str(tmp_path / "sessions")
    mock_config.log_dir = str(tmp_path / "logs")
    mock_config.anthropic_api_key = "test"
    mock_config.tavily_api_key = "test"
    mock_config.default_model = "claude-test"
    mock_config.max_search_results = 10

    mock_logger = MagicMock()
    mock_logger.get_session_totals = MagicMock(return_value={
        "total_input_tokens": 0, "total_output_tokens": 0, "total_search_count": 0,
    })

    with patch("src.main.Config", return_value=mock_config), \
         patch("src.main.LLMClient"), \
         patch("src.main.SearchClient"), \
         patch("src.main.CheckpointManager", return_value=checkpoint_mgr), \
         patch("src.main.RunLogger", return_value=mock_logger), \
         patch("src.main.Orchestrator", return_value=mock_orch), \
         patch("builtins.input", return_value="3"):  # "3" = "Save summary and exit"
        await resume_run(session_id)

    mock_orch.generate_research_plan.assert_called_once()
    mock_orch.run_research.assert_called_once()
    mock_orch.run_gap_synthesis.assert_called_once()
