import json
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from src.orchestrator import Orchestrator
from src.llm_client import LLMResponse
from src.search import SearchResult
from src.models import (
    SynthesisOutput, CompetitorResearchOutput, CompetitorEntry, CompetitorCategory,
    MarketResearchOutput, UserPainPoint,
    MarketContext, MarketSizing, RegulatoryLandscape, UnitEconomics,
    DimensionScore, ConfidenceLevel, CompetitiveLandscapeSummary,
    CompetitorCategorySummary, Recommendation,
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
        "market_trends": ["side project idea validation trends"],
        "user_pain_points": ["validate side project idea site:reddit.com"],
        "market_sizing": ["side project market size"],
        "regulatory": [],
        "unit_economics": ["side project app CAC benchmark"],
        "competitor_deep_dive": ["ProductHunt vs Indie Hackers review"],
    },
    "research_scope": {
        "geography": "US",
        "segments_to_explore": ["indie hackers", "solo founders"],
        "regulatory_areas": [],
        "time_horizon": "2023–2025",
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
    "use_case_fit": "Covers post-build discovery only. No pre-build validation.",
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
    "use_case_fit": "Community opinions, not structured research.",
    "source_urls": ["https://indiehackers.com"],
})

MARKET_RESEARCH_RESPONSE = json.dumps({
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
    "source_urls": [
        "https://reddit.com/r/sideproject/test",
        "https://indiehackers.com/post/test",
    ],
})

SYNTHESIS_RESPONSE = json.dumps({
    "executive_summary": "Existing platforms cover post-build exposure and community opinions but none automate pre-build validation.",
    "opportunity_scores": [
        {
            "dimension_name": "Unmet pain points",
            "evidence": "Reddit and IndieHackers threads cite manual research burden",
            "reasoning": "High severity gap with no automated solution",
            "score": 4,
            "confidence": "high",
            "data_gaps": [],
        }
    ],
    "competitive_landscape": {
        "positioning_summary": "White space in automated pre-build validation",
        "competitive_density": "sparse",
        "key_differentiator_needed": "Automated competitor discovery and gap analysis",
        "competitor_categories": [
            {
                "category": "Direct",
                "names": ["ProductHunt"],
                "threat_level": "low",
                "summary": "Post-build only, no pre-build validation",
            }
        ],
    },
    "pain_point_priorities": [
        {
            "pain_point": "No automated competitor discovery",
            "severity": "high",
            "gap_assessment": "No current automated solution",
            "opportunity_size": "Large",
        }
    ],
    "segment_analysis": [],
    "key_risks": [],
    "insufficient_data_flags": [],
    "recommendation": "cautious-go",
    "recommendation_narrative": "Gap is real but market is nascent.",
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
            pricing_tiers=[], use_case_fit="Post-build discovery only.",
            source_urls=["https://producthunt.com"],
        ),
        CompetitorEntry(
            name="Indie Hackers", category=CompetitorCategory.INDIRECT,
            description="Community for indie founders", monetization_model="Free",
            key_features=["forum"], main_user_flow="Post question, get advice",
            app_store_rating=None, user_pain_points_satisfied=["community support"],
            user_pain_points_unsatisfied=["manual and slow"], estimated_users="1M MAU",
            pricing_tiers=[], use_case_fit="Community opinions, not structured research.",
            source_urls=["https://indiehackers.com"],
        ),
    ])


def _make_market_output():
    return MarketResearchOutput(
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
        market_context=MarketContext(
            technology_shifts=[],
            regulatory_changes=[],
            cultural_behavioral_trends=[],
            platform_ecosystem_changes=[],
            macro_conditions=[],
        ),
        market_sizing=MarketSizing(
            tam="$5B",
            tam_source="IDC 2024",
            sam="$500M",
            sam_methodology="TAM × 10%",
            som="$50M",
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
            benchmark_cac="$10",
            benchmark_conversion_rate="5%",
            benchmark_retention="D30: 15%",
            benchmark_arpu="$12/mo",
            pricing_analysis="Market supports $12/mo",
            confidence_note="estimated",
        ),
        source_urls=["https://reddit.com/r/sideproject/test", "https://indiehackers.com/post/test"],
    )


def _make_synthesis_output():
    return SynthesisOutput(
        executive_summary="Existing platforms don't automate pre-build validation.",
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
                    names=["ProductHunt"],
                    threat_level="low",
                    summary="Post-build only",
                )
            ],
        ),
        pain_point_priorities=[],
        segment_analysis=[],
        key_risks=[],
        insufficient_data_flags=[],
        recommendation=Recommendation.CAUTIOUS_GO,
        recommendation_narrative="Gap is real but market is nascent.",
    )


async def test_full_flow_to_synthesis():
    """Test the flow from clarification through synthesis (steps 1-3+synthesis).

    The parallel competitor + market research phase is mocked at agent level to avoid
    asyncio.gather non-determinism with sequential LLM side_effect lists.
    """
    llm = MagicMock()
    llm.model = "claude-test"
    llm.call = AsyncMock(side_effect=[
        LLMResponse(text=CLARIFICATION_RESPONSE, model="claude-test", input_tokens=100, output_tokens=50),
        LLMResponse(text=RESEARCH_PLAN_RESPONSE, model="claude-test", input_tokens=150, output_tokens=80),
        LLMResponse(text=SYNTHESIS_RESPONSE, model="claude-test", input_tokens=300, output_tokens=120),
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
        return_value=(_make_market_output(), 300, 100, 2)
    )

    clarification = await orch.clarify_idea("A tool to check if your side project idea already exists")
    assert clarification["is_clear"] is True

    research_plan = await orch.generate_research_plan("A tool to check if your side project idea already exists")
    assert len(research_plan["competitors"]) == 2

    competitor_output, market_output = await orch.run_research(
        "A tool to check if your side project idea already exists",
        research_plan,
    )
    assert len(competitor_output.competitors) == 2
    assert market_output is not None
    assert len(market_output.user_pain_points) == 2

    synthesis = await orch.run_synthesis(
        "A tool to check if your side project idea already exists",
        competitor_output,
        market_output,
    )
    assert isinstance(synthesis, SynthesisOutput)
    assert synthesis.recommendation == Recommendation.CAUTIOUS_GO
    assert len(synthesis.opportunity_scores) >= 1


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

    synthesis = _make_synthesis_output()

    build_complexity = await orch.run_build_complexity(
        "A tool to check if your side project idea already exists",
        synthesis,
    )
    assert build_complexity is not None
    assert build_complexity["complexity"] == "month-long"
    assert len(build_complexity["tools"]) == 3
    assert len(build_complexity["services_needed"]) == 2


def test_format_report_synthesis():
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
            use_case_fit="Post-build only.",
            source_urls=["https://producthunt.com"],
        )
    ])

    synthesis = _make_synthesis_output()

    report = format_report(
        idea="Pre-flight check for side projects",
        synthesis=synthesis,
        competitor_output=competitor_output,
    )

    assert "Ship or Skip" in report
    assert "ProductHunt" in report
    assert "Build Reality Check" not in report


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
            "pricing_tiers": [], "use_case_fit": "partial",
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
            "market_context": {
                "technology_shifts": [], "regulatory_changes": [],
                "cultural_behavioral_trends": [], "platform_ecosystem_changes": [],
                "macro_conditions": [],
            },
            "market_sizing": {
                "tam": "$1B", "tam_source": "Statista", "sam": "$100M",
                "sam_methodology": "TAM × 10%", "som": "$10M",
                "som_methodology": "SAM × 10%", "target_geography": "US",
                "confidence_note": "estimated",
            },
            "user_segments": [],
            "regulatory_landscape": {"key_regulations": [], "risks": [], "uncertainty_flags": []},
            "unit_economics": {
                "benchmark_cac": "$5", "benchmark_conversion_rate": "3%",
                "benchmark_retention": "D30: 10%", "benchmark_arpu": "$10/mo",
                "pricing_analysis": "Market supports $10/mo",
                "confidence_note": "estimated",
            },
            "source_urls": ["https://reddit.com/test"],
        }
    })

    synthesis_result = _make_synthesis_output()

    mock_orch = MagicMock()
    mock_orch.run_synthesis = AsyncMock(return_value=synthesis_result)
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

    # run_synthesis was called — research was NOT re-run
    mock_orch.run_synthesis.assert_called_once()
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

    synthesis_result = _make_synthesis_output()
    competitor_output = _make_competitor_output()
    market_output = _make_market_output()

    mock_orch = MagicMock()
    mock_orch.generate_research_plan = AsyncMock(return_value={
        "competitors": [{"name": "TestCo", "category": "direct", "why_included": "test"}],
        "search_keywords": {
            "market_trends": ["test"],
            "user_pain_points": ["test"],
            "market_sizing": [],
            "regulatory": [],
            "unit_economics": [],
            "competitor_deep_dive": [],
        },
        "research_scope": {
            "geography": "US",
            "segments_to_explore": [],
            "regulatory_areas": [],
            "time_horizon": "2023-2025",
        },
    })
    mock_orch.run_research = AsyncMock(return_value=(competitor_output, market_output))
    mock_orch.run_synthesis = AsyncMock(return_value=synthesis_result)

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
    mock_orch.run_synthesis.assert_called_once()
