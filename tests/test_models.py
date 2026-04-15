import pytest
from pydantic import ValidationError
from src.models import (
    CompetitorEntry, CompetitorCategory,
    UserPainPoint, GapEvidenceOutput,
    SolutionCompleteness, GapSynthesisOutput,
    BuildComplexity, BuildTool, ServiceRequired, BuildComplexityOutput,
)


def test_competitor_entry_has_solution_completeness_note():
    entry = CompetitorEntry(
        name="Notion",
        category=CompetitorCategory.DIRECT,
        description="All-in-one workspace",
        monetization_model="Freemium",
        key_features=["docs", "databases"],
        main_user_flow="Create pages",
        app_store_rating=None,
        user_pain_points_satisfied=["flexible"],
        user_pain_points_unsatisfied=["slow mobile"],
        estimated_users="30M+ users",
        pricing_tiers=[],
        solution_completeness_note="Partially solves the problem — covers docs but lacks automation.",
        source_urls=["https://notion.so"],
    )
    assert entry.solution_completeness_note == "Partially solves the problem — covers docs but lacks automation."


def test_competitor_entry_missing_solution_completeness_note_raises():
    with pytest.raises(ValidationError):
        CompetitorEntry(
            name="Notion",
            category=CompetitorCategory.DIRECT,
            description="All-in-one workspace",
            monetization_model="Freemium",
            key_features=[],
            main_user_flow="Create pages",
            app_store_rating=None,
            user_pain_points_satisfied=[],
            user_pain_points_unsatisfied=[],
            estimated_users="30M+ users",
            pricing_tiers=[],
            # solution_completeness_note missing
            source_urls=[],
        )


def test_gap_evidence_output():
    pain_point = UserPainPoint(
        pain_point="No offline mode",
        severity="high",
        frequency="common",
        existing_solutions="None found",
        source_description="App Store reviews",
        source_url="https://apps.apple.com/app",
        source_count=12,
    )
    output = GapEvidenceOutput(
        user_pain_points=[pain_point],
        source_urls=["https://apps.apple.com/app"],
    )
    assert len(output.user_pain_points) == 1
    assert output.source_urls[0] == "https://apps.apple.com/app"


def test_gap_synthesis_output():
    output = GapSynthesisOutput(
        gap_summary="Existing tools cover discovery but fail at workflow integration.",
        solution_completeness=SolutionCompleteness.PARTIALLY_COVERED,
        top_complaints=["no API", "poor mobile UX"],
        gap_confidence="high",
        source_count=5,
    )
    assert output.solution_completeness == SolutionCompleteness.PARTIALLY_COVERED
    assert output.gap_confidence == "high"


def test_gap_synthesis_invalid_confidence_raises():
    with pytest.raises(ValidationError):
        GapSynthesisOutput(
            gap_summary="test",
            solution_completeness=SolutionCompleteness.WELL_COVERED,
            top_complaints=[],
            gap_confidence="maybe",  # invalid
            source_count=1,
        )


def test_gap_synthesis_invalid_source_count_raises():
    with pytest.raises(ValidationError):
        GapSynthesisOutput(
            gap_summary="test",
            solution_completeness=SolutionCompleteness.WELL_COVERED,
            top_complaints=[],
            gap_confidence="high",
            source_count=0,  # invalid - must be ge=1
        )


def test_build_complexity_output():
    output = BuildComplexityOutput(
        minimal_cycle="User enters idea → sees gap summary",
        tools=[
            BuildTool(tool="Lovable", use_case="Frontend UI", shortcut_level="replaces"),
            BuildTool(tool="n8n", use_case="Search orchestration", shortcut_level="accelerates"),
        ],
        services_needed=[
            ServiceRequired(service="Tavily API", why_needed="web search", cost_note="paid"),
        ],
        complexity=BuildComplexity.MONTH_LONG,
        biggest_unknowns=["How to rank gap evidence quality"],
    )
    assert output.complexity == BuildComplexity.MONTH_LONG
    assert output.tools[0].shortcut_level == "replaces"


def test_build_tool_invalid_shortcut_level_raises():
    with pytest.raises(ValidationError):
        BuildTool(tool="X", use_case="Y", shortcut_level="maybe")  # invalid


def test_old_market_research_output_removed():
    import src.models as m
    assert not hasattr(m, "MarketResearchOutput")
    assert not hasattr(m, "SynthesisOutput")
    assert not hasattr(m, "MarketSizing")
    assert not hasattr(m, "UnitEconomics")
    assert not hasattr(m, "RegulatoryLandscape")
    assert not hasattr(m, "UserSegment")
    assert not hasattr(m, "SegmentAssessment")
    assert not hasattr(m, "DimensionScore")
    assert not hasattr(m, "Risk")
    assert not hasattr(m, "Recommendation")
    assert not hasattr(m, "RelativeSize")
    assert not hasattr(m, "ConfidenceLevel")
    assert not hasattr(m, "MarketContext")
    assert not hasattr(m, "CompetitorCategorySummary")
    assert not hasattr(m, "CompetitiveLandscapeSummary")
    assert not hasattr(m, "PainPointPriority")
