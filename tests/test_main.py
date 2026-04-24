# tests/test_main.py
import pytest
from src.main import format_report
from src.models import (
    CompetitorEntry, CompetitorCategory, CompetitorResearchOutput,
    GapSynthesisOutput, SolutionCompleteness,
    BuildComplexityOutput, BuildComplexity, BuildTool, ServiceRequired,
)


def make_competitor_output():
    return CompetitorResearchOutput(competitors=[
        CompetitorEntry(
            name="ProductHunt",
            category=CompetitorCategory.DIRECT,
            description="Product discovery platform",
            monetization_model="Freemium",
            key_features=["launches", "upvotes"],
            main_user_flow="Submit product, get upvotes",
            app_store_rating=None,
            user_pain_points_satisfied=["exposure"],
            user_pain_points_unsatisfied=["no gap analysis", "no validation"],
            estimated_users="5M MAU",
            pricing_tiers=[],
            solution_completeness_note="Covers discovery only — no structured gap analysis.",
            source_urls=["https://producthunt.com"],
        )
    ])


def make_gap_synthesis():
    return GapSynthesisOutput(
        gap_summary="Existing tools cover discovery but not structured gap analysis for solo builders.",
        solution_completeness=SolutionCompleteness.PARTIALLY_COVERED,
        top_complaints=["no gap analysis", "no build assessment", "manual research required"],
        gap_confidence="high",
        source_count=6,
    )


def make_build_complexity():
    return BuildComplexityOutput(
        minimal_cycle="User enters idea → CLI returns gap summary",
        tools=[
            BuildTool(tool="Lovable", use_case="Web frontend if needed", shortcut_level="replaces"),
            BuildTool(tool="n8n", use_case="Search automation", shortcut_level="accelerates"),
        ],
        services_needed=[
            ServiceRequired(service="Anthropic API", why_needed="LLM calls", cost_note="paid"),
            ServiceRequired(service="Tavily API", why_needed="web search", cost_note="paid"),
        ],
        complexity=BuildComplexity.MONTH_LONG,
        biggest_unknowns=["How to rank gap evidence quality", "Whether CLI is sufficient"],
    )


def test_format_report_gap_only_contains_required_sections():
    report = format_report(
        clarified_idea="A pre-flight check for side project ideas",
        gap_synthesis=make_gap_synthesis(),
        competitor_output=make_competitor_output(),
    )
    assert "# Ship or Skip" in report
    assert "## Gap Summary" in report
    assert "## Competitors" in report
    assert "## Top Complaints" in report
    assert "## Build Reality Check" not in report


def test_format_report_gap_only_shows_solution_completeness():
    report = format_report(
        clarified_idea="test",
        gap_synthesis=make_gap_synthesis(),
        competitor_output=make_competitor_output(),
    )
    assert "partially-covered" in report


def test_format_report_gap_only_lists_competitors():
    report = format_report(
        clarified_idea="test",
        gap_synthesis=make_gap_synthesis(),
        competitor_output=make_competitor_output(),
    )
    assert "ProductHunt" in report
    assert "Covers discovery only" in report


def test_format_report_gap_only_shows_top_complaints():
    report = format_report(
        clarified_idea="test",
        gap_synthesis=make_gap_synthesis(),
        competitor_output=make_competitor_output(),
    )
    assert "no gap analysis" in report
    assert "no build assessment" in report


def test_format_report_full_contains_build_section():
    report = format_report(
        clarified_idea="test",
        gap_synthesis=make_gap_synthesis(),
        competitor_output=make_competitor_output(),
        build_complexity=make_build_complexity(),
    )
    assert "## Build Reality Check" in report
    assert "Lovable" in report
    assert "month-long" in report


def test_format_report_full_shows_services_needed():
    report = format_report(
        clarified_idea="test",
        gap_synthesis=make_gap_synthesis(),
        competitor_output=make_competitor_output(),
        build_complexity=make_build_complexity(),
    )
    assert "Anthropic API" in report
    assert "Tavily API" in report


def test_format_report_full_shows_biggest_unknowns():
    report = format_report(
        clarified_idea="test",
        gap_synthesis=make_gap_synthesis(),
        competitor_output=make_competitor_output(),
        build_complexity=make_build_complexity(),
    )
    assert "How to rank gap evidence quality" in report


def test_format_report_shows_gap_confidence():
    report = format_report(
        clarified_idea="test",
        gap_synthesis=make_gap_synthesis(),
        competitor_output=make_competitor_output(),
    )
    assert "high" in report
