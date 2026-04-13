# tests/test_main.py
import pytest
from src.main import format_synthesis_markdown
from src.models import (
    SynthesisOutput, DimensionScore, Recommendation,
    ConfidenceLevel, CompetitiveLandscapeSummary,
    CompetitorCategorySummary, PainPointPriority,
    SegmentAssessment, Risk,
)


def make_synthesis():
    return SynthesisOutput(
        executive_summary="Strong opportunity in conversational German practice. Key risk is incumbent response from Duolingo.",
        opportunity_scores=[
            DimensionScore(
                dimension_name="Market size",
                evidence="TAM $15B",
                reasoning="Large market",
                score=4,
                confidence=ConfidenceLevel.HIGH,
                data_gaps=["No primary research"],
            )
        ],
        competitive_landscape=CompetitiveLandscapeSummary(
            positioning_summary="White space in speech practice",
            competitive_density="moderate",
            key_differentiator_needed="Real-time conversational AI",
            competitor_categories=[
                CompetitorCategorySummary(
                    category="Direct apps",
                    names=["Duolingo", "Babbel"],
                    threat_level="high",
                    summary="Dominant players with large user bases",
                )
            ],
        ),
        pain_point_priorities=[
            PainPointPriority(
                pain_point="No affordable speaking practice",
                severity="high",
                gap_assessment="Existing solutions expensive or low quality",
                opportunity_size="Core differentiator",
            )
        ],
        segment_analysis=[
            SegmentAssessment(
                segment_name="Corporate Professionals",
                size="medium",
                willingness_to_pay="high",
                accessibility="easy",
                product_fit="strong",
                priority="high",
                rationale="High WTP, reachable, product fits commuter use case",
                kill_reason=None,
            ),
            SegmentAssessment(
                segment_name="Under-18 Students",
                size="large",
                willingness_to_pay="low",
                accessibility="hard",
                product_fit="moderate",
                priority="low",
                rationale="Large segment but hard to reach",
                kill_reason="Requires institutional sales; no purchasing power",
            ),
        ],
        key_risks=[
            Risk(
                risk="Duolingo launches speech feature",
                likelihood="medium",
                impact="high",
                mitigation="Niche focus on German depth",
            )
        ],
        insufficient_data_flags=["Pricing sensitivity"],
        recommendation=Recommendation.GO,
        recommendation_narrative="Strong fundamentals.",
    )


def test_format_synthesis_markdown_executive_summary():
    md = format_synthesis_markdown("My idea", make_synthesis())
    assert "## Executive Summary" in md
    assert "Strong opportunity" in md


def test_format_synthesis_markdown_opportunity_scores():
    md = format_synthesis_markdown("My idea", make_synthesis())
    assert "## Opportunity Scores" in md
    assert "Market size" in md
    assert "Score: 4/5" in md


def test_format_synthesis_markdown_competitive_landscape():
    md = format_synthesis_markdown("My idea", make_synthesis())
    assert "## Competitive Landscape" in md
    assert "moderate" in md
    assert "Direct apps" in md
    assert "Duolingo" in md


def test_format_synthesis_markdown_pain_point_priorities():
    md = format_synthesis_markdown("My idea", make_synthesis())
    assert "## Pain Point Priorities" in md
    assert "No affordable speaking practice" in md


def test_format_synthesis_markdown_target_segments():
    md = format_synthesis_markdown("My idea", make_synthesis())
    assert "## Target Segments" in md
    assert "Corporate Professionals" in md
    assert "Under-18 Students" in md
    assert "Requires institutional sales" in md


def test_format_synthesis_markdown_key_risks():
    md = format_synthesis_markdown("My idea", make_synthesis())
    assert "## Key Risks" in md
    assert "Duolingo launches speech feature" in md


def test_format_synthesis_markdown_insufficient_data():
    md = format_synthesis_markdown("My idea", make_synthesis())
    assert "## Insufficient Data Flags" in md
    assert "Pricing sensitivity" in md


def test_format_synthesis_markdown_recommendation():
    md = format_synthesis_markdown("My idea", make_synthesis())
    assert "**Recommendation: GO**" in md


def test_format_synthesis_markdown_no_sources():
    md = format_synthesis_markdown("My idea", make_synthesis())
    assert "## Sources" not in md


def test_format_synthesis_markdown_with_competitor_sources():
    sources = {
        "competitors": [
            {"name": "Duolingo", "urls": ["https://duolingo.com"]},
        ],
        "market": [],
    }
    md = format_synthesis_markdown("My idea", make_synthesis(), sources)
    assert "## Sources" in md
    assert "### Competitor Research" in md
    assert "**Duolingo**" in md


def test_format_synthesis_markdown_with_market_sources():
    sources = {
        "competitors": [],
        "market": ["https://statista.com/abc"],
    }
    md = format_synthesis_markdown("My idea", make_synthesis(), sources)
    assert "## Sources" in md
    assert "### Market Research" in md


def test_format_synthesis_markdown_with_both_sources():
    sources = {
        "competitors": [{"name": "Babbel", "urls": ["https://babbel.com"]}],
        "market": ["https://spherical.com"],
    }
    md = format_synthesis_markdown("My idea", make_synthesis(), sources)
    assert "### Competitor Research" in md
    assert "### Market Research" in md


def test_format_synthesis_markdown_empty_sources_dict():
    sources = {"competitors": [], "market": []}
    md = format_synthesis_markdown("My idea", make_synthesis(), sources)
    assert "## Sources" not in md
