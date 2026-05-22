import pytest
from src.main import format_report
from src.models import (
    SynthesisOutput, DimensionScore, Recommendation,
    ConfidenceLevel, CompetitiveLandscapeSummary,
    CompetitorCategorySummary, PainPointPriority,
    SegmentAssessment, Risk, CompetitorResearchOutput,
    CompetitorEntry,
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


def make_competitor_output():
    return CompetitorResearchOutput(competitors=[
        CompetitorEntry(
            name="Duolingo",
            category="direct",
            description="Gamified language learning",
            monetization_model="Freemium",
            key_features=["Gamification", "Streaks"],
            main_user_flow="Open → lesson → streak",
            app_store_rating=None,
            user_pain_points_satisfied=["Free", "Fun"],
            user_pain_points_unsatisfied=["No speaking practice"],
            estimated_users="500M+ downloads",
            pricing_tiers=[],
            use_case_fit="Weak fit — no real conversational practice",
            source_urls=["https://duolingo.com"],
        )
    ])


def test_format_report_executive_summary():
    md = format_report("My idea", make_synthesis(), make_competitor_output())
    assert "## Executive Summary" in md
    assert "Strong opportunity" in md


def test_format_report_opportunity_scores():
    md = format_report("My idea", make_synthesis(), make_competitor_output())
    assert "## Opportunity Scores" in md
    assert "Market size" in md
    assert "4/5" in md


def test_format_report_competitive_landscape():
    md = format_report("My idea", make_synthesis(), make_competitor_output())
    assert "## Competitive Landscape" in md
    assert "moderate" in md
    assert "Direct apps" in md
    assert "Duolingo" in md


def test_format_report_pain_point_priorities():
    md = format_report("My idea", make_synthesis(), make_competitor_output())
    assert "## Pain Point Priorities" in md
    assert "No affordable speaking practice" in md


def test_format_report_target_segments():
    md = format_report("My idea", make_synthesis(), make_competitor_output())
    assert "## Target Segments" in md
    assert "Corporate Professionals" in md
    assert "Under-18 Students" in md
    assert "Requires institutional sales" in md


def test_format_report_key_risks():
    md = format_report("My idea", make_synthesis(), make_competitor_output())
    assert "## Key Risks" in md
    assert "Duolingo launches speech feature" in md


def test_format_report_insufficient_data():
    md = format_report("My idea", make_synthesis(), make_competitor_output())
    assert "Pricing sensitivity" in md


def test_format_report_recommendation():
    md = format_report("My idea", make_synthesis(), make_competitor_output())
    assert "GO" in md


def test_format_report_competitor_section():
    md = format_report("My idea", make_synthesis(), make_competitor_output())
    assert "Duolingo" in md
