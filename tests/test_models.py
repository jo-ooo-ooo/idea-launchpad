import pytest
from pydantic import ValidationError
from src.models import CompetitorEntry, CompetitorResearchOutput


def test_competitor_entry_valid():
    entry = CompetitorEntry(
        name="Notion",
        category="direct",
        description="All-in-one workspace for notes and docs",
        monetization_model="Freemium with team plans",
        key_features=["Blocks editor", "Database views", "Templates"],
        main_user_flow="Create page → add blocks → organize in sidebar",
        app_store_rating={"score": 4.7, "review_count": 125000},
        user_pain_points_satisfied=["Flexible structure", "Good templates"],
        user_pain_points_unsatisfied=["Slow on mobile", "Offline mode lacking"],
        source_urls=["https://example.com/notion-review"],
    )
    assert entry.name == "Notion"
    assert entry.category == "direct"


def test_competitor_entry_invalid_category():
    with pytest.raises(ValidationError):
        CompetitorEntry(
            name="Test",
            category="unknown",
            description="Test",
            monetization_model="Free",
            key_features=[],
            main_user_flow="Test",
            app_store_rating=None,
            user_pain_points_satisfied=[],
            user_pain_points_unsatisfied=[],
            source_urls=[],
        )


def test_competitor_entry_app_store_rating_optional():
    entry = CompetitorEntry(
        name="Test",
        category="indirect",
        description="Test",
        monetization_model="Free",
        key_features=[],
        main_user_flow="Test",
        app_store_rating=None,
        user_pain_points_satisfied=[],
        user_pain_points_unsatisfied=[],
        source_urls=[],
    )
    assert entry.app_store_rating is None


def test_competitor_research_output_valid():
    entry = CompetitorEntry(
        name="Notion",
        category="direct",
        description="All-in-one workspace",
        monetization_model="Freemium",
        key_features=["Blocks"],
        main_user_flow="Create → edit",
        app_store_rating=None,
        user_pain_points_satisfied=["Flexible"],
        user_pain_points_unsatisfied=["Slow"],
        source_urls=["https://example.com"],
    )
    output = CompetitorResearchOutput(competitors=[entry])
    assert len(output.competitors) == 1


from src.models import (
    UserPainPoint,
    MarketContext,
    MarketSizing,
    UserSegment,
    RegulatoryLandscape,
    MarketResearchOutput,
)


def test_user_pain_point_valid():
    pp = UserPainPoint(
        pain_point="Can't read Korean comics without translation",
        source_description="Reddit r/manhwa thread",
        source_url="https://reddit.com/r/manhwa/abc",
    )
    assert pp.pain_point.startswith("Can't")


def test_market_sizing_valid():
    sizing = MarketSizing(
        tam="$15B global digital comics market",
        sam="$3B English-speaking manga/manhwa readers",
        som="$150M US-based manhwa readers willing to pay for translation tools",
        target_geography="United States — largest English-speaking manhwa audience",
    )
    assert "15B" in sizing.tam


def test_user_segment_valid():
    seg = UserSegment(
        segment_name="Casual K-comic readers",
        description="Read 1-3 series, mostly free platforms",
        estimated_relative_size="large",
        primary_pain_point="No easy way to read untranslated series",
        distinguishing_behavior="Browse by recommendation, not by search",
    )
    assert seg.estimated_relative_size == "large"


def test_user_segment_invalid_size():
    with pytest.raises(ValidationError):
        UserSegment(
            segment_name="Test",
            description="Test",
            estimated_relative_size="huge",
            primary_pain_point="Test",
            distinguishing_behavior="Test",
        )


def test_market_research_output_valid():
    output = MarketResearchOutput(
        user_pain_points=[
            UserPainPoint(
                pain_point="Translation quality is poor",
                source_description="Reddit thread",
                source_url="https://reddit.com/r/test",
            )
        ],
        market_context=MarketContext(
            technology_shifts=["OCR + LLM translation improving rapidly"],
            regulatory_changes=["Korean copyright enforcement increasing"],
            cultural_behavioral_trends=["K-content global popularity surging"],
            platform_ecosystem_changes=["Webtoon expanding English catalog"],
            macro_conditions=[],
        ),
        market_sizing=MarketSizing(
            tam="$15B global digital comics",
            sam="$3B English-speaking segment",
            som="$150M reachable US segment",
            target_geography="United States",
        ),
        user_segments=[
            UserSegment(
                segment_name="Power readers",
                description="Read 10+ series weekly",
                estimated_relative_size="small",
                primary_pain_point="Not enough translated content",
                distinguishing_behavior="Use multiple platforms, pay for premium",
            )
        ],
        regulatory_landscape=RegulatoryLandscape(
            key_regulations=["DMCA applies to translated content"],
            risks=["Copyright claims from Korean publishers"],
            uncertainty_flags=["AI-generated translations legal status unclear"],
        ),
        source_urls=["https://example.com"],
    )
    assert len(output.user_pain_points) == 1
    assert len(output.user_segments) == 1


from src.models import (
    ConfidenceLevel,
    DimensionScore,
    SegmentSummary,
    SynthesisOutput,
    Recommendation,
)


def test_dimension_score_valid():
    ds = DimensionScore(
        dimension_name="Market size",
        evidence="TAM estimated at $15B based on 3 sources",
        reasoning="Large addressable market with clear growth trajectory",
        score=4,
        confidence=ConfidenceLevel.HIGH,
        data_gaps=["No primary research on willingness to pay"],
    )
    assert ds.score == 4
    assert ds.confidence == ConfidenceLevel.HIGH


def test_dimension_score_invalid_range():
    with pytest.raises(ValidationError):
        DimensionScore(
            dimension_name="Market size",
            evidence="Test",
            reasoning="Test",
            score=6,
            confidence=ConfidenceLevel.HIGH,
            data_gaps=[],
        )


def test_dimension_score_zero_invalid():
    with pytest.raises(ValidationError):
        DimensionScore(
            dimension_name="Market size",
            evidence="Test",
            reasoning="Test",
            score=0,
            confidence=ConfidenceLevel.HIGH,
            data_gaps=[],
        )


def test_synthesis_output_valid():
    ds = DimensionScore(
        dimension_name="Market size",
        evidence="TAM $15B from multiple sources",
        reasoning="Large and growing",
        score=4,
        confidence=ConfidenceLevel.HIGH,
        data_gaps=[],
    )
    seg = SegmentSummary(
        segment_name="Power readers",
        assessment="Most promising — high willingness to pay, clear pain point",
        priority="high",
    )
    output = SynthesisOutput(
        dimension_scores=[ds],
        segments_summary=[seg],
        insufficient_data_flags=["Pricing sensitivity data missing"],
        recommendation=Recommendation.GO,
        recommendation_narrative="Strong market with clear unmet need",
    )
    assert output.recommendation == Recommendation.GO
    assert len(output.dimension_scores) == 1


def test_synthesis_recommendation_values():
    assert Recommendation.GO == "go"
    assert Recommendation.CAUTIOUS_GO == "cautious-go"
    assert Recommendation.DO_NOT_PROCEED == "do-not-proceed"
