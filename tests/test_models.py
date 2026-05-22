import pytest
from pydantic import ValidationError
from src.models import (
    CompetitorEntry,
    CompetitorResearchOutput,
    UserPainPoint,
    MarketContext,
    MarketSizing,
    UserSegment,
    RegulatoryLandscape,
    MarketResearchOutput,
    ConfidenceLevel,
    DimensionScore,
    SynthesisOutput,
    Recommendation,
    PricingTier,
    UnitEconomics,
    CompetitiveLandscapeSummary,
    CompetitorCategorySummary,
    PainPointPriority,
    SegmentAssessment,
    Risk,
    CompetitorCategory,
    AppStoreRating,
    RelativeSize,
)


# --- CompetitorEntry tests ---

def test_competitor_entry_valid():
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
        estimated_users="82M+ MAU",
        pricing_tiers=[],
        use_case_fit="Direct competitor",
        source_urls=["https://notion.so"],
    )
    assert entry.use_case_fit == "Direct competitor"
    assert entry.estimated_users == "82M+ MAU"


def test_competitor_entry_invalid_category():
    with pytest.raises(ValidationError):
        CompetitorEntry(
            name="Notion",
            category="invalid_category",
            description="All-in-one workspace",
            monetization_model="Freemium",
            key_features=[],
            main_user_flow="Create pages",
            app_store_rating=None,
            user_pain_points_satisfied=[],
            user_pain_points_unsatisfied=[],
            estimated_users="82M+ MAU",
            pricing_tiers=[],
            use_case_fit="Direct competitor",
            source_urls=[],
        )


def test_competitor_entry_app_store_rating_optional():
    entry = CompetitorEntry(
        name="Notion",
        category=CompetitorCategory.DIRECT,
        description="All-in-one workspace",
        monetization_model="Freemium",
        key_features=[],
        main_user_flow="Create pages",
        app_store_rating=None,
        user_pain_points_satisfied=[],
        user_pain_points_unsatisfied=[],
        estimated_users="82M+ MAU",
        pricing_tiers=[],
        use_case_fit="Direct competitor",
        source_urls=[],
    )
    assert entry.app_store_rating is None


def test_competitor_research_output_valid():
    entry = CompetitorEntry(
        name="Notion",
        category=CompetitorCategory.DIRECT,
        description="All-in-one workspace",
        monetization_model="Freemium",
        key_features=["docs"],
        main_user_flow="Create pages",
        app_store_rating=None,
        user_pain_points_satisfied=[],
        user_pain_points_unsatisfied=[],
        estimated_users="82M+ MAU",
        pricing_tiers=[],
        use_case_fit="Direct competitor",
        source_urls=["https://notion.so"],
    )
    output = CompetitorResearchOutput(competitors=[entry])
    assert len(output.competitors) == 1


# --- UserPainPoint tests ---

def test_user_pain_point_valid():
    pp = UserPainPoint(
        pain_point="No offline mode",
        severity="high",
        frequency="common",
        existing_solutions="Manual workaround",
        source_description="App Store reviews",
        source_url="https://apps.apple.com/app",
        source_count=3,
    )
    assert pp.severity == "high"
    assert pp.frequency == "common"
    assert pp.source_count == 3


# --- MarketSizing tests ---

def test_market_sizing_valid():
    sizing = MarketSizing(
        tam="$15B global market",
        tam_source="Statista 2025",
        sam="$2B segment",
        sam_methodology="TAM × 20% share",
        som="$100M capture",
        som_methodology="SAM × 5% capture",
        target_geography="US",
        confidence_note="TAM sourced, rest estimated",
    )
    assert "Statista" in sizing.tam_source
    assert sizing.sam_methodology == "TAM × 20% share"


# --- MarketResearchOutput tests ---

def test_market_research_output_valid():
    output = MarketResearchOutput(
        user_pain_points=[
            UserPainPoint(
                pain_point="No offline mode",
                severity="high",
                frequency="common",
                existing_solutions="Manual workaround",
                source_description="App Store reviews",
                source_url="https://apps.apple.com/app",
                source_count=3,
            )
        ],
        market_context=MarketContext(
            technology_shifts=["AI improvements"],
            regulatory_changes=[],
            cultural_behavioral_trends=["Remote work"],
            platform_ecosystem_changes=[],
            macro_conditions=[],
        ),
        market_sizing=MarketSizing(
            tam="$15B global market",
            tam_source="Statista 2025",
            sam="$2B segment",
            sam_methodology="TAM × 20% share",
            som="$100M capture",
            som_methodology="SAM × 5% capture",
            target_geography="US",
            confidence_note="TAM sourced, rest estimated",
        ),
        user_segments=[
            UserSegment(
                segment_name="Corporate Professionals",
                description="Business users",
                estimated_relative_size=RelativeSize.MEDIUM,
                primary_pain_point="Time constraints",
                distinguishing_behavior="Commuters",
            )
        ],
        regulatory_landscape=RegulatoryLandscape(
            key_regulations=[], risks=[], uncertainty_flags=[],
        ),
        unit_economics=UnitEconomics(
            benchmark_cac="$5-15",
            benchmark_conversion_rate="3-7%",
            benchmark_retention="D30: 10%",
            benchmark_arpu="$8-15/mo",
            pricing_analysis="Market supports $10/mo",
            confidence_note="Reading app benchmarks",
        ),
        source_urls=["https://apps.apple.com/app"],
    )
    assert output.unit_economics.benchmark_cac == "$5-15"
    assert len(output.user_pain_points) == 1


# --- SynthesisOutput tests ---

def test_synthesis_output_valid():
    ds = DimensionScore(
        dimension_name="Market size",
        evidence="TAM $15B",
        reasoning="Large market",
        score=4,
        confidence=ConfidenceLevel.HIGH,
        data_gaps=[],
    )
    landscape = CompetitiveLandscapeSummary(
        positioning_summary="White space in speech practice",
        competitive_density="moderate",
        key_differentiator_needed="Real-time conversational AI",
        competitor_categories=[
            CompetitorCategorySummary(
                category="Direct", names=["Duolingo"], threat_level="high",
                summary="Dominant player",
            )
        ],
    )
    pain = PainPointPriority(
        pain_point="No affordable speaking practice",
        severity="high",
        gap_assessment="Existing solutions are expensive or low quality",
        opportunity_size="Core differentiator",
    )
    segment = SegmentAssessment(
        segment_name="Corporate",
        size="medium",
        willingness_to_pay="high",
        accessibility="easy",
        product_fit="strong",
        priority="high",
        rationale="High WTP, reachable",
        kill_reason=None,
    )
    risk = Risk(
        risk="Duolingo launches speech feature",
        likelihood="medium",
        impact="high",
        mitigation="Niche focus on German",
    )
    output = SynthesisOutput(
        executive_summary="Strong opportunity in German conversational practice.",
        opportunity_scores=[ds],
        competitive_landscape=landscape,
        pain_point_priorities=[pain],
        segment_analysis=[segment],
        key_risks=[risk],
        insufficient_data_flags=["Pricing sensitivity"],
        recommendation=Recommendation.GO,
        recommendation_narrative="Strong market timing with clear unmet need",
    )
    assert output.recommendation == Recommendation.GO
    assert len(output.opportunity_scores) == 1


# --- New model tests ---

def test_pricing_tier_valid():
    tier = PricingTier(tier="Premium", price="$12.99/mo", key_features="Unlimited + offline")
    assert tier.tier == "Premium"
    assert tier.price == "$12.99/mo"


def test_unit_economics_valid():
    ue = UnitEconomics(
        benchmark_cac="$5-15 for education apps (Adjust 2024 report)",
        benchmark_conversion_rate="2-5% free-to-paid for language apps (Statista)",
        benchmark_retention="D1: 40%, D7: 20%, D30: 10% for education apps",
        benchmark_arpu="$8-15/month for language subscription apps",
        pricing_analysis="Competitors charge $7-15/month; market supports premium pricing at $12.99",
        confidence_note="Benchmarks from education apps category; exact language app data limited",
    )
    assert "Adjust" in ue.benchmark_cac


def test_competitive_landscape_summary_valid():
    summary = CompetitiveLandscapeSummary(
        positioning_summary="White space in hands-free conversational practice",
        competitive_density="moderate",
        key_differentiator_needed="Real-time speech practice with native-like feedback",
        competitor_categories=[
            CompetitorCategorySummary(
                category="Direct apps",
                names=["Duolingo", "Babbel"],
                threat_level="high",
                summary="Established players with large user bases",
            )
        ],
    )
    assert summary.competitive_density == "moderate"
    assert len(summary.competitor_categories) == 1


def test_competitor_category_summary_valid():
    cat = CompetitorCategorySummary(
        category="Tutoring platforms",
        names=["italki", "Preply"],
        threat_level="medium",
        summary="Solve speaking practice but expensive and unscalable",
    )
    assert cat.threat_level == "medium"


def test_pain_point_priority_valid():
    pp = PainPointPriority(
        pain_point="No affordable way to practice speaking",
        severity="high",
        gap_assessment="Existing apps focus on reading/writing; speaking add-ons are basic",
        opportunity_size="Core differentiator for 60% of language learners who cite speaking as primary goal",
    )
    assert pp.severity == "high"


def test_segment_assessment_valid():
    seg = SegmentAssessment(
        segment_name="Corporate Professionals",
        size="medium",
        willingness_to_pay="high",
        accessibility="easy",
        product_fit="strong",
        priority="high",
        rationale="High WTP, easy to reach via LinkedIn/B2B, product fits commuter use case",
        kill_reason=None,
    )
    assert seg.priority == "high"
    assert seg.kill_reason is None


def test_segment_assessment_with_kill_reason():
    seg = SegmentAssessment(
        segment_name="Under-18 Students",
        size="large",
        willingness_to_pay="low",
        accessibility="hard",
        product_fit="moderate",
        priority="low",
        rationale="Large segment but requires institutional sales",
        kill_reason="Requires institutional sales; no purchasing power",
    )
    assert seg.kill_reason is not None


def test_risk_valid():
    risk = Risk(
        risk="Duolingo launches competing speech feature",
        likelihood="medium",
        impact="high",
        mitigation="Focus on niche (German) and depth over breadth",
    )
    assert risk.likelihood == "medium"


def test_competitor_entry_free_alternative_category():
    entry = CompetitorEntry(
        name="YouTube German channels",
        category="free_alternative",
        description="Free German learning content on YouTube",
        monetization_model="Ad-supported",
        key_features=["Free lessons", "Native speaker content"],
        main_user_flow="Search → watch → repeat",
        app_store_rating=None,
        user_pain_points_satisfied=["Free", "Native pronunciation"],
        user_pain_points_unsatisfied=["No structure", "No feedback"],
        estimated_users="Millions of views across channels",
        pricing_tiers=[],
        use_case_fit="Weak fit — passive listening, no interactive practice or progress tracking",
        source_urls=["https://example.com/youtube-german"],
    )
    assert entry.category == "free_alternative"
    assert entry.estimated_users == "Millions of views across channels"
    assert entry.pricing_tiers == []


def test_competitor_entry_with_pricing_tiers():
    entry = CompetitorEntry(
        name="Babbel",
        category="direct",
        description="Language learning app",
        monetization_model="Subscription",
        key_features=["Grammar", "Vocabulary"],
        main_user_flow="Lesson → practice → review",
        app_store_rating={"score": 4.5, "review_count": 200000},
        user_pain_points_satisfied=["Structured curriculum"],
        user_pain_points_unsatisfied=["Limited speaking practice"],
        estimated_users="10M+ downloads",
        pricing_tiers=[
            {"tier": "Monthly", "price": "$14.99/mo", "key_features": "Full access"},
            {"tier": "Annual", "price": "$6.99/mo", "key_features": "Full access, billed annually"},
        ],
        use_case_fit="Moderate fit — good for grammar but weak on conversational practice",
        source_urls=["https://babbel.com"],
    )
    assert len(entry.pricing_tiers) == 2
    assert entry.pricing_tiers[0].tier == "Monthly"


def test_user_pain_point_with_severity():
    pp = UserPainPoint(
        pain_point="Speaking practice is too expensive with tutors",
        severity="high",
        frequency="common",
        existing_solutions="Use italki ($15-30/hour) or language exchange apps",
        source_description="Reddit r/languagelearning multiple threads",
        source_url="https://reddit.com/r/languagelearning/abc",
        source_count=5,
    )
    assert pp.severity == "high"
    assert pp.frequency == "common"
    assert pp.source_count == 5


def test_market_sizing_with_methodology():
    sizing = MarketSizing(
        tam="$15B global language learning market (HolonIQ 2025)",
        tam_source="HolonIQ 2025 Language Learning Market Report, published Jan 2025",
        sam="$2.7B = TAM $15B × 18% German language share (Ethnologue) × estimated mobile penetration",
        sam_methodology="TAM × German language share (18% of language learners per Ethnologue) × 100% mobile-first (all competitors are mobile)",
        som="$135M = SAM $2.7B × 5% realistic capture in year 3",
        som_methodology="SAM × 5% market share target based on Babbel's early growth trajectory in German market",
        target_geography="Germany, Austria, Switzerland (DACH region)",
        confidence_note="TAM is sourced; SAM uses estimated German share; SOM is projected",
    )
    assert "HolonIQ" in sizing.tam_source
    assert "methodology" not in sizing.tam


def test_market_research_output_with_unit_economics():
    output = MarketResearchOutput(
        user_pain_points=[
            UserPainPoint(
                pain_point="Can't practice speaking affordably",
                severity="high",
                frequency="common",
                existing_solutions="Tutors, language exchanges",
                source_description="Reddit",
                source_url="https://reddit.com/test",
                source_count=3,
            )
        ],
        market_context=MarketContext(
            technology_shifts=["AI speech recognition improving"],
            regulatory_changes=[],
            cultural_behavioral_trends=["Remote work driving language learning"],
            platform_ecosystem_changes=[],
            macro_conditions=[],
        ),
        market_sizing=MarketSizing(
            tam="$15B global language learning (HolonIQ 2025)",
            tam_source="HolonIQ 2025",
            sam="$2.7B German language segment",
            sam_methodology="TAM × 18% German share",
            som="$135M capture target",
            som_methodology="SAM × 5% market share",
            target_geography="DACH region",
            confidence_note="TAM sourced, rest estimated",
        ),
        user_segments=[
            UserSegment(
                segment_name="Corporate Professionals",
                description="Business users learning German",
                estimated_relative_size="medium",
                primary_pain_point="Speaking skills for meetings",
                distinguishing_behavior="Commuters, time-constrained",
            )
        ],
        regulatory_landscape=RegulatoryLandscape(
            key_regulations=[], risks=[], uncertainty_flags=[],
        ),
        unit_economics=UnitEconomics(
            benchmark_cac="$5-15",
            benchmark_conversion_rate="2-5%",
            benchmark_retention="D30: 10%",
            benchmark_arpu="$8-15/mo",
            pricing_analysis="Market supports $12.99/mo",
            confidence_note="Education app benchmarks",
        ),
        source_urls=["https://reddit.com/test"],
    )
    assert output.unit_economics.benchmark_cac == "$5-15"


def test_synthesis_output_new_structure():
    ds = DimensionScore(
        dimension_name="Market size",
        evidence="TAM $15B",
        reasoning="Large market",
        score=4,
        confidence=ConfidenceLevel.HIGH,
        data_gaps=[],
    )
    landscape = CompetitiveLandscapeSummary(
        positioning_summary="White space in speech practice",
        competitive_density="moderate",
        key_differentiator_needed="Real-time conversational AI",
        competitor_categories=[
            CompetitorCategorySummary(
                category="Direct", names=["Duolingo"], threat_level="high",
                summary="Dominant player",
            )
        ],
    )
    pain = PainPointPriority(
        pain_point="No affordable speaking practice",
        severity="high",
        gap_assessment="Existing solutions are expensive or low quality",
        opportunity_size="Core differentiator",
    )
    segment = SegmentAssessment(
        segment_name="Corporate",
        size="medium",
        willingness_to_pay="high",
        accessibility="easy",
        product_fit="strong",
        priority="high",
        rationale="High WTP, reachable",
        kill_reason=None,
    )
    risk = Risk(
        risk="Duolingo launches speech feature",
        likelihood="medium",
        impact="high",
        mitigation="Niche focus on German",
    )
    output = SynthesisOutput(
        executive_summary="Strong opportunity in German conversational practice. Key risk is incumbent response.",
        opportunity_scores=[ds],
        competitive_landscape=landscape,
        pain_point_priorities=[pain],
        segment_analysis=[segment],
        key_risks=[risk],
        insufficient_data_flags=["Pricing sensitivity"],
        recommendation=Recommendation.GO,
        recommendation_narrative="Strong market timing with clear unmet need",
    )
    assert output.executive_summary.startswith("Strong")
    assert len(output.opportunity_scores) == 1
    assert output.competitive_landscape.competitive_density == "moderate"
    assert len(output.pain_point_priorities) == 1
    assert len(output.segment_analysis) == 1
    assert len(output.key_risks) == 1
    assert output.recommendation == Recommendation.GO
