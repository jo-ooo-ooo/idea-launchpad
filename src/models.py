from __future__ import annotations
from typing import Literal
from pydantic import BaseModel, Field
from enum import Enum


class CompetitorCategory(str, Enum):
    DIRECT = "direct"
    INDIRECT = "indirect"
    ADJACENT = "adjacent"
    FREE_ALTERNATIVE = "free_alternative"


class AppStoreRating(BaseModel):
    score: float = Field(ge=0, le=5)
    review_count: int = Field(ge=0)


class PricingTier(BaseModel):
    tier: str
    price: str
    key_features: str


class CompetitorEntry(BaseModel):
    name: str
    category: CompetitorCategory
    description: str
    monetization_model: str
    key_features: list[str]
    main_user_flow: str
    app_store_rating: AppStoreRating | None
    user_pain_points_satisfied: list[str]
    user_pain_points_unsatisfied: list[str]
    estimated_users: str
    pricing_tiers: list[PricingTier]
    use_case_fit: str
    source_urls: list[str]


class CompetitorResearchOutput(BaseModel):
    competitors: list[CompetitorEntry]


class RelativeSize(str, Enum):
    LARGE = "large"
    MEDIUM = "medium"
    SMALL = "small"


class UserPainPoint(BaseModel):
    pain_point: str
    severity: Literal["high", "medium", "low"]
    frequency: Literal["common", "occasional", "rare"]
    existing_solutions: str
    source_description: str
    source_url: str
    source_count: int = Field(ge=1)


class MarketContext(BaseModel):
    technology_shifts: list[str]
    regulatory_changes: list[str]
    cultural_behavioral_trends: list[str]
    platform_ecosystem_changes: list[str]
    macro_conditions: list[str]


class MarketSizing(BaseModel):
    tam: str
    tam_source: str
    sam: str
    sam_methodology: str
    som: str
    som_methodology: str
    target_geography: str
    confidence_note: str


class UserSegment(BaseModel):
    segment_name: str
    description: str
    estimated_relative_size: RelativeSize
    primary_pain_point: str
    distinguishing_behavior: str


class RegulatoryLandscape(BaseModel):
    key_regulations: list[str]
    risks: list[str]
    uncertainty_flags: list[str]


class UnitEconomics(BaseModel):
    benchmark_cac: str
    benchmark_conversion_rate: str
    benchmark_retention: str
    benchmark_arpu: str
    pricing_analysis: str
    confidence_note: str


class MarketResearchOutput(BaseModel):
    user_pain_points: list[UserPainPoint]
    market_context: MarketContext
    market_sizing: MarketSizing
    user_segments: list[UserSegment]
    regulatory_landscape: RegulatoryLandscape
    unit_economics: UnitEconomics
    source_urls: list[str]


class ConfidenceLevel(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class Recommendation(str, Enum):
    GO = "go"
    CAUTIOUS_GO = "cautious-go"
    DO_NOT_PROCEED = "do-not-proceed"


class DimensionScore(BaseModel):
    dimension_name: str
    evidence: str
    reasoning: str
    score: int = Field(ge=1, le=5)
    confidence: ConfidenceLevel
    data_gaps: list[str]


class CompetitorCategorySummary(BaseModel):
    category: str
    names: list[str]
    threat_level: Literal["high", "medium", "low"]
    summary: str


class CompetitiveLandscapeSummary(BaseModel):
    positioning_summary: str
    competitive_density: Literal["crowded", "moderate", "sparse"]
    key_differentiator_needed: str
    competitor_categories: list[CompetitorCategorySummary]


class PainPointPriority(BaseModel):
    pain_point: str
    severity: Literal["high", "medium", "low"]
    gap_assessment: str
    opportunity_size: str


class SegmentAssessment(BaseModel):
    segment_name: str
    size: Literal["large", "medium", "small"]
    willingness_to_pay: Literal["high", "medium", "low"]
    accessibility: Literal["easy", "moderate", "hard"]
    product_fit: Literal["strong", "moderate", "weak"]
    priority: Literal["high", "medium", "low"]
    rationale: str
    kill_reason: str | None


class Risk(BaseModel):
    risk: str
    likelihood: Literal["high", "medium", "low"]
    impact: Literal["high", "medium", "low"]
    mitigation: str


class SynthesisOutput(BaseModel):
    executive_summary: str
    opportunity_scores: list[DimensionScore] = Field(min_length=1)
    competitive_landscape: CompetitiveLandscapeSummary
    pain_point_priorities: list[PainPointPriority]
    segment_analysis: list[SegmentAssessment]
    key_risks: list[Risk]
    insufficient_data_flags: list[str]
    recommendation: Recommendation
    recommendation_narrative: str
