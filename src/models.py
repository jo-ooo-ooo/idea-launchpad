from __future__ import annotations
from pydantic import BaseModel, Field
from typing import Literal
from enum import Enum


class CompetitorCategory(str, Enum):
    DIRECT = "direct"
    INDIRECT = "indirect"
    ADJACENT = "adjacent"


class AppStoreRating(BaseModel):
    score: float = Field(ge=0, le=5)
    review_count: int = Field(ge=0)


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
    source_urls: list[str]


class CompetitorResearchOutput(BaseModel):
    competitors: list[CompetitorEntry]


class RelativeSize(str, Enum):
    LARGE = "large"
    MEDIUM = "medium"
    SMALL = "small"


class UserPainPoint(BaseModel):
    pain_point: str
    source_description: str
    source_url: str


class MarketContext(BaseModel):
    technology_shifts: list[str]
    regulatory_changes: list[str]
    cultural_behavioral_trends: list[str]
    platform_ecosystem_changes: list[str]
    macro_conditions: list[str]


class MarketSizing(BaseModel):
    tam: str
    sam: str
    som: str
    target_geography: str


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


class MarketResearchOutput(BaseModel):
    user_pain_points: list[UserPainPoint]
    market_context: MarketContext
    market_sizing: MarketSizing
    user_segments: list[UserSegment]
    regulatory_landscape: RegulatoryLandscape
    source_urls: list[str]


class ConfidenceLevel(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class Recommendation(str, Enum):
    GO = "go"
    CAUTIOUS_GO = "cautious-go"
    DO_NOT_PROCEED = "do-not-proceed"


class SegmentPriority(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class DimensionScore(BaseModel):
    dimension_name: str
    evidence: str
    reasoning: str
    score: int = Field(ge=1, le=5)
    confidence: ConfidenceLevel
    data_gaps: list[str]


class SegmentSummary(BaseModel):
    segment_name: str
    assessment: str
    priority: SegmentPriority


class SynthesisOutput(BaseModel):
    dimension_scores: list[DimensionScore]
    segments_summary: list[SegmentSummary]
    insufficient_data_flags: list[str]
    recommendation: Recommendation
    recommendation_narrative: str
