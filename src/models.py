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
    solution_completeness_note: str
    source_urls: list[str]


class CompetitorResearchOutput(BaseModel):
    competitors: list[CompetitorEntry]


class UserPainPoint(BaseModel):
    pain_point: str
    severity: Literal["high", "medium", "low"]
    frequency: Literal["common", "occasional", "rare"]
    existing_solutions: str
    source_description: str
    source_url: str
    source_count: int = Field(ge=1)


class GapEvidenceOutput(BaseModel):
    user_pain_points: list[UserPainPoint]
    source_urls: list[str]


class SolutionCompleteness(str, Enum):
    WELL_COVERED = "well-covered"
    PARTIALLY_COVERED = "partially-covered"
    POORLY_COVERED = "poorly-covered"


class GapSynthesisOutput(BaseModel):
    gap_summary: str
    solution_completeness: SolutionCompleteness
    top_complaints: list[str]
    gap_confidence: Literal["high", "medium", "low"]
    source_count: int = Field(ge=1)


class BuildComplexity(str, Enum):
    WEEKEND = "weekend"
    MONTH_LONG = "month-long"
    NEEDS_A_TEAM = "needs-a-team"


class BuildTool(BaseModel):
    tool: str
    use_case: str
    shortcut_level: Literal["replaces", "accelerates", "complements"]


class ServiceRequired(BaseModel):
    service: str
    why_needed: str
    cost_note: str


class BuildComplexityOutput(BaseModel):
    minimal_cycle: str
    tools: list[BuildTool]
    services_needed: list[ServiceRequired]
    complexity: BuildComplexity
    biggest_unknowns: list[str]
