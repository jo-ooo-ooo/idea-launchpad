# Design: Report Quality Redesign

**Date:** 2026-04-13
**Status:** Draft

## Problem

The first end-to-end run exposed systemic quality gaps in the synthesis report. The report is not decision-grade — a Head of Product or CEO could not confidently make a go/no-go call from it. Specific issues:

1. **Shallow competitive landscape.** Only obvious direct app competitors listed. No indirect competitors (YouTube channels, tutoring platforms, podcasts), no adjacent competitors, no free alternatives. This makes competition intensity scores unreliable.
2. **Hand-wavy market sizing.** One source (Spherical Insights) for the entire growth claim. No dollar figures for TAM/SAM/SOM. No derivation methodology.
3. **Unstructured pain points.** Flat list with no severity or frequency signals. No way to distinguish "one Reddit user mentioned this" from "this is a widespread, blocking problem."
4. **Weak segment prioritization.** No scoring framework. Under-18 students rated "high priority" despite requiring institutional sales and having no purchasing power. No kill criteria applied.
5. **Missing unit economics.** No CAC benchmarks, retention rates, conversion rates, or pricing analysis. A go/no-go decision without unit economics is incomplete.
6. **Low source diversity.** Report built on ~5 web sources, mostly blog posts. No source quality labeling.
7. **No structured intake.** The agent starts research with only the idea text — no context about user's target geography, segment hypothesis, or known competitors, leading to misaligned research.

## Approach

Prompt + schema overhaul across all agents. No new agents, no architectural changes. Same 4-agent pipeline (orchestrator → competitor agent + market agent in parallel → synthesis agent). Changes are to the prompts, Pydantic schemas, and the report formatter.

## Constraints

- V1 scope: external research + synthesis only. Solution generation, differentiation thesis, and critical unknowns are post-V1.
- Unit economics is in scope (benchmarks from comparable apps/categories).
- No new agents. If a single prompt gets too complex, we split later with data.

---

## Change 1: Structured Intake After Clarification

### Current behavior

After the idea is confirmed clear (or the user picks an interpretation), the orchestrator moves directly to the research plan. The only context downstream agents have is the clarified idea string.

### New behavior

After clarification, the orchestrator asks up to 5 short intake questions. All are optional — the user can skip any by pressing Enter.

Questions:

1. **Target geography**: "Where are your target users? (e.g., Germany, US, global)" → string or empty
2. **Target segment hypothesis**: "Who do you think the primary user is? (or press Enter if unsure)" → string or empty
3. **Known competitors**: "Any competitors you already know about? (comma-separated, or press Enter)" → list of strings or empty
4. **Pricing hypothesis**: "Any pricing model in mind? (e.g., freemium, subscription, B2B) (or press Enter)" → string or empty
5. **Key concern**: "What's the biggest risk you're worried about? (or press Enter)" → string or empty

### How intake is used

The intake answers are stored in the clarification checkpoint alongside the clarified idea. They are threaded into downstream prompts as additional context:

- **Research plan prompt**: Intake geography narrows `research_scope.geography`. Known competitors are pre-populated in the competitor list. Segment hypothesis is added to `segments_to_explore`.
- **Market prompt**: Segment hypothesis and pricing hypothesis are included as context so the LLM focuses search on relevant segments and pricing models.
- **Synthesis prompt**: Key concern is passed as a specific dimension to address in the recommendation narrative. Segment hypothesis influences whether the LLM should validate or challenge the user's assumption.

### Schema

No new Pydantic model needed. The intake is stored as a dict in the clarification checkpoint:

```python
{
    "original_idea": str,
    "clarified_idea": str,
    "clarification_result": dict,
    "intake": {
        "target_geography": str | None,
        "target_segment": str | None,
        "known_competitors": list[str],
        "pricing_hypothesis": str | None,
        "key_concern": str | None,
    }
}
```

### Files changed

| File | Change |
|---|---|
| `src/main.py` | Add intake questions after clarification in `run()`. Thread intake into checkpoint save. |
| `src/prompts/research_plan.py` | Accept intake context in the user prompt template. |
| `src/prompts/market.py` | Accept intake context in the user prompt template. |
| `src/prompts/synthesis.py` | Accept key concern in the user prompt template. |
| `src/orchestrator.py` | Pass intake to `generate_research_plan()`, thread through to agents. |

---

## Change 2: Research Plan — Richer Competitor List and Search Keywords

### Current research plan schema

```python
{
    "competitors": [{"name": str, "category": "direct"|"indirect"|"adjacent", "why_included": str}],
    "search_keywords": {"market_trends": [...], "user_pain_points": [...], "market_sizing": [...], "regulatory": [...]},
    "research_scope": {"geography": str, "segments_to_explore": [...], "regulatory_areas": [...], "time_horizon": str}
}
```

### New research plan schema

```python
{
    "competitors": [{"name": str, "category": "direct"|"indirect"|"adjacent"|"free_alternative", "why_included": str}],
    "search_keywords": {
        "market_trends": [...],
        "user_pain_points": [...],
        "market_sizing": [...],
        "regulatory": [...],
        "unit_economics": [...],           # NEW
        "competitor_deep_dive": [...]       # NEW
    },
    "research_scope": {"geography": str, "segments_to_explore": [...], "regulatory_areas": [...], "time_horizon": str}
}
```

### Prompt changes

The research plan prompt adds:

- Minimum counts per category: "Include at least 3 direct competitors, 2 indirect competitors, 1 adjacent market competitor, and 1 free alternative. Indirect competitors include platforms that solve overlapping user needs through different means (e.g., YouTube channels, tutoring platforms, podcast-based learning for a language app). Free alternatives include anything users currently do for free instead of paying for a product like this."
- If the user provided known competitors in intake, the prompt includes: "The user has identified these competitors: {known_competitors}. Include them in the appropriate category and add others."
- `unit_economics` keywords: "Search terms to find CAC benchmarks, conversion rates, retention rates, and pricing analysis for this category. Examples: '{category} app customer acquisition cost', '{competitor} conversion rate freemium', '{category} app D30 retention benchmark'."
- `competitor_deep_dive` keywords: "Search terms to find comparison articles, teardowns, and detailed reviews. Examples: '{competitor1} vs {competitor2} review', 'best {category} apps 2025 comparison'."
- `"free_alternative"` is added as a valid competitor category.

### Files changed

| File | Change |
|---|---|
| `src/prompts/research_plan.py` | Rewrite prompt to enforce minimum competitor counts, new keyword categories, and intake context. |

---

## Change 3: Competitor Schema — Richer Per-Competitor Data

### Current `CompetitorEntry` fields

`name`, `category`, `description`, `monetization_model`, `key_features`, `main_user_flow`, `app_store_rating`, `user_pain_points_satisfied`, `user_pain_points_unsatisfied`, `source_urls`

### New fields added to `CompetitorEntry`

```python
estimated_users: str
    # Order-of-magnitude user base: "500K+ downloads", "2M MAU", or "Not found in sources"

pricing_tiers: list[PricingTier]
    # Each: {"tier": str, "price": str, "key_features": str}
    # e.g. [{"tier": "Free", "price": "$0", "key_features": "5 lessons/day"},
    #        {"tier": "Premium", "price": "$12.99/mo", "key_features": "Unlimited + offline"}]
    # Empty list if not found.

use_case_fit: str
    # 1-2 sentence assessment of how well this competitor addresses the SPECIFIC use case
    # in the clarified product idea. Not a generic description — a judgment.
    # e.g., "Weak fit — gamified reading/writing focus, speech recognition exists
    #        but is basic and not designed for hands-free commuter use."
```

### New Pydantic model

```python
class PricingTier(BaseModel):
    tier: str
    price: str
    key_features: str
```

### Competitor prompt changes

- Add a search query per competitor targeting pricing pages: `"{name} pricing plans tiers"`
- Instruct the LLM: "Assess `use_case_fit` relative to the clarified product idea, not as a generic product description. Be specific about what the competitor does well and poorly for this exact use case."
- For indirect/adjacent competitors: "These competitors don't map 1:1 to the product idea. Assess the overlap: what user need do they partially satisfy? What would a user lose by choosing them instead?"
- Add `"free_alternative"` to the valid categories: `"direct" | "indirect" | "adjacent" | "free_alternative"`

### Files changed

| File | Change |
|---|---|
| `src/models.py` | Add `PricingTier` model. Add `estimated_users`, `pricing_tiers`, `use_case_fit` to `CompetitorEntry`. Add `"free_alternative"` to `CompetitorCategory` enum. |
| `src/prompts/competitor.py` | Rewrite prompt to collect new fields and assess use_case_fit. |
| `src/agents/competitor.py` | Add pricing-page search query to the query list. |

---

## Change 4: Market Schema — Structured Pain Points, Sizing Methodology, Unit Economics

### Pain points — severity and frequency signals

Current `UserPainPoint`: `pain_point`, `source_description`, `source_url`

New `UserPainPoint`:

```python
class UserPainPoint(BaseModel):
    pain_point: str
    severity: Literal["high", "medium", "low"]
        # high = blocking, causes churn/quitting
        # medium = significant annoyance, users work around it
        # low = minor friction
    frequency: Literal["common", "occasional", "rare"]
        # common = 3+ independent sources mention it
        # occasional = 2 sources
        # rare = single source
    existing_solutions: str
        # What users currently do about it: "Use a tutor", "Give up", "Switch apps"
    source_description: str
    source_url: str
    source_count: int
        # How many independent sources/threads mention this (1 thread = 1, pattern across 3 = 3)
```

### Market sizing — require methodology

Current `MarketSizing`: `tam`, `sam`, `som`, `target_geography` (all strings).

New `MarketSizing`:

```python
class MarketSizing(BaseModel):
    tam: str                    # Top-level market with dollar figure and source
    tam_source: str             # Where the number came from and data recency
    sam: str                    # Serviceable addressable market
    sam_methodology: str        # How SAM was derived from TAM (show the math)
    som: str                    # Serviceable obtainable market
    som_methodology: str        # How SOM was derived from SAM (show the math)
    target_geography: str
    confidence_note: str        # What's estimated vs. sourced
```

### Unit economics — new section

New model added to `MarketResearchOutput`:

```python
class UnitEconomics(BaseModel):
    benchmark_cac: str
        # CAC benchmarks from comparable apps/categories, with sources
    benchmark_conversion_rate: str
        # Free-to-paid conversion rate benchmarks
    benchmark_retention: str
        # D1/D7/D30 retention rate benchmarks for the category
    benchmark_arpu: str
        # Average revenue per user benchmarks
    pricing_analysis: str
        # Summary: what competitors charge, what the market bears, suggested range
    confidence_note: str
        # How reliable: exact category data vs. adjacent category approximation
```

`MarketResearchOutput` gains a new field: `unit_economics: UnitEconomics`.

### Market prompt changes

- Pain point instructions: "Only mark severity as 'high' if users describe it as blocking, a reason to quit, or a reason to churn. Only mark frequency as 'common' if you find 3+ independent mentions. Count each independent source (a Reddit thread, a review site, a forum post) separately."
- Sizing instructions: "TAM/SAM/SOM must include dollar figures. If you cannot find a specific number, derive one with explicit math and label each assumption. Example: 'SAM = TAM ($15B) × 20% German language share × 60% mobile = $1.8B (estimated)'. A transparent estimate is better than a vague label."
- Unit economics instructions: "Use benchmark data from the closest comparable app category. If exact category data isn't available, use the broader category (e.g., 'education apps' or 'subscription apps') and note the approximation. Include sources for every benchmark."
- If intake provided a pricing hypothesis, include it: "The user's pricing hypothesis is: {pricing_hypothesis}. Assess whether benchmark data supports this model."

### Files changed

| File | Change |
|---|---|
| `src/models.py` | Update `UserPainPoint`, `MarketSizing`. Add `UnitEconomics`. Add `unit_economics` field to `MarketResearchOutput`. |
| `src/prompts/market.py` | Rewrite prompt with severity/frequency rules, sizing methodology requirements, unit economics section. |

---

## Change 5: Synthesis Schema — Structured Report Output

### Current `SynthesisOutput`

```python
dimension_scores: list[DimensionScore]      # 7 scored dimensions
segments_summary: list[SegmentSummary]       # name, assessment, priority
insufficient_data_flags: list[str]
recommendation: Recommendation
recommendation_narrative: str
```

### New `SynthesisOutput`

```python
class SynthesisOutput(BaseModel):
    executive_summary: str
        # 3-4 sentences: verdict, key opportunity, key risk, what has to be true

    opportunity_scores: list[DimensionScore]
        # Rename from dimension_scores. Same DimensionScore model.
        # 6 dimensions (revised list):
        #   1. Market size
        #   2. Market growth
        #   3. Competition intensity
        #   4. Unmet pain points (opportunity gap)
        #   5. Unit economics viability (NEW)
        #   6. Market timing (why now)

    competitive_landscape: CompetitiveLandscapeSummary
        # NEW — synthesized from competitor data

    pain_point_priorities: list[PainPointPriority]
        # NEW — top 5 prioritized pain points

    segment_analysis: list[SegmentAssessment]
        # REPLACES segments_summary — scored on 4 axes

    key_risks: list[Risk]
        # NEW — from regulatory + competitive + market risks

    insufficient_data_flags: list[str]
    recommendation: Recommendation
    recommendation_narrative: str
```

### New supporting models

```python
class CompetitiveLandscapeSummary(BaseModel):
    positioning_summary: str
        # Where the white space is
    competitive_density: Literal["crowded", "moderate", "sparse"]
    key_differentiator_needed: str
        # What you'd need to win in this market
    competitor_categories: list[CompetitorCategorySummary]

class CompetitorCategorySummary(BaseModel):
    category: str               # "Direct apps", "Tutoring platforms", etc.
    names: list[str]            # Competitor names in this category
    threat_level: Literal["high", "medium", "low"]
    summary: str                # 1-2 sentence assessment of this category

class PainPointPriority(BaseModel):
    pain_point: str
    severity: Literal["high", "medium", "low"]
    gap_assessment: str         # How poorly current solutions address this
    opportunity_size: str       # What solving this is worth

class SegmentAssessment(BaseModel):
    segment_name: str
    size: Literal["large", "medium", "small"]
    willingness_to_pay: Literal["high", "medium", "low"]
    accessibility: Literal["easy", "moderate", "hard"]
        # Can you reach them through available channels?
    product_fit: Literal["strong", "moderate", "weak"]
        # Does the proposed product actually solve their problem?
    priority: Literal["high", "medium", "low"]
        # Derived from the above four axes
    rationale: str
    kill_reason: str | None
        # If deprioritized, why. e.g., "Requires institutional sales",
        # "No purchasing power". Null if not deprioritized.

class Risk(BaseModel):
    risk: str
    likelihood: Literal["high", "medium", "low"]
    impact: Literal["high", "medium", "low"]
    mitigation: str
```

### Synthesis prompt changes

The prompt is restructured to produce the analysis in a specific order:

1. **Executive summary first** — forces the LLM to commit to a thesis before producing details
2. **Scored dimensions** — 6 dimensions with the same evidence → reasoning → score chain. "Unit economics viability" replaces "Regulatory risk" and "Segment clarity" as scored dimensions. Regulatory risk moves to the key_risks section. Segment clarity is replaced by the segment_analysis grid.
3. **Competitive landscape** — synthesize the competitor data into a positioning map. "Group competitors by category. For each category, assess the threat level. Identify the white space — where is the gap that the proposed product could fill?"
4. **Pain point priorities** — select the top 5 pain points by severity × gap. "Rank by: how much does this hurt (severity) × how poorly is it currently addressed (gap). Only include pain points where there is a real opportunity to do better."
5. **Segment analysis** — score each segment on the 4 axes. "Apply kill criteria: if a segment scores 'hard' on accessibility AND 'low' on willingness_to_pay, it should be deprioritized regardless of size. State the kill reason explicitly."
6. **Key risks** — pull from regulatory landscape, competitive threats, and market risks. "Rank by likelihood × impact. Include a concrete mitigation for each."

If the user provided a key concern in intake, the prompt includes: "The user's primary concern is: {key_concern}. Address this explicitly in the recommendation narrative and ensure it is covered in the risks section."

If the user provided a segment hypothesis in intake, the prompt includes: "The user hypothesizes that {target_segment} is the primary segment. Validate or challenge this with the data."

### Files changed

| File | Change |
|---|---|
| `src/models.py` | Add `CompetitiveLandscapeSummary`, `CompetitorCategorySummary`, `PainPointPriority`, `SegmentAssessment`, `Risk`. Replace `SynthesisOutput` fields. Remove `SegmentSummary`, `SegmentPriority`. |
| `src/prompts/synthesis.py` | Full rewrite — new structure, new instructions, intake context threading. |

---

## Change 6: Report Format

`format_synthesis_markdown()` in `src/main.py` is rewritten to produce the new 8-section report.

### New report structure

```markdown
# Idea Launchpad — Synthesis Report

**Idea:** {clarified_idea}
**Generated:** {timestamp}
**Recommendation: {recommendation}**

## Executive Summary

{executive_summary}

## Opportunity Scores

### Market size — Score: {score}/5 (Confidence: {confidence})
**Evidence:** ...
**Reasoning:** ...
**Data gaps:** ...

[repeat for each of 6 dimensions]

## Competitive Landscape

**Density:** {competitive_density}
**Positioning:** {positioning_summary}
**Key differentiator needed:** {key_differentiator_needed}

| Category | Competitors | Threat |
|---|---|---|
| {category} | {names} | {threat_level} |

## Pain Point Priorities

| # | Pain Point | Severity | Gap | Opportunity |
|---|---|---|---|---|
| 1 | {pain_point} | {severity} | {gap_assessment} | {opportunity_size} |

## Target Segments

| Segment | Size | WTP | Access | Fit | Priority |
|---|---|---|---|---|---|
| {name} | {size} | {wtp} | {access} | {fit} | {priority} |

{rationale per segment, with kill_reason if present}

## Key Risks

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| {risk} | {likelihood} | {impact} | {mitigation} |

## Insufficient Data Flags

- {flag}

## Sources

### Competitor Research
- **{name}**: {urls}

### Market Research
- {url}
```

### Files changed

| File | Change |
|---|---|
| `src/main.py` | Rewrite `format_synthesis_markdown()` for new structure. |

---

## What Doesn't Change

- **Agent architecture**: Same 4 agents, same pipeline, same parallel execution.
- **Checkpoint system**: Same checkpoints at the same steps. Intake is added to the clarification checkpoint.
- **Search client**: No changes to `src/search.py`.
- **LLM client**: No changes to `src/llm_client.py`.
- **Follow-up loop**: `post_synthesis_loop()` continues to work — `deep_dive_segment()` and `answer_question()` use the orchestrator methods already implemented. One small update needed: the deep-dive segment picker reads `synthesis.segments_summary` — this must change to `synthesis.segment_analysis` and use `.segment_name` (same field name, compatible).
- **Logger**: No changes.

---

## Migration Notes

- Existing saved sessions (from before this change) will not be compatible with the new schemas. Old checkpoints with the old `CompetitorEntry` or `MarketResearchOutput` format will fail to load. Since this is a pre-launch development tool with no real users, this is acceptable — old sessions can be deleted.
- All existing tests will need to be updated to use the new schemas. Test fixtures that construct `CompetitorEntry`, `MarketResearchOutput`, `SynthesisOutput`, etc. must be updated to include the new fields.

---

## Summary of All Files Changed

| File | Change |
|---|---|
| `src/main.py` | Add intake questions in `run()`, rewrite `format_synthesis_markdown()`, update `post_synthesis_loop()` segment picker to use `segment_analysis` |
| `src/models.py` | Add `PricingTier`, `UnitEconomics`, `CompetitiveLandscapeSummary`, `CompetitorCategorySummary`, `PainPointPriority`, `SegmentAssessment`, `Risk`. Update `CompetitorEntry`, `CompetitorCategory`, `UserPainPoint`, `MarketSizing`, `MarketResearchOutput`, `SynthesisOutput`. Remove `SegmentSummary`, `SegmentPriority`. |
| `src/prompts/clarification.py` | No change (clarification logic unchanged) |
| `src/prompts/research_plan.py` | Rewrite: minimum competitor counts, new keyword categories, intake context |
| `src/prompts/competitor.py` | Rewrite: new fields, use_case_fit assessment, pricing search |
| `src/prompts/market.py` | Rewrite: severity/frequency rules, sizing methodology, unit economics section |
| `src/prompts/synthesis.py` | Full rewrite: new report structure, segment scoring framework, risk section |
| `src/agents/competitor.py` | Add pricing-page search query |
| `src/orchestrator.py` | Thread intake through to agents — update `clarify_idea()` return, `generate_research_plan()`, `run_research()`, `run_synthesis()` signatures to pass intake context |
| `tests/test_models.py` | Update for new schemas |
| `tests/test_main.py` | Update for new `format_synthesis_markdown()` |
| `tests/test_competitor.py` | Update fixtures for new `CompetitorEntry` fields |
| `tests/test_market.py` | Update fixtures for new `MarketResearchOutput` fields |
| `tests/test_synthesis.py` | Update fixtures for new `SynthesisOutput` structure |
| `tests/test_orchestrator.py` | Update for intake threading |
