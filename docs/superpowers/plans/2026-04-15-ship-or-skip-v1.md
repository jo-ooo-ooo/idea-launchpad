# Ship or Skip V1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Pivot the existing Idea Launchpad codebase into Ship or Skip — a 5-step pre-flight check for vibe coders (idea → competitor sweep → gap evidence → personal fit checkpoint → optional build reality check).

**Architecture:** One orchestrator coordinates two parallel research agents (competitor + gap evidence), feeds both outputs to a gap synthesis agent, then optionally runs a build complexity agent if the user wants to build. The existing LLMClient, SearchClient, CheckpointManager, RunLogger, and orchestrator pattern carry forward unchanged.

**Tech Stack:** Python 3.11+, Anthropic SDK (via existing LLMClient), Tavily (via existing SearchClient), Pydantic v2, pytest-asyncio, CLI

---

## File Structure

| File | Action | Responsibility |
|------|--------|----------------|
| `src/models.py` | Rewrite | New models: GapEvidenceOutput, GapSynthesisOutput, BuildComplexityOutput; remove old V1 market/synthesis models |
| `src/prompts/competitor.py` | Modify | Add `solution_completeness_note` field and framing |
| `src/prompts/research_plan.py` | Rewrite | New keyword categories (user_complaints + gap_evidence); remove intake_context + research_scope |
| `src/prompts/market.py` | Rewrite | Gap evidence analyst prompt (drop market sizing, regulatory, segments) |
| `src/prompts/synthesis.py` | Rewrite | Gap synthesis prompt (GapSynthesisOutput; no scores/segments/recommendation) |
| `src/prompts/build_complexity.py` | Create | New: build complexity analyst prompt |
| `src/agents/market.py` | Rewrite | Simplified signature, returns GapEvidenceOutput |
| `src/agents/synthesis.py` | Rewrite | Returns GapSynthesisOutput, removes Q&A methods |
| `src/agents/build_complexity.py` | Create | New: BuildComplexityOutput from clarified idea + gap synthesis |
| `src/orchestrator.py` | Rewrite | New methods: run_gap_synthesis, run_build_complexity; remove intake threading, answer_question, deep_dive_segment |
| `src/main.py` | Rewrite | New 5-step flow with personal fit checkpoint and conditional step 5 |
| `tests/test_models.py` | Create | Pydantic model validation tests |
| `tests/test_agents.py` | Modify | Update market + synthesis agent tests; add build_complexity agent tests |
| `tests/test_main.py` | Rewrite | Tests for new format_report function |
| `tests/test_integration.py` | Rewrite | End-to-end test for new 5-step flow |

---

### Task 1: Update Pydantic Models

**Files:**
- Rewrite: `src/models.py`
- Create: `tests/test_models.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_models.py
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
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/test_models.py -v
```
Expected: FAIL — `GapEvidenceOutput`, `GapSynthesisOutput`, etc. not found.

- [ ] **Step 3: Rewrite `src/models.py`**

```python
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
    source_count: int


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
```

- [ ] **Step 4: Run test to verify it passes**

```bash
pytest tests/test_models.py -v
```
Expected: All 8 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/models.py tests/test_models.py
git commit -m "feat: replace V1 models with Ship or Skip models (GapEvidence, GapSynthesis, BuildComplexity)"
```

---

### Task 2: Update Competitor Prompt

**Files:**
- Modify: `src/prompts/competitor.py`

- [ ] **Step 1: Write the failing test**

```python
# Add to tests/test_agents.py (create file if it doesn't exist yet)
from src.prompts.competitor import SYSTEM_PROMPT, USER_PROMPT_TEMPLATE


def test_competitor_prompt_contains_solution_completeness_note():
    assert "solution_completeness_note" in USER_PROMPT_TEMPLATE


def test_competitor_prompt_does_not_contain_use_case_fit():
    assert "use_case_fit" not in USER_PROMPT_TEMPLATE
    assert "use_case_fit" not in SYSTEM_PROMPT


def test_competitor_system_prompt_mentions_solution_completeness():
    assert "solution completeness" in SYSTEM_PROMPT.lower()
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/test_agents.py::test_competitor_prompt_contains_solution_completeness_note \
       tests/test_agents.py::test_competitor_prompt_does_not_contain_use_case_fit \
       tests/test_agents.py::test_competitor_system_prompt_mentions_solution_completeness -v
```
Expected: FAIL — `use_case_fit` is present, `solution_completeness_note` is absent.

- [ ] **Step 3: Update `src/prompts/competitor.py`**

```python
# src/prompts/competitor.py

SYSTEM_PROMPT = """You are a competitor research analyst. You will receive search results about a specific competitor and must extract structured information.

Rules:
- Only include information that is directly supported by the provided search results
- If information is not available in the search results, use null, empty list, or "Not found in sources" — never fabricate
- For app_store_rating, only include if you found actual rating data
- source_urls must be real URLs from the search results you were given
- If user pain points aren't clear from the data, leave the list empty rather than guessing
- For estimated_users, use order-of-magnitude figures: "500K+ downloads", "2M MAU", or "Not found in sources"
- For pricing_tiers, extract actual pricing from the search results. If not found, use an empty list.
- Assess solution_completeness_note relative to the clarified product idea. How completely does this product solve the target problem end-to-end? What do real users say is still missing?
- For indirect/adjacent/free_alternative competitors: assess the overlap — what user need do they partially satisfy? What would a user lose by choosing them instead?"""

USER_PROMPT_TEMPLATE = """Research this competitor: {competitor_name}
Category: {competitor_category}
Context: {idea_context}

Here are the search results to analyze:

{search_results}

Extract competitor information in this exact JSON format:
{{
    "name": "{competitor_name}",
    "category": "{competitor_category}",
    "description": "One-line summary of what they do",
    "monetization_model": "How they make money (or 'Unknown' if not found)",
    "key_features": ["feature1", "feature2"],
    "main_user_flow": "Summary of core user journey (or 'Not found in sources')",
    "app_store_rating": {{"score": 4.5, "review_count": 10000}} or null,
    "user_pain_points_satisfied": ["what users like"],
    "user_pain_points_unsatisfied": ["what users consistently complain about"],
    "estimated_users": "Order-of-magnitude user base (e.g., '500K+ downloads', '2M MAU') or 'Not found in sources'",
    "pricing_tiers": [
        {{"tier": "Free", "price": "$0", "key_features": "Basic features"}},
        {{"tier": "Premium", "price": "$12.99/mo", "key_features": "Full access"}}
    ],
    "solution_completeness_note": "1-2 sentence assessment of how completely this competitor solves the target problem and what users say is still missing",
    "source_urls": ["urls from the search results you used"]
}}"""
```

- [ ] **Step 4: Run test to verify it passes**

```bash
pytest tests/test_agents.py::test_competitor_prompt_contains_solution_completeness_note \
       tests/test_agents.py::test_competitor_prompt_does_not_contain_use_case_fit \
       tests/test_agents.py::test_competitor_system_prompt_mentions_solution_completeness -v
```
Expected: All 3 PASS.

- [ ] **Step 5: Commit**

```bash
git add src/prompts/competitor.py tests/test_agents.py
git commit -m "feat: update competitor prompt — replace use_case_fit with solution_completeness_note"
```

---

### Task 3: Update Research Plan Prompt

**Files:**
- Rewrite: `src/prompts/research_plan.py`

- [ ] **Step 1: Write the failing test**

Add to `tests/test_agents.py`:

```python
from src.prompts.research_plan import SYSTEM_PROMPT as PLAN_SYSTEM, USER_PROMPT_TEMPLATE as PLAN_USER


def test_research_plan_prompt_has_user_complaints_category():
    assert "user_complaints" in PLAN_USER


def test_research_plan_prompt_has_gap_evidence_category():
    assert "gap_evidence" in PLAN_USER


def test_research_plan_prompt_no_market_sizing():
    assert "market_sizing" not in PLAN_USER
    assert "market_sizing" not in PLAN_SYSTEM


def test_research_plan_prompt_no_research_scope():
    assert "research_scope" not in PLAN_USER


def test_research_plan_prompt_no_intake_context():
    assert "intake_context" not in PLAN_USER
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/test_agents.py::test_research_plan_prompt_has_user_complaints_category \
       tests/test_agents.py::test_research_plan_prompt_has_gap_evidence_category \
       tests/test_agents.py::test_research_plan_prompt_no_market_sizing \
       tests/test_agents.py::test_research_plan_prompt_no_research_scope \
       tests/test_agents.py::test_research_plan_prompt_no_intake_context -v
```
Expected: All 5 FAIL.

- [ ] **Step 3: Rewrite `src/prompts/research_plan.py`**

```python
# src/prompts/research_plan.py

SYSTEM_PROMPT = """You are a product research planner. Given a clarified product idea, generate a structured research plan covering competitors and gap evidence search keywords.

Rules:
- Categorize competitors as direct, indirect, adjacent, or free_alternative
- Include at least 3 direct competitors, 2 indirect competitors, 1 adjacent market competitor, and 1 free alternative
- Indirect competitors include platforms that solve overlapping user needs through different means
- Free alternatives include anything users currently do for free instead of paying for a product like this
- For search_keywords, focus entirely on finding user complaints, pain points, and unresolved frustrations about existing solutions
- Propose specific search keywords (not generic) — include product names where known"""

USER_PROMPT_TEMPLATE = """Clarified product idea:

"{clarified_idea}"

Generate a research plan in this exact JSON format:
{{
    "competitors": [
        {{
            "name": "Company/Product name",
            "category": "direct" | "indirect" | "adjacent" | "free_alternative",
            "why_included": "One sentence on relevance"
        }}
    ],
    "search_keywords": {{
        "user_complaints": ["[product] problems site:reddit.com", "[product] alternatives", "[product] complaints"],
        "gap_evidence": ["[problem space] frustrations", "[product] reviews negative", "[problem space] still missing"]
    }}
}}

IMPORTANT:
- You MUST include at least 3 direct, 2 indirect, 1 adjacent, and 1 free_alternative competitor
- user_complaints: search terms to find what users say is broken or missing in existing solutions
- gap_evidence: search terms to find forum discussions, app store reviews, and Reddit threads about the broader problem space"""
```

- [ ] **Step 4: Run test to verify it passes**

```bash
pytest tests/test_agents.py::test_research_plan_prompt_has_user_complaints_category \
       tests/test_agents.py::test_research_plan_prompt_has_gap_evidence_category \
       tests/test_agents.py::test_research_plan_prompt_no_market_sizing \
       tests/test_agents.py::test_research_plan_prompt_no_research_scope \
       tests/test_agents.py::test_research_plan_prompt_no_intake_context -v
```
Expected: All 5 PASS.

- [ ] **Step 5: Commit**

```bash
git add src/prompts/research_plan.py tests/test_agents.py
git commit -m "feat: update research plan prompt — gap evidence focus, remove market sizing and intake context"
```

---

### Task 4: Rewrite Gap Evidence Prompt + Agent

**Files:**
- Rewrite: `src/prompts/market.py`
- Rewrite: `src/agents/market.py`

- [ ] **Step 1: Write the failing test**

Add to `tests/test_agents.py`:

```python
import json
import pytest
from unittest.mock import AsyncMock, MagicMock
from src.agents.market import MarketAgent
from src.llm_client import LLMResponse
from src.search import SearchResult
from src.models import GapEvidenceOutput
from src.prompts.market import SYSTEM_PROMPT as MARKET_SYSTEM


def make_search_result(url="https://example.com", title="Test", content="content", score=0.9):
    return SearchResult(url=url, title=title, content=content, score=score)


GAP_EVIDENCE_RESPONSE = json.dumps({
    "user_pain_points": [
        {
            "pain_point": "No offline mode",
            "severity": "high",
            "frequency": "common",
            "existing_solutions": "None found",
            "source_description": "App Store reviews",
            "source_url": "https://apps.apple.com/test",
            "source_count": 8,
        }
    ],
    "source_urls": ["https://apps.apple.com/test"],
})


@pytest.mark.asyncio
async def test_market_agent_returns_gap_evidence_output():
    llm = MagicMock()
    llm.call = AsyncMock(return_value=LLMResponse(
        text=GAP_EVIDENCE_RESPONSE,
        model="claude-test",
        input_tokens=100,
        output_tokens=50,
    ))
    search = MagicMock()
    search.search = AsyncMock(return_value=[make_search_result()])
    search.fetch_page = AsyncMock(return_value="page content")

    agent = MarketAgent(llm_client=llm, search_client=search)
    result = await agent.research(
        clarified_idea="A tool to validate side project ideas",
        search_keywords={
            "user_complaints": ["validate idea site:reddit.com"],
            "gap_evidence": ["idea validation frustrations"],
        },
    )

    assert isinstance(result, GapEvidenceOutput)
    assert len(result.user_pain_points) == 1
    assert result.user_pain_points[0].pain_point == "No offline mode"


@pytest.mark.asyncio
async def test_market_agent_returns_none_on_parse_error():
    llm = MagicMock()
    llm.call = AsyncMock(return_value=LLMResponse(
        text="not valid json",
        model="claude-test",
        input_tokens=100,
        output_tokens=10,
    ))
    search = MagicMock()
    search.search = AsyncMock(return_value=[])
    search.fetch_page = AsyncMock(return_value=None)

    agent = MarketAgent(llm_client=llm, search_client=search)
    result = await agent.research(
        clarified_idea="test",
        search_keywords={"user_complaints": ["test"], "gap_evidence": []},
    )
    assert result is None


def test_market_system_prompt_is_gap_focused():
    assert "gap" in MARKET_SYSTEM.lower()
    assert "market sizing" not in MARKET_SYSTEM.lower()
    assert "regulatory" not in MARKET_SYSTEM.lower()
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/test_agents.py::test_market_agent_returns_gap_evidence_output \
       tests/test_agents.py::test_market_agent_returns_none_on_parse_error \
       tests/test_agents.py::test_market_system_prompt_is_gap_focused -v
```
Expected: FAIL — current agent returns `MarketResearchOutput`, prompt is wrong.

- [ ] **Step 3: Rewrite `src/prompts/market.py`**

```python
# src/prompts/market.py

SYSTEM_PROMPT = """You are a gap research analyst. Your job is to mine user reviews, forum discussions, Reddit threads, and app store reviews for unresolved complaints about existing solutions in a product space.

Rules:
- Only report pain points that are directly supported by the search results provided
- Every pain point must have a source URL from the search results
- If a complaint appears in multiple sources, set source_count accordingly
- Do NOT infer pain points — only report what users explicitly say
- Do NOT include market sizing, regulatory landscape, or unit economics
- Focus on what is broken, missing, or frustrating in existing solutions"""

USER_PROMPT_TEMPLATE = """Product idea: {clarified_idea}

Here are the search results to analyze:

{search_results}

Extract gap evidence in this exact JSON format:
{{
    "user_pain_points": [
        {{
            "pain_point": "Specific complaint or missing feature",
            "severity": "high" | "medium" | "low",
            "frequency": "common" | "occasional" | "rare",
            "existing_solutions": "What users currently do instead (or 'None found')",
            "source_description": "Brief description of the source (e.g., 'Reddit thread', 'App Store reviews')",
            "source_url": "URL from the search results",
            "source_count": 3
        }}
    ],
    "source_urls": ["all URLs referenced in pain points"]
}}

Severity guide: high = blocks core use case, medium = significant friction, low = minor annoyance.
Frequency guide: common = mentioned repeatedly across sources, occasional = 2-3 mentions, rare = single mention."""
```

- [ ] **Step 4: Rewrite `src/agents/market.py`**

```python
import sys
from typing import TYPE_CHECKING

from src.llm_client import LLMClient
from src.models import GapEvidenceOutput
from src.search import SearchClient
from src.prompts.market import SYSTEM_PROMPT, USER_PROMPT_TEMPLATE
from src.utils import parse_json

if TYPE_CHECKING:
    from src.logger import RunLogger


class MarketAgent:
    def __init__(
        self,
        llm_client: LLMClient,
        search_client: SearchClient,
        logger: "RunLogger | None" = None,
    ):
        self.llm = llm_client
        self.search = search_client
        self.logger = logger

    async def research(
        self,
        clarified_idea: str,
        search_keywords: dict,
    ) -> GapEvidenceOutput | None:
        all_results = []
        for category, keywords in search_keywords.items():
            for keyword in keywords:
                results = await self.search.search(keyword, max_results=5)
                all_results.extend(results)

        seen_urls: set[str] = set()
        unique_results = []
        for r in sorted(all_results, key=lambda r: r.score, reverse=True):
            if r.url not in seen_urls:
                seen_urls.add(r.url)
                unique_results.append(r)

        top_urls = [r.url for r in unique_results[:5]]
        page_contents = []
        for url in top_urls:
            content = await self.search.fetch_page(url)
            if content:
                page_contents.append(f"[{url}]\n{content[:3000]}")

        fetched_urls = set(top_urls)
        search_text = "\n\n---\n\n".join(
            [f"**{r.title}** ({r.url})\n{r.content}" for r in unique_results[:15] if r.url not in fetched_urls]
            + page_contents
        )

        user_prompt = USER_PROMPT_TEMPLATE.format(
            clarified_idea=clarified_idea,
            search_results=search_text,
        )

        response = await self.llm.call(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )

        try:
            data = parse_json(response.text)
            return GapEvidenceOutput(**data)
        except Exception as e:
            error_msg = f"Failed to parse LLM response: {e}"
            if self.logger:
                self.logger.log_error(
                    agent_name="market",
                    error_message=error_msg,
                    raw_response=response.text,
                )
            else:
                print(f"[market] {error_msg}", file=sys.stderr)
            return None
```

- [ ] **Step 5: Run test to verify it passes**

```bash
pytest tests/test_agents.py::test_market_agent_returns_gap_evidence_output \
       tests/test_agents.py::test_market_agent_returns_none_on_parse_error \
       tests/test_agents.py::test_market_system_prompt_is_gap_focused -v
```
Expected: All 3 PASS.

- [ ] **Step 6: Commit**

```bash
git add src/prompts/market.py src/agents/market.py tests/test_agents.py
git commit -m "feat: rewrite market agent as gap evidence agent (GapEvidenceOutput, simplified signature)"
```

---

### Task 5: Rewrite Gap Synthesis Prompt + Agent

**Files:**
- Rewrite: `src/prompts/synthesis.py`
- Rewrite: `src/agents/synthesis.py`

- [ ] **Step 1: Write the failing test**

Add to `tests/test_agents.py`:

```python
from src.agents.synthesis import SynthesisAgent
from src.models import (
    CompetitorEntry, CompetitorCategory, CompetitorResearchOutput,
    UserPainPoint, GapEvidenceOutput, GapSynthesisOutput, SolutionCompleteness,
)
from src.prompts.synthesis import SYSTEM_PROMPT as SYNTH_SYSTEM


GAP_SYNTHESIS_RESPONSE = json.dumps({
    "gap_summary": "Existing tools cover discovery but not integration. Users consistently complain about the lack of API support.",
    "solution_completeness": "partially-covered",
    "top_complaints": ["no API", "poor mobile UX", "no offline mode"],
    "gap_confidence": "high",
    "source_count": 7,
})


def make_competitor_output():
    entry = CompetitorEntry(
        name="Notion",
        category=CompetitorCategory.DIRECT,
        description="All-in-one workspace",
        monetization_model="Freemium",
        key_features=["docs"],
        main_user_flow="Create pages",
        app_store_rating=None,
        user_pain_points_satisfied=["flexible"],
        user_pain_points_unsatisfied=["no API"],
        estimated_users="30M+",
        pricing_tiers=[],
        solution_completeness_note="Partially covers the use case.",
        source_urls=["https://notion.so"],
    )
    return CompetitorResearchOutput(competitors=[entry])


def make_gap_evidence():
    return GapEvidenceOutput(
        user_pain_points=[
            UserPainPoint(
                pain_point="No API",
                severity="high",
                frequency="common",
                existing_solutions="None",
                source_description="Reddit",
                source_url="https://reddit.com/test",
                source_count=5,
            )
        ],
        source_urls=["https://reddit.com/test"],
    )


@pytest.mark.asyncio
async def test_synthesis_agent_returns_gap_synthesis_output():
    llm = MagicMock()
    llm.call = AsyncMock(return_value=LLMResponse(
        text=GAP_SYNTHESIS_RESPONSE,
        model="claude-test",
        input_tokens=200,
        output_tokens=100,
    ))

    agent = SynthesisAgent(llm_client=llm)
    result, input_tokens, output_tokens = await agent.synthesize(
        clarified_idea="A workspace with API access",
        competitor_output=make_competitor_output(),
        gap_evidence=make_gap_evidence(),
    )

    assert isinstance(result, GapSynthesisOutput)
    assert result.solution_completeness == SolutionCompleteness.PARTIALLY_COVERED
    assert result.gap_confidence == "high"
    assert input_tokens == 200
    assert output_tokens == 100


@pytest.mark.asyncio
async def test_synthesis_agent_returns_none_on_parse_error():
    llm = MagicMock()
    llm.call = AsyncMock(return_value=LLMResponse(
        text="not valid json",
        model="claude-test",
        input_tokens=100,
        output_tokens=10,
    ))

    agent = SynthesisAgent(llm_client=llm)
    result, _, _ = await agent.synthesize(
        clarified_idea="test",
        competitor_output=make_competitor_output(),
        gap_evidence=make_gap_evidence(),
    )
    assert result is None


def test_synthesis_agent_has_no_answer_question_method():
    agent = SynthesisAgent(llm_client=MagicMock())
    assert not hasattr(agent, "answer_question")
    assert not hasattr(agent, "answer_with_search")


def test_synthesis_system_prompt_no_recommendation():
    assert "go/no-go" not in SYNTH_SYSTEM.lower()
    assert "recommendation" not in SYNTH_SYSTEM.lower()
    assert "gap" in SYNTH_SYSTEM.lower()
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/test_agents.py::test_synthesis_agent_returns_gap_synthesis_output \
       tests/test_agents.py::test_synthesis_agent_returns_none_on_parse_error \
       tests/test_agents.py::test_synthesis_agent_has_no_answer_question_method \
       tests/test_agents.py::test_synthesis_system_prompt_no_recommendation -v
```
Expected: FAIL — current agent takes `market_output: MarketResearchOutput`, has Q&A methods, returns `SynthesisOutput`.

- [ ] **Step 3: Rewrite `src/prompts/synthesis.py`**

```python
# src/prompts/synthesis.py

SYSTEM_PROMPT = """You are a gap synthesis analyst. You receive structured competitor research and gap evidence, and produce a plain-language gap summary.

Rules:
- Do NOT make a go/no-go recommendation — that is the user's decision
- Every complaint in top_complaints must be supported by the competitor or gap evidence data
- solution_completeness reflects how well existing solutions cover the problem end-to-end
- gap_confidence reflects source count: high = 3+ independent sources, medium = 2 sources, low = 1 source
- Write gap_summary in plain language — avoid jargon, aim for 2-3 sentences
- Cross-check competitor complaints and market pain points for consistency"""

USER_PROMPT_TEMPLATE = """Product idea: {clarified_idea}

## Competitor Research
{competitor_data}

## Gap Evidence
{gap_evidence_data}

Produce a gap synthesis in this exact JSON format:
{{
    "gap_summary": "2-3 sentence plain-language description of the gap in existing solutions",
    "solution_completeness": "well-covered" | "partially-covered" | "poorly-covered",
    "top_complaints": ["top 3-5 specific complaints across all sources, with enough detail to be actionable"],
    "gap_confidence": "high" | "medium" | "low",
    "source_count": 5
}}

solution_completeness guide:
- well-covered: existing solutions handle the core problem well; gap is minor or niche
- partially-covered: existing solutions work for some users or some parts of the problem; clear gaps remain
- poorly-covered: existing solutions miss the core problem; real opportunity exists"""
```

- [ ] **Step 4: Rewrite `src/agents/synthesis.py`**

```python
import json
import sys
from typing import TYPE_CHECKING

from src.llm_client import LLMClient
from src.models import CompetitorResearchOutput, GapEvidenceOutput, GapSynthesisOutput
from src.prompts.synthesis import SYSTEM_PROMPT, USER_PROMPT_TEMPLATE
from src.utils import parse_json

if TYPE_CHECKING:
    from src.logger import RunLogger


class SynthesisAgent:
    def __init__(
        self,
        llm_client: LLMClient,
        logger: "RunLogger | None" = None,
    ):
        self.llm = llm_client
        self.logger = logger

    async def synthesize(
        self,
        clarified_idea: str,
        competitor_output: CompetitorResearchOutput,
        gap_evidence: GapEvidenceOutput,
    ) -> tuple[GapSynthesisOutput | None, int, int]:
        competitor_data = json.dumps(
            [c.model_dump() for c in competitor_output.competitors],
            indent=2,
        )
        gap_evidence_data = json.dumps(gap_evidence.model_dump(), indent=2)

        user_prompt = USER_PROMPT_TEMPLATE.format(
            clarified_idea=clarified_idea,
            competitor_data=competitor_data,
            gap_evidence_data=gap_evidence_data,
        )

        response = await self.llm.call(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            max_tokens=2048,
        )

        try:
            data = parse_json(response.text)
            return GapSynthesisOutput(**data), response.input_tokens, response.output_tokens
        except Exception as e:
            error_msg = f"Failed to parse LLM response: {e}"
            if self.logger:
                self.logger.log_error(
                    agent_name="synthesis",
                    error_message=error_msg,
                    raw_response=response.text,
                )
            else:
                print(f"[synthesis] {error_msg}", file=sys.stderr)
            return None, response.input_tokens, response.output_tokens
```

- [ ] **Step 5: Run test to verify it passes**

```bash
pytest tests/test_agents.py::test_synthesis_agent_returns_gap_synthesis_output \
       tests/test_agents.py::test_synthesis_agent_returns_none_on_parse_error \
       tests/test_agents.py::test_synthesis_agent_has_no_answer_question_method \
       tests/test_agents.py::test_synthesis_system_prompt_no_recommendation -v
```
Expected: All 4 PASS.

- [ ] **Step 6: Commit**

```bash
git add src/prompts/synthesis.py src/agents/synthesis.py tests/test_agents.py
git commit -m "feat: rewrite synthesis agent as gap synthesis agent (GapSynthesisOutput, no Q&A methods)"
```

---

### Task 6: New Build Complexity Prompt + Agent

**Files:**
- Create: `src/prompts/build_complexity.py`
- Create: `src/agents/build_complexity.py`

- [ ] **Step 1: Write the failing test**

Add to `tests/test_agents.py`:

```python
from src.agents.build_complexity import BuildComplexityAgent
from src.models import (
    GapSynthesisOutput, SolutionCompleteness,
    BuildComplexityOutput, BuildComplexity,
)


BUILD_COMPLEXITY_RESPONSE = json.dumps({
    "minimal_cycle": "User enters idea → gets gap summary in CLI",
    "tools": [
        {"tool": "Lovable", "use_case": "Frontend UI if web needed", "shortcut_level": "replaces"},
        {"tool": "n8n", "use_case": "Search orchestration automation", "shortcut_level": "accelerates"},
    ],
    "services_needed": [
        {"service": "Anthropic API", "why_needed": "LLM calls", "cost_note": "paid"},
        {"service": "Tavily API", "why_needed": "web search", "cost_note": "paid"},
    ],
    "complexity": "month-long",
    "biggest_unknowns": ["How to rank gap evidence quality", "Whether CLI is enough or web UI needed"],
})


def make_gap_synthesis():
    return GapSynthesisOutput(
        gap_summary="Existing tools don't give vibe coders a quick pre-flight check.",
        solution_completeness=SolutionCompleteness.PARTIALLY_COVERED,
        top_complaints=["too complex", "no gap analysis"],
        gap_confidence="high",
        source_count=5,
    )


@pytest.mark.asyncio
async def test_build_complexity_agent_returns_output():
    llm = MagicMock()
    llm.call = AsyncMock(return_value=LLMResponse(
        text=BUILD_COMPLEXITY_RESPONSE,
        model="claude-test",
        input_tokens=150,
        output_tokens=80,
    ))
    search = MagicMock()
    search.search = AsyncMock(return_value=[make_search_result()])
    search.fetch_page = AsyncMock(return_value=None)

    agent = BuildComplexityAgent(llm_client=llm, search_client=search)
    result, input_tokens, output_tokens = await agent.assess(
        clarified_idea="A pre-flight check for side project ideas",
        gap_synthesis=make_gap_synthesis(),
    )

    assert isinstance(result, BuildComplexityOutput)
    assert result.complexity == BuildComplexity.MONTH_LONG
    assert len(result.tools) == 2
    assert len(result.services_needed) == 2
    assert input_tokens == 150


@pytest.mark.asyncio
async def test_build_complexity_agent_returns_none_on_parse_error():
    llm = MagicMock()
    llm.call = AsyncMock(return_value=LLMResponse(
        text="not valid json",
        model="claude-test",
        input_tokens=100,
        output_tokens=10,
    ))
    search = MagicMock()
    search.search = AsyncMock(return_value=[])
    search.fetch_page = AsyncMock(return_value=None)

    agent = BuildComplexityAgent(llm_client=llm, search_client=search)
    result, _, _ = await agent.assess(
        clarified_idea="test",
        gap_synthesis=make_gap_synthesis(),
    )
    assert result is None
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/test_agents.py::test_build_complexity_agent_returns_output \
       tests/test_agents.py::test_build_complexity_agent_returns_none_on_parse_error -v
```
Expected: FAIL — `BuildComplexityAgent` doesn't exist.

- [ ] **Step 3: Create `src/prompts/build_complexity.py`**

```python
# src/prompts/build_complexity.py

SYSTEM_PROMPT = """You are a build complexity analyst for solo builders who use AI tools. Given a product idea and a gap summary, research what tools, MCPs, APIs, and no-code platforms are available and produce a practical build assessment.

Rules:
- Name real, specific tools (Lovable, n8n, Cursor, Claude API, Stripe, etc.) — not generic categories
- Only include tools that are directly relevant to this specific idea
- For complexity: weekend = 1-3 days with a focused builder; month-long = 1-4 weeks; needs-a-team = requires multiple people or specialized skills
- biggest_unknowns must be specific to this idea — not generic risks
- Do NOT produce cost estimates — focus on what the builder would actually touch"""

USER_PROMPT_TEMPLATE = """Product idea: {clarified_idea}

Gap summary: {gap_summary}

Here are search results about available tools and services for this problem space:

{search_results}

Produce a build complexity assessment in this exact JSON format:
{{
    "minimal_cycle": "One sentence: what is the smallest version that lets a user complete the full journey once?",
    "tools": [
        {{
            "tool": "Tool name (e.g., Lovable, n8n, Claude API)",
            "use_case": "What part of the build this tool handles",
            "shortcut_level": "replaces" | "accelerates" | "complements"
        }}
    ],
    "services_needed": [
        {{
            "service": "Service name (e.g., Anthropic API, Stripe, Apple Developer Account)",
            "why_needed": "One sentence on why this is required",
            "cost_note": "free / paid / free tier available / account required with lead time"
        }}
    ],
    "complexity": "weekend" | "month-long" | "needs-a-team",
    "biggest_unknowns": ["Top 2-3 specific things to figure out before building"]
}}

shortcut_level guide:
- replaces: this tool does the whole job — you don't need to build that part
- accelerates: this tool speeds up the build significantly but you still need to wire things together
- complements: useful addition but not central to the build"""
```

- [ ] **Step 4: Create `src/agents/build_complexity.py`**

```python
import sys
from typing import TYPE_CHECKING

from src.llm_client import LLMClient
from src.models import GapSynthesisOutput, BuildComplexityOutput
from src.search import SearchClient
from src.prompts.build_complexity import SYSTEM_PROMPT, USER_PROMPT_TEMPLATE
from src.utils import parse_json

if TYPE_CHECKING:
    from src.logger import RunLogger


class BuildComplexityAgent:
    def __init__(
        self,
        llm_client: LLMClient,
        search_client: SearchClient,
        logger: "RunLogger | None" = None,
    ):
        self.llm = llm_client
        self.search = search_client
        self.logger = logger

    async def assess(
        self,
        clarified_idea: str,
        gap_synthesis: GapSynthesisOutput,
    ) -> tuple[BuildComplexityOutput | None, int, int]:
        search_queries = [
            f"{clarified_idea} no-code solution",
            f"{clarified_idea} MCP",
            f"build {clarified_idea} with Lovable",
            f"{clarified_idea} API third-party service",
        ]

        all_results = []
        for query in search_queries:
            results = await self.search.search(query, max_results=4)
            all_results.extend(results)

        seen_urls: set[str] = set()
        unique_results = []
        for r in sorted(all_results, key=lambda r: r.score, reverse=True):
            if r.url not in seen_urls:
                seen_urls.add(r.url)
                unique_results.append(r)

        search_text = "\n\n---\n\n".join(
            f"**{r.title}** ({r.url})\n{r.content}" for r in unique_results[:12]
        )

        user_prompt = USER_PROMPT_TEMPLATE.format(
            clarified_idea=clarified_idea,
            gap_summary=gap_synthesis.gap_summary,
            search_results=search_text,
        )

        response = await self.llm.call(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            max_tokens=2048,
        )

        try:
            data = parse_json(response.text)
            return BuildComplexityOutput(**data), response.input_tokens, response.output_tokens
        except Exception as e:
            error_msg = f"Failed to parse LLM response: {e}"
            if self.logger:
                self.logger.log_error(
                    agent_name="build_complexity",
                    error_message=error_msg,
                    raw_response=response.text,
                )
            else:
                print(f"[build_complexity] {error_msg}", file=sys.stderr)
            return None, response.input_tokens, response.output_tokens
```

- [ ] **Step 5: Run test to verify it passes**

```bash
pytest tests/test_agents.py::test_build_complexity_agent_returns_output \
       tests/test_agents.py::test_build_complexity_agent_returns_none_on_parse_error -v
```
Expected: Both PASS.

- [ ] **Step 6: Run all agent tests**

```bash
pytest tests/test_agents.py -v
```
Expected: All tests PASS.

- [ ] **Step 7: Commit**

```bash
git add src/prompts/build_complexity.py src/agents/build_complexity.py tests/test_agents.py
git commit -m "feat: add build complexity prompt and agent (BuildComplexityOutput)"
```

---

### Task 7: Update Orchestrator

**Files:**
- Rewrite: `src/orchestrator.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_orchestrator.py
import json
import pytest
from unittest.mock import AsyncMock, MagicMock
from src.orchestrator import Orchestrator
from src.llm_client import LLMResponse
from src.search import SearchResult
from src.models import GapSynthesisOutput, SolutionCompleteness, BuildComplexityOutput, BuildComplexity


def make_llm(responses: list[str]) -> MagicMock:
    """LLM that returns each response in sequence."""
    llm = MagicMock()
    llm.model = "claude-test"
    llm.call = AsyncMock(side_effect=[
        LLMResponse(text=r, model="claude-test", input_tokens=100, output_tokens=50)
        for r in responses
    ])
    return llm


def make_search() -> MagicMock:
    search = MagicMock()
    search.search = AsyncMock(return_value=[
        SearchResult(url="https://example.com", title="Test", content="content", score=0.9)
    ])
    search.fetch_page = AsyncMock(return_value=None)
    return search


RESEARCH_PLAN_RESPONSE = json.dumps({
    "competitors": [
        {"name": "ProductHunt", "category": "direct", "why_included": "Largest platform"},
    ],
    "search_keywords": {
        "user_complaints": ["validate idea reddit"],
        "gap_evidence": ["idea validation frustrations"],
    },
})

COMPETITOR_RESPONSE = json.dumps({
    "name": "ProductHunt",
    "category": "direct",
    "description": "Product discovery platform",
    "monetization_model": "Freemium",
    "key_features": ["launches"],
    "main_user_flow": "Submit and vote",
    "app_store_rating": None,
    "user_pain_points_satisfied": ["exposure"],
    "user_pain_points_unsatisfied": ["no gap analysis"],
    "estimated_users": "5M MAU",
    "pricing_tiers": [],
    "solution_completeness_note": "Covers discovery only, not validation.",
    "source_urls": ["https://producthunt.com"],
})

GAP_EVIDENCE_RESPONSE = json.dumps({
    "user_pain_points": [
        {
            "pain_point": "No structured validation",
            "severity": "high",
            "frequency": "common",
            "existing_solutions": "Manual search",
            "source_description": "Reddit",
            "source_url": "https://reddit.com/test",
            "source_count": 4,
        }
    ],
    "source_urls": ["https://reddit.com/test"],
})

GAP_SYNTHESIS_RESPONSE = json.dumps({
    "gap_summary": "Existing tools cover discovery but not structured gap analysis.",
    "solution_completeness": "partially-covered",
    "top_complaints": ["no gap analysis", "manual work"],
    "gap_confidence": "high",
    "source_count": 5,
})

BUILD_COMPLEXITY_RESPONSE = json.dumps({
    "minimal_cycle": "User enters idea → sees gap summary",
    "tools": [{"tool": "Lovable", "use_case": "Frontend", "shortcut_level": "replaces"}],
    "services_needed": [{"service": "Anthropic API", "why_needed": "LLM calls", "cost_note": "paid"}],
    "complexity": "month-long",
    "biggest_unknowns": ["Search quality"],
})


def make_orch(llm_responses: list[str]) -> tuple[Orchestrator, MagicMock, MagicMock]:
    llm = make_llm(llm_responses)
    search = make_search()
    checkpoint = MagicMock()
    logger = MagicMock()
    logger.log_agent_run = MagicMock()
    logger.log_error = MagicMock()
    orch = Orchestrator(
        llm_client=llm,
        search_client=search,
        checkpoint_mgr=checkpoint,
        logger=logger,
    )
    return orch, llm, search


@pytest.mark.asyncio
async def test_orchestrator_generate_research_plan_no_intake():
    orch, llm, _ = make_orch([RESEARCH_PLAN_RESPONSE])
    plan = await orch.generate_research_plan("A pre-flight check for side projects")
    assert "competitors" in plan
    assert "search_keywords" in plan
    assert "research_scope" not in plan


@pytest.mark.asyncio
async def test_orchestrator_run_research_returns_competitor_and_gap_evidence():
    orch, _, _ = make_orch([COMPETITOR_RESPONSE, GAP_EVIDENCE_RESPONSE])
    from src.models import CompetitorResearchOutput, GapEvidenceOutput
    research_plan = json.loads(RESEARCH_PLAN_RESPONSE)
    competitor_output, gap_evidence = await orch.run_research("test idea", research_plan)
    assert isinstance(competitor_output, CompetitorResearchOutput)
    assert isinstance(gap_evidence, GapEvidenceOutput)


@pytest.mark.asyncio
async def test_orchestrator_run_gap_synthesis():
    orch, _, _ = make_orch([GAP_SYNTHESIS_RESPONSE])
    from src.models import CompetitorResearchOutput, CompetitorEntry, CompetitorCategory, GapEvidenceOutput, UserPainPoint
    competitor_output = CompetitorResearchOutput(competitors=[
        CompetitorEntry(
            name="PH", category=CompetitorCategory.DIRECT, description="d",
            monetization_model="m", key_features=[], main_user_flow="f",
            app_store_rating=None, user_pain_points_satisfied=[],
            user_pain_points_unsatisfied=["no gap"], estimated_users="1M",
            pricing_tiers=[], solution_completeness_note="partial",
            source_urls=["https://ph.com"],
        )
    ])
    gap_evidence = GapEvidenceOutput(
        user_pain_points=[UserPainPoint(
            pain_point="no gap analysis", severity="high", frequency="common",
            existing_solutions="none", source_description="Reddit",
            source_url="https://reddit.com/t", source_count=4,
        )],
        source_urls=["https://reddit.com/t"],
    )
    result = await orch.run_gap_synthesis("test idea", competitor_output, gap_evidence)
    assert isinstance(result, GapSynthesisOutput)
    assert result.solution_completeness == SolutionCompleteness.PARTIALLY_COVERED


@pytest.mark.asyncio
async def test_orchestrator_run_build_complexity():
    orch, _, _ = make_orch([BUILD_COMPLEXITY_RESPONSE])
    gap_synthesis = GapSynthesisOutput(
        gap_summary="Existing tools miss gap analysis.",
        solution_completeness=SolutionCompleteness.PARTIALLY_COVERED,
        top_complaints=["no gap analysis"],
        gap_confidence="high",
        source_count=5,
    )
    result = await orch.run_build_complexity("test idea", gap_synthesis)
    assert isinstance(result, BuildComplexityOutput)
    assert result.complexity == BuildComplexity.MONTH_LONG


def test_orchestrator_has_no_intake_methods():
    orch, _, _ = make_orch([])
    assert not hasattr(orch, "_build_intake_context")
    assert not hasattr(orch, "answer_question")
    assert not hasattr(orch, "deep_dive_segment")
    assert not hasattr(orch, "run_synthesis")
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/test_orchestrator.py -v
```
Expected: All FAIL — methods don't match new signatures.

- [ ] **Step 3: Rewrite `src/orchestrator.py`**

```python
import asyncio
import json
import time

from src.llm_client import LLMClient
from src.utils import parse_json
from src.search import SearchClient
from src.checkpoint import CheckpointManager
from src.logger import RunLogger
from src.agents.competitor import CompetitorAgent
from src.agents.market import MarketAgent
from src.agents.synthesis import SynthesisAgent
from src.agents.build_complexity import BuildComplexityAgent
from src.models import (
    GapSynthesisOutput, GapEvidenceOutput,
    CompetitorResearchOutput, BuildComplexityOutput,
)
from src.prompts.clarification import (
    SYSTEM_PROMPT as CLARIFY_SYSTEM,
    USER_PROMPT_TEMPLATE as CLARIFY_USER,
)
from src.prompts.research_plan import (
    SYSTEM_PROMPT as PLAN_SYSTEM,
    USER_PROMPT_TEMPLATE as PLAN_USER,
)


class Orchestrator:
    def __init__(
        self,
        llm_client: LLMClient,
        search_client: SearchClient,
        checkpoint_mgr: CheckpointManager,
        logger: RunLogger,
    ):
        self.llm = llm_client
        self.search = search_client
        self.checkpoint = checkpoint_mgr
        self.logger = logger
        self.competitor_agent = CompetitorAgent(llm_client=llm_client, search_client=search_client, logger=logger)
        self.market_agent = MarketAgent(llm_client=llm_client, search_client=search_client, logger=logger)
        self.synthesis_agent = SynthesisAgent(llm_client=llm_client, logger=logger)
        self.build_complexity_agent = BuildComplexityAgent(llm_client=llm_client, search_client=search_client, logger=logger)
        self.session_id: str | None = None

    async def clarify_idea(self, idea: str) -> dict:
        start = time.time()
        user_prompt = CLARIFY_USER.format(idea=idea)
        response = await self.llm.call(
            system_prompt=CLARIFY_SYSTEM,
            user_prompt=user_prompt,
        )
        self.logger.log_agent_run(
            agent_name="clarification",
            model=response.model,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            wall_clock_seconds=time.time() - start,
            search_count=0,
        )
        try:
            return parse_json(response.text)
        except json.JSONDecodeError as e:
            self.logger.log_error(
                agent_name="clarification",
                error_message=f"Clarification response was not valid JSON: {e}",
                raw_response=response.text,
            )
            raise RuntimeError(
                f"Clarification response was not valid JSON: {e}\nRaw response: {response.text[:500]}"
            ) from e

    async def generate_research_plan(self, clarified_idea: str) -> dict:
        start = time.time()
        user_prompt = PLAN_USER.format(clarified_idea=clarified_idea)
        response = await self.llm.call(
            system_prompt=PLAN_SYSTEM,
            user_prompt=user_prompt,
        )
        self.logger.log_agent_run(
            agent_name="research_plan",
            model=response.model,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            wall_clock_seconds=time.time() - start,
            search_count=0,
        )
        try:
            return parse_json(response.text)
        except json.JSONDecodeError as e:
            self.logger.log_error(
                agent_name="research_plan",
                error_message=f"Research plan response was not valid JSON: {e}",
                raw_response=response.text,
            )
            raise RuntimeError(
                f"Research plan response was not valid JSON: {e}\nRaw response: {response.text[:500]}"
            ) from e

    async def run_research(
        self,
        clarified_idea: str,
        research_plan: dict,
    ) -> tuple[CompetitorResearchOutput, GapEvidenceOutput | None]:
        competitor_task = self.competitor_agent.research_all(
            competitors=research_plan["competitors"],
            idea_context=clarified_idea,
        )
        market_task = self.market_agent.research(
            clarified_idea=clarified_idea,
            search_keywords=research_plan["search_keywords"],
        )
        competitor_output, gap_evidence = await asyncio.gather(
            competitor_task, market_task
        )
        return competitor_output, gap_evidence

    async def run_gap_synthesis(
        self,
        clarified_idea: str,
        competitor_output: CompetitorResearchOutput,
        gap_evidence: GapEvidenceOutput,
    ) -> GapSynthesisOutput | None:
        start = time.time()
        result, input_tokens, output_tokens = await self.synthesis_agent.synthesize(
            clarified_idea=clarified_idea,
            competitor_output=competitor_output,
            gap_evidence=gap_evidence,
        )
        self.logger.log_agent_run(
            agent_name="gap_synthesis",
            model=self.llm.model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            wall_clock_seconds=time.time() - start,
            search_count=0,
        )
        return result

    async def run_build_complexity(
        self,
        clarified_idea: str,
        gap_synthesis: GapSynthesisOutput,
    ) -> BuildComplexityOutput | None:
        start = time.time()
        result, input_tokens, output_tokens = await self.build_complexity_agent.assess(
            clarified_idea=clarified_idea,
            gap_synthesis=gap_synthesis,
        )
        self.logger.log_agent_run(
            agent_name="build_complexity",
            model=self.llm.model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            wall_clock_seconds=time.time() - start,
            search_count=0,
        )
        return result
```

- [ ] **Step 4: Run test to verify it passes**

```bash
pytest tests/test_orchestrator.py -v
```
Expected: All 5 PASS.

- [ ] **Step 5: Commit**

```bash
git add src/orchestrator.py tests/test_orchestrator.py
git commit -m "feat: rewrite orchestrator for Ship or Skip flow (run_gap_synthesis, run_build_complexity, no intake threading)"
```

---

### Task 8: Rewrite main.py

**Files:**
- Rewrite: `src/main.py`
- Rewrite: `tests/test_main.py`

- [ ] **Step 1: Write the failing tests**

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/test_main.py -v
```
Expected: All FAIL — `format_report` doesn't exist.

- [ ] **Step 3: Rewrite `src/main.py`**

```python
# src/main.py
import asyncio
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from src.config import Config
from src.llm_client import LLMClient
from src.search import SearchClient
from src.checkpoint import CheckpointManager
from src.logger import RunLogger
from src.orchestrator import Orchestrator
from src.models import (
    GapSynthesisOutput, CompetitorResearchOutput,
    GapEvidenceOutput, BuildComplexityOutput,
)


def print_header(text: str) -> None:
    print(f"\n{'='*60}")
    print(f"  {text}")
    print(f"{'='*60}\n")


def print_step(step: int, text: str) -> None:
    print(f"\n--- Step {step}: {text} ---\n")


def get_user_choice(prompt: str, options: list[str]) -> str:
    print(prompt)
    for i, option in enumerate(options, 1):
        print(f"  {i}. {option}")
    while True:
        choice = input("\nYour choice: ").strip()
        if choice.isdigit() and 1 <= int(choice) <= len(options):
            return options[int(choice) - 1]
        print(f"Please enter a number between 1 and {len(options)}")


def format_report(
    clarified_idea: str,
    gap_synthesis: GapSynthesisOutput,
    competitor_output: CompetitorResearchOutput,
    build_complexity: BuildComplexityOutput | None = None,
) -> str:
    lines = [
        "# Ship or Skip — Report",
        "",
        f"**Idea:** {clarified_idea}",
        f"**Generated:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        "",
        "## Gap Summary",
        "",
        gap_synthesis.gap_summary,
        "",
        f"**Solution completeness:** {gap_synthesis.solution_completeness.value}",
        f"**Confidence:** {gap_synthesis.gap_confidence} ({gap_synthesis.source_count} sources)",
        "",
        "## Top Complaints",
        "",
    ]
    for complaint in gap_synthesis.top_complaints:
        lines.append(f"- {complaint}")
    lines.append("")

    lines.extend([
        "## Competitors",
        "",
        "| Name | Category | Solution Completeness |",
        "|------|----------|-----------------------|",
    ])
    for c in competitor_output.competitors:
        lines.append(f"| {c.name} | {c.category.value} | {c.solution_completeness_note} |")
    lines.append("")

    all_sources = []
    for c in competitor_output.competitors:
        all_sources.extend(c.source_urls)
    if all_sources:
        lines.extend(["## Sources", ""])
        for url in sorted(set(all_sources)):
            lines.append(f"- {url}")
        lines.append("")

    if build_complexity is not None:
        lines.extend([
            "## Build Reality Check",
            "",
            f"**Minimal cycle:** {build_complexity.minimal_cycle}",
            f"**Complexity:** {build_complexity.complexity.value}",
            "",
            "### Tools",
            "",
            "| Tool | Use Case | Shortcut Level |",
            "|------|----------|----------------|",
        ])
        for tool in build_complexity.tools:
            lines.append(f"| {tool.tool} | {tool.use_case} | {tool.shortcut_level} |")
        lines.append("")

        lines.extend([
            "### Services Needed",
            "",
            "| Service | Why Needed | Cost |",
            "|---------|------------|------|",
        ])
        for svc in build_complexity.services_needed:
            lines.append(f"| {svc.service} | {svc.why_needed} | {svc.cost_note} |")
        lines.append("")

        if build_complexity.biggest_unknowns:
            lines.extend(["### Biggest Unknowns", ""])
            for unknown in build_complexity.biggest_unknowns:
                lines.append(f"- {unknown}")
            lines.append("")

    return "\n".join(lines)


async def run() -> None:
    config = Config()

    llm = LLMClient(api_key=config.anthropic_api_key, model=config.default_model)
    search = SearchClient(api_key=config.tavily_api_key, max_results=config.max_search_results)
    checkpoint = CheckpointManager(session_dir=config.session_dir)
    logger = RunLogger(log_dir=config.log_dir, session_id="pending")

    orch = Orchestrator(
        llm_client=llm,
        search_client=search,
        checkpoint_mgr=checkpoint,
        logger=logger,
    )

    print_header("Ship or Skip")

    # Step 1: Idea Input & Clarification
    print_step(1, "Idea Input & Clarification")
    idea = input("Enter your product idea:\n> ").strip()
    if not idea:
        print("No idea entered. Exiting.")
        return

    session_id = checkpoint.create_session(idea)
    logger.session_id = session_id
    print(f"\nSession: {session_id}")

    print("\nAnalyzing your idea...")
    clarification = await orch.clarify_idea(idea)

    if clarification["is_clear"]:
        print(f"\nYour idea is clear: {idea}")
        clarified_idea = idea
    else:
        print("\nYour idea could be interpreted in multiple ways:")
        interps = clarification["interpretations"]
        options = [f"{i['label']}: {i['description']}" for i in interps]
        options.append("Use my original idea as-is")
        options.append("Let me rewrite it")

        choice = get_user_choice("\nWhich interpretation?", options)
        if choice == "Let me rewrite it":
            clarified_idea = input("\nRewrite your idea:\n> ").strip()
        elif choice == "Use my original idea as-is":
            clarified_idea = idea
        else:
            clarified_idea = choice

    checkpoint.save_checkpoint(session_id, "clarification", {
        "original_idea": idea,
        "clarified_idea": clarified_idea,
        "clarification_result": clarification,
    })
    print(f"\n[Checkpoint 1 saved] Clarified idea confirmed.")

    # Step 2+3: Silent research plan + parallel research
    print_step(2, "Competitor Sweep & Gap Analysis")
    print("Generating research plan...")
    research_plan = await orch.generate_research_plan(clarified_idea)

    print("Running competitor sweep and gap analysis in parallel...")
    print("(This may take a few minutes)\n")
    competitor_output, gap_evidence = await orch.run_research(clarified_idea, research_plan)

    if gap_evidence is None:
        print("ERROR: Gap analysis failed. Check logs for details.")
        return

    checkpoint.save_checkpoint(session_id, "competitor_research", {
        "output": [c.model_dump() for c in competitor_output.competitors],
    })
    checkpoint.save_checkpoint(session_id, "gap_evidence", {
        "output": gap_evidence.model_dump(),
    })

    comp_count = len(competitor_output.competitors)
    pain_count = len(gap_evidence.user_pain_points)
    print(f"Research complete: {comp_count} competitors, {pain_count} gap evidence points found.")

    # Gap synthesis (silent, feeds checkpoint 3)
    print("\nSynthesizing gap...")
    gap_synthesis = await orch.run_gap_synthesis(clarified_idea, competitor_output, gap_evidence)
    if gap_synthesis is None:
        print("ERROR: Gap synthesis failed. Check logs for details.")
        return

    checkpoint.save_checkpoint(session_id, "gap_synthesis", {
        "output": gap_synthesis.model_dump(),
    })

    # Step 4: Personal Fit Checkpoint
    print_step(4, "Personal Fit Checkpoint")
    print(f"Gap summary: {gap_synthesis.gap_summary}")
    print(f"\nSolution completeness: {gap_synthesis.solution_completeness.value}")
    print(f"Confidence: {gap_synthesis.gap_confidence} ({gap_synthesis.source_count} sources)")
    print("\nTop complaints:")
    for complaint in gap_synthesis.top_complaints:
        print(f"  - {complaint}")

    choice = get_user_choice(
        "\nWhat would you like to do?",
        [
            "The existing solution is good enough — I'll use it",
            "The gap is real and I want to build this",
            "Save summary and exit",
        ],
    )

    if choice != "The gap is real and I want to build this":
        md = format_report(clarified_idea, gap_synthesis, competitor_output)
        output_path = Path(f"sessions/{session_id}/report.md")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(md)
        print(f"\nReport saved to {output_path}")
        _print_session_stats(logger, session_id)
        return

    # Step 5: Build Reality Check (conditional)
    print_step(5, "Build Reality Check")
    print("Assessing build complexity...")
    build_complexity = await orch.run_build_complexity(clarified_idea, gap_synthesis)
    if build_complexity is None:
        print("ERROR: Build complexity assessment failed. Saving gap report.")
        md = format_report(clarified_idea, gap_synthesis, competitor_output)
    else:
        checkpoint.save_checkpoint(session_id, "build_complexity", {
            "output": build_complexity.model_dump(),
        })
        md = format_report(clarified_idea, gap_synthesis, competitor_output, build_complexity)
        print_header(f"BUILD COMPLEXITY: {build_complexity.complexity.value.upper()}")
        print(f"Minimal cycle: {build_complexity.minimal_cycle}")
        print("\nTools:")
        for tool in build_complexity.tools:
            print(f"  - {tool.tool} ({tool.shortcut_level}): {tool.use_case}")
        print("\nBiggest unknowns:")
        for unknown in build_complexity.biggest_unknowns:
            print(f"  - {unknown}")

    output_path = Path(f"sessions/{session_id}/report.md")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(md)
    print(f"\nFull report saved to {output_path}")

    _print_session_stats(logger, session_id)


def _print_session_stats(logger: RunLogger, session_id: str) -> None:
    totals = logger.get_session_totals()
    print(f"\nSession stats:")
    print(f"  Total tokens: {totals['total_input_tokens'] + totals['total_output_tokens']}")
    print(f"  Total searches: {totals['total_search_count']}")
    print(f"  Total time: {totals.get('total_wall_clock_seconds', 0):.1f}s")
    print(f"\nSession ID: {session_id}")
    print("Done.")


def main():
    config = Config()
    llm = LLMClient(api_key=config.anthropic_api_key, model=config.default_model)
    search = SearchClient(api_key=config.tavily_api_key, max_results=config.max_search_results)
    checkpoint = CheckpointManager(session_dir=config.session_dir)

    incomplete = [
        s for s in checkpoint.list_sessions()
        if s["current_step"] not in ("build_complexity", "gap_synthesis")
    ]

    if incomplete:
        print("\nIncomplete sessions found:")
        for i, s in enumerate(incomplete, 1):
            print(f"  {i}. {s['session_id']} — \"{s['original_idea']}\" (stopped at: {s['current_step']})")
        print()
        choice = input("Resume a session? Enter number, or press Enter to start fresh: ").strip()
        if choice.isdigit() and 1 <= int(choice) <= len(incomplete):
            print("Session resume not yet implemented. Starting fresh.")

    asyncio.run(run())


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test to verify it passes**

```bash
pytest tests/test_main.py -v
```
Expected: All PASS.

- [ ] **Step 5: Commit**

```bash
git add src/main.py tests/test_main.py
git commit -m "feat: rewrite main.py with 5-step Ship or Skip flow (personal fit checkpoint, conditional build step)"
```

---

### Task 9: Update All Tests + Integration Test

**Files:**
- Rewrite: `tests/test_integration.py`

- [ ] **Step 1: Run the full test suite and note failures**

```bash
pytest --tb=short 2>&1 | head -60
```
Expected: Some existing tests fail due to removed models/old imports.

- [ ] **Step 2: Write the new integration test**

```python
# tests/test_integration.py
import json
import pytest
from unittest.mock import AsyncMock, MagicMock
from src.orchestrator import Orchestrator
from src.llm_client import LLMResponse
from src.search import SearchResult
from src.models import GapSynthesisOutput, BuildComplexityOutput, SolutionCompleteness, BuildComplexity


CLARIFICATION_RESPONSE = json.dumps({
    "is_clear": True,
    "interpretations": [],
    "reasoning": "The idea is specific enough.",
})

RESEARCH_PLAN_RESPONSE = json.dumps({
    "competitors": [
        {"name": "ProductHunt", "category": "direct", "why_included": "Largest launch platform"},
        {"name": "Indie Hackers", "category": "indirect", "why_included": "Community validation"},
    ],
    "search_keywords": {
        "user_complaints": ["validate side project idea site:reddit.com"],
        "gap_evidence": ["side project idea validation frustrations"],
    },
})

COMPETITOR_RESPONSE_PH = json.dumps({
    "name": "ProductHunt",
    "category": "direct",
    "description": "Product discovery and launch platform",
    "monetization_model": "Freemium",
    "key_features": ["launches", "upvotes", "discussion"],
    "main_user_flow": "Submit product, community upvotes",
    "app_store_rating": None,
    "user_pain_points_satisfied": ["exposure to early adopters"],
    "user_pain_points_unsatisfied": ["no validation before launch", "no gap analysis"],
    "estimated_users": "5M MAU",
    "pricing_tiers": [],
    "solution_completeness_note": "Covers post-build discovery only. No pre-build validation.",
    "source_urls": ["https://producthunt.com"],
})

COMPETITOR_RESPONSE_IH = json.dumps({
    "name": "Indie Hackers",
    "category": "indirect",
    "description": "Community for indie founders",
    "monetization_model": "Free",
    "key_features": ["forum", "revenue sharing"],
    "main_user_flow": "Post question, get community advice",
    "app_store_rating": None,
    "user_pain_points_satisfied": ["community support"],
    "user_pain_points_unsatisfied": ["manual and slow", "opinion-based not data-based"],
    "estimated_users": "1M MAU",
    "pricing_tiers": [],
    "solution_completeness_note": "Community opinions, not structured research.",
    "source_urls": ["https://indiehackers.com"],
})

GAP_EVIDENCE_RESPONSE = json.dumps({
    "user_pain_points": [
        {
            "pain_point": "No automated way to check if an idea already exists",
            "severity": "high",
            "frequency": "common",
            "existing_solutions": "Manual Google search",
            "source_description": "Reddit r/SideProject",
            "source_url": "https://reddit.com/r/sideproject/test",
            "source_count": 12,
        },
        {
            "pain_point": "Hard to find real user complaints about existing products",
            "severity": "medium",
            "frequency": "common",
            "existing_solutions": "App store manual browsing",
            "source_description": "IndieHackers forum",
            "source_url": "https://indiehackers.com/post/test",
            "source_count": 6,
        },
    ],
    "source_urls": [
        "https://reddit.com/r/sideproject/test",
        "https://indiehackers.com/post/test",
    ],
})

GAP_SYNTHESIS_RESPONSE = json.dumps({
    "gap_summary": "Existing platforms cover post-build exposure (ProductHunt) and community opinions (Indie Hackers) but none automate pre-build validation — checking if the idea exists and where the real gaps are.",
    "solution_completeness": "poorly-covered",
    "top_complaints": [
        "No automated competitor discovery",
        "Gap analysis requires manual research",
        "Community feedback is opinion-based, not data-driven",
    ],
    "gap_confidence": "high",
    "source_count": 18,
})

BUILD_COMPLEXITY_RESPONSE = json.dumps({
    "minimal_cycle": "User enters idea → CLI returns gap summary with top complaints and solution completeness rating",
    "tools": [
        {"tool": "Claude API", "use_case": "LLM orchestration and synthesis", "shortcut_level": "replaces"},
        {"tool": "Tavily API", "use_case": "Web search for competitor research and gap evidence", "shortcut_level": "replaces"},
        {"tool": "n8n", "use_case": "Workflow automation if adding webhook triggers", "shortcut_level": "complements"},
    ],
    "services_needed": [
        {"service": "Anthropic API", "why_needed": "Powers all LLM calls", "cost_note": "paid"},
        {"service": "Tavily API", "why_needed": "Powers web search", "cost_note": "paid, free tier available"},
    ],
    "complexity": "month-long",
    "biggest_unknowns": [
        "How to score gap evidence quality across sources",
        "Whether CLI UX is sufficient or a web UI is needed",
    ],
})


@pytest.mark.asyncio
async def test_full_flow_to_gap_synthesis():
    """Test the flow from clarification through gap synthesis (steps 1-3+synthesis)."""
    llm = MagicMock()
    llm.model = "claude-test"
    llm.call = AsyncMock(side_effect=[
        LLMResponse(text=CLARIFICATION_RESPONSE, model="claude-test", input_tokens=100, output_tokens=50),
        LLMResponse(text=RESEARCH_PLAN_RESPONSE, model="claude-test", input_tokens=150, output_tokens=80),
        LLMResponse(text=COMPETITOR_RESPONSE_PH, model="claude-test", input_tokens=200, output_tokens=100),
        LLMResponse(text=COMPETITOR_RESPONSE_IH, model="claude-test", input_tokens=200, output_tokens=100),
        LLMResponse(text=GAP_EVIDENCE_RESPONSE, model="claude-test", input_tokens=180, output_tokens=90),
        LLMResponse(text=GAP_SYNTHESIS_RESPONSE, model="claude-test", input_tokens=300, output_tokens=120),
    ])

    search = MagicMock()
    search.search = AsyncMock(return_value=[
        SearchResult(url="https://example.com", title="Test", content="content", score=0.9)
    ])
    search.fetch_page = AsyncMock(return_value=None)

    checkpoint = MagicMock()
    logger = MagicMock()
    logger.log_agent_run = MagicMock()
    logger.log_error = MagicMock()

    orch = Orchestrator(
        llm_client=llm,
        search_client=search,
        checkpoint_mgr=checkpoint,
        logger=logger,
    )

    clarification = await orch.clarify_idea("A tool to check if your side project idea already exists")
    assert clarification["is_clear"] is True

    research_plan = await orch.generate_research_plan("A tool to check if your side project idea already exists")
    assert len(research_plan["competitors"]) == 2

    competitor_output, gap_evidence = await orch.run_research(
        "A tool to check if your side project idea already exists",
        research_plan,
    )
    assert len(competitor_output.competitors) == 2
    assert gap_evidence is not None
    assert len(gap_evidence.user_pain_points) == 2

    gap_synthesis = await orch.run_gap_synthesis(
        "A tool to check if your side project idea already exists",
        competitor_output,
        gap_evidence,
    )
    assert isinstance(gap_synthesis, GapSynthesisOutput)
    assert gap_synthesis.solution_completeness == SolutionCompleteness.POORLY_COVERED
    assert gap_synthesis.gap_confidence == "high"
    assert len(gap_synthesis.top_complaints) == 3


@pytest.mark.asyncio
async def test_full_flow_with_build_complexity():
    """Test the conditional step 5: build complexity assessment."""
    llm = MagicMock()
    llm.model = "claude-test"
    llm.call = AsyncMock(return_value=LLMResponse(
        text=BUILD_COMPLEXITY_RESPONSE,
        model="claude-test",
        input_tokens=250,
        output_tokens=130,
    ))

    search = MagicMock()
    search.search = AsyncMock(return_value=[
        SearchResult(url="https://example.com", title="Tool", content="content", score=0.8)
    ])
    search.fetch_page = AsyncMock(return_value=None)

    checkpoint = MagicMock()
    logger = MagicMock()
    logger.log_agent_run = MagicMock()
    logger.log_error = MagicMock()

    orch = Orchestrator(
        llm_client=llm,
        search_client=search,
        checkpoint_mgr=checkpoint,
        logger=logger,
    )

    gap_synthesis = GapSynthesisOutput(
        gap_summary="Existing platforms don't automate pre-build validation.",
        solution_completeness=SolutionCompleteness.POORLY_COVERED,
        top_complaints=["No automated competitor discovery"],
        gap_confidence="high",
        source_count=18,
    )

    build_complexity = await orch.run_build_complexity(
        "A tool to check if your side project idea already exists",
        gap_synthesis,
    )
    assert isinstance(build_complexity, BuildComplexityOutput)
    assert build_complexity.complexity == BuildComplexity.MONTH_LONG
    assert len(build_complexity.tools) == 3
    assert len(build_complexity.services_needed) == 2


def test_format_report_gap_only():
    from src.main import format_report
    from src.models import CompetitorResearchOutput, CompetitorEntry, CompetitorCategory

    competitor_output = CompetitorResearchOutput(competitors=[
        CompetitorEntry(
            name="ProductHunt",
            category=CompetitorCategory.DIRECT,
            description="Discovery platform",
            monetization_model="Freemium",
            key_features=[],
            main_user_flow="submit and vote",
            app_store_rating=None,
            user_pain_points_satisfied=[],
            user_pain_points_unsatisfied=["no validation"],
            estimated_users="5M",
            pricing_tiers=[],
            solution_completeness_note="Post-build only.",
            source_urls=["https://producthunt.com"],
        )
    ])

    gap_synthesis = GapSynthesisOutput(
        gap_summary="No pre-build validation exists.",
        solution_completeness=SolutionCompleteness.POORLY_COVERED,
        top_complaints=["no automation"],
        gap_confidence="high",
        source_count=5,
    )

    report = format_report(
        clarified_idea="Pre-flight check for side projects",
        gap_synthesis=gap_synthesis,
        competitor_output=competitor_output,
    )

    assert "Ship or Skip" in report
    assert "No pre-build validation" in report
    assert "ProductHunt" in report
    assert "no automation" in report
    assert "Build Reality Check" not in report
```

- [ ] **Step 3: Run to verify it fails**

```bash
pytest tests/test_integration.py -v
```
Expected: All FAIL — old test imports `Recommendation` which no longer exists.

- [ ] **Step 4: Run the full test suite**

```bash
pytest -v 2>&1 | tail -30
```

- [ ] **Step 5: Fix any remaining import errors in other test files**

If `tests/test_orchestrator.py` or other files import removed models (`SynthesisOutput`, `MarketResearchOutput`, `Recommendation`), remove those imports. The only test files that should exist at this point are:
- `tests/test_models.py` — written in Task 1
- `tests/test_agents.py` — written in Tasks 2-6
- `tests/test_orchestrator.py` — written in Task 7
- `tests/test_main.py` — written in Task 8
- `tests/test_integration.py` — written in this task

Any other test files that import removed models should be deleted.

```bash
pytest -v
```
Expected: All tests PASS.

- [ ] **Step 6: Commit**

```bash
git add tests/test_integration.py
git commit -m "test: rewrite integration test for Ship or Skip 5-step flow"
```

- [ ] **Step 7: Final smoke check**

```bash
pytest -v --tb=short
```
Expected: All tests PASS with no warnings about removed models.

---

## Self-Review Checklist

After writing this plan, cross-checking against the spec:

**Spec coverage:**
- [x] Task 1 — new Pydantic models (`GapEvidenceOutput`, `GapSynthesisOutput`, `BuildComplexityOutput`) — covered
- [x] Task 2 — competitor prompt: `use_case_fit` → `solution_completeness_note` — covered
- [x] Task 3 — research plan prompt: keyword categories → `user_complaints` + `gap_evidence`, remove `research_scope` + `intake_context` — covered
- [x] Task 4 — market agent: simplified signature, returns `GapEvidenceOutput` — covered
- [x] Task 5 — synthesis agent: returns `GapSynthesisOutput`, removes Q&A methods — covered
- [x] Task 6 — build complexity agent (new file, conditional step 5) — covered
- [x] Task 7 — orchestrator: `run_gap_synthesis`, `run_build_complexity`, no intake threading — covered
- [x] Task 8 — main.py: 5-step flow, personal fit checkpoint, conditional step 5, `format_report` — covered
- [x] Task 9 — integration test for new flow — covered

**Type consistency checks:**
- `GapEvidenceOutput` used in: models.py Task 1, agents/market.py Task 4, orchestrator Task 7, integration test Task 9 — consistent
- `GapSynthesisOutput` used in: models.py Task 1, agents/synthesis.py Task 5, agents/build_complexity.py Task 6, orchestrator Task 7, main.py Task 8 — consistent
- `solution_completeness_note` field name consistent across competitor prompt (Task 2), models.py (Task 1), all test fixtures
- `gap_evidence` parameter name in `SynthesisAgent.synthesize()` matches usage in orchestrator `run_gap_synthesis()` — consistent

**Placeholder scan:** No TBDs or "implement later" found.
