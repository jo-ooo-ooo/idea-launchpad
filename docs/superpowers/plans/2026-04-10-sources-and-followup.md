# Sources + Checkpoint 3 Follow-up Loop Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add source links to the markdown report and a post-synthesis interactive loop where users can deep-dive a segment or ask free-text follow-up questions before saving.

**Architecture:** Six sequential tasks — format function update → prompt templates → synthesis agent methods → market agent params → orchestrator methods → main.py wiring. Each task is independently testable before the next begins.

**Tech Stack:** Python 3.13, Anthropic SDK (via `LLMClient`), Pydantic v2, pytest-asyncio

---

## File Map

| File | Change |
|---|---|
| `src/main.py` | Update `format_synthesis_markdown()` with `sources` arg; add `post_synthesis_loop()`; wire into `run()` and `resume()` |
| `src/prompts/followup.py` | **New file** — four prompt constants for answer-question and answer-with-search |
| `src/agents/synthesis.py` | Add `answer_question()` and `answer_with_search()` methods |
| `src/agents/market.py` | Add optional `segment_focus` and `focus_questions` params to `research()` |
| `src/orchestrator.py` | Add `answer_question()` and `deep_dive_segment()` methods |
| `tests/test_main.py` | **New file** — tests for `format_synthesis_markdown()` with sources |
| `tests/test_synthesis.py` | Add tests for `answer_question()` and `answer_with_search()` |
| `tests/test_market.py` | Add test for `research()` with segment focus params |
| `tests/test_orchestrator.py` | Add tests for `answer_question()` and `deep_dive_segment()` |

**Key data model facts (do not get these wrong):**
- `CompetitorEntry.source_urls: list[str]`
- `MarketResearchOutput.source_urls: list[str]` ← field is `source_urls`, NOT `raw_sources`
- `SynthesisOutput` has no sources field — sources are passed separately

---

## Task 1: Update `format_synthesis_markdown()` with sources section

**Files:**
- Modify: `src/main.py:38-78`
- Create: `tests/test_main.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_main.py
import pytest
from src.main import format_synthesis_markdown
from src.models import (
    SynthesisOutput, DimensionScore, SegmentSummary, Recommendation,
    ConfidenceLevel,
)


def make_synthesis():
    return SynthesisOutput(
        dimension_scores=[
            DimensionScore(
                dimension_name="Market size",
                evidence="TAM $15B",
                reasoning="Large market",
                score=4,
                confidence=ConfidenceLevel.HIGH,
                data_gaps=[],
            )
        ],
        segments_summary=[
            SegmentSummary(
                segment_name="Power readers",
                assessment="High willingness to pay",
                priority="high",
            )
        ],
        insufficient_data_flags=["Pricing sensitivity"],
        recommendation=Recommendation.GO,
        recommendation_narrative="Strong fundamentals.",
    )


def test_format_synthesis_markdown_no_sources():
    md = format_synthesis_markdown("My idea", make_synthesis())
    assert "## Sources" not in md
    assert "My idea" in md
    assert "RECOMMENDATION: GO" in md


def test_format_synthesis_markdown_with_competitor_sources():
    sources = {
        "competitors": [
            {"name": "Webtoon", "urls": ["https://webtoon.com", "https://example.com"]},
        ],
        "market": [],
    }
    md = format_synthesis_markdown("My idea", make_synthesis(), sources)
    assert "## Sources" in md
    assert "### Competitor Research" in md
    assert "**Webtoon**" in md
    assert "https://webtoon.com" in md
    assert "### Market Research" not in md  # empty market list → omitted


def test_format_synthesis_markdown_with_market_sources():
    sources = {
        "competitors": [],
        "market": ["https://statista.com/abc", "https://reddit.com/test"],
    }
    md = format_synthesis_markdown("My idea", make_synthesis(), sources)
    assert "## Sources" in md
    assert "### Market Research" in md
    assert "https://statista.com/abc" in md
    assert "### Competitor Research" not in md  # empty competitors list → omitted


def test_format_synthesis_markdown_with_both_sources():
    sources = {
        "competitors": [
            {"name": "Babbel", "urls": ["https://babbel.com"]},
        ],
        "market": ["https://spherical.com"],
    }
    md = format_synthesis_markdown("My idea", make_synthesis(), sources)
    assert "## Sources" in md
    assert "### Competitor Research" in md
    assert "### Market Research" in md


def test_format_synthesis_markdown_empty_sources_dict():
    sources = {"competitors": [], "market": []}
    md = format_synthesis_markdown("My idea", make_synthesis(), sources)
    assert "## Sources" not in md
```

- [ ] **Step 2: Run tests to verify they fail**

```
pytest tests/test_main.py -v
```

Expected: FAIL — `format_synthesis_markdown()` doesn't accept a `sources` argument yet.

- [ ] **Step 3: Update `format_synthesis_markdown()` in `src/main.py`**

Replace the function signature and add the sources section at the end (before `return "\n".join(lines)`):

Old signature (line 38):
```python
def format_synthesis_markdown(idea: str, synthesis: SynthesisOutput) -> str:
```

New signature:
```python
def format_synthesis_markdown(idea: str, synthesis: SynthesisOutput, sources: dict | None = None) -> str:
```

Add this block just before `return "\n".join(lines)` (after the `insufficient_data_flags` block, around line 76):

```python
    if sources:
        competitor_sources = [c for c in sources.get("competitors", []) if c.get("urls")]
        market_sources = sources.get("market", [])
        if competitor_sources or market_sources:
            lines.extend(["## Sources", ""])
            if competitor_sources:
                lines.extend(["### Competitor Research", ""])
                for c in competitor_sources:
                    urls_str = " · ".join(c["urls"])
                    lines.append(f"- **{c['name']}**: {urls_str}")
                lines.append("")
            if market_sources:
                lines.extend(["### Market Research", ""])
                for url in market_sources:
                    lines.append(f"- {url}")
                lines.append("")
```

- [ ] **Step 4: Run tests to verify they pass**

```
pytest tests/test_main.py -v
```

Expected: 5 PASSED

- [ ] **Step 5: Commit**

```bash
git add tests/test_main.py src/main.py
git commit -m "feat: add sources section to synthesis report markdown"
```

---

## Task 2: Create `src/prompts/followup.py`

**Files:**
- Create: `src/prompts/followup.py`

No test needed — prompt constants have no logic. They are exercised by Task 3 tests.

- [ ] **Step 1: Create the file**

```python
# src/prompts/followup.py

ANSWER_QUESTION_SYSTEM = """\
You are a market research analyst reviewing a product idea validation report.
You have access to competitor research and market research data.
Answer the user's question using the provided data.

Return a JSON object with exactly these fields:
- "answer": string — your answer to the question
- "needs_more_data": boolean — true only if the existing data is clearly insufficient to give a useful answer
- "search_queries": list of strings — 1 to 3 search queries to run if needs_more_data is true, empty list otherwise
"""

ANSWER_QUESTION_USER_TEMPLATE = """\
Product idea: {clarified_idea}

Competitor research:
{competitor_data}

Market research:
{market_data}

Question: {question}

Return JSON only, no markdown fences.
"""

ANSWER_WITH_SEARCH_SYSTEM = """\
You are a market research analyst reviewing a product idea validation report.
You have access to competitor research, market research data, and additional search results.
Answer the user's question definitively using all provided data.
Do not request further data — give the best answer you can.

Return a JSON object with exactly this field:
- "answer": string — your comprehensive answer to the question
"""

ANSWER_WITH_SEARCH_USER_TEMPLATE = """\
Product idea: {clarified_idea}

Competitor research:
{competitor_data}

Market research:
{market_data}

Additional search results:
{search_results}

Question: {question}

Return JSON only, no markdown fences.
"""
```

- [ ] **Step 2: Commit**

```bash
git add src/prompts/followup.py
git commit -m "feat: add follow-up question prompt templates"
```

---

## Task 3: Add `answer_question()` and `answer_with_search()` to `SynthesisAgent`

**Files:**
- Modify: `src/agents/synthesis.py`
- Modify: `tests/test_synthesis.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_synthesis.py`:

```python
MOCK_ANSWER_JSON = json.dumps({
    "answer": "The corporate segment represents ~50% of revenue.",
    "needs_more_data": False,
    "search_queries": [],
})

MOCK_ANSWER_NEEDS_SEARCH_JSON = json.dumps({
    "answer": "Insufficient data available.",
    "needs_more_data": True,
    "search_queries": ["German language learning market size 2024", "Babbel revenue 2024"],
})

MOCK_ANSWER_WITH_SEARCH_JSON = json.dumps({
    "answer": "Based on additional research, the market is worth $2.5B.",
})


async def test_answer_question_returns_answer(sample_competitor_output, sample_market_output):
    llm = MagicMock()
    llm.call = AsyncMock(return_value=LLMResponse(
        text=MOCK_ANSWER_JSON,
        input_tokens=500,
        output_tokens=100,
        model="claude-sonnet-4-20250514",
    ))
    agent = SynthesisAgent(llm_client=llm)
    result = await agent.answer_question(
        question="Which segment is most valuable?",
        clarified_idea="German language app",
        competitor_output=sample_competitor_output,
        market_output=sample_market_output,
    )
    assert result["answer"] == "The corporate segment represents ~50% of revenue."
    assert result["needs_more_data"] is False
    assert result["search_queries"] == []
    assert result["input_tokens"] == 500
    assert result["output_tokens"] == 100


async def test_answer_question_needs_more_data(sample_competitor_output, sample_market_output):
    llm = MagicMock()
    llm.call = AsyncMock(return_value=LLMResponse(
        text=MOCK_ANSWER_NEEDS_SEARCH_JSON,
        input_tokens=500,
        output_tokens=100,
        model="claude-sonnet-4-20250514",
    ))
    agent = SynthesisAgent(llm_client=llm)
    result = await agent.answer_question(
        question="What is the exact market size?",
        clarified_idea="German language app",
        competitor_output=sample_competitor_output,
        market_output=sample_market_output,
    )
    assert result["needs_more_data"] is True
    assert len(result["search_queries"]) == 2


async def test_answer_with_search_returns_answer(sample_competitor_output, sample_market_output):
    from src.search import SearchResult
    llm = MagicMock()
    llm.call = AsyncMock(return_value=LLMResponse(
        text=MOCK_ANSWER_WITH_SEARCH_JSON,
        input_tokens=700,
        output_tokens=150,
        model="claude-sonnet-4-20250514",
    ))
    agent = SynthesisAgent(llm_client=llm)
    search_results = [
        SearchResult(title="Market report", url="https://example.com", content="Market is $2.5B", score=0.9)
    ]
    result = await agent.answer_with_search(
        question="What is the exact market size?",
        clarified_idea="German language app",
        competitor_output=sample_competitor_output,
        market_output=sample_market_output,
        search_results=search_results,
    )
    assert result["answer"] == "Based on additional research, the market is worth $2.5B."
    assert result["input_tokens"] == 700
    assert result["output_tokens"] == 150
```

- [ ] **Step 2: Run tests to verify they fail**

```
pytest tests/test_synthesis.py::test_answer_question_returns_answer tests/test_synthesis.py::test_answer_question_needs_more_data tests/test_synthesis.py::test_answer_with_search_returns_answer -v
```

Expected: FAIL — methods don't exist yet.

- [ ] **Step 3: Add `answer_question()` and `answer_with_search()` to `SynthesisAgent`**

In `src/agents/synthesis.py`, add these imports at the top:

```python
import json
import sys
from typing import TYPE_CHECKING

from src.llm_client import LLMClient
from src.models import CompetitorResearchOutput, MarketResearchOutput, SynthesisOutput
from src.prompts.synthesis import SYSTEM_PROMPT, USER_PROMPT_TEMPLATE
from src.prompts.followup import (
    ANSWER_QUESTION_SYSTEM,
    ANSWER_QUESTION_USER_TEMPLATE,
    ANSWER_WITH_SEARCH_SYSTEM,
    ANSWER_WITH_SEARCH_USER_TEMPLATE,
)
from src.search import SearchResult
from src.utils import parse_json

if TYPE_CHECKING:
    from src.logger import RunLogger
```

Then add these two methods to the `SynthesisAgent` class, after the existing `synthesize()` method:

```python
    async def answer_question(
        self,
        question: str,
        clarified_idea: str,
        competitor_output: CompetitorResearchOutput,
        market_output: MarketResearchOutput,
    ) -> dict:
        """Returns dict with: answer, needs_more_data, search_queries, input_tokens, output_tokens."""
        competitor_data = json.dumps(
            [c.model_dump() for c in competitor_output.competitors], indent=2
        )
        market_data = json.dumps(market_output.model_dump(), indent=2)
        user_prompt = ANSWER_QUESTION_USER_TEMPLATE.format(
            clarified_idea=clarified_idea,
            competitor_data=competitor_data,
            market_data=market_data,
            question=question,
        )
        response = await self.llm.call(
            system_prompt=ANSWER_QUESTION_SYSTEM,
            user_prompt=user_prompt,
        )
        try:
            data = parse_json(response.text)
            return {
                "answer": data.get("answer", ""),
                "needs_more_data": data.get("needs_more_data", False),
                "search_queries": data.get("search_queries", []),
                "input_tokens": response.input_tokens,
                "output_tokens": response.output_tokens,
            }
        except Exception as e:
            error_msg = f"Failed to parse answer_question response: {e}"
            if self.logger:
                self.logger.log_error(
                    agent_name="answer_question",
                    error_message=error_msg,
                    raw_response=response.text,
                )
            else:
                print(f"[synthesis] {error_msg}", file=sys.stderr)
            return {
                "answer": "Sorry, I couldn't process that question. Please try again.",
                "needs_more_data": False,
                "search_queries": [],
                "input_tokens": response.input_tokens,
                "output_tokens": response.output_tokens,
            }

    async def answer_with_search(
        self,
        question: str,
        clarified_idea: str,
        competitor_output: CompetitorResearchOutput,
        market_output: MarketResearchOutput,
        search_results: list[SearchResult],
    ) -> dict:
        """Returns dict with: answer, input_tokens, output_tokens."""
        competitor_data = json.dumps(
            [c.model_dump() for c in competitor_output.competitors], indent=2
        )
        market_data = json.dumps(market_output.model_dump(), indent=2)
        search_text = "\n\n---\n\n".join(
            f"**{r.title}** ({r.url})\n{r.content}" for r in search_results
        )
        user_prompt = ANSWER_WITH_SEARCH_USER_TEMPLATE.format(
            clarified_idea=clarified_idea,
            competitor_data=competitor_data,
            market_data=market_data,
            search_results=search_text,
            question=question,
        )
        response = await self.llm.call(
            system_prompt=ANSWER_WITH_SEARCH_SYSTEM,
            user_prompt=user_prompt,
        )
        try:
            data = parse_json(response.text)
            return {
                "answer": data.get("answer", ""),
                "input_tokens": response.input_tokens,
                "output_tokens": response.output_tokens,
            }
        except Exception as e:
            error_msg = f"Failed to parse answer_with_search response: {e}"
            if self.logger:
                self.logger.log_error(
                    agent_name="answer_with_search",
                    error_message=error_msg,
                    raw_response=response.text,
                )
            else:
                print(f"[synthesis] {error_msg}", file=sys.stderr)
            return {
                "answer": "Sorry, I couldn't process the search results. Please try again.",
                "input_tokens": response.input_tokens,
                "output_tokens": response.output_tokens,
            }
```

- [ ] **Step 4: Run tests to verify they pass**

```
pytest tests/test_synthesis.py -v
```

Expected: All PASSED (existing 3 + new 3 = 6 total)

- [ ] **Step 5: Commit**

```bash
git add src/agents/synthesis.py tests/test_synthesis.py src/prompts/followup.py
git commit -m "feat: add answer_question and answer_with_search to SynthesisAgent"
```

---

## Task 4: Add optional segment focus params to `MarketAgent.research()`

**Files:**
- Modify: `src/agents/market.py`
- Modify: `tests/test_market.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_market.py` (after the existing tests):

```python
async def test_research_with_segment_focus(mock_search_client):
    llm = MagicMock()
    llm.call = AsyncMock(return_value=LLMResponse(
        text=MOCK_MARKET_JSON,
        input_tokens=1000,
        output_tokens=500,
        model="claude-sonnet-4-20250514",
    ))
    agent = MarketAgent(llm_client=llm, search_client=mock_search_client)
    result = await agent.research(
        clarified_idea="German language app",
        search_keywords={"market_trends": ["language learning market"]},
        research_scope={"geography": "Germany", "segments_to_explore": ["corporate"], "regulatory_areas": [], "time_horizon": "2024-2026"},
        segment_focus="Corporate/Business Professionals",
        focus_questions=["What are corporate German learners' specific needs?"],
    )
    assert result is not None
    assert isinstance(result, MarketResearchOutput)
    # Verify the segment focus was included in the prompt sent to the LLM
    call_args = llm.call.call_args
    user_prompt = call_args.kwargs.get("user_prompt") or call_args.args[1] if call_args.args else call_args.kwargs["user_prompt"]
    assert "Corporate/Business Professionals" in user_prompt
    assert "What are corporate German learners" in user_prompt
```

- [ ] **Step 2: Run test to verify it fails**

```
pytest tests/test_market.py::test_research_with_segment_focus -v
```

Expected: FAIL — `research()` doesn't accept `segment_focus` or `focus_questions` yet.

- [ ] **Step 3: Update `MarketAgent.research()` in `src/agents/market.py`**

Change the method signature from:
```python
    async def research(
        self,
        clarified_idea: str,
        search_keywords: dict,
        research_scope: dict,
    ) -> MarketResearchOutput | None:
```

To:
```python
    async def research(
        self,
        clarified_idea: str,
        search_keywords: dict,
        research_scope: dict,
        segment_focus: str | None = None,
        focus_questions: list[str] | None = None,
    ) -> MarketResearchOutput | None:
```

Then, just before `user_prompt = USER_PROMPT_TEMPLATE.format(...)`, add:

```python
        if segment_focus:
            idea_for_prompt = f"{clarified_idea}\n\nFocus specifically on this segment: {segment_focus}"
            if focus_questions:
                idea_for_prompt += "\n\nKey questions to answer:\n" + "\n".join(f"- {q}" for q in focus_questions)
        else:
            idea_for_prompt = clarified_idea
```

And change the `USER_PROMPT_TEMPLATE.format(...)` call from:
```python
        user_prompt = USER_PROMPT_TEMPLATE.format(
            clarified_idea=clarified_idea,
            research_scope=json.dumps(research_scope, indent=2),
            search_results=search_text,
        )
```

To:
```python
        user_prompt = USER_PROMPT_TEMPLATE.format(
            clarified_idea=idea_for_prompt,
            research_scope=json.dumps(research_scope, indent=2),
            search_results=search_text,
        )
```

- [ ] **Step 4: Run all market tests to verify they pass**

```
pytest tests/test_market.py -v
```

Expected: All PASSED

- [ ] **Step 5: Commit**

```bash
git add src/agents/market.py tests/test_market.py
git commit -m "feat: add optional segment_focus params to MarketAgent.research()"
```

---

## Task 5: Add `answer_question()` and `deep_dive_segment()` to `Orchestrator`

**Files:**
- Modify: `src/orchestrator.py`
- Modify: `tests/test_orchestrator.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_orchestrator.py`:

```python
from src.models import (
    CompetitorResearchOutput, CompetitorEntry,
    MarketResearchOutput, UserPainPoint, MarketContext, MarketSizing,
    UserSegment, RegulatoryLandscape, SynthesisOutput, DimensionScore,
    SegmentSummary, Recommendation, ConfidenceLevel,
)


@pytest.fixture
def sample_competitor_output():
    return CompetitorResearchOutput(competitors=[
        CompetitorEntry(
            name="Babbel",
            category="direct",
            description="Language app",
            monetization_model="Subscription",
            key_features=["German lessons"],
            main_user_flow="Browse → lesson → practice",
            app_store_rating=None,
            user_pain_points_satisfied=["Grammar"],
            user_pain_points_unsatisfied=["Speaking"],
            source_urls=["https://babbel.com"],
        )
    ])


@pytest.fixture
def sample_market_output():
    return MarketResearchOutput(
        user_pain_points=[UserPainPoint(
            pain_point="Hard to practice speaking",
            source_description="Reddit",
            source_url="https://reddit.com/test",
        )],
        market_context=MarketContext(
            technology_shifts=[],
            regulatory_changes=[],
            cultural_behavioral_trends=[],
            platform_ecosystem_changes=[],
            macro_conditions=[],
        ),
        market_sizing=MarketSizing(tam="$5B", sam="$500M", som="$50M", target_geography="Germany"),
        user_segments=[UserSegment(
            segment_name="Corporate Professionals",
            description="Business users",
            estimated_relative_size="medium",
            primary_pain_point="Speaking skills",
            distinguishing_behavior="Commuters",
        )],
        regulatory_landscape=RegulatoryLandscape(
            key_regulations=[], risks=[], uncertainty_flags=[],
        ),
        source_urls=["https://reddit.com/test"],
    )


async def test_orchestrator_answer_question_no_search_needed(
    mock_deps, sample_competitor_output, sample_market_output
):
    mock_deps["llm_client"].call = AsyncMock(return_value=LLMResponse(
        text=json.dumps({
            "answer": "The corporate segment is most valuable.",
            "needs_more_data": False,
            "search_queries": [],
        }),
        input_tokens=500,
        output_tokens=100,
        model="claude-sonnet-4-20250514",
    ))
    orch = Orchestrator(**mock_deps)
    answer = await orch.answer_question(
        question="Which segment is most valuable?",
        clarified_idea="German language app",
        competitor_output=sample_competitor_output,
        market_output=sample_market_output,
    )
    assert answer == "The corporate segment is most valuable."
    mock_deps["logger"].log_agent_run.assert_called()


async def test_orchestrator_answer_question_with_search(
    mock_deps, sample_competitor_output, sample_market_output
):
    from src.search import SearchResult
    # First call: needs_more_data=True
    # Second call: definitive answer
    mock_deps["llm_client"].call = AsyncMock(side_effect=[
        LLMResponse(
            text=json.dumps({
                "answer": "Not enough data.",
                "needs_more_data": True,
                "search_queries": ["German language market size 2024"],
            }),
            input_tokens=500, output_tokens=100, model="claude-sonnet-4-20250514",
        ),
        LLMResponse(
            text=json.dumps({"answer": "Market is worth $2.5B based on research."}),
            input_tokens=700, output_tokens=150, model="claude-sonnet-4-20250514",
        ),
    ])
    mock_deps["search_client"].search = AsyncMock(return_value=[
        SearchResult(title="Report", url="https://example.com", content="$2.5B market", score=0.9)
    ])
    orch = Orchestrator(**mock_deps)
    answer = await orch.answer_question(
        question="What is the exact market size?",
        clarified_idea="German language app",
        competitor_output=sample_competitor_output,
        market_output=sample_market_output,
    )
    assert answer == "Market is worth $2.5B based on research."
    assert mock_deps["llm_client"].call.call_count == 2


async def test_orchestrator_deep_dive_segment(
    mock_deps, sample_competitor_output, sample_market_output
):
    import json as _json
    synthesis_json = _json.dumps({
        "dimension_scores": [{
            "dimension_name": "Market size",
            "evidence": "Large corporate segment",
            "reasoning": "50% of revenue",
            "score": 4,
            "confidence": "high",
            "data_gaps": [],
        }],
        "segments_summary": [{"segment_name": "Corporate", "assessment": "Top priority", "priority": "high"}],
        "insufficient_data_flags": [],
        "recommendation": "go",
        "recommendation_narrative": "Strong corporate opportunity.",
    })
    market_json = json.dumps({
        "user_pain_points": [{"pain_point": "Corporate speaking gap", "source_description": "Survey", "source_url": "https://example.com"}],
        "market_context": {"technology_shifts": [], "regulatory_changes": [], "cultural_behavioral_trends": [], "platform_ecosystem_changes": [], "macro_conditions": []},
        "market_sizing": {"tam": "$5B", "sam": "$500M", "som": "$50M", "target_geography": "Germany"},
        "user_segments": [{"segment_name": "Corporate Professionals", "description": "Business", "estimated_relative_size": "medium", "primary_pain_point": "Speaking", "distinguishing_behavior": "Commuting"}],
        "regulatory_landscape": {"key_regulations": [], "risks": [], "uncertainty_flags": []},
        "source_urls": ["https://example.com"],
    })
    mock_deps["llm_client"].call = AsyncMock(side_effect=[
        LLMResponse(text=market_json, input_tokens=500, output_tokens=300, model="claude-sonnet-4-20250514"),
        LLMResponse(text=synthesis_json, input_tokens=800, output_tokens=400, model="claude-sonnet-4-20250514"),
    ])
    mock_deps["search_client"].search = AsyncMock(return_value=[])
    mock_deps["search_client"].fetch_page = AsyncMock(return_value="")
    orch = Orchestrator(**mock_deps)
    research_plan = {
        "search_keywords": {"market_trends": ["corporate language learning"]},
        "research_scope": {"geography": "Germany", "segments_to_explore": ["corporate"], "regulatory_areas": [], "time_horizon": "2024-2026"},
    }
    result = await orch.deep_dive_segment(
        segment_name="Corporate/Business Professionals",
        clarified_idea="German language app",
        research_plan=research_plan,
        existing_competitor_output=sample_competitor_output,
        existing_market_output=sample_market_output,
    )
    assert result is not None
    assert isinstance(result, SynthesisOutput)
    assert result.recommendation == Recommendation.GO
```

- [ ] **Step 2: Run tests to verify they fail**

```
pytest tests/test_orchestrator.py::test_orchestrator_answer_question_no_search_needed tests/test_orchestrator.py::test_orchestrator_answer_question_with_search tests/test_orchestrator.py::test_orchestrator_deep_dive_segment -v
```

Expected: FAIL — methods don't exist yet.

- [ ] **Step 3: Add imports and methods to `src/orchestrator.py`**

Add these imports to the import block at the top of `src/orchestrator.py`:

```python
from src.models import (
    SynthesisOutput,
    CompetitorResearchOutput,
    MarketResearchOutput,
)
```

(Note: `SynthesisOutput` is already imported. Add `CompetitorResearchOutput` and `MarketResearchOutput`.)

Then add these two methods to the `Orchestrator` class, after `run_synthesis()`:

```python
    async def answer_question(
        self,
        question: str,
        clarified_idea: str,
        competitor_output: CompetitorResearchOutput,
        market_output: MarketResearchOutput,
    ) -> str:
        start = time.time()
        result = await self.synthesis_agent.answer_question(
            question=question,
            clarified_idea=clarified_idea,
            competitor_output=competitor_output,
            market_output=market_output,
        )
        self.logger.log_agent_run(
            agent_name="answer_question",
            model=self.llm.model,
            input_tokens=result["input_tokens"],
            output_tokens=result["output_tokens"],
            wall_clock_seconds=time.time() - start,
            search_count=0,
        )
        if not result["needs_more_data"]:
            return result["answer"]

        # Run searches then get refined answer
        search_results = []
        for query in result.get("search_queries", []):
            results = await self.search.search(query, max_results=5)
            search_results.extend(results)

        refined = await self.synthesis_agent.answer_with_search(
            question=question,
            clarified_idea=clarified_idea,
            competitor_output=competitor_output,
            market_output=market_output,
            search_results=search_results,
        )
        self.logger.log_agent_run(
            agent_name="answer_with_search",
            model=self.llm.model,
            input_tokens=refined["input_tokens"],
            output_tokens=refined["output_tokens"],
            wall_clock_seconds=time.time() - start,
            search_count=len(result.get("search_queries", [])),
        )
        return refined["answer"]

    async def deep_dive_segment(
        self,
        segment_name: str,
        clarified_idea: str,
        research_plan: dict,
        existing_competitor_output: CompetitorResearchOutput,
        existing_market_output: MarketResearchOutput,
    ) -> SynthesisOutput | None:
        focus_questions = [
            f"What are the specific pain points of the {segment_name} segment?",
            f"What is the market size and willingness to pay for the {segment_name} segment?",
            f"Which competitors most directly target the {segment_name} segment?",
        ]
        supplemental_market = await self.market_agent.research(
            clarified_idea=clarified_idea,
            search_keywords=research_plan["search_keywords"],
            research_scope=research_plan["research_scope"],
            segment_focus=segment_name,
            focus_questions=focus_questions,
        )
        if supplemental_market is None:
            return None

        merged_market = MarketResearchOutput(
            user_pain_points=existing_market_output.user_pain_points + supplemental_market.user_pain_points,
            market_context=supplemental_market.market_context,
            market_sizing=supplemental_market.market_sizing,
            user_segments=existing_market_output.user_segments + supplemental_market.user_segments,
            regulatory_landscape=supplemental_market.regulatory_landscape,
            source_urls=list(set(existing_market_output.source_urls + supplemental_market.source_urls)),
        )

        start = time.time()
        result, input_tokens, output_tokens = await self.synthesis_agent.synthesize(
            clarified_idea=clarified_idea,
            competitor_output=existing_competitor_output,
            market_output=merged_market,
        )
        self.logger.log_agent_run(
            agent_name="deep_dive_synthesis",
            model=self.llm.model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            wall_clock_seconds=time.time() - start,
            search_count=0,
        )
        return result
```

- [ ] **Step 4: Run all orchestrator tests to verify they pass**

```
pytest tests/test_orchestrator.py -v
```

Expected: All PASSED (existing 4 + new 3 = 7 total)

- [ ] **Step 5: Commit**

```bash
git add src/orchestrator.py tests/test_orchestrator.py
git commit -m "feat: add answer_question and deep_dive_segment to Orchestrator"
```

---

## Task 6: Add `post_synthesis_loop()` to `main.py` and wire into `run()` and `resume()`

**Files:**
- Modify: `src/main.py`

No unit tests for this task — it's interactive UI logic wiring together already-tested components.

- [ ] **Step 1: Add `post_synthesis_loop()` function to `src/main.py`**

Add this function before the `resume()` function (around line 81). It takes the place of the old save prompt:

```python
async def post_synthesis_loop(
    clarified_idea: str,
    synthesis: SynthesisOutput,
    competitor_output,
    market_output,
    research_plan: dict,
    orch,
    session_id: str,
) -> None:
    while True:
        choice = get_user_choice(
            "\nWhat would you like to do?",
            [
                "Deep dive on a segment",
                "Ask a follow-up question",
                "Save report and exit",
                "Exit without saving",
            ],
        )

        if choice == "Deep dive on a segment":
            segments = [seg.segment_name for seg in synthesis.segments_summary]
            if not segments:
                print("No segments available for deep dive.")
                continue
            segment_name = get_user_choice("Which segment?", segments)
            print(f"\nRunning deep dive on: {segment_name}...")
            updated = await orch.deep_dive_segment(
                segment_name=segment_name,
                clarified_idea=clarified_idea,
                research_plan=research_plan,
                existing_competitor_output=competitor_output,
                existing_market_output=market_output,
            )
            if updated is None:
                print("Deep dive failed. Please try again.")
                continue
            synthesis = updated
            print_header(f"UPDATED RECOMMENDATION: {synthesis.recommendation.value.upper()}")
            print(synthesis.recommendation_narrative)
            print()
            for ds in synthesis.dimension_scores:
                print(f"  {ds.dimension_name}: {ds.score}/5 ({ds.confidence.value} confidence)")

        elif choice == "Ask a follow-up question":
            question = input("\nYour question:\n> ").strip()
            if not question:
                continue
            print("\nSearching for answer...")
            answer = await orch.answer_question(
                question=question,
                clarified_idea=clarified_idea,
                competitor_output=competitor_output,
                market_output=market_output,
            )
            print(f"\n{answer}")

        elif choice == "Save report and exit":
            sources = {
                "competitors": [
                    {"name": c.name, "urls": c.source_urls}
                    for c in competitor_output.competitors
                    if c.source_urls
                ],
                "market": market_output.source_urls,
            }
            md = format_synthesis_markdown(clarified_idea, synthesis, sources)
            output_path = Path(f"sessions/{session_id}/report.md")
            output_path.write_text(md)
            print(f"Report saved to {output_path}")
            break

        else:  # Exit without saving
            break
```

- [ ] **Step 2: Update `run()` to call `post_synthesis_loop()` instead of the old save prompt**

In `src/main.py`, find this block in `run()` (around lines 344-362):

```python
    # Checkpoint 3: User reviews
    if synthesis.recommendation.value == "do-not-proceed":
        print("The analysis recommends NOT proceeding with this idea.")
        choice = get_user_choice(
            "\nWhat would you like to do?",
            ["Save report & exit", "Revise idea and re-run"],
        )
        if choice == "Revise idea and re-run":
            print("\nYou can re-run the tool with a modified idea.")
            print(f"Your session is saved: {session_id}")
            return

    # Export
    export = input("\nSave full report as markdown? (yes/no): ").strip().lower()
    if export == "yes":
        md = format_synthesis_markdown(clarified_idea, synthesis)
        output_path = Path(f"sessions/{session_id}/report.md")
        output_path.write_text(md)
        print(f"Report saved to {output_path}")
```

Replace it with:

```python
    await post_synthesis_loop(
        clarified_idea=clarified_idea,
        synthesis=synthesis,
        competitor_output=competitor_output,
        market_output=market_output,
        research_plan=research_plan,
        orch=orch,
        session_id=session_id,
    )
```

- [ ] **Step 3: Update `resume()` to call `post_synthesis_loop()` instead of the old save prompt**

In `src/main.py`, find this block in `resume()` (around lines 190-195):

```python
    export = input("\nSave full report as markdown? (yes/no): ").strip().lower()
    if export == "yes":
        md = format_synthesis_markdown(clarified_idea, synthesis)
        output_path = Path(f"sessions/{session_id}/report.md")
        output_path.write_text(md)
        print(f"Report saved to {output_path}")
```

Replace it with:

```python
    await post_synthesis_loop(
        clarified_idea=clarified_idea,
        synthesis=synthesis,
        competitor_output=competitor_output,
        market_output=market_output,
        research_plan=research_plan,
        orch=orch,
        session_id=session_id,
    )
```

Note: `research_plan` is already available in `resume()` at this point (loaded from checkpoint or generated).

- [ ] **Step 4: Remove the "Session stats" block from the old save-prompt flow in `run()` if it was after the replaced block**

The session stats block (around lines 365-371) should remain — it's after the `post_synthesis_loop` call:

```python
    # Show session totals
    totals = logger.get_session_totals()
    print(f"\nSession stats:")
    print(f"  Total tokens: {totals['total_input_tokens'] + totals['total_output_tokens']}")
    print(f"  Total searches: {totals['total_search_count']}")
    print(f"  Total time: {totals.get('total_wall_clock_seconds', 0):.1f}s")

    print(f"\nSession ID: {session_id}")
    print("Done.")
```

Keep this block after the `post_synthesis_loop` call. Similarly keep the stats block in `resume()`.

- [ ] **Step 5: Run the full test suite**

```
pytest -v
```

Expected: All existing tests PASS. (The new loop is wiring-only, no regressions.)

- [ ] **Step 6: Commit**

```bash
git add src/main.py
git commit -m "feat: add post-synthesis loop with segment deep dive and follow-up Q&A"
```

---

## Self-Review Checklist

**Spec coverage:**
- [x] Feature 1: `format_synthesis_markdown()` gets `sources` arg → Task 1
- [x] Sources built from `competitor_output.competitors[i].source_urls` and `market_output.source_urls` → Task 6 (`post_synthesis_loop`)
- [x] Sources section omitted when empty → Task 1 tests
- [x] Feature 2 menu: 4 options (deep dive, follow-up, save, exit) → Task 6
- [x] Segment deep dive: market agent re-runs with segment_focus → Task 4 + Task 5
- [x] Synthesis re-runs with merged market data → Task 5
- [x] Deep dive does NOT overwrite checkpoint → not in any task (by design — loop is in-memory only)
- [x] Free-text follow-up: answer_question on orchestrator → Task 5
- [x] needs_more_data=True → runs search queries → answer_with_search → Task 5
- [x] Prompt templates for both answer scenarios → Task 2
- [x] Both `run()` and `resume()` use `post_synthesis_loop()` → Task 6
- [x] `market_output.source_urls` used (NOT `raw_sources`) → Task 6

**Placeholder scan:** No TBDs, no "implement later", all code blocks complete.

**Type consistency:**
- `answer_question()` on SynthesisAgent returns `dict` with `answer`, `needs_more_data`, `search_queries`, `input_tokens`, `output_tokens` → consistent across Task 3 (implementation) and Task 5 (usage)
- `answer_with_search()` returns `dict` with `answer`, `input_tokens`, `output_tokens` → consistent
- `deep_dive_segment()` signature uses `existing_competitor_output` and `existing_market_output` → consistent in Task 5 (implementation) and Task 6 (call site)
- `post_synthesis_loop()` calls `orch.deep_dive_segment(existing_competitor_output=..., existing_market_output=...)` → matches Task 5 signature
