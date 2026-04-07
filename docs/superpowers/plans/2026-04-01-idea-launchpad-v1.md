# Idea Launchpad V1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a CLI multi-agent tool that takes a vague product idea, runs structured competitor + market research via web search, and produces a scored go/no-go synthesis.

**Architecture:** An orchestrator manages user flow (clarification → research plan → execution → synthesis). Two research agents (competitor, market) run in parallel using Tavily for web search and return structured JSON. A synthesis agent cross-checks and scores the combined research. State is checkpointed to local JSON files after each step.

**Tech Stack:** Python 3.11+, Anthropic SDK, Tavily API, httpx, beautifulsoup4, asyncio, pydantic (for schema validation)

---

## File Structure

```
idea-launchpad/
├── pyproject.toml              # Project config, dependencies
├── .env.example                # Template for API keys
├── src/
│   ├── __init__.py
│   ├── main.py                 # CLI entry point
│   ├── config.py               # API keys, model config, constants
│   ├── models.py               # Pydantic schemas for all agent inputs/outputs
│   ├── llm_client.py           # Thin wrapper over Anthropic SDK (swappable for model comparison)
│   ├── search.py               # Tavily search + httpx page fetching
│   ├── checkpoint.py           # Save/load session state to JSON files
│   ├── logger.py               # Token/time/cost logging per agent per run
│   ├── orchestrator.py         # User-facing flow: clarification, research plan, routing, output
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── competitor.py       # Competitor research agent
│   │   ├── market.py           # Market research agent
│   │   └── synthesis.py        # Synthesis + cross-checking agent
│   └── prompts/
│       ├── __init__.py
│       ├── clarification.py    # Prompt templates for idea clarification
│       ├── research_plan.py    # Prompt templates for research plan generation
│       ├── competitor.py       # Prompt templates for competitor research
│       ├── market.py           # Prompt templates for market research
│       └── synthesis.py        # Prompt templates for synthesis + scoring
├── tests/
│   ├── __init__.py
│   ├── test_models.py          # Schema validation tests
│   ├── test_llm_client.py      # LLM wrapper tests (mocked)
│   ├── test_search.py          # Search + fetch tests (mocked)
│   ├── test_checkpoint.py      # Checkpoint save/load tests
│   ├── test_logger.py          # Logging tests
│   ├── test_orchestrator.py    # Orchestrator flow tests (mocked agents)
│   ├── test_competitor.py      # Competitor agent tests (mocked LLM + search)
│   ├── test_market.py          # Market agent tests (mocked LLM + search)
│   └── test_synthesis.py       # Synthesis agent tests (mocked)
├── sessions/                   # Checkpoint data (gitignored)
└── logs/                       # Run logs (gitignored)
```

---

## Task 1: Project Scaffolding & Dependencies

**Files:**
- Create: `pyproject.toml`
- Create: `.env.example`
- Create: `.gitignore`
- Create: `src/__init__.py`
- Create: `src/agents/__init__.py`
- Create: `src/prompts/__init__.py`
- Create: `tests/__init__.py`

- [ ] **Step 1: Initialize git repo**

```bash
cd /Users/yuntzuchen/Desktop/idea-launchpad
git init
```

- [ ] **Step 2: Create pyproject.toml**

```toml
[project]
name = "idea-launchpad"
version = "0.1.0"
description = "Multi-agent product idea research and validation tool"
requires-python = ">=3.11"
dependencies = [
    "anthropic>=0.40.0",
    "pydantic>=2.0.0",
    "httpx>=0.27.0",
    "beautifulsoup4>=4.12.0",
    "tavily-python>=0.5.0",
    "python-dotenv>=1.0.0",
]

[project.optional-dependencies]
dev = [
    "pytest>=8.0.0",
    "pytest-asyncio>=0.24.0",
]

[project.scripts]
idea-launchpad = "src.main:main"
```

- [ ] **Step 3: Create .env.example**

```
ANTHROPIC_API_KEY=your-key-here
TAVILY_API_KEY=your-key-here
```

- [ ] **Step 4: Create .gitignore**

```
__pycache__/
*.pyc
.env
sessions/
logs/
.venv/
dist/
*.egg-info/
```

- [ ] **Step 5: Create empty __init__.py files**

Create these empty files:
- `src/__init__.py`
- `src/agents/__init__.py`
- `src/prompts/__init__.py`
- `tests/__init__.py`

- [ ] **Step 6: Create virtual environment and install**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

- [ ] **Step 7: Verify pytest runs**

```bash
pytest --co
```

Expected: "no tests ran" (no errors)

- [ ] **Step 8: Commit**

```bash
git add pyproject.toml .env.example .gitignore src/__init__.py src/agents/__init__.py src/prompts/__init__.py tests/__init__.py
git commit -m "chore: scaffold project with dependencies"
```

---

## Task 2: Pydantic Schemas (`models.py`)

All agent input/output contracts defined upfront. This is the backbone — everything else types against these.

**Files:**
- Create: `src/models.py`
- Create: `tests/test_models.py`

- [ ] **Step 1: Write failing tests for competitor output schema**

```python
# tests/test_models.py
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
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_models.py -v
```

Expected: FAIL — `ModuleNotFoundError: No module named 'src.models'`

- [ ] **Step 3: Implement competitor schemas**

```python
# src/models.py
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
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_models.py -v
```

Expected: 4 passed

- [ ] **Step 5: Write failing tests for market research output schema**

Append to `tests/test_models.py`:

```python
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
```

- [ ] **Step 6: Run tests to verify new tests fail**

```bash
pytest tests/test_models.py -v
```

Expected: New tests FAIL with ImportError

- [ ] **Step 7: Implement market research schemas**

Append to `src/models.py`:

```python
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
```

- [ ] **Step 8: Run tests to verify they pass**

```bash
pytest tests/test_models.py -v
```

Expected: All tests pass

- [ ] **Step 9: Write failing tests for synthesis output schema**

Append to `tests/test_models.py`:

```python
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
```

- [ ] **Step 10: Run tests to verify new tests fail**

```bash
pytest tests/test_models.py -v
```

Expected: New tests FAIL with ImportError

- [ ] **Step 11: Implement synthesis schemas**

Append to `src/models.py`:

```python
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
```

- [ ] **Step 12: Run all tests**

```bash
pytest tests/test_models.py -v
```

Expected: All tests pass

- [ ] **Step 13: Commit**

```bash
git add src/models.py tests/test_models.py
git commit -m "feat: add pydantic schemas for all agent inputs/outputs"
```

---

## Task 3: Config & Environment (`config.py`)

**Files:**
- Create: `src/config.py`
- Create: `tests/test_config.py`

- [ ] **Step 1: Write failing test**

```python
# tests/test_config.py
import os
import pytest
from unittest.mock import patch


def test_config_loads_api_keys():
    with patch.dict(os.environ, {
        "ANTHROPIC_API_KEY": "test-anthropic-key",
        "TAVILY_API_KEY": "test-tavily-key",
    }):
        # Re-import to pick up patched env
        from src.config import Config
        config = Config()
        assert config.anthropic_api_key == "test-anthropic-key"
        assert config.tavily_api_key == "test-tavily-key"


def test_config_missing_key_raises():
    with patch.dict(os.environ, {}, clear=True):
        from src.config import Config
        with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
            Config()


def test_config_default_model():
    with patch.dict(os.environ, {
        "ANTHROPIC_API_KEY": "test",
        "TAVILY_API_KEY": "test",
    }):
        from src.config import Config
        config = Config()
        assert config.default_model == "claude-sonnet-4-20250514"
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/test_config.py -v
```

Expected: FAIL

- [ ] **Step 3: Implement config**

```python
# src/config.py
import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    def __init__(self):
        self.anthropic_api_key = os.environ.get("ANTHROPIC_API_KEY")
        self.tavily_api_key = os.environ.get("TAVILY_API_KEY")

        if not self.anthropic_api_key:
            raise ValueError("ANTHROPIC_API_KEY environment variable is required")
        if not self.tavily_api_key:
            raise ValueError("TAVILY_API_KEY environment variable is required")

        self.default_model = os.environ.get("MODEL", "claude-sonnet-4-20250514")
        self.max_search_results = 10
        self.max_retries = 3
        self.session_dir = "sessions"
        self.log_dir = "logs"
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_config.py -v
```

Expected: All pass

- [ ] **Step 5: Commit**

```bash
git add src/config.py tests/test_config.py
git commit -m "feat: add config with env-based API key loading"
```

---

## Task 4: LLM Client Wrapper (`llm_client.py`)

Thin wrapper over Anthropic SDK. Returns structured output. Logs token usage. Designed to be swapped for OpenAI/Gemini later.

**Files:**
- Create: `src/llm_client.py`
- Create: `tests/test_llm_client.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_llm_client.py
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from src.llm_client import LLMClient


@pytest.fixture
def mock_anthropic():
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.content = [MagicMock(text='{"name": "test"}')]
    mock_response.usage.input_tokens = 100
    mock_response.usage.output_tokens = 50
    mock_response.model = "claude-sonnet-4-20250514"
    mock_client.messages.create = AsyncMock(return_value=mock_response)
    return mock_client


@pytest.mark.asyncio
async def test_llm_client_call_returns_text(mock_anthropic):
    with patch("src.llm_client.AsyncAnthropic", return_value=mock_anthropic):
        client = LLMClient(api_key="test-key", model="claude-sonnet-4-20250514")
        result = await client.call(
            system_prompt="You are a helpful assistant.",
            user_prompt="Hello",
        )
        assert result.text == '{"name": "test"}'
        assert result.input_tokens == 100
        assert result.output_tokens == 50


@pytest.mark.asyncio
async def test_llm_client_call_passes_correct_params(mock_anthropic):
    with patch("src.llm_client.AsyncAnthropic", return_value=mock_anthropic):
        client = LLMClient(api_key="test-key", model="claude-sonnet-4-20250514")
        await client.call(
            system_prompt="System",
            user_prompt="User",
            max_tokens=2000,
        )
        mock_anthropic.messages.create.assert_called_once_with(
            model="claude-sonnet-4-20250514",
            max_tokens=2000,
            system="System",
            messages=[{"role": "user", "content": "User"}],
        )
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_llm_client.py -v
```

Expected: FAIL

- [ ] **Step 3: Implement LLM client**

```python
# src/llm_client.py
from dataclasses import dataclass
from anthropic import AsyncAnthropic


@dataclass
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int
    model: str


class LLMClient:
    def __init__(self, api_key: str, model: str):
        self.client = AsyncAnthropic(api_key=api_key)
        self.model = model

    async def call(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 4096,
    ) -> LLMResponse:
        response = await self.client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        return LLMResponse(
            text=response.content[0].text,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            model=response.model,
        )
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_llm_client.py -v
```

Expected: All pass

- [ ] **Step 5: Commit**

```bash
git add src/llm_client.py tests/test_llm_client.py
git commit -m "feat: add thin LLM client wrapper over Anthropic SDK"
```

---

## Task 5: Search & Page Fetching (`search.py`)

Tavily search + httpx page fetching with retry logic.

**Files:**
- Create: `src/search.py`
- Create: `tests/test_search.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_search.py
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from src.search import SearchClient, SearchResult


@pytest.fixture
def mock_tavily():
    mock = MagicMock()
    mock.search = AsyncMock(return_value={
        "results": [
            {
                "title": "Test Result",
                "url": "https://example.com/test",
                "content": "This is a test search result about product management.",
                "score": 0.95,
            }
        ]
    })
    return mock


@pytest.mark.asyncio
async def test_search_returns_results(mock_tavily):
    with patch("src.search.AsyncTavilyClient", return_value=mock_tavily):
        client = SearchClient(api_key="test-key")
        results = await client.search("product management tools")
        assert len(results) == 1
        assert results[0].title == "Test Result"
        assert results[0].url == "https://example.com/test"


@pytest.mark.asyncio
async def test_search_empty_results():
    mock = MagicMock()
    mock.search = AsyncMock(return_value={"results": []})
    with patch("src.search.AsyncTavilyClient", return_value=mock):
        client = SearchClient(api_key="test-key")
        results = await client.search("xyznonexistent")
        assert results == []


@pytest.mark.asyncio
async def test_fetch_page_returns_text():
    html = "<html><body><h1>Title</h1><p>Content here</p></body></html>"
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.text = html

    with patch("src.search.httpx.AsyncClient") as mock_httpx:
        mock_httpx.return_value.__aenter__ = AsyncMock(return_value=mock_httpx.return_value)
        mock_httpx.return_value.__aexit__ = AsyncMock(return_value=False)
        mock_httpx.return_value.get = AsyncMock(return_value=mock_response)

        client = SearchClient(api_key="test-key")
        text = await client.fetch_page("https://example.com")
        assert "Content here" in text


@pytest.mark.asyncio
async def test_fetch_page_returns_empty_on_error():
    with patch("src.search.httpx.AsyncClient") as mock_httpx:
        mock_httpx.return_value.__aenter__ = AsyncMock(return_value=mock_httpx.return_value)
        mock_httpx.return_value.__aexit__ = AsyncMock(return_value=False)
        mock_httpx.return_value.get = AsyncMock(side_effect=Exception("Connection error"))

        client = SearchClient(api_key="test-key")
        text = await client.fetch_page("https://example.com")
        assert text == ""
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_search.py -v
```

Expected: FAIL

- [ ] **Step 3: Implement search client**

```python
# src/search.py
from dataclasses import dataclass
import httpx
from bs4 import BeautifulSoup
from tavily import AsyncTavilyClient


@dataclass
class SearchResult:
    title: str
    url: str
    content: str
    score: float


class SearchClient:
    def __init__(self, api_key: str, max_results: int = 10):
        self.client = AsyncTavilyClient(api_key=api_key)
        self.max_results = max_results

    async def search(self, query: str, max_results: int | None = None) -> list[SearchResult]:
        response = await self.client.search(
            query=query,
            max_results=max_results or self.max_results,
        )
        return [
            SearchResult(
                title=r["title"],
                url=r["url"],
                content=r["content"],
                score=r.get("score", 0.0),
            )
            for r in response.get("results", [])
        ]

    async def fetch_page(self, url: str) -> str:
        try:
            async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as http:
                response = await http.get(url)
                if response.status_code != 200:
                    return ""
                soup = BeautifulSoup(response.text, "html.parser")
                for tag in soup(["script", "style", "nav", "footer", "header"]):
                    tag.decompose()
                return soup.get_text(separator="\n", strip=True)
        except Exception:
            return ""
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_search.py -v
```

Expected: All pass

- [ ] **Step 5: Commit**

```bash
git add src/search.py tests/test_search.py
git commit -m "feat: add Tavily search client and page fetcher"
```

---

## Task 6: Checkpoint System (`checkpoint.py`)

Save/load session state to local JSON files after each step.

**Files:**
- Create: `src/checkpoint.py`
- Create: `tests/test_checkpoint.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_checkpoint.py
import json
import pytest
from pathlib import Path
from src.checkpoint import CheckpointManager, SessionState


@pytest.fixture
def tmp_session_dir(tmp_path):
    return tmp_path / "sessions"


def test_create_session(tmp_session_dir):
    mgr = CheckpointManager(session_dir=str(tmp_session_dir))
    session_id = mgr.create_session("Test idea about K-comics")
    assert session_id is not None
    assert (tmp_session_dir / session_id / "state.json").exists()


def test_save_and_load_checkpoint(tmp_session_dir):
    mgr = CheckpointManager(session_dir=str(tmp_session_dir))
    session_id = mgr.create_session("Test idea")

    mgr.save_checkpoint(session_id, "clarification", {
        "original_idea": "Test idea",
        "clarified_idea": "A tool for testing ideas",
    })

    state = mgr.load_session(session_id)
    assert state.current_step == "clarification"
    assert state.data["clarification"]["clarified_idea"] == "A tool for testing ideas"


def test_save_multiple_checkpoints(tmp_session_dir):
    mgr = CheckpointManager(session_dir=str(tmp_session_dir))
    session_id = mgr.create_session("Test idea")

    mgr.save_checkpoint(session_id, "clarification", {"clarified_idea": "Refined"})
    mgr.save_checkpoint(session_id, "research_plan", {"competitors": ["A", "B"]})

    state = mgr.load_session(session_id)
    assert state.current_step == "research_plan"
    assert "clarification" in state.data
    assert "research_plan" in state.data


def test_load_nonexistent_session(tmp_session_dir):
    mgr = CheckpointManager(session_dir=str(tmp_session_dir))
    state = mgr.load_session("nonexistent-id")
    assert state is None


def test_list_sessions(tmp_session_dir):
    mgr = CheckpointManager(session_dir=str(tmp_session_dir))
    mgr.create_session("Idea 1")
    mgr.create_session("Idea 2")
    sessions = mgr.list_sessions()
    assert len(sessions) == 2
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_checkpoint.py -v
```

Expected: FAIL

- [ ] **Step 3: Implement checkpoint manager**

```python
# src/checkpoint.py
import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path


@dataclass
class SessionState:
    session_id: str
    original_idea: str
    current_step: str
    data: dict = field(default_factory=dict)
    created_at: str = ""


class CheckpointManager:
    STEPS_ORDER = [
        "created",
        "clarification",
        "research_plan",
        "competitor_research",
        "market_research",
        "synthesis",
    ]

    def __init__(self, session_dir: str = "sessions"):
        self.session_dir = Path(session_dir)

    def create_session(self, original_idea: str) -> str:
        session_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:8]
        session_path = self.session_dir / session_id
        session_path.mkdir(parents=True, exist_ok=True)

        state = SessionState(
            session_id=session_id,
            original_idea=original_idea,
            current_step="created",
            data={},
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        self._save_state(session_id, state)
        return session_id

    def save_checkpoint(self, session_id: str, step: str, data: dict) -> None:
        state = self.load_session(session_id)
        if state is None:
            raise ValueError(f"Session {session_id} not found")
        state.current_step = step
        state.data[step] = data
        self._save_state(session_id, state)

    def load_session(self, session_id: str) -> SessionState | None:
        state_path = self.session_dir / session_id / "state.json"
        if not state_path.exists():
            return None
        raw = json.loads(state_path.read_text())
        return SessionState(**raw)

    def list_sessions(self) -> list[dict]:
        if not self.session_dir.exists():
            return []
        sessions = []
        for d in sorted(self.session_dir.iterdir()):
            state = self.load_session(d.name)
            if state:
                sessions.append({
                    "session_id": state.session_id,
                    "original_idea": state.original_idea,
                    "current_step": state.current_step,
                    "created_at": state.created_at,
                })
        return sessions

    def _save_state(self, session_id: str, state: SessionState) -> None:
        state_path = self.session_dir / session_id / "state.json"
        state_path.write_text(json.dumps({
            "session_id": state.session_id,
            "original_idea": state.original_idea,
            "current_step": state.current_step,
            "data": state.data,
            "created_at": state.created_at,
        }, indent=2))
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_checkpoint.py -v
```

Expected: All pass

- [ ] **Step 5: Commit**

```bash
git add src/checkpoint.py tests/test_checkpoint.py
git commit -m "feat: add checkpoint system for session state persistence"
```

---

## Task 7: Run Logger (`logger.py`)

Logs token counts, wall-clock time, model, and search counts per agent per run.

**Files:**
- Create: `src/logger.py`
- Create: `tests/test_logger.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_logger.py
import json
import pytest
from pathlib import Path
from src.logger import RunLogger


@pytest.fixture
def tmp_log_dir(tmp_path):
    return tmp_path / "logs"


def test_log_agent_run(tmp_log_dir):
    logger = RunLogger(log_dir=str(tmp_log_dir), session_id="test-session")
    logger.log_agent_run(
        agent_name="competitor",
        model="claude-sonnet-4-20250514",
        input_tokens=500,
        output_tokens=1200,
        wall_clock_seconds=12.5,
        search_count=3,
    )
    log_path = tmp_log_dir / "test-session.jsonl"
    assert log_path.exists()
    entries = [json.loads(line) for line in log_path.read_text().strip().split("\n")]
    assert len(entries) == 1
    assert entries[0]["agent_name"] == "competitor"
    assert entries[0]["input_tokens"] == 500
    assert entries[0]["search_count"] == 3


def test_log_multiple_entries(tmp_log_dir):
    logger = RunLogger(log_dir=str(tmp_log_dir), session_id="test-session")
    logger.log_agent_run("competitor", "claude-sonnet-4-20250514", 500, 1200, 12.5, 3)
    logger.log_agent_run("market", "claude-sonnet-4-20250514", 800, 2000, 18.0, 5)

    log_path = tmp_log_dir / "test-session.jsonl"
    entries = [json.loads(line) for line in log_path.read_text().strip().split("\n")]
    assert len(entries) == 2


def test_get_session_totals(tmp_log_dir):
    logger = RunLogger(log_dir=str(tmp_log_dir), session_id="test-session")
    logger.log_agent_run("competitor", "claude-sonnet-4-20250514", 500, 1200, 12.5, 3)
    logger.log_agent_run("market", "claude-sonnet-4-20250514", 800, 2000, 18.0, 5)

    totals = logger.get_session_totals()
    assert totals["total_input_tokens"] == 1300
    assert totals["total_output_tokens"] == 3200
    assert totals["total_search_count"] == 8
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_logger.py -v
```

Expected: FAIL

- [ ] **Step 3: Implement run logger**

```python
# src/logger.py
import json
from datetime import datetime, timezone
from pathlib import Path


class RunLogger:
    def __init__(self, log_dir: str = "logs", session_id: str = "default"):
        self.log_dir = Path(log_dir)
        self.session_id = session_id
        self.log_dir.mkdir(parents=True, exist_ok=True)

    def log_agent_run(
        self,
        agent_name: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        wall_clock_seconds: float,
        search_count: int,
    ) -> None:
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "agent_name": agent_name,
            "model": model,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "wall_clock_seconds": wall_clock_seconds,
            "search_count": search_count,
        }
        log_path = self.log_dir / f"{self.session_id}.jsonl"
        with open(log_path, "a") as f:
            f.write(json.dumps(entry) + "\n")

    def get_session_totals(self) -> dict:
        log_path = self.log_dir / f"{self.session_id}.jsonl"
        if not log_path.exists():
            return {"total_input_tokens": 0, "total_output_tokens": 0, "total_search_count": 0}
        entries = [json.loads(line) for line in log_path.read_text().strip().split("\n")]
        return {
            "total_input_tokens": sum(e["input_tokens"] for e in entries),
            "total_output_tokens": sum(e["output_tokens"] for e in entries),
            "total_search_count": sum(e["search_count"] for e in entries),
            "total_wall_clock_seconds": sum(e["wall_clock_seconds"] for e in entries),
            "entries": entries,
        }
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_logger.py -v
```

Expected: All pass

- [ ] **Step 5: Commit**

```bash
git add src/logger.py tests/test_logger.py
git commit -m "feat: add per-agent run logger for token/time/search tracking"
```

---

## Task 8: Prompt Templates

All prompt templates for each agent. Separate from agent logic so they can be iterated independently.

**Files:**
- Create: `src/prompts/clarification.py`
- Create: `src/prompts/research_plan.py`
- Create: `src/prompts/competitor.py`
- Create: `src/prompts/market.py`
- Create: `src/prompts/synthesis.py`

- [ ] **Step 1: Create clarification prompts**

```python
# src/prompts/clarification.py

SYSTEM_PROMPT = """You are a product strategy assistant helping a PM clarify a product idea before research begins.

Your job: determine if the idea is clear enough to research. If it's ambiguous, generate up to 3 distinct interpretations.

Rules:
- Only generate interpretations if the idea is genuinely ambiguous
- Each interpretation must be meaningfully different (different target user, different problem, or different solution approach)
- Don't pad — if only 2 interpretations are solid, only output 2
- If the idea is already clear, say so"""

USER_PROMPT_TEMPLATE = """The user submitted this product idea:

"{idea}"

Respond in this exact JSON format:
{{
    "is_clear": true/false,
    "interpretations": [
        {{
            "label": "Short label (5 words max)",
            "description": "One paragraph explaining this interpretation — who it's for, what problem it solves, what the product does"
        }}
    ],
    "reasoning": "Why you think the idea is clear or ambiguous"
}}

If is_clear is true, interpretations should be an empty list.
If is_clear is false, include up to 3 interpretations (minimum 2)."""
```

- [ ] **Step 2: Create research plan prompts**

```python
# src/prompts/research_plan.py

SYSTEM_PROMPT = """You are a product research planner. Given a clarified product idea, generate a structured research plan covering competitors, market search strategy, and research scope.

Rules:
- Categorize competitors as direct, indirect, or adjacent
- Propose specific search keywords (not generic)
- Be specific about geography and segments to explore
- Include regulatory areas only if relevant to the idea"""

USER_PROMPT_TEMPLATE = """Clarified product idea:

"{clarified_idea}"

Generate a research plan in this exact JSON format:
{{
    "competitors": [
        {{
            "name": "Company/Product name",
            "category": "direct" | "indirect" | "adjacent",
            "why_included": "One sentence on relevance"
        }}
    ],
    "search_keywords": {{
        "market_trends": ["keyword1", "keyword2"],
        "user_pain_points": ["keyword1 site:reddit.com", "keyword2"],
        "market_sizing": ["keyword1", "keyword2"],
        "regulatory": ["keyword1", "keyword2"]
    }},
    "research_scope": {{
        "geography": "Primary geography with rationale",
        "segments_to_explore": ["segment1", "segment2"],
        "regulatory_areas": ["area1"] or [],
        "time_horizon": "How far back/forward to look"
    }}
}}"""
```

- [ ] **Step 3: Create competitor research prompts**

```python
# src/prompts/competitor.py

SYSTEM_PROMPT = """You are a competitor research analyst. You will receive search results about a specific competitor and must extract structured information.

Rules:
- Only include information that is directly supported by the provided search results
- If information is not available in the search results, use null or empty list — never fabricate
- For app_store_rating, only include if you found actual rating data
- source_urls must be real URLs from the search results you were given
- If user pain points aren't clear from the data, leave the list empty rather than guessing"""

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
    "user_pain_points_unsatisfied": ["what users complain about"],
    "source_urls": ["urls from the search results you used"]
}}"""
```

- [ ] **Step 4: Create market research prompts**

```python
# src/prompts/market.py

SYSTEM_PROMPT = """You are a market research analyst. You will receive search results about a product space and must extract structured market intelligence.

Rules:
- Every claim must reference a specific source from the search results
- Market sizing estimates must include reasoning and acknowledge uncertainty
- User pain points must come from actual user discussions (forums, reviews), not your inference
- If a section has insufficient data, include what you found and flag the gap
- Do not fabricate statistics — if you can't find a number, say "Not found in sources"

Data quality standards:
- 3+ independent sources = high confidence
- 2 sources = note "limited sourcing"
- 1 source = flag "low confidence — single source"
- 0 sources = mark "unverified" """

USER_PROMPT_TEMPLATE = """Product idea: {clarified_idea}
Research scope: {research_scope}

Here are the search results to analyze:

{search_results}

Extract market intelligence in this exact JSON format:
{{
    "user_pain_points": [
        {{
            "pain_point": "Description of the pain point",
            "source_description": "Where this was found (e.g., 'Reddit r/manhwa thread')",
            "source_url": "URL from search results"
        }}
    ],
    "market_context": {{
        "technology_shifts": ["tech trend with source reference"],
        "regulatory_changes": ["change with source reference"],
        "cultural_behavioral_trends": ["trend with source reference"],
        "platform_ecosystem_changes": ["change with source reference"],
        "macro_conditions": ["condition with source reference"] or []
    }},
    "market_sizing": {{
        "tam": "Estimate with reasoning and source",
        "sam": "Estimate with reasoning and source",
        "som": "Estimate with reasoning and source",
        "target_geography": "Geography with rationale"
    }},
    "user_segments": [
        {{
            "segment_name": "Name",
            "description": "Description",
            "estimated_relative_size": "large" | "medium" | "small",
            "primary_pain_point": "Main pain point",
            "distinguishing_behavior": "What makes this segment different"
        }}
    ],
    "regulatory_landscape": {{
        "key_regulations": ["regulation with source"],
        "risks": ["risk"],
        "uncertainty_flags": ["area where regulation is evolving"]
    }},
    "source_urls": ["all URLs referenced in this output"]
}}"""
```

- [ ] **Step 5: Create synthesis prompts**

```python
# src/prompts/synthesis.py

SYSTEM_PROMPT = """You are a product strategy synthesis analyst. You receive structured competitor and market research and produce a scored assessment with a go/no-go recommendation.

CRITICAL RULES:
- Cross-check: If competitor data contradicts market data, flag the contradiction explicitly
- Every score must follow the evidence → reasoning → score chain. Commit to the logic BEFORE outputting the number.
- Claims without source URLs in the research data should be marked as unverified and excluded from scoring
- Data gaps must be flagged honestly — a gap is more valuable than a guess

Scoring rubric (1-5):
- 5: Strong signal with high-confidence data — clear opportunity or clear risk
- 4: Positive/notable signal, well-supported but with some gaps
- 3: Mixed or neutral signal — data exists but doesn't point clearly either way
- 2: Weak or concerning signal, limited data support
- 1: Strong negative signal or near-total data absence

Confidence levels:
- high: 3+ independent sources, data < 2 years old
- medium: 2 sources, or data 2-4 years old
- low: single source, or data > 4 years old, or inferred"""

USER_PROMPT_TEMPLATE = """Product idea: {clarified_idea}

## Competitor Research Data
{competitor_data}

## Market Research Data
{market_data}

Produce a synthesis in this exact JSON format:
{{
    "dimension_scores": [
        {{
            "dimension_name": "Market size",
            "evidence": "What the data says (specific facts with source references)",
            "reasoning": "How this evidence maps to the score",
            "score": 1-5,
            "confidence": "high" | "medium" | "low",
            "data_gaps": ["What's missing"]
        }}
    ],
    "segments_summary": [
        {{
            "segment_name": "Name",
            "assessment": "Why this segment is promising or not",
            "priority": "high" | "medium" | "low"
        }}
    ],
    "insufficient_data_flags": ["Areas where research was too thin to judge"],
    "recommendation": "go" | "cautious-go" | "do-not-proceed",
    "recommendation_narrative": "Overall reasoning connecting the dimension scores to the recommendation"
}}

Required dimensions (score all 7):
1. Market size
2. Market growth
3. Competition intensity
4. Unmet pain points (opportunity gap)
5. Regulatory risk
6. Segment clarity
7. Market timing (why now)

IMPORTANT: If you find contradictions between competitor and market data, note them explicitly in the relevant dimension's evidence field."""
```

- [ ] **Step 6: Commit**

```bash
git add src/prompts/
git commit -m "feat: add prompt templates for all agents"
```

---

## Task 9: Competitor Research Agent (`agents/competitor.py`)

Receives a competitor list, searches for each, calls LLM to extract structured data.

**Files:**
- Create: `src/agents/competitor.py`
- Create: `tests/test_competitor.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_competitor.py
import json
import pytest
from unittest.mock import AsyncMock, MagicMock
from src.agents.competitor import CompetitorAgent
from src.models import CompetitorResearchOutput, CompetitorEntry
from src.llm_client import LLMResponse
from src.search import SearchResult


MOCK_COMPETITOR_JSON = json.dumps({
    "name": "Webtoon",
    "category": "direct",
    "description": "Digital comics platform with translated Korean content",
    "monetization_model": "Freemium with daily pass and coin system",
    "key_features": ["Daily free episodes", "Coin unlocks", "Community comments"],
    "main_user_flow": "Browse → read free daily → unlock with coins",
    "app_store_rating": {"score": 4.6, "review_count": 500000},
    "user_pain_points_satisfied": ["Large catalog", "Free daily access"],
    "user_pain_points_unsatisfied": ["Translation delays", "Coin prices too high"],
    "source_urls": ["https://example.com/webtoon-review"],
})


@pytest.fixture
def mock_search_client():
    client = MagicMock()
    client.search = AsyncMock(return_value=[
        SearchResult(
            title="Webtoon Review",
            url="https://example.com/webtoon-review",
            content="Webtoon is a digital comics platform...",
            score=0.9,
        ),
    ])
    client.fetch_page = AsyncMock(return_value="Detailed Webtoon content here...")
    return client


@pytest.fixture
def mock_llm_client():
    client = MagicMock()
    client.call = AsyncMock(return_value=LLMResponse(
        text=MOCK_COMPETITOR_JSON,
        input_tokens=500,
        output_tokens=300,
        model="claude-sonnet-4-20250514",
    ))
    return client


@pytest.mark.asyncio
async def test_competitor_agent_researches_single(mock_search_client, mock_llm_client):
    agent = CompetitorAgent(
        llm_client=mock_llm_client,
        search_client=mock_search_client,
    )
    result = await agent.research_competitor(
        name="Webtoon",
        category="direct",
        idea_context="Screenshot reading tool for K-comics",
    )
    assert result.name == "Webtoon"
    assert result.category == "direct"
    assert len(result.source_urls) > 0


@pytest.mark.asyncio
async def test_competitor_agent_research_all(mock_search_client, mock_llm_client):
    agent = CompetitorAgent(
        llm_client=mock_llm_client,
        search_client=mock_search_client,
    )
    competitors = [
        {"name": "Webtoon", "category": "direct"},
    ]
    output = await agent.research_all(
        competitors=competitors,
        idea_context="Screenshot reading tool for K-comics",
    )
    assert isinstance(output, CompetitorResearchOutput)
    assert len(output.competitors) == 1


@pytest.mark.asyncio
async def test_competitor_agent_handles_invalid_llm_response(mock_search_client):
    bad_llm = MagicMock()
    bad_llm.call = AsyncMock(return_value=LLMResponse(
        text="not valid json at all",
        input_tokens=100,
        output_tokens=50,
        model="claude-sonnet-4-20250514",
    ))
    agent = CompetitorAgent(llm_client=bad_llm, search_client=mock_search_client)
    result = await agent.research_competitor(
        name="Webtoon",
        category="direct",
        idea_context="Test",
    )
    # Should return None for unparseable responses
    assert result is None
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_competitor.py -v
```

Expected: FAIL

- [ ] **Step 3: Implement competitor agent**

```python
# src/agents/competitor.py
import json
import time

from src.llm_client import LLMClient
from src.models import CompetitorEntry, CompetitorResearchOutput
from src.search import SearchClient
from src.prompts.competitor import SYSTEM_PROMPT, USER_PROMPT_TEMPLATE


class CompetitorAgent:
    def __init__(self, llm_client: LLMClient, search_client: SearchClient):
        self.llm = llm_client
        self.search = search_client

    async def research_competitor(
        self,
        name: str,
        category: str,
        idea_context: str,
    ) -> CompetitorEntry | None:
        # Search for competitor info
        queries = [
            f"{name} product review features pricing",
            f"{name} app store reviews user complaints",
            f"{name} {idea_context} competitor analysis",
        ]
        all_results = []
        for query in queries:
            results = await self.search.search(query, max_results=5)
            all_results.extend(results)

        # Fetch top pages for more detail
        top_urls = [r.url for r in sorted(all_results, key=lambda r: r.score, reverse=True)[:3]]
        page_contents = []
        for url in top_urls:
            content = await self.search.fetch_page(url)
            if content:
                page_contents.append(f"[{url}]\n{content[:3000]}")

        search_text = "\n\n---\n\n".join(
            [f"**{r.title}** ({r.url})\n{r.content}" for r in all_results]
            + page_contents
        )

        user_prompt = USER_PROMPT_TEMPLATE.format(
            competitor_name=name,
            competitor_category=category,
            idea_context=idea_context,
            search_results=search_text,
        )

        response = await self.llm.call(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )

        try:
            data = json.loads(response.text)
            return CompetitorEntry(**data)
        except (json.JSONDecodeError, Exception):
            return None

    async def research_all(
        self,
        competitors: list[dict],
        idea_context: str,
    ) -> CompetitorResearchOutput:
        entries = []
        for comp in competitors:
            entry = await self.research_competitor(
                name=comp["name"],
                category=comp["category"],
                idea_context=idea_context,
            )
            if entry is not None:
                entries.append(entry)
        return CompetitorResearchOutput(competitors=entries)
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_competitor.py -v
```

Expected: All pass

- [ ] **Step 5: Commit**

```bash
git add src/agents/competitor.py tests/test_competitor.py
git commit -m "feat: add competitor research agent"
```

---

## Task 10: Market Research Agent (`agents/market.py`)

Receives the clarified idea and research scope, searches for market data, calls LLM to extract structured output.

**Files:**
- Create: `src/agents/market.py`
- Create: `tests/test_market.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_market.py
import json
import pytest
from unittest.mock import AsyncMock, MagicMock
from src.agents.market import MarketAgent
from src.models import MarketResearchOutput
from src.llm_client import LLMResponse
from src.search import SearchResult


MOCK_MARKET_JSON = json.dumps({
    "user_pain_points": [
        {
            "pain_point": "Can't read untranslated Korean comics",
            "source_description": "Reddit r/manhwa",
            "source_url": "https://reddit.com/r/manhwa/abc",
        }
    ],
    "market_context": {
        "technology_shifts": ["OCR + LLM translation rapidly improving"],
        "regulatory_changes": [],
        "cultural_behavioral_trends": ["K-content global popularity surge"],
        "platform_ecosystem_changes": ["Webtoon expanding catalog"],
        "macro_conditions": [],
    },
    "market_sizing": {
        "tam": "$15B global digital comics market (Statista 2025)",
        "sam": "$3B English-speaking manga/manhwa segment",
        "som": "$150M US K-comics readers",
        "target_geography": "United States",
    },
    "user_segments": [
        {
            "segment_name": "Power readers",
            "description": "Read 10+ series weekly",
            "estimated_relative_size": "small",
            "primary_pain_point": "Not enough translated content",
            "distinguishing_behavior": "Use multiple platforms",
        }
    ],
    "regulatory_landscape": {
        "key_regulations": ["DMCA"],
        "risks": ["Copyright claims"],
        "uncertainty_flags": ["AI translation legal status"],
    },
    "source_urls": ["https://reddit.com/r/manhwa/abc"],
})


@pytest.fixture
def mock_search_client():
    client = MagicMock()
    client.search = AsyncMock(return_value=[
        SearchResult(title="Test", url="https://example.com", content="Market data...", score=0.9),
    ])
    client.fetch_page = AsyncMock(return_value="Page content...")
    return client


@pytest.fixture
def mock_llm_client():
    client = MagicMock()
    client.call = AsyncMock(return_value=LLMResponse(
        text=MOCK_MARKET_JSON,
        input_tokens=800,
        output_tokens=600,
        model="claude-sonnet-4-20250514",
    ))
    return client


@pytest.mark.asyncio
async def test_market_agent_research(mock_search_client, mock_llm_client):
    agent = MarketAgent(llm_client=mock_llm_client, search_client=mock_search_client)
    output = await agent.research(
        clarified_idea="Screenshot-based Korean comic translation tool for English readers",
        search_keywords={
            "market_trends": ["K-comics market size"],
            "user_pain_points": ["manhwa translation site:reddit.com"],
            "market_sizing": ["digital comics market size"],
            "regulatory": ["comic translation copyright"],
        },
        research_scope={
            "geography": "United States",
            "segments_to_explore": ["power readers", "casual readers"],
            "regulatory_areas": ["copyright"],
            "time_horizon": "2023-2026",
        },
    )
    assert isinstance(output, MarketResearchOutput)
    assert len(output.user_pain_points) > 0
    assert len(output.user_segments) > 0


@pytest.mark.asyncio
async def test_market_agent_handles_invalid_llm_response(mock_search_client):
    bad_llm = MagicMock()
    bad_llm.call = AsyncMock(return_value=LLMResponse(
        text="not json",
        input_tokens=100,
        output_tokens=50,
        model="claude-sonnet-4-20250514",
    ))
    agent = MarketAgent(llm_client=bad_llm, search_client=mock_search_client)
    output = await agent.research(
        clarified_idea="Test idea",
        search_keywords={"market_trends": ["test"], "user_pain_points": [], "market_sizing": [], "regulatory": []},
        research_scope={"geography": "US", "segments_to_explore": [], "regulatory_areas": [], "time_horizon": "2025"},
    )
    assert output is None
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_market.py -v
```

Expected: FAIL

- [ ] **Step 3: Implement market agent**

```python
# src/agents/market.py
import json

from src.llm_client import LLMClient
from src.models import MarketResearchOutput
from src.search import SearchClient
from src.prompts.market import SYSTEM_PROMPT, USER_PROMPT_TEMPLATE


class MarketAgent:
    def __init__(self, llm_client: LLMClient, search_client: SearchClient):
        self.llm = llm_client
        self.search = search_client

    async def research(
        self,
        clarified_idea: str,
        search_keywords: dict,
        research_scope: dict,
    ) -> MarketResearchOutput | None:
        # Run all keyword searches
        all_results = []
        for category, keywords in search_keywords.items():
            for keyword in keywords:
                results = await self.search.search(keyword, max_results=5)
                all_results.extend(results)

        # Fetch top pages
        seen_urls = set()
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

        search_text = "\n\n---\n\n".join(
            [f"**{r.title}** ({r.url})\n{r.content}" for r in unique_results[:15]]
            + page_contents
        )

        user_prompt = USER_PROMPT_TEMPLATE.format(
            clarified_idea=clarified_idea,
            research_scope=json.dumps(research_scope, indent=2),
            search_results=search_text,
        )

        response = await self.llm.call(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )

        try:
            data = json.loads(response.text)
            return MarketResearchOutput(**data)
        except (json.JSONDecodeError, Exception):
            return None
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_market.py -v
```

Expected: All pass

- [ ] **Step 5: Commit**

```bash
git add src/agents/market.py tests/test_market.py
git commit -m "feat: add market research agent"
```

---

## Task 11: Synthesis Agent (`agents/synthesis.py`)

Receives both research outputs, cross-checks, scores, and recommends.

**Files:**
- Create: `src/agents/synthesis.py`
- Create: `tests/test_synthesis.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_synthesis.py
import json
import pytest
from unittest.mock import AsyncMock, MagicMock
from src.agents.synthesis import SynthesisAgent
from src.models import (
    CompetitorResearchOutput,
    CompetitorEntry,
    MarketResearchOutput,
    UserPainPoint,
    MarketContext,
    MarketSizing,
    UserSegment,
    RegulatoryLandscape,
    SynthesisOutput,
    Recommendation,
)
from src.llm_client import LLMResponse


MOCK_SYNTHESIS_JSON = json.dumps({
    "dimension_scores": [
        {
            "dimension_name": "Market size",
            "evidence": "TAM $15B from Statista, SAM $3B",
            "reasoning": "Large addressable market with growth",
            "score": 4,
            "confidence": "high",
            "data_gaps": [],
        },
        {
            "dimension_name": "Market growth",
            "evidence": "K-content growing 25% YoY",
            "reasoning": "Strong growth trajectory",
            "score": 5,
            "confidence": "medium",
            "data_gaps": ["No primary growth data"],
        },
        {
            "dimension_name": "Competition intensity",
            "evidence": "Webtoon dominates, few translation tools",
            "reasoning": "Low direct competition for translation",
            "score": 4,
            "confidence": "high",
            "data_gaps": [],
        },
        {
            "dimension_name": "Unmet pain points (opportunity gap)",
            "evidence": "Reddit users complain about translation quality",
            "reasoning": "Clear unmet need",
            "score": 4,
            "confidence": "medium",
            "data_gaps": ["Limited to Reddit data"],
        },
        {
            "dimension_name": "Regulatory risk",
            "evidence": "DMCA applies, AI translation status unclear",
            "reasoning": "Moderate risk, manageable",
            "score": 3,
            "confidence": "low",
            "data_gaps": ["AI translation legal precedent missing"],
        },
        {
            "dimension_name": "Segment clarity",
            "evidence": "Power readers and casual readers identified",
            "reasoning": "Segments are distinct and actionable",
            "score": 4,
            "confidence": "medium",
            "data_gaps": [],
        },
        {
            "dimension_name": "Market timing (why now)",
            "evidence": "OCR + LLM improving, K-content surging",
            "reasoning": "Technology and culture converging",
            "score": 5,
            "confidence": "high",
            "data_gaps": [],
        },
    ],
    "segments_summary": [
        {
            "segment_name": "Power readers",
            "assessment": "Most promising — high willingness to pay",
            "priority": "high",
        }
    ],
    "insufficient_data_flags": ["Pricing sensitivity"],
    "recommendation": "go",
    "recommendation_narrative": "Strong market timing with clear unmet need",
})


@pytest.fixture
def sample_competitor_output():
    return CompetitorResearchOutput(competitors=[
        CompetitorEntry(
            name="Webtoon",
            category="direct",
            description="Digital comics platform",
            monetization_model="Freemium",
            key_features=["Daily free episodes"],
            main_user_flow="Browse → read → unlock",
            app_store_rating=None,
            user_pain_points_satisfied=["Large catalog"],
            user_pain_points_unsatisfied=["Translation delays"],
            source_urls=["https://example.com"],
        )
    ])


@pytest.fixture
def sample_market_output():
    return MarketResearchOutput(
        user_pain_points=[UserPainPoint(
            pain_point="Can't read untranslated comics",
            source_description="Reddit",
            source_url="https://reddit.com/test",
        )],
        market_context=MarketContext(
            technology_shifts=["OCR improving"],
            regulatory_changes=[],
            cultural_behavioral_trends=["K-content growing"],
            platform_ecosystem_changes=[],
            macro_conditions=[],
        ),
        market_sizing=MarketSizing(
            tam="$15B", sam="$3B", som="$150M", target_geography="US",
        ),
        user_segments=[UserSegment(
            segment_name="Power readers",
            description="Read 10+ series",
            estimated_relative_size="small",
            primary_pain_point="Not enough content",
            distinguishing_behavior="Multi-platform",
        )],
        regulatory_landscape=RegulatoryLandscape(
            key_regulations=["DMCA"],
            risks=["Copyright"],
            uncertainty_flags=["AI translation"],
        ),
        source_urls=["https://reddit.com/test"],
    )


@pytest.fixture
def mock_llm_client():
    client = MagicMock()
    client.call = AsyncMock(return_value=LLMResponse(
        text=MOCK_SYNTHESIS_JSON,
        input_tokens=2000,
        output_tokens=1500,
        model="claude-sonnet-4-20250514",
    ))
    return client


@pytest.mark.asyncio
async def test_synthesis_agent_produces_output(
    mock_llm_client, sample_competitor_output, sample_market_output
):
    agent = SynthesisAgent(llm_client=mock_llm_client)
    output = await agent.synthesize(
        clarified_idea="K-comics translation tool",
        competitor_output=sample_competitor_output,
        market_output=sample_market_output,
    )
    assert isinstance(output, SynthesisOutput)
    assert len(output.dimension_scores) == 7
    assert output.recommendation == Recommendation.GO


@pytest.mark.asyncio
async def test_synthesis_agent_handles_invalid_response(
    sample_competitor_output, sample_market_output
):
    bad_llm = MagicMock()
    bad_llm.call = AsyncMock(return_value=LLMResponse(
        text="not json", input_tokens=100, output_tokens=50, model="test",
    ))
    agent = SynthesisAgent(llm_client=bad_llm)
    output = await agent.synthesize(
        clarified_idea="Test",
        competitor_output=sample_competitor_output,
        market_output=sample_market_output,
    )
    assert output is None
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_synthesis.py -v
```

Expected: FAIL

- [ ] **Step 3: Implement synthesis agent**

```python
# src/agents/synthesis.py
import json

from src.llm_client import LLMClient
from src.models import CompetitorResearchOutput, MarketResearchOutput, SynthesisOutput
from src.prompts.synthesis import SYSTEM_PROMPT, USER_PROMPT_TEMPLATE


class SynthesisAgent:
    def __init__(self, llm_client: LLMClient):
        self.llm = llm_client

    async def synthesize(
        self,
        clarified_idea: str,
        competitor_output: CompetitorResearchOutput,
        market_output: MarketResearchOutput,
    ) -> SynthesisOutput | None:
        competitor_data = json.dumps(
            [c.model_dump() for c in competitor_output.competitors],
            indent=2,
        )
        market_data = json.dumps(market_output.model_dump(), indent=2)

        user_prompt = USER_PROMPT_TEMPLATE.format(
            clarified_idea=clarified_idea,
            competitor_data=competitor_data,
            market_data=market_data,
        )

        response = await self.llm.call(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            max_tokens=4096,
        )

        try:
            data = json.loads(response.text)
            return SynthesisOutput(**data)
        except (json.JSONDecodeError, Exception):
            return None
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_synthesis.py -v
```

Expected: All pass

- [ ] **Step 5: Commit**

```bash
git add src/agents/synthesis.py tests/test_synthesis.py
git commit -m "feat: add synthesis agent with cross-checking and scoring"
```

---

## Task 12: Orchestrator (`orchestrator.py`)

The main flow controller: clarification → research plan → parallel research → synthesis → output. Manages checkpoints and user interaction.

**Files:**
- Create: `src/orchestrator.py`
- Create: `tests/test_orchestrator.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_orchestrator.py
import json
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from src.orchestrator import Orchestrator
from src.llm_client import LLMResponse


@pytest.fixture
def mock_deps(tmp_path):
    """Create all mocked dependencies for the orchestrator."""
    llm = MagicMock()
    search = MagicMock()
    checkpoint_mgr = MagicMock()
    logger = MagicMock()

    checkpoint_mgr.create_session.return_value = "test-session-id"
    checkpoint_mgr.save_checkpoint = MagicMock()
    checkpoint_mgr.load_session.return_value = None

    return {
        "llm_client": llm,
        "search_client": search,
        "checkpoint_mgr": checkpoint_mgr,
        "logger": logger,
    }


@pytest.mark.asyncio
async def test_clarify_idea_clear(mock_deps):
    mock_deps["llm_client"].call = AsyncMock(return_value=LLMResponse(
        text=json.dumps({
            "is_clear": True,
            "interpretations": [],
            "reasoning": "The idea is specific enough",
        }),
        input_tokens=200,
        output_tokens=100,
        model="claude-sonnet-4-20250514",
    ))

    orch = Orchestrator(**mock_deps)
    result = await orch.clarify_idea("A Slack bot that summarizes threads")
    assert result["is_clear"] is True


@pytest.mark.asyncio
async def test_clarify_idea_ambiguous(mock_deps):
    mock_deps["llm_client"].call = AsyncMock(return_value=LLMResponse(
        text=json.dumps({
            "is_clear": False,
            "interpretations": [
                {"label": "Translation tool", "description": "A tool that translates comics"},
                {"label": "Reading app", "description": "An app for reading comics"},
            ],
            "reasoning": "Ambiguous — could be translation or reading",
        }),
        input_tokens=200,
        output_tokens=150,
        model="claude-sonnet-4-20250514",
    ))

    orch = Orchestrator(**mock_deps)
    result = await orch.clarify_idea("Screenshot reading for K-comics")
    assert result["is_clear"] is False
    assert len(result["interpretations"]) == 2


@pytest.mark.asyncio
async def test_generate_research_plan(mock_deps):
    mock_deps["llm_client"].call = AsyncMock(return_value=LLMResponse(
        text=json.dumps({
            "competitors": [
                {"name": "Webtoon", "category": "direct", "why_included": "Largest platform"},
            ],
            "search_keywords": {
                "market_trends": ["K-comics market"],
                "user_pain_points": ["manhwa translation reddit"],
                "market_sizing": ["digital comics market size"],
                "regulatory": ["comic copyright"],
            },
            "research_scope": {
                "geography": "United States",
                "segments_to_explore": ["power readers"],
                "regulatory_areas": ["copyright"],
                "time_horizon": "2023-2026",
            },
        }),
        input_tokens=300,
        output_tokens=200,
        model="claude-sonnet-4-20250514",
    ))

    orch = Orchestrator(**mock_deps)
    plan = await orch.generate_research_plan("K-comics translation tool")
    assert len(plan["competitors"]) == 1
    assert plan["competitors"][0]["name"] == "Webtoon"
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_orchestrator.py -v
```

Expected: FAIL

- [ ] **Step 3: Implement orchestrator**

```python
# src/orchestrator.py
import asyncio
import json
import time

from src.llm_client import LLMClient
from src.search import SearchClient
from src.checkpoint import CheckpointManager
from src.logger import RunLogger
from src.agents.competitor import CompetitorAgent
from src.agents.market import MarketAgent
from src.agents.synthesis import SynthesisAgent
from src.models import SynthesisOutput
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
        self.competitor_agent = CompetitorAgent(llm_client=llm_client, search_client=search_client)
        self.market_agent = MarketAgent(llm_client=llm_client, search_client=search_client)
        self.synthesis_agent = SynthesisAgent(llm_client=llm_client)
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
        return json.loads(response.text)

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
        return json.loads(response.text)

    async def run_research(
        self,
        clarified_idea: str,
        research_plan: dict,
    ) -> tuple:
        competitor_task = self.competitor_agent.research_all(
            competitors=research_plan["competitors"],
            idea_context=clarified_idea,
        )
        market_task = self.market_agent.research(
            clarified_idea=clarified_idea,
            search_keywords=research_plan["search_keywords"],
            research_scope=research_plan["research_scope"],
        )
        competitor_output, market_output = await asyncio.gather(
            competitor_task, market_task
        )
        return competitor_output, market_output

    async def run_synthesis(
        self,
        clarified_idea: str,
        competitor_output,
        market_output,
    ) -> SynthesisOutput | None:
        start = time.time()
        result = await self.synthesis_agent.synthesize(
            clarified_idea=clarified_idea,
            competitor_output=competitor_output,
            market_output=market_output,
        )
        self.logger.log_agent_run(
            agent_name="synthesis",
            model="claude-sonnet-4-20250514",
            input_tokens=0,
            output_tokens=0,
            wall_clock_seconds=time.time() - start,
            search_count=0,
        )
        return result
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_orchestrator.py -v
```

Expected: All pass

- [ ] **Step 5: Commit**

```bash
git add src/orchestrator.py tests/test_orchestrator.py
git commit -m "feat: add orchestrator with clarification, research plan, parallel execution, and synthesis"
```

---

## Task 13: CLI Entry Point & Markdown Export (`main.py`)

The user-facing CLI that ties everything together. Handles input prompts, checkpoints, and output formatting.

**Files:**
- Create: `src/main.py`

- [ ] **Step 1: Implement CLI entry point**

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
from src.models import SynthesisOutput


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


def format_synthesis_markdown(idea: str, synthesis: SynthesisOutput) -> str:
    lines = [
        f"# Idea Launchpad — Synthesis Report",
        f"",
        f"**Idea:** {idea}",
        f"**Generated:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        f"**Recommendation: {synthesis.recommendation.value.upper()}**",
        f"",
        f"## Recommendation",
        f"",
        synthesis.recommendation_narrative,
        f"",
        f"## Dimension Scores",
        f"",
    ]
    for ds in synthesis.dimension_scores:
        lines.extend([
            f"### {ds.dimension_name} — Score: {ds.score}/5 (Confidence: {ds.confidence.value})",
            f"",
            f"**Evidence:** {ds.evidence}",
            f"",
            f"**Reasoning:** {ds.reasoning}",
            f"",
        ])
        if ds.data_gaps:
            lines.append(f"**Data gaps:** {', '.join(ds.data_gaps)}")
            lines.append("")

    if synthesis.segments_summary:
        lines.extend(["## Segments", ""])
        for seg in synthesis.segments_summary:
            lines.append(f"- **{seg.segment_name}** ({seg.priority.value} priority): {seg.assessment}")
        lines.append("")

    if synthesis.insufficient_data_flags:
        lines.extend(["## Insufficient Data Flags", ""])
        for flag in synthesis.insufficient_data_flags:
            lines.append(f"- {flag}")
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

    print_header("Idea Launchpad V1")

    # Step 1: Idea Input
    print_step(1, "Idea Input & Clarification")
    idea = input("Enter your product idea:\n> ").strip()
    if not idea:
        print("No idea entered. Exiting.")
        return

    session_id = checkpoint.create_session(idea)
    logger.session_id = session_id
    print(f"\nSession: {session_id}")

    # Clarify
    print("\nAnalyzing your idea...")
    clarification = await orch.clarify_idea(idea)

    if clarification["is_clear"]:
        print(f"\nYour idea is clear: {idea}")
        clarified_idea = idea
    else:
        print(f"\nYour idea could be interpreted in multiple ways:")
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

    # Step 2: Research Plan
    print_step(2, "Research Plan")
    print("Generating research plan...")
    research_plan = await orch.generate_research_plan(clarified_idea)

    print("\nProposed competitors:")
    for c in research_plan["competitors"]:
        print(f"  - {c['name']} ({c['category']}): {c['why_included']}")

    print(f"\nResearch scope: {research_plan['research_scope']['geography']}")
    print(f"Segments to explore: {', '.join(research_plan['research_scope']['segments_to_explore'])}")

    confirm = input("\nProceed with this plan? (yes / edit competitors / no): ").strip().lower()
    if confirm == "no":
        print("Exiting.")
        return
    elif confirm == "edit competitors":
        print("Enter competitor names (comma-separated) to add:")
        new_comps = input("> ").strip()
        if new_comps:
            for name in new_comps.split(","):
                name = name.strip()
                if name:
                    research_plan["competitors"].append({
                        "name": name,
                        "category": "direct",
                        "why_included": "User-added",
                    })

    checkpoint.save_checkpoint(session_id, "research_plan", research_plan)
    print(f"\n[Checkpoint 2 saved] Research plan confirmed.")

    # Step 3: Research Execution
    print_step(3, "Research Execution")
    print("Running competitor and market research in parallel...")
    print("(This may take a few minutes)\n")

    competitor_output, market_output = await orch.run_research(clarified_idea, research_plan)

    if competitor_output is None or market_output is None:
        print("ERROR: Research failed. Check logs for details.")
        return

    checkpoint.save_checkpoint(session_id, "competitor_research", {
        "output": [c.model_dump() for c in competitor_output.competitors],
    })
    checkpoint.save_checkpoint(session_id, "market_research", {
        "output": market_output.model_dump(),
    })

    comp_count = len(competitor_output.competitors)
    pain_count = len(market_output.user_pain_points)
    seg_count = len(market_output.user_segments)
    print(f"Research complete: {comp_count} competitors, {pain_count} pain points, {seg_count} segments found.")

    # Step 4: Synthesis
    print_step(4, "Synthesis")
    print("Synthesizing findings...")

    synthesis = await orch.run_synthesis(clarified_idea, competitor_output, market_output)
    if synthesis is None:
        print("ERROR: Synthesis failed. Check logs for details.")
        return

    checkpoint.save_checkpoint(session_id, "synthesis", {
        "output": synthesis.model_dump(),
    })

    # Display results
    print_header(f"RECOMMENDATION: {synthesis.recommendation.value.upper()}")
    print(synthesis.recommendation_narrative)
    print()

    for ds in synthesis.dimension_scores:
        print(f"  {ds.dimension_name}: {ds.score}/5 ({ds.confidence.value} confidence)")
    print()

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

    # Show session totals
    totals = logger.get_session_totals()
    print(f"\nSession stats:")
    print(f"  Total tokens: {totals['total_input_tokens'] + totals['total_output_tokens']}")
    print(f"  Total searches: {totals['total_search_count']}")
    print(f"  Total time: {totals.get('total_wall_clock_seconds', 0):.1f}s")

    print(f"\nSession ID: {session_id}")
    print("Done.")


def main():
    asyncio.run(run())


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Verify the CLI wires together correctly**

```bash
python -c "from src.main import main; print('Import OK')"
```

Expected: "Import OK" (no import errors)

- [ ] **Step 3: Commit**

```bash
git add src/main.py
git commit -m "feat: add CLI entry point with full user flow and markdown export"
```

---

## Task 14: Integration Test — End-to-End with Mocks

A single test that runs the full flow with mocked LLM and search to verify all pieces connect.

**Files:**
- Create: `tests/test_integration.py`

- [ ] **Step 1: Write integration test**

```python
# tests/test_integration.py
import json
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from src.orchestrator import Orchestrator
from src.llm_client import LLMResponse
from src.search import SearchResult
from src.models import Recommendation


CLARIFICATION_RESPONSE = json.dumps({
    "is_clear": True,
    "interpretations": [],
    "reasoning": "The idea is specific",
})

RESEARCH_PLAN_RESPONSE = json.dumps({
    "competitors": [
        {"name": "Webtoon", "category": "direct", "why_included": "Largest platform"},
    ],
    "search_keywords": {
        "market_trends": ["K-comics"],
        "user_pain_points": ["manhwa site:reddit.com"],
        "market_sizing": ["digital comics market"],
        "regulatory": ["copyright"],
    },
    "research_scope": {
        "geography": "US",
        "segments_to_explore": ["power readers"],
        "regulatory_areas": ["copyright"],
        "time_horizon": "2023-2026",
    },
})

COMPETITOR_RESPONSE = json.dumps({
    "name": "Webtoon",
    "category": "direct",
    "description": "Digital comics platform",
    "monetization_model": "Freemium",
    "key_features": ["Daily episodes"],
    "main_user_flow": "Browse and read",
    "app_store_rating": None,
    "user_pain_points_satisfied": ["Large catalog"],
    "user_pain_points_unsatisfied": ["Translation delays"],
    "source_urls": ["https://example.com"],
})

MARKET_RESPONSE = json.dumps({
    "user_pain_points": [{"pain_point": "Translation quality", "source_description": "Reddit", "source_url": "https://reddit.com/test"}],
    "market_context": {"technology_shifts": ["OCR"], "regulatory_changes": [], "cultural_behavioral_trends": ["K-wave"], "platform_ecosystem_changes": [], "macro_conditions": []},
    "market_sizing": {"tam": "$15B", "sam": "$3B", "som": "$150M", "target_geography": "US"},
    "user_segments": [{"segment_name": "Power readers", "description": "10+ series", "estimated_relative_size": "small", "primary_pain_point": "Content", "distinguishing_behavior": "Multi-platform"}],
    "regulatory_landscape": {"key_regulations": ["DMCA"], "risks": ["Copyright"], "uncertainty_flags": ["AI translation"]},
    "source_urls": ["https://reddit.com/test"],
})

SYNTHESIS_RESPONSE = json.dumps({
    "dimension_scores": [
        {"dimension_name": f"Dim {i}", "evidence": "E", "reasoning": "R", "score": 4, "confidence": "high", "data_gaps": []}
        for i in range(7)
    ],
    "segments_summary": [{"segment_name": "Power readers", "assessment": "Promising", "priority": "high"}],
    "insufficient_data_flags": [],
    "recommendation": "go",
    "recommendation_narrative": "Strong opportunity",
})


@pytest.mark.asyncio
async def test_full_flow_end_to_end(tmp_path):
    """Test the complete orchestrator flow with mocked dependencies."""

    # Track which call we're on to return different responses
    call_count = 0
    responses = [
        CLARIFICATION_RESPONSE,
        RESEARCH_PLAN_RESPONSE,
        COMPETITOR_RESPONSE,
        MARKET_RESPONSE,
        SYNTHESIS_RESPONSE,
    ]

    async def mock_llm_call(**kwargs):
        nonlocal call_count
        text = responses[min(call_count, len(responses) - 1)]
        call_count += 1
        return LLMResponse(text=text, input_tokens=100, output_tokens=100, model="test")

    llm = MagicMock()
    llm.call = mock_llm_call

    search = MagicMock()
    search.search = AsyncMock(return_value=[
        SearchResult(title="Result", url="https://example.com", content="Content", score=0.9),
    ])
    search.fetch_page = AsyncMock(return_value="Page text")

    from src.checkpoint import CheckpointManager
    from src.logger import RunLogger

    checkpoint = CheckpointManager(session_dir=str(tmp_path / "sessions"))
    logger = RunLogger(log_dir=str(tmp_path / "logs"), session_id="integration-test")

    orch = Orchestrator(
        llm_client=llm,
        search_client=search,
        checkpoint_mgr=checkpoint,
        logger=logger,
    )

    # Step 1: Clarify
    clarification = await orch.clarify_idea("K-comics translation tool")
    assert clarification["is_clear"] is True

    # Step 2: Research plan
    plan = await orch.generate_research_plan("K-comics translation tool")
    assert len(plan["competitors"]) >= 1

    # Step 3: Research
    comp_output, market_output = await orch.run_research("K-comics translation tool", plan)
    assert comp_output is not None
    assert market_output is not None

    # Step 4: Synthesis
    synthesis = await orch.run_synthesis("K-comics translation tool", comp_output, market_output)
    assert synthesis is not None
    assert synthesis.recommendation == Recommendation.GO
```

- [ ] **Step 2: Run integration test**

```bash
pytest tests/test_integration.py -v
```

Expected: PASS

- [ ] **Step 3: Run all tests to confirm nothing is broken**

```bash
pytest tests/ -v
```

Expected: All tests pass

- [ ] **Step 4: Commit**

```bash
git add tests/test_integration.py
git commit -m "test: add end-to-end integration test with mocked dependencies"
```

---

## Task 15: Live Smoke Test

First real run with actual API keys. This is where you'll discover if prompts produce parseable JSON and if search results are useful.

**Files:**
- Create: `.env` (from `.env.example`, with real keys — gitignored)

- [ ] **Step 1: Set up .env with real API keys**

```bash
cp .env.example .env
# Edit .env with your actual ANTHROPIC_API_KEY and TAVILY_API_KEY
```

- [ ] **Step 2: Run the tool end-to-end**

```bash
python -m src.main
```

Test with the idea: "Screenshot reading for K-comic or books targeting K-comic users"

Walk through all checkpoints. Observe:
- Does clarification produce parseable JSON with sensible interpretations?
- Does the research plan produce real competitors?
- Do the research agents return structured data?
- Does synthesis produce a scored recommendation?

- [ ] **Step 3: Review the output**

Check `sessions/<session-id>/state.json` for checkpointed data.
Check `logs/<session-id>.jsonl` for token/time stats.
If markdown was exported, check `sessions/<session-id>/report.md`.

- [ ] **Step 4: Document observations**

Note in a file what worked and what didn't. This is the start of your portfolio "learnings" doc.

```bash
touch docs/observations.md
```

Write down:
- Did the LLM return valid JSON every time? If not, what broke?
- Were competitors real? Were market sizing numbers sourced?
- How long did the full run take? How many tokens?
- What would you change about the prompts?

- [ ] **Step 5: Commit observations**

```bash
git add docs/observations.md
git commit -m "docs: add observations from first live run"
```

---

## Summary

| Task | What it builds | Depends on |
|------|---------------|------------|
| 1 | Project scaffolding | Nothing |
| 2 | Pydantic schemas | Task 1 |
| 3 | Config | Task 1 |
| 4 | LLM client wrapper | Task 1 |
| 5 | Search client | Task 1 |
| 6 | Checkpoint system | Task 1 |
| 7 | Run logger | Task 1 |
| 8 | Prompt templates | Task 2 (uses schema field names) |
| 9 | Competitor agent | Tasks 2, 4, 5, 8 |
| 10 | Market agent | Tasks 2, 4, 5, 8 |
| 11 | Synthesis agent | Tasks 2, 4, 8 |
| 12 | Orchestrator | Tasks 3, 4, 5, 6, 7, 9, 10, 11 |
| 13 | CLI entry point | Task 12 |
| 14 | Integration test | Tasks 1-12 |
| 15 | Live smoke test | Tasks 1-14 |

Tasks 3-7 can be built in parallel (all depend only on Task 1).
Tasks 9-11 can be built in parallel (all depend on Tasks 2, 4, 5, 8).
