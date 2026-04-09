# Error Logging + Session Resume Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add full-detail error logging to the `.jsonl` run log, and let users resume incomplete sessions from the CLI on startup.

**Architecture:** `RunLogger` gains a `log_error()` method writing to the same `.jsonl` file as successes. Agents accept an optional logger and call it on failure. `main.py` gains a `resume()` function and a startup check that offers to resume any incomplete session.

**Tech Stack:** Python 3.11+, existing `RunLogger`, `CheckpointManager`, `Orchestrator` — no new dependencies.

---

## File Map

| File | Change |
|---|---|
| `src/logger.py` | Add `log_error()`, add `"type"` field to `log_agent_run()`, filter success entries in `get_session_totals()` |
| `src/agents/competitor.py` | Accept optional `logger`, call `log_error()` in `except` block |
| `src/agents/market.py` | Accept optional `logger`, call `log_error()` in `except` block |
| `src/agents/synthesis.py` | Accept optional `logger`, call `log_error()` in `except` block |
| `src/orchestrator.py` | Pass `self.logger` to agent constructors, call `log_error()` in orchestrator `except` blocks |
| `src/main.py` | Add `resume()` async function, add startup incomplete-session check in `main()` |
| `tests/test_logger.py` | Add tests for `log_error()` and `"type"` field |
| `tests/test_competitor.py` | Add test: error is logged when LLM response is unparseable |
| `tests/test_market.py` | Add test: error is logged when LLM response is unparseable |
| `tests/test_synthesis.py` | Add test: error is logged when LLM response is unparseable |

---

## Task 1: Add `log_error()` to RunLogger

**Files:**
- Modify: `src/logger.py`
- Modify: `tests/test_logger.py`

- [ ] **Step 1: Write the failing tests**

Add to `tests/test_logger.py`:

```python
def test_log_error_writes_to_jsonl(tmp_log_dir):
    logger = RunLogger(log_dir=str(tmp_log_dir), session_id="test-session")
    logger.log_error(
        agent_name="research_plan",
        error_message="JSONDecodeError: Expecting value",
        raw_response="```json\n{incomplete...",
    )
    log_path = tmp_log_dir / "test-session.jsonl"
    assert log_path.exists()
    entries = [json.loads(line) for line in log_path.read_text().strip().split("\n")]
    assert len(entries) == 1
    assert entries[0]["type"] == "error"
    assert entries[0]["agent_name"] == "research_plan"
    assert entries[0]["error_message"] == "JSONDecodeError: Expecting value"
    assert "```json" in entries[0]["raw_response"]


def test_log_agent_run_has_success_type(tmp_log_dir):
    logger = RunLogger(log_dir=str(tmp_log_dir), session_id="test-session")
    logger.log_agent_run("competitor", "claude-sonnet-4-20250514", 500, 1200, 12.5, 3)
    log_path = tmp_log_dir / "test-session.jsonl"
    entries = [json.loads(line) for line in log_path.read_text().strip().split("\n")]
    assert entries[0]["type"] == "success"


def test_get_session_totals_ignores_error_entries(tmp_log_dir):
    logger = RunLogger(log_dir=str(tmp_log_dir), session_id="test-session")
    logger.log_agent_run("competitor", "claude-sonnet-4-20250514", 500, 1200, 12.5, 3)
    logger.log_error("market", "parse failed", "raw text here")
    totals = logger.get_session_totals()
    # Only the success entry should count toward token totals
    assert totals["total_input_tokens"] == 500
    assert totals["total_output_tokens"] == 1200
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_logger.py::test_log_error_writes_to_jsonl tests/test_logger.py::test_log_agent_run_has_success_type tests/test_logger.py::test_get_session_totals_ignores_error_entries -v
```

Expected: FAIL — `log_error` not defined, `"type"` field missing.

- [ ] **Step 3: Update `src/logger.py`**

Replace the full file contents:

```python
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
            "type": "success",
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

    def log_error(
        self,
        agent_name: str,
        error_message: str,
        raw_response: str,
    ) -> None:
        entry = {
            "type": "error",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "agent_name": agent_name,
            "error_message": error_message,
            "raw_response": raw_response,
        }
        log_path = self.log_dir / f"{self.session_id}.jsonl"
        with open(log_path, "a") as f:
            f.write(json.dumps(entry) + "\n")

    def get_session_totals(self) -> dict:
        log_path = self.log_dir / f"{self.session_id}.jsonl"
        if not log_path.exists():
            return {"total_input_tokens": 0, "total_output_tokens": 0, "total_search_count": 0}
        content = log_path.read_text().strip()
        if not content:
            return {"total_input_tokens": 0, "total_output_tokens": 0, "total_search_count": 0}
        all_entries = [json.loads(line) for line in content.split("\n")]
        entries = [e for e in all_entries if e.get("type", "success") == "success"]
        return {
            "total_input_tokens": sum(e["input_tokens"] for e in entries),
            "total_output_tokens": sum(e["output_tokens"] for e in entries),
            "total_search_count": sum(e["search_count"] for e in entries),
            "total_wall_clock_seconds": sum(e["wall_clock_seconds"] for e in entries),
            "entries": all_entries,
        }
```

- [ ] **Step 4: Run all logger tests**

```bash
pytest tests/test_logger.py -v
```

Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add src/logger.py tests/test_logger.py
git commit -m "feat: add log_error() to RunLogger with type field"
```

---

## Task 2: Add optional logger to agents

**Files:**
- Modify: `src/agents/competitor.py`
- Modify: `src/agents/market.py`
- Modify: `src/agents/synthesis.py`
- Modify: `tests/test_competitor.py`
- Modify: `tests/test_market.py`
- Modify: `tests/test_synthesis.py`

- [ ] **Step 1: Write failing tests for competitor error logging**

Add to `tests/test_competitor.py`:

```python
from src.logger import RunLogger

async def test_competitor_agent_logs_error_on_invalid_response(mock_search_client, tmp_path):
    bad_llm = MagicMock()
    bad_llm.call = AsyncMock(return_value=LLMResponse(
        text="not valid json at all",
        input_tokens=100,
        output_tokens=50,
        model="claude-sonnet-4-20250514",
    ))
    logger = RunLogger(log_dir=str(tmp_path / "logs"), session_id="test")
    agent = CompetitorAgent(llm_client=bad_llm, search_client=mock_search_client, logger=logger)
    result = await agent.research_competitor(
        name="Webtoon",
        category="direct",
        idea_context="Test",
    )
    assert result is None
    log_path = tmp_path / "logs" / "test.jsonl"
    entries = [json.loads(line) for line in log_path.read_text().strip().split("\n")]
    assert entries[0]["type"] == "error"
    assert entries[0]["agent_name"] == "competitor"
    assert "not valid json" in entries[0]["raw_response"]
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/test_competitor.py::test_competitor_agent_logs_error_on_invalid_response -v
```

Expected: FAIL — `CompetitorAgent.__init__()` doesn't accept `logger`.

- [ ] **Step 3: Update `src/agents/competitor.py`**

Replace the full file:

```python
import asyncio
import json
import re
import sys
from typing import TYPE_CHECKING

from src.llm_client import LLMClient
from src.models import CompetitorEntry, CompetitorResearchOutput
from src.search import SearchClient
from src.prompts.competitor import SYSTEM_PROMPT, USER_PROMPT_TEMPLATE

if TYPE_CHECKING:
    from src.logger import RunLogger


def _parse_json(text: str) -> any:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return json.loads(text.strip())


class CompetitorAgent:
    def __init__(
        self,
        llm_client: LLMClient,
        search_client: SearchClient,
        logger: "RunLogger | None" = None,
    ):
        self.llm = llm_client
        self.search = search_client
        self.logger = logger

    async def research_competitor(
        self,
        name: str,
        category: str,
        idea_context: str,
    ) -> CompetitorEntry | None:
        queries = [
            f"{name} product review features pricing",
            f"{name} app store reviews user complaints",
            f"{name} {idea_context} competitor analysis",
        ]
        all_results = []
        for query in queries:
            results = await self.search.search(query, max_results=5)
            all_results.extend(results)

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
            data = _parse_json(response.text)
            return CompetitorEntry(**data)
        except Exception as e:
            error_msg = f"Failed to parse LLM response for {name}: {e}"
            if self.logger:
                self.logger.log_error(
                    agent_name="competitor",
                    error_message=error_msg,
                    raw_response=response.text,
                )
            else:
                print(f"[competitor] {error_msg}", file=sys.stderr)
            return None

    async def research_all(
        self,
        competitors: list[dict],
        idea_context: str,
    ) -> CompetitorResearchOutput:
        tasks = [
            self.research_competitor(
                name=comp["name"],
                category=comp["category"],
                idea_context=idea_context,
            )
            for comp in competitors
        ]
        results = await asyncio.gather(*tasks)
        entries = [entry for entry in results if entry is not None]
        return CompetitorResearchOutput(competitors=entries)
```

- [ ] **Step 4: Run competitor tests**

```bash
pytest tests/test_competitor.py -v
```

Expected: all PASS (existing tests pass because `logger` defaults to `None`).

- [ ] **Step 5: Write failing test for market agent error logging**

Add to `tests/test_market.py`:

```python
from src.logger import RunLogger

async def test_market_agent_logs_error_on_invalid_response(tmp_path):
    bad_llm = MagicMock()
    bad_llm.call = AsyncMock(return_value=LLMResponse(
        text="not valid json",
        input_tokens=100,
        output_tokens=50,
        model="claude-sonnet-4-20250514",
    ))
    mock_search = MagicMock()
    mock_search.search = AsyncMock(return_value=[])
    mock_search.fetch_page = AsyncMock(return_value="")
    logger = RunLogger(log_dir=str(tmp_path / "logs"), session_id="test")
    agent = MarketAgent(llm_client=bad_llm, search_client=mock_search, logger=logger)
    result = await agent.research(
        clarified_idea="Test idea",
        search_keywords={"market_trends": ["test keyword"]},
        research_scope={"geography": "US", "segments_to_explore": [], "regulatory_areas": [], "time_horizon": "2024"},
    )
    assert result is None
    log_path = tmp_path / "logs" / "test.jsonl"
    entries = [json.loads(line) for line in log_path.read_text().strip().split("\n")]
    assert entries[0]["type"] == "error"
    assert entries[0]["agent_name"] == "market"
```

- [ ] **Step 6: Update `src/agents/market.py`**

Replace the full file:

```python
import json
import re
import sys
from typing import TYPE_CHECKING

from src.llm_client import LLMClient
from src.models import MarketResearchOutput
from src.search import SearchClient
from src.prompts.market import SYSTEM_PROMPT, USER_PROMPT_TEMPLATE

if TYPE_CHECKING:
    from src.logger import RunLogger


def _parse_json(text: str) -> any:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return json.loads(text.strip())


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
        research_scope: dict,
    ) -> MarketResearchOutput | None:
        all_results = []
        for category, keywords in search_keywords.items():
            for keyword in keywords:
                results = await self.search.search(keyword, max_results=5)
                all_results.extend(results)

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

        fetched_urls = set(top_urls)
        search_text = "\n\n---\n\n".join(
            [f"**{r.title}** ({r.url})\n{r.content}" for r in unique_results[:15] if r.url not in fetched_urls]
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
            data = _parse_json(response.text)
            return MarketResearchOutput(**data)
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

- [ ] **Step 7: Write failing test for synthesis agent error logging**

Add to `tests/test_synthesis.py` (check the existing fixture names first with a quick read):

```python
from src.logger import RunLogger

async def test_synthesis_agent_logs_error_on_invalid_response(tmp_path):
    bad_llm = MagicMock()
    bad_llm.call = AsyncMock(return_value=LLMResponse(
        text="not valid json",
        input_tokens=100,
        output_tokens=50,
        model="claude-sonnet-4-20250514",
    ))
    logger = RunLogger(log_dir=str(tmp_path / "logs"), session_id="test")
    agent = SynthesisAgent(llm_client=bad_llm, logger=logger)
    result, _, _ = await agent.synthesize(
        clarified_idea="Test idea",
        competitor_output=CompetitorResearchOutput(competitors=[]),
        market_output=MarketResearchOutput(
            user_pain_points=[],
            user_segments=[],
            market_sizing={},
            regulatory_landscape=[],
            raw_sources=[],
        ),
    )
    assert result is None
    log_path = tmp_path / "logs" / "test.jsonl"
    entries = [json.loads(line) for line in log_path.read_text().strip().split("\n")]
    assert entries[0]["type"] == "error"
    assert entries[0]["agent_name"] == "synthesis"
```

- [ ] **Step 8: Update `src/agents/synthesis.py`**

Replace the full file:

```python
import json
import re
import sys
from typing import TYPE_CHECKING

from src.llm_client import LLMClient
from src.models import CompetitorResearchOutput, MarketResearchOutput, SynthesisOutput
from src.prompts.synthesis import SYSTEM_PROMPT, USER_PROMPT_TEMPLATE

if TYPE_CHECKING:
    from src.logger import RunLogger


def _parse_json(text: str) -> any:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return json.loads(text.strip())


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
        market_output: MarketResearchOutput,
    ) -> tuple[SynthesisOutput | None, int, int]:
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
            data = _parse_json(response.text)
            return SynthesisOutput(**data), response.input_tokens, response.output_tokens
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

- [ ] **Step 9: Run all agent tests**

```bash
pytest tests/test_competitor.py tests/test_market.py tests/test_synthesis.py -v
```

Expected: all PASS.

- [ ] **Step 10: Commit**

```bash
git add src/agents/competitor.py src/agents/market.py src/agents/synthesis.py \
        tests/test_competitor.py tests/test_market.py tests/test_synthesis.py
git commit -m "feat: add optional logger to agents, log errors to jsonl"
```

---

## Task 3: Pass logger to agents in Orchestrator

**Files:**
- Modify: `src/orchestrator.py`
- Modify: `tests/test_orchestrator.py`

- [ ] **Step 1: Write failing test**

Add to `tests/test_orchestrator.py`:

```python
async def test_orchestrator_logs_error_on_bad_clarification(mock_deps):
    mock_deps["llm_client"].call = AsyncMock(return_value=LLMResponse(
        text="not valid json",
        input_tokens=100,
        output_tokens=50,
        model="claude-sonnet-4-20250514",
    ))
    orch = Orchestrator(**mock_deps)
    with pytest.raises(RuntimeError, match="not valid JSON"):
        await orch.clarify_idea("Some idea")
    mock_deps["logger"].log_error.assert_called_once()
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/test_orchestrator.py::test_orchestrator_logs_error_on_bad_clarification -v
```

Expected: FAIL — `log_error` not called.

- [ ] **Step 3: Update `src/orchestrator.py`**

Replace the full file:

```python
import asyncio
import json
import re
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


def _parse_json(text: str) -> any:
    """Strip markdown code fences then parse JSON."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return json.loads(text.strip())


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
        self.competitor_agent = CompetitorAgent(
            llm_client=llm_client,
            search_client=search_client,
            logger=logger,
        )
        self.market_agent = MarketAgent(
            llm_client=llm_client,
            search_client=search_client,
            logger=logger,
        )
        self.synthesis_agent = SynthesisAgent(
            llm_client=llm_client,
            logger=logger,
        )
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
            return _parse_json(response.text)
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
            return _parse_json(response.text)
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
        result, input_tokens, output_tokens = await self.synthesis_agent.synthesize(
            clarified_idea=clarified_idea,
            competitor_output=competitor_output,
            market_output=market_output,
        )
        self.logger.log_agent_run(
            agent_name="synthesis",
            model=self.llm.model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            wall_clock_seconds=time.time() - start,
            search_count=0,
        )
        return result
```

- [ ] **Step 4: Run all orchestrator tests**

```bash
pytest tests/test_orchestrator.py -v
```

Expected: all PASS.

- [ ] **Step 5: Run full test suite to check nothing broke**

```bash
pytest tests/ -v
```

Expected: all PASS.

- [ ] **Step 6: Commit**

```bash
git add src/orchestrator.py tests/test_orchestrator.py
git commit -m "feat: pass logger to agents from orchestrator, log errors on parse failure"
```

---

## Task 4: Add resume feature to main.py

**Files:**
- Modify: `src/main.py`

No unit tests for `main.py` — it's a CLI entry point with interactive `input()` calls. Manual verification via the smoke test is the appropriate test here.

- [ ] **Step 1: Add `resume()` function to `src/main.py`**

Add this function after `format_synthesis_markdown()` and before `run()`:

```python
async def resume(
    state,
    orch: "Orchestrator",
    checkpoint,
    logger,
) -> None:
    session_id = state.session_id
    clarified_idea = None
    research_plan = None

    # Step 1: Clarification
    if "clarification" in state.data:
        clarified_idea = state.data["clarification"]["clarified_idea"]
        print(f"\n[Skipping clarification — already done]")
        print(f"Idea: {clarified_idea}")
    else:
        print_step(1, "Idea Input & Clarification")
        idea = state.original_idea
        print(f"Original idea: {idea}\n")
        print("Analyzing your idea...")
        clarification = await orch.clarify_idea(idea)
        if clarification["is_clear"]:
            clarified_idea = idea
        else:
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
            "clarification_result": clarification if "clarification" not in state.data else state.data["clarification"],
        })
        print(f"\n[Checkpoint 1 saved] Clarified idea confirmed.")

    # Step 2: Research Plan
    if "research_plan" in state.data:
        research_plan = state.data["research_plan"]
        print(f"\n[Skipping research plan — already done]")
        print(f"Competitors: {[c['name'] for c in research_plan['competitors']]}")
    else:
        print_step(2, "Research Plan")
        print("Generating research plan...")
        research_plan = await orch.generate_research_plan(clarified_idea)
        print("\nProposed competitors:")
        for c in research_plan["competitors"]:
            print(f"  - {c['name']} ({c['category']}): {c['why_included']}")
        confirm = input("\nProceed with this plan? (yes / no): ").strip().lower()
        if confirm == "no":
            print("Exiting.")
            return
        checkpoint.save_checkpoint(session_id, "research_plan", research_plan)
        print(f"\n[Checkpoint 2 saved] Research plan confirmed.")

    # Step 3: Research Execution
    if "competitor_research" in state.data and "market_research" in state.data:
        print(f"\n[Skipping research — already done]")
        from src.models import CompetitorResearchOutput, CompetitorEntry, MarketResearchOutput
        competitor_output = CompetitorResearchOutput(
            competitors=[CompetitorEntry(**c) for c in state.data["competitor_research"]["output"]]
        )
        market_output = MarketResearchOutput(**state.data["market_research"]["output"])
    else:
        print_step(3, "Research Execution")
        print("Running competitor and market research in parallel...")
        print("(This may take a few minutes)\n")
        competitor_output, market_output = await orch.run_research(clarified_idea, research_plan)
        if market_output is None:
            print("ERROR: Market research failed. Check logs for details.")
            return
        checkpoint.save_checkpoint(session_id, "competitor_research", {
            "output": [c.model_dump() for c in competitor_output.competitors],
        })
        checkpoint.save_checkpoint(session_id, "market_research", {
            "output": market_output.model_dump(),
        })
        print(f"Research complete: {len(competitor_output.competitors)} competitors, "
              f"{len(market_output.user_pain_points)} pain points found.")

    # Step 4: Synthesis
    if "synthesis" in state.data:
        print(f"\n[Skipping synthesis — already done]")
        print("Session was already fully completed.")
        return

    print_step(4, "Synthesis")
    print("Synthesizing findings...")
    synthesis = await orch.run_synthesis(clarified_idea, competitor_output, market_output)
    if synthesis is None:
        print("ERROR: Synthesis failed. Check logs for details.")
        return
    checkpoint.save_checkpoint(session_id, "synthesis", {"output": synthesis.model_dump()})

    print_header(f"RECOMMENDATION: {synthesis.recommendation.value.upper()}")
    print(synthesis.recommendation_narrative)
    print()
    for ds in synthesis.dimension_scores:
        print(f"  {ds.dimension_name}: {ds.score}/5 ({ds.confidence.value} confidence)")
    print()

    export = input("\nSave full report as markdown? (yes/no): ").strip().lower()
    if export == "yes":
        from pathlib import Path
        md = format_synthesis_markdown(clarified_idea, synthesis)
        output_path = Path(f"sessions/{session_id}/report.md")
        output_path.write_text(md)
        print(f"Report saved to {output_path}")

    totals = logger.get_session_totals()
    print(f"\nSession stats:")
    print(f"  Total tokens: {totals['total_input_tokens'] + totals['total_output_tokens']}")
    print(f"  Total searches: {totals['total_search_count']}")
    print(f"  Total time: {totals.get('total_wall_clock_seconds', 0):.1f}s")
    print(f"\nSession ID: {session_id}")
    print("Done.")
```

- [ ] **Step 2: Update `main()` to check for incomplete sessions**

Replace the `main()` function at the bottom of `src/main.py`:

```python
def main():
    from src.config import Config
    from src.llm_client import LLMClient
    from src.search import SearchClient
    from src.checkpoint import CheckpointManager
    from src.logger import RunLogger
    from src.orchestrator import Orchestrator

    config = Config()
    llm = LLMClient(api_key=config.anthropic_api_key, model=config.default_model)
    search = SearchClient(api_key=config.tavily_api_key, max_results=config.max_search_results)
    checkpoint = CheckpointManager(session_dir=config.session_dir)

    # Check for incomplete sessions
    incomplete = [
        s for s in checkpoint.list_sessions()
        if s["current_step"] != "synthesis"
    ]

    chosen_session = None
    if incomplete:
        print("\nIncomplete sessions found:")
        for i, s in enumerate(incomplete, 1):
            print(f"  {i}. {s['session_id']} — \"{s['original_idea']}\" (stopped at: {s['current_step']})")
        print()
        choice = input("Resume a session? Enter number, or press Enter to start fresh: ").strip()
        if choice.isdigit() and 1 <= int(choice) <= len(incomplete):
            chosen_session = incomplete[int(choice) - 1]["session_id"]

    if chosen_session:
        state = checkpoint.load_session(chosen_session)
        logger = RunLogger(log_dir=config.log_dir, session_id=chosen_session)
        orch = Orchestrator(
            llm_client=llm,
            search_client=search,
            checkpoint_mgr=checkpoint,
            logger=logger,
        )
        print(f"\nResuming session: {chosen_session}")
        asyncio.run(resume(state, orch, checkpoint, logger))
    else:
        logger = RunLogger(log_dir=config.log_dir, session_id="pending")
        orch = Orchestrator(
            llm_client=llm,
            search_client=search,
            checkpoint_mgr=checkpoint,
            logger=logger,
        )
        asyncio.run(run())
```

- [ ] **Step 3: Leave `run()` unchanged**

`run()` already initializes everything it needs internally. Do not modify it. The objects initialized in `main()` (for the session check and resume path) are separate — the small duplication of initialization for the `run()` path is acceptable for this project.

- [ ] **Step 4: Verify the full test suite still passes**

```bash
pytest tests/ -v
```

Expected: all PASS. (No tests cover `main()` directly — the change is validated by manual smoke test.)

- [ ] **Step 5: Manually verify the resume flow**

Run the tool, enter an idea, let it complete clarification and research plan, then kill it with `Ctrl+C` before research executes. Run it again — you should see the incomplete session listed and be offered to resume.

```bash
python -m src.main
# Enter idea, complete clarification and research plan steps, then Ctrl+C
python -m src.main
# Should show: "Incomplete sessions found: 1. <session-id> — ..."
```

- [ ] **Step 6: Commit**

```bash
git add src/main.py
git commit -m "feat: add session resume on startup and resume() function"
```
