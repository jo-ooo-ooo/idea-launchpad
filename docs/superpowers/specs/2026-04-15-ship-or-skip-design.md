# Ship or Skip — V2 Design Spec

## Overview

Ship or Skip is a pre-flight check for vibe coders. Before committing to building a side project, the user runs their idea through the tool to find out: does this already exist, is the existing solution good enough, and if not — what would it actually take to build?

This is a pivot from V1 (market research for PMs) to V2 (pre-flight check for vibe coders). The codebase is partially reused; architecture and agent outputs change significantly.

---

## Target User

Solo builders and indie hackers who build with AI tools — Lovable, n8n, Cursor, MCPs, or direct API calls. They move fast, ship small, and want to validate before committing weeks to something that already exists. Not corporate PMs. Not teams. Someone who would wire up an MCP rather than build an integration from scratch.

---

## User Flow

### Step 1: Idea Input & Clarification
User enters a product idea in natural language. If ambiguous, the agent presents up to three interpretations; user selects one, edits, or proceeds as-is. Single round — no back-and-forth.

**→ Checkpoint: user confirms clarified idea.**

### Step 2: Competitor Sweep (silent)
The orchestrator runs a silent research plan step to identify relevant products, then the competitor agent researches each one. No user-facing checkpoint — runs automatically after step 1.

Focus shifts from V1: instead of assessing competitive threat, the agent assesses **solution completeness** — how well does each product solve the user's problem, and what do real users say is still broken?

### Step 3: Gap Analysis
A refocused market agent mines user reviews, Reddit threads, forum posts, and app store reviews for what existing solutions get wrong. Output is pain points with severity, frequency, and sources — no market sizing, no regulatory analysis.

Steps 2 and 3 run in parallel (same as V1).

### Step 4: Personal Fit Checkpoint
The gap synthesis agent combines competitor complaints and market pain points into a gap summary. The tool presents:
- What exists and how complete the coverage is
- The most common complaints across existing solutions
- A confidence level on the gap

The user then decides:
- "The existing solution is good enough — I'll use it"
- "The gap is real and I want to build this"
- "Save summary and exit"

**→ Checkpoint: user decides to stop or continue.**

If the user stops, the tool saves a summary report and exits. No build complexity step runs.

### Step 5: Build Reality Check (conditional)
Only runs if the user chooses to continue past step 4. A new build complexity agent takes the clarified idea and gap summary and produces a practical build assessment targeted at vibe coders.

Output:
- What's the minimal product that runs the full user cycle once?
- What no-code/low-code tools or MCPs shortcut the build?
- What services/accounts are needed before starting?
- Rough complexity: weekend / month-long / needs-a-team
- Top 2-3 unknowns to resolve before building

---

## Architecture

### What Stays (unchanged)
- `LLMClient` — Anthropic SDK wrapper
- `SearchClient` — Tavily wrapper
- `CheckpointManager` — session state persistence
- `RunLogger` — per-agent token/time logging
- Orchestrator pattern — coordination layer
- CLI interface, checkpointing, markdown export

### What Changes

**Competitor agent** (`src/agents/competitor.py`, `src/prompts/competitor.py`)
Minor prompt changes: reframe `use_case_fit` to emphasize solution completeness rather than competitive threat. Keep all existing fields — `user_pain_points_unsatisfied` is the primary gap signal.

**Market agent → Gap evidence agent** (`src/agents/market.py`, `src/prompts/market.py`)
Drop: `market_sizing`, `unit_economics`, `regulatory_landscape`, `user_segments`, `market_context`.
Keep: `user_pain_points` (with severity/frequency/source), `source_urls`.
Refocus search keywords toward reviews, complaints, and forum discussions.

**Synthesis agent** (`src/agents/synthesis.py`, `src/prompts/synthesis.py`)
Replaces the V1 go/no-go synthesis with gap synthesis. Takes competitor pain points + market pain points and produces a gap summary with solution completeness assessment. No scoring dimensions, no segment analysis, no recommendation.

**Build complexity agent** (`src/agents/build_complexity.py`, `src/prompts/build_complexity.py`) — new
New agent that runs only if the user continues past the personal fit checkpoint. Takes the clarified idea and gap summary, runs targeted searches (build tools, MCPs, no-code options), and outputs a practical build assessment.

**`src/main.py`**
- Remove research plan checkpoint (step 2 is silent)
- Add personal fit checkpoint gate between steps 3 and 4
- Add conditional step 5 that only runs on user choice
- Update report format for new output structure

**`src/models.py`**
- Remove: `MarketSizing`, `UnitEconomics`, `CompetitiveLandscapeSummary`, `CompetitorCategorySummary`, `PainPointPriority`, `SegmentAssessment`, `Risk`, `SynthesisOutput` (current structure)
- Keep: `CompetitorEntry`, `CompetitorResearchOutput`, `UserPainPoint`, `PricingTier`, `ConfidenceLevel`, `DimensionScore` (partially)
- Add: `GapSynthesisOutput`, `BuildComplexityOutput`

---

## Pydantic Models

### GapSynthesisOutput
```python
class SolutionCompleteness(str, Enum):
    WELL_COVERED = "well-covered"
    PARTIALLY_COVERED = "partially-covered"
    POORLY_COVERED = "poorly-covered"

class GapSynthesisOutput(BaseModel):
    gap_summary: str                          # one paragraph plain-language summary
    solution_completeness: SolutionCompleteness
    top_complaints: list[str]                 # top 3-5 specific complaints across all sources
    gap_confidence: Literal["high", "medium", "low"]
    source_count: int                         # total distinct sources informing this gap
```

### BuildComplexityOutput
```python
class BuildComplexity(str, Enum):
    WEEKEND = "weekend"
    MONTH_LONG = "month-long"
    NEEDS_A_TEAM = "needs-a-team"

class BuildTool(BaseModel):
    tool: str           # e.g. "Lovable", "n8n", "MCP with Notion"
    use_case: str       # what part of the build this tool handles
    shortcut_level: Literal["replaces", "accelerates", "complements"]

class ServiceRequired(BaseModel):
    service: str        # e.g. "Claude API", "Stripe", "Apple Developer Account"
    why_needed: str
    cost_note: str      # free / paid / account required with lead time

class BuildComplexityOutput(BaseModel):
    minimal_cycle: str              # what's the smallest version that runs the full user journey
    tools: list[BuildTool]
    services_needed: list[ServiceRequired]
    complexity: BuildComplexity
    biggest_unknowns: list[str]     # top 2-3 things to resolve before building
```

### Updated CompetitorEntry
Add one field:
```python
solution_completeness_note: str   # how completely does this solve the target problem?
```

### Removed Models
`MarketSizing`, `UnitEconomics`, `CompetitiveLandscapeSummary`, `CompetitorCategorySummary`, `PainPointPriority`, `SegmentAssessment`, `Risk`, `SynthesisOutput` — all removed.

---

## Agent Prompt Changes

### Competitor prompt
Change `use_case_fit` framing from "competitive threat assessment" to "solution completeness assessment": how well does this product solve the stated problem end-to-end, and what do users say is still missing?

Add `solution_completeness_note` to the JSON output.

### Gap evidence prompt (market agent rewrite)
System prompt: you are a gap research analyst. Mine user reviews, forum discussions, Reddit threads, and app store reviews for unresolved complaints about existing solutions.

Search keyword categories:
- `user_complaints`: `[product] problems site:reddit.com`, `[product] alternatives`
- `gap_evidence`: `[problem space] frustrations`, `[product] reviews negative`

Drop all market sizing, unit economics, regulatory, and segment search categories.

Output: `user_pain_points` (keep existing `UserPainPoint` model) and `source_urls`.

### Gap synthesis prompt (synthesis agent rewrite)
Input: competitor pain points unsatisfied + market pain points.
Task: synthesize into a gap summary. Assess solution completeness across the competitive landscape. Surface the top complaints with evidence. Do not make a go/no-go recommendation — that is the user's decision.

### Build complexity prompt (new)
Input: clarified idea + gap summary.
System prompt: you are a build complexity analyst for solo builders who use AI tools. Research what tools, MCPs, APIs, and no-code platforms are available for this problem space. Produce a practical build assessment — not a cost estimate, but a clear picture of what the builder would actually need to touch.

Search keyword categories:
- `build_tools`: `[problem] no-code solution`, `[problem] MCP`, `build [product type] with Lovable`
- `services`: `[problem] API`, `[product type] third-party service`

---

## Orchestrator Flow

```python
async def run() -> None:
    # Step 1: Clarification (unchanged)
    clarification = await orch.clarify_idea(idea)
    # ... user checkpoint ...

    # Step 2: Silent research plan (no user checkpoint)
    research_plan = await orch.generate_research_plan(clarified_idea)

    # Steps 2+3 parallel: competitor sweep + gap evidence
    competitor_output, gap_evidence = await asyncio.gather(
        competitor_agent.research_all(research_plan["competitors"], clarified_idea),
        gap_evidence_agent.research(clarified_idea, research_plan["search_keywords"]),
    )

    # Gap synthesis
    gap_synthesis = await gap_synthesis_agent.synthesize(
        clarified_idea, competitor_output, gap_evidence
    )

    # Step 4: Personal fit checkpoint
    display_gap_summary(gap_synthesis)
    choice = get_user_choice(...)

    if choice != "build":
        save_gap_report_and_exit()
        return

    # Step 5: Build reality check (conditional)
    build_complexity = await build_complexity_agent.assess(
        clarified_idea, gap_synthesis
    )
    display_and_save_full_report(gap_synthesis, build_complexity)
```

---

## Report Format

**If user stops at checkpoint (gap report only):**
- What exists (competitor table)
- Gap summary
- Top complaints with sources
- Solution completeness rating

**If user continues (full report):**
All of the above, plus:
- Minimal viable cycle
- Tools and shortcuts
- Services needed
- Complexity rating
- Biggest unknowns

---

## Out of Scope (V2)

- Market sizing (TAM/SAM/SOM)
- Regulatory landscape
- Unit economics
- Segment scoring
- Go/no-go recommendation (user decides)
- Deep dive loops (removed)
- Intake questions (removed — too much friction for vibe coders)
- Web app (post-V2)

---

## Success Criteria

1. End-to-end flow runs from idea to build reality check
2. Competitor sweep surfaces real products with honest completeness assessment
3. Gap evidence comes from actual user reviews and forums, not inference
4. Personal fit checkpoint feels like a natural pause, not a forced gate
5. Build reality check output names real tools (Lovable, n8n, specific MCPs) relevant to the idea, not generic advice
6. A vibe coder reading the output could act on it without further research
