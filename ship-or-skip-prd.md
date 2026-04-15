# Ship or Skip — PRD

## Problem Statement

There's a fun saying that vibe coders frequently build things that already exist — there are thousands of to-do apps, expense tracking tools, and recipe agents. I have built all of them, and have more ideas coming while I identified there's a pain point.

While the cost of building has dropped to near zero, the more important question is: why are you spending your tokens building this? Before committing weeks to a brilliant idea, the right first question is: does this already exist, and is the gap worth filling?

Answering that question manually means searching Product Hunt, scrolling Reddit, reading app store reviews, and synthesizing it all yourself. Ship or Skip automates that pre-flight check and adds something manual research misses: an honest, sourced assessment of whether the gap is real and what it would actually take to build.

The tool is not a go/no-go oracle. It gives the builder the information to make that call themselves. I built this as a side project to explore and learn AI systems better. I did not run the idea on this agent beforehand, because, well, it didn't exist.

---

## Target User

Solo builders and indie hackers who build with AI tools: Lovable, n8n, Cursor, MCPs, or direct API calls. They move fast, ship small, and want to validate before committing. They would wire up an MCP rather than build an integration from scratch. They are not corporate PMs and do not need TAM/SAM/SOM estimates.

---

## Vision

A pre-flight check for side project ideas. Takes a vague idea as input, finds what already exists, surfaces the gap from real user reviews, lets the builder decide if it's worth building, and — if yes — maps out the tools, services, and complexity they'd actually encounter.

---

## V1 Scope

V1 covers: **idea clarification → competitor sweep → gap analysis → personal fit checkpoint → build reality check (optional).**

Out of scope for V1:
- Market sizing (TAM/SAM/SOM)
- Regulatory landscape
- Unit economics
- Segment scoring
- Go/no-go recommendation (user decides, not the agent)
- Web app (CLI only)
- Internal data (org context, team-specific constraints)

---

## User Flow

### Step 1: Idea Input & Clarification
User enters a product idea in natural language — vague is fine. If the idea is ambiguous, the agent presents up to three interpretations; the user selects one, rewrites, or proceeds as-is. Single round of clarification.

**→ Checkpoint: user confirms clarified idea.**

### Step 2 + 3: Competitor Sweep & Gap Analysis (parallel, silent)
No user checkpoint. The tool identifies relevant products and researches them in parallel with a gap evidence search.

**Competitor sweep** — for each product: what it does, how it solves the problem, what users like, and what users consistently complain about.

**Gap analysis** — mines Reddit threads, app store reviews, and forum discussions for unresolved complaints across the product space.

### Step 4: Personal Fit Checkpoint
The tool synthesizes the gap: how complete are existing solutions, what are the top complaints, and how confident is the assessment.

The user sees this summary and chooses:
- "The existing solution is good enough — I'll use it"
- "The gap is real and I want to build this"
- "Save summary and exit"

**→ Checkpoint: user decides to stop or continue.**

If the user stops, a gap report is saved and the session ends. No build assessment runs.

### Step 5: Build Reality Check (conditional)
Only runs if the user chooses to continue. A build complexity agent assesses what building would actually involve for a solo vibe coder:

- What's the minimal product that runs the full user cycle once?
- What no-code tools, MCPs, or APIs shortcut the build? (e.g., "Lovable for the frontend, n8n for the automation layer, MCP with Notion for data")
- What services or accounts are needed before starting?
- Rough complexity: weekend / month-long / needs-a-team
- Top 2-3 unknowns to resolve before building

---

## Architecture

**One orchestrator + two parallel research agents + two synthesis steps + one conditional build agent.**

### Orchestrator
Manages the flow, handles checkpoints, coordinates parallel research, routes output to synthesis. Not a research agent — coordination only.

### Competitor Agent
Researches each identified competitor: features, user flow, reviews, pricing, and crucially — what users say is still broken. Solution completeness (how well does this product cover the need end-to-end?) is the primary lens.

### Gap Evidence Agent
Mines user reviews, Reddit, forums, and app store comments for unresolved complaints about existing solutions. Outputs structured pain points with severity, frequency, and source citations. No market sizing, no regulatory research.

### Gap Synthesis Agent
Combines competitor complaints and market pain points into a readable gap summary with solution completeness rating and confidence level. Does not produce a recommendation — that is the user's call.

### Build Complexity Agent (conditional)
Only runs after the user confirms they want to build. Researches what tools, MCPs, and services exist for the problem space and produces a practical build assessment for a solo vibe coder.

---

## Agent Outputs

### Competitor Research
Per competitor:
- `name`, `category`, `description`, `monetization_model`
- `key_features`, `main_user_flow`, `app_store_rating`
- `user_pain_points_satisfied`: what users like
- `user_pain_points_unsatisfied`: what users consistently complain about
- `solution_completeness_note`: how completely does this solve the stated problem?
- `estimated_users`, `pricing_tiers`, `source_urls`

### Gap Evidence
- `user_pain_points`: structured list with severity (high/medium/low), frequency (common/occasional/rare), source description, source URL, source count
- `source_urls`

### Gap Synthesis
- `gap_summary`: one-paragraph plain-language gap description
- `solution_completeness`: well-covered / partially-covered / poorly-covered
- `top_complaints`: top 3-5 specific complaints across all sources with evidence
- `gap_confidence`: high / medium / low (based on source count and recency)

### Build Complexity
- `minimal_cycle`: smallest version that completes the full user journey once
- `tools`: list of tools that shortcut the build, with what each handles and how much it helps
- `services_needed`: external services and accounts required before starting, with cost notes
- `complexity`: weekend / month-long / needs-a-team
- `biggest_unknowns`: top 2-3 things to figure out before building

---

## Technical Approach

- **Language**: Python 3.11+
- **LLM**: Anthropic SDK (model-agnostic wrapper — swapping models is a config change)
- **Web search**: Tavily API
- **Interface**: CLI tool
- **State**: Local JSON checkpointing per session — resume from last completed step if session crashes
- **Output**: Markdown report exported to `sessions/<session-id>/report.md`
- **Logging**: Per-agent token count, wall-clock time, search count — stored as JSON per session

---

## Data Quality Rules

All gap claims must be sourced. Unsourced complaints are excluded from the gap synthesis.

| Confidence | Definition |
|---|---|
| High | 3+ independent sources |
| Medium | 2 sources |
| Low | 1 source |

The gap confidence level in the synthesis output reflects this directly.

---

## Success Criteria

1. End-to-end flow runs from idea to build reality check
2. Competitor sweep surfaces real products with honest completeness assessment — not just a list of names
3. Gap evidence comes from actual user reviews and forums, not model inference
4. Personal fit checkpoint is a natural pause point, not a forced gate
5. Build reality check names real tools relevant to the idea — a vibe coder reading it could act on it immediately
6. A builder could run this in under 10 minutes and have a clear picture of whether to proceed

---

## Codebase Origin

Ship or Skip is built on top of Idea Launchpad, an earlier prototype that targeted PMs doing market research — competitor landscape, TAM/SAM/SOM, regulatory analysis, segment scoring. That framing was wrong for vibe coders, so the product was repositioned.

The underlying infrastructure carries forward: LLM client, search client, checkpointing, logging, and the orchestrator pattern. The competitor agent is largely reused. The market research agent is refocused to gap evidence only. The synthesis and output layers are rewritten for the new flow.
