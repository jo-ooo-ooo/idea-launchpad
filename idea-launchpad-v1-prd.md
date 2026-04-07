# Idea Launchpad — V1 PRD

## Problem Statement

The early stages of the product development cycle are slow and manual. Before a PM can even begin validating an idea, they need to collect context from multiple layers: competitor landscape, market dynamics, user pain points scattered across forums and social media, regulatory environment, and technology trends. Each layer requires hours of searching, reading, and synthesizing.

Since this context is knowledge work — discoverable, structured, and analyzable — much of the manual collection can be automated, freeing the PM to focus on the judgment call: should we pursue this or not?

### Limitations (V1)

Internal context — company business plans, team goals, existing product data, and internal user feedback — is out of scope. V1 operates purely on externally available information. This means the tool is most useful for evaluating *new* ideas rather than prioritizing within an existing product roadmap.

---

## Target User

PMs at small-to-medium companies who wear many hats and don't have dedicated research teams. They need to evaluate product ideas quickly with limited resources. They may have a vague hunch about an opportunity and need structured external research to decide whether it's worth pursuing.

V1 focuses on PMs. PMMs and other adjacent roles are a future consideration.

---

## Vision

A multi-agent workflow that takes a vague product idea as input, conducts structured external research, and produces a scored synthesis that enables a go/no-go decision — reducing what typically takes a PM days of manual research into a single automated run.

---

## V1 Scope

V1 covers: **idea clarification → external research → synthesis.**

Out of scope for V1:
- Internal research (no org data)
- Solution generation (three product approaches)
- PRD generation
- Prototype generation

---

## Architecture

**One orchestrator + two research agents + one synthesis agent.**

### Orchestrator

Manages the entire user-facing flow: receives the initial idea, handles clarification, presents research plans and checkpoints, routes work to research agents, and delivers final output. This is not a research agent — it's the conversation and coordination layer.

### Competitor Research Agent

Receives a confirmed competitor list and produces structured research on each.

### Market Research Agent

Receives the clarified idea and produces market context, user pain points, sizing, segmentation, and regulatory landscape.

### Synthesis Agent

Receives structured output from both research agents. Produces a scored assessment across multiple dimensions, flags data gaps, proposes user segments, and delivers a go/no-go recommendation.

This agent also serves as the **cross-checking layer**: since it's the only agent that sees all research outputs, it is explicitly responsible for flagging contradictions between competitor and market data, identifying unverified claims (no source URL), and marking data-thin areas.

---

## User Flow & Checkpoints

### Step 1: Idea Input & Clarification

The user enters a product idea in natural language. It can be vague (e.g., "Screenshot reading for K-comic or books targeting K-comic users").

If the idea is unclear, the orchestrator presents **up to three assumptions** for the user to choose between (only as many as are genuinely distinct and solid — don't pad to fill a quota). The user can also:
- Select one of the assumptions
- Edit the prompt themselves
- Proceed with the original prompt as-is

This is a single round of clarification, not an extended back-and-forth.

**→ Checkpoint 1: User confirms the clarified idea.**

### Step 2: Research Plan

The orchestrator generates a research plan covering:
- Proposed competitor list with categories (direct, indirect, adjacent market)
- Search keywords and platforms for market research
- Research scope (geography, segments to explore, regulatory areas)

**→ Checkpoint 2: User confirms, edits, or adds to the research plan (especially the competitor list).**

### Step 3: Research Execution

Competitor Research Agent and Market Research Agent run in parallel. Both use web search and page fetching as the primary research mechanism. English-language sources only in V1.

No human checkpoint during execution — agents work autonomously until research is complete.

### Step 4: Synthesis

The synthesis agent receives structured JSON from both research agents and produces:
- Scored assessment across defined dimensions (see Synthesis Output below)
- Written narrative per dimension explaining the reasoning
- Data gap flags where information was insufficient
- Proposed user segments with lightweight summaries
- Overall go/no-go recommendation

**→ Checkpoint 3: User reviews synthesis.**

If the synthesis flags "insufficient data" on user segments, or if the user wants more depth on a specific segment (e.g., distribution channels, pricing sensitivity, reachability), they can **optionally** request a deeper dive on a selected segment. This is a conditional loop, not a mandatory step.

The deep dive is handled by the **market research agent** re-running with a narrowed scope (specific segment + specific questions), not by a new agent. The synthesis agent then re-incorporates the new data and updates relevant scores. This reuses existing agents rather than adding architectural complexity.

If the synthesis recommends "do not proceed," the user receives a structured explanation of why (which dimensions scored poorly, what data supports it). The user is then offered two options:
- **Save & exit**: Export the full report (markdown) for reference and end the session
- **Revise & re-run**: Return to Step 1 or Step 2 to modify the idea or research plan and re-run from that checkpoint (leveraging saved state so they don't start from zero)

---

## Agent Outputs (JSON Schemas)

Schemas are designed backwards from the synthesis agent's needs.

### Competitor Research Agent Output

Per competitor:
- `name`: Competitor name
- `category`: direct / indirect / adjacent
- `description`: One-line summary of what they do
- `monetization_model`: How they make money
- `key_features`: List of notable features
- `main_user_flow`: Summary of core user journey
- `app_store_rating`: Rating and review count (if applicable)
- `user_pain_points_satisfied`: What users like (from reviews/forums)
- `user_pain_points_unsatisfied`: What users complain about
- `source_urls`: Where the data came from

### Market Research Agent Output

- `user_pain_points`: List of pain points sourced from Reddit, forums, and web (with source URLs)
- `market_context`:
  - `technology_shifts`: Tech developments making this newly feasible or better
  - `regulatory_changes`: New or upcoming regulations affecting this space
  - `cultural_behavioral_trends`: Shifts in user behavior or cultural adoption
  - `platform_ecosystem_changes`: Major players entering/exiting, platform shifts
  - `macro_conditions`: Economic or political factors (if relevant)
- `market_sizing`:
  - `tam`: Total addressable market estimate with reasoning
  - `sam`: Serviceable addressable market estimate with reasoning
  - `som`: Serviceable obtainable market estimate with reasoning
  - `target_geography`: Identified geography with rationale
- `user_segments`: List of proposed segments, each with:
  - `segment_name`
  - `description`
  - `estimated_relative_size`: (e.g., large / medium / small)
  - `primary_pain_point`
  - `distinguishing_behavior`: What makes this segment different
- `regulatory_landscape`:
  - `key_regulations`: Applicable laws or policies
  - `risks`: Specific regulatory risks
  - `uncertainty_flags`: Areas where regulation is evolving
- `source_urls`

### Synthesis Agent Output

- `dimension_scores`: Scored assessment using chain-of-thought format. Each dimension includes:
  - `dimension_name`
  - `evidence`: What the collected data says (specific facts, with source references)
  - `reasoning`: How the evidence maps to this dimension's score
  - `score`: 1-5 numeric scale (see scoring rubric below)
  - `confidence`: high / medium / low (based on Data Quality Rules)
  - `data_gaps`: What's missing

  Dimensions (draft — to be refined through testing):
  - Market size
  - Market growth
  - Competition intensity
  - Unmet pain points (opportunity gap)
  - Regulatory risk
  - Segment clarity
  - Market timing (why now)

  **Scoring Rubric (1-5 scale, per dimension):**
  - **5**: Strong signal with high-confidence data — clear opportunity or clear risk
  - **4**: Positive/notable signal, well-supported but with some gaps
  - **3**: Mixed or neutral signal — data exists but doesn't point clearly either way
  - **2**: Weak or concerning signal, limited data support
  - **1**: Strong negative signal or near-total data absence

  The evidence → reasoning → score order is mandatory. The model must commit to a logic chain before outputting a number to ensure scoring stability.

- `segments_summary`: Lightweight segment proposals from market research, with synthesis agent's assessment of which look most promising
- `insufficient_data_flags`: Areas where the research was too thin to judge
- `recommendation`: go / cautious-go / do-not-proceed
- `recommendation_narrative`: Overall reasoning

---

## Failure Modes & Recovery

### System-Level Failures
- **API rate limit / timeout**: Automatic retry with exponential backoff (no user involvement)
- **Session crash mid-run**: Checkpointing (see State Persistence below) allows restart from last completed step, not from scratch

### Agent-Level Failures
- **Search returns irrelevant or empty results**: Do not retry the same query. The agent reformulates search terms (different keywords, different phrasing) and retries once. If still empty, flag the gap and move on.
- **Contradictory data across sources**: The synthesis agent flags the contradiction explicitly, presents both sides, and notes which source appears more authoritative (based on recency, specificity, and source type).
- **Competitor doesn't exist or data is too thin**: Agent marks the entry as "unverifiable" rather than filling in plausible-sounding details. Better to surface a gap than a hallucination.

### Data Quality Rules

Every claim surfaced to the user must meet these standards:

| Confidence Level | Definition | Display Behavior |
|---|---|---|
| High | 3+ independent sources, data < 2 years old | Shown normally with source links |
| Medium | 2 independent sources, or data 2-4 years old | Shown with a note: "limited sourcing" |
| Low | Single source, or data > 4 years old, or inferred | Explicitly flagged: "low confidence — single source" |
| Unverified | No source URL, or agent-generated inference | Labeled "unverified" — not included in scoring |

All data presented to users must include source URLs. Claims without sources are not used in synthesis scoring.

---

## Technical Approach

### Tech Stack
- **Language**: Python 3.11+
- **LLM integration**: Direct SDK calls (Anthropic Python SDK first, then OpenAI/Google SDKs for model comparison). No LangChain/LangGraph — we own the orchestration logic.
- **Web search**: Tavily API (free tier: 1,000 searches/month, returns structured results optimized for AI consumption)
- **Page fetching**: `httpx` + `beautifulsoup4` for extracting full content from URLs found via search
- **CLI**: Simple `input()` prompts at checkpoints (no framework needed for V1)

### Data Sources (V1)
- Tavily web search (primary mechanism for all research)
- Direct page fetching and parsing (for detailed content from search results)
- Reddit content surfaced via web search (e.g., `site:reddit.com` queries)
- App store and Google Play content surfaced via web search

No direct API integrations beyond Tavily in V1. X, Quora, and other platforms are accessed only through what web search surfaces.

### Model Strategy
- Start with Claude (via Anthropic SDK) across all agents to get the workflow running end-to-end
- Then swap in OpenAI and Gemini SDKs per agent role to find the best fit for each task
- Model comparison is a core experimental goal of this project
- The agent-to-model interface should be a thin wrapper so swapping models is a config change, not a rewrite

### Inter-Agent Communication
- JSON schemas define the contract between agents
- Schemas are designed backwards from the synthesis agent's requirements
- Research agents return structured JSON; the orchestrator passes it through to synthesis

### State Persistence & Checkpointing
- Save state after each completed step: clarification confirmed, research plan confirmed, each agent's research output, synthesis output
- If session crashes mid-run, user restarts from the last completed checkpoint rather than from scratch
- Storage: local JSON files per session (simple, no database needed for V1)

### Observability & Logging
- Log per-agent per-run: token count (input + output), wall-clock time, model used, number of web searches performed
- Store as a simple CSV or JSON log file per run
- Primary use: baseline data for model comparison, cost estimation, and anomaly detection
- If a run exceeds 2x the rolling average token count or time, flag it to the user before proceeding to synthesis

### Interface
- CLI tool for V1
- User interacts through terminal prompts at each checkpoint
- Final synthesis output displayed in terminal and optionally saved to file (markdown export for portfolio-readiness)
- Web app is a post-V1 consideration

---

## Evaluation Strategy

This is a development tool, not a user-facing feature.

### Phase 1: Manual Evaluation
- Author evaluates the first several runs manually
- Documents what "good" and "bad" looks like per output section
- Observations become the rubric for automated evaluation

### Phase 2: Rubric-Based Evaluator Agent
- An evaluator agent applies the rubric from Phase 1
- Checks specific criteria: are sources cited, are segments specific enough to act on, are data gaps flagged, are scores consistent with narratives
- Primary use: comparing model performance and prompt iterations per agent role
- Does not replace human judgment — scales it

### Phase 3: Model Comparison
- Run the same ideas through different model configurations
- Evaluator agent scores both outputs and identifies which model performs better per agent role
- Feeds back into model selection decisions

---

## Success Criteria

For V1, success means:
1. The workflow runs end-to-end from vague idea input to scored synthesis
2. Competitor research surfaces real, verifiable competitors with accurate details
3. Market research finds genuine user pain points and produces defensible (not hallucinated) sizing estimates
4. Synthesis produces a recommendation that a PM would consider credible and actionable
5. The tool saves meaningful time compared to doing this research manually
6. Model comparison produces actionable insights about which model fits which agent role

---

## Open Items (To Resolve During Build)

### Resolved
- ~~Exact scoring scale~~ → 1-5 numeric with rubric defined above
- ~~Whether parallel execution is feasible~~ → Yes, required for V1
- ~~State persistence priority~~ → Promoted to V1 requirement (checkpointing)
- ~~Output format~~ → Markdown export + JSON (for machine readability)

### Resolved Before Building
- ~~Tech stack~~ → Python 3.11+, direct SDK calls, Tavily for search
- ~~Clarification UX~~ → Up to 3 assumptions (only as many as are genuinely distinct)
- ~~"Do not proceed" exit path~~ → Save & exit, or revise & re-run from a checkpoint
- ~~Segment deep-dive routing~~ → Market research agent re-runs with narrowed scope; synthesis re-incorporates

### To Resolve During Building
- Final list of synthesis dimensions (current list is a draft — refine after first 3-5 test runs)
- Detailed JSON schema field types and validation rules
- Optimal prompt engineering per agent per model (document approach and iterations)
- Anomaly detection thresholds for token/time flagging (need baseline data first)

### To Document After Building (Portfolio Value)
- What surprised you about agent behavior
- Where the initial architecture didn't work and how you adapted
- Concrete model comparison results with data
- Prompt engineering iterations and what improved/degraded quality
- What you'd do differently in V2

---

## Post-V1 Roadmap

In priority order:
1. **Solution Generation**: Three differentiated product approaches with MVP target user recommendation
2. **PRD Generation**: Assemble all outputs into a structured PRD document
3. **Internal Research Agent**: Integrate org data (business plans, product data, user feedback)
4. **Multi-language Research**: Non-English sources, especially for specific market ideas
5. **Prototype Generation**: Clickable Figma-like prototype based on proposed solution
6. **PMM Support**: Positioning, messaging, and go-to-market research tailored to PMM needs
