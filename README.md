# Ship or Skip

> **Work in Progress** — core agents are built and tested; live API integration is next.

A pre-flight check for side project ideas. Takes a vague idea, finds what already exists, surfaces the gap from real user reviews, and maps out the build complexity if the gap is worth filling — so you can decide whether to ship or skip before spending weeks on something that already exists.

## What it does

1. **Clarifies your idea** — if your input is ambiguous, the tool surfaces up to 3 distinct interpretations for you to confirm or edit
2. **Collects intake context** — asks a few optional questions (target geography, primary user, known competitors, pricing hypothesis, key risk) to focus the research
3. **Runs competitor sweep + gap analysis in parallel** — a competitor agent and a gap evidence agent search the web simultaneously; competitor agent maps what exists and what users complain about, gap agent mines Reddit, app store reviews, and forums for unresolved pain points
4. **Personal fit checkpoint** — synthesizes findings into a structured report and lets you decide: use what exists, build the gap, or exit
5. **Build reality check (if you choose to build)** — assesses what it would actually take to build: tools, integrations, complexity, and a minimal first cycle

The output report includes: executive summary, opportunity scores across 6 dimensions, competitive landscape (with threat levels per category), prioritized pain points (severity × gap), segment scoring grid, key risks, and a recommendation narrative.

Sessions are checkpointed to local JSON files so a crashed run can resume from where it left off.

## Architecture

```
Orchestrator
├── Competitor Agent     (web search → per-competitor features, pricing, user reviews)
├── Gap Evidence Agent   (web search → unresolved pain points across the space)
├── Synthesis Agent      (cross-check + score 6 dimensions + recommendation)
└── Build Complexity Agent  (conditional — only if user chooses to build)
```

All agents communicate through typed Pydantic schemas. The LLM client is a thin wrapper over the Anthropic SDK.

## Tech stack

- Python 3.11+
- [Anthropic SDK](https://github.com/anthropics/anthropic-sdk-python)
- [Tavily](https://tavily.com/) for web search
- [Pydantic v2](https://docs.pydantic.dev/) for schema validation
- `httpx` + `beautifulsoup4` for page fetching

## Project status

| Component | Status |
|---|---|
| Pydantic schemas | ✅ Done |
| LLM client wrapper | ✅ Done |
| Search & page fetching | ✅ Done |
| Checkpoint system | ✅ Done |
| Run logger (tokens, time, cost) | ✅ Done |
| Prompt templates | ✅ Done |
| Competitor agent | ✅ Done |
| Gap evidence agent | ✅ Done |
| Synthesis agent | ✅ Done |
| Build complexity agent | ✅ Done |
| Orchestrator | ✅ Done |
| CLI entry point | ✅ Done |
| Integration tests (mocked) | ✅ Done (108 tests passing) |
| Live smoke test | ⏳ In progress |
| Model comparison (Claude vs GPT vs Gemini) | 📋 Planned |
| Evaluator agent | 📋 Planned |

## Setup

```bash
git clone https://github.com/jo-ooo-ooo/idea-launchpad
cd idea-launchpad
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
# add your ANTHROPIC_API_KEY and TAVILY_API_KEY to .env
```

## Run

```bash
python -m src.main
```

## Test

```bash
pytest tests/ -v
```

## Background

Built as a side project to learn how to design, build, and stabilize a multi-agent system — and as a portfolio piece exploring AI PM skills: agent architecture decisions, prompt engineering, evaluation strategy, and model comparison methodology.

See [`ship-or-skip-prd.md`](./ship-or-skip-prd.md) for the full product requirements and design decisions.
