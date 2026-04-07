# Idea Launchpad

> **Work in Progress** — core agents are built and tested; live API integration is next.

A multi-agent CLI tool that takes a vague product idea, runs structured external research, and produces a scored go/no-go recommendation — reducing what typically takes a PM days of manual research into a single automated run.

## What it does

1. **Clarifies your idea** — if your input is ambiguous, the orchestrator surfaces up to 3 distinct interpretations for you to confirm or edit
2. **Generates a research plan** — proposes competitors (direct, indirect, adjacent), search keywords, and research scope
3. **Runs research in parallel** — a competitor agent and a market agent search the web simultaneously, sourcing user pain points, market sizing, regulatory landscape, and per-competitor feature/review data
4. **Synthesizes findings** — a synthesis agent cross-checks both outputs, scores 7 dimensions (market size, growth, competition intensity, unmet pain points, regulatory risk, segment clarity, market timing), and delivers a go / cautious-go / do-not-proceed recommendation with a written narrative

Sessions are checkpointed to local JSON files so a crashed run can resume from where it left off.

## Architecture

```
Orchestrator
├── Competitor Research Agent  (web search → structured JSON per competitor)
├── Market Research Agent      (web search → pain points, sizing, segments, regulatory)
└── Synthesis Agent            (cross-check + score + recommend)
```

All agents communicate through typed Pydantic schemas. The LLM client is a thin wrapper over the Anthropic SDK, designed to be swappable for OpenAI or Gemini for model comparison experiments.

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
| Competitor research agent | ✅ Done |
| Market research agent | ✅ Done |
| Synthesis agent | ✅ Done |
| Orchestrator | ✅ Done |
| CLI entry point | ✅ Done |
| Integration tests (mocked) | ✅ Done (45 tests passing) |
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

Built as a learning project to understand how to design, build, and stabilize a multi-agent system — and as a portfolio piece exploring AI PM skills: agent architecture decisions, evaluation strategy, prompt engineering, and model comparison methodology.

See [`idea-launchpad-v1-prd.md`](./idea-launchpad-v1-prd.md) for the full product requirements and design decisions.
