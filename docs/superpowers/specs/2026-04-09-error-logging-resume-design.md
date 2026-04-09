# Design: Error Logging + Session Resume

**Date:** 2026-04-09
**Status:** Approved

## Problem

Two gaps found during smoke testing:

1. **Silent failures aren't persisted.** When an agent fails (bad JSON, API error), the error is printed to stderr and lost. No record survives the process.
2. **Crashes force a full re-run.** The checkpoint system saves state after each step, but `main.py` always starts fresh — the saved data is never used to resume.

## Design

### 1. Error Logging

**Change: `src/logger.py`**

Add a `log_error()` method to `RunLogger`:

```python
def log_error(self, agent_name: str, error_message: str, raw_response: str) -> None:
```

Writes to the same `logs/<session-id>.jsonl` file as `log_agent_run()`, with an additional `"type": "error"` field (successful entries get `"type": "success"`). This gives a single file that tells the full timeline of a run.

Entry shape:
```json
{
  "type": "error",
  "timestamp": "...",
  "agent_name": "research_plan",
  "error_message": "Research plan response was not valid JSON: ...",
  "raw_response": "```json\n{..."
}
```

**Change: all agent `except` blocks**

Replace `print(..., file=sys.stderr)` calls in `competitor.py`, `market.py`, `synthesis.py`, and `orchestrator.py` with `logger.log_error(...)`. The logger must be passed into each agent that needs it.

Currently agents only receive `llm_client` and `search_client`. `RunLogger` will be added as an optional third argument (defaults to `None` so existing tests don't break).

### 2. Session Resume

**Change: `src/main.py`**

Add a `resume(session_id, state, ...)` async function that accepts a loaded `SessionState` and runs only the steps not yet present in `state.data`.

Step skip logic — each step checks before running:
- `clarification` — skip if `"clarification"` in `state.data`
- `research_plan` — skip if `"research_plan"` in `state.data`
- `competitor_research` + `market_research` — skip if both keys present
- `synthesis` — skip if `"synthesis"` in `state.data`

**Change: `main()` startup flow**

Before calling `run()`, `main()` checks `CheckpointManager.list_sessions()` for incomplete sessions (sessions where `current_step != "synthesis"`). If any exist:

```
Incomplete sessions found:
  1. 20260409-143201-abc12345 — "German language learning app" (stopped at: research_plan)
  2. 20260409-151002-def67890 — "K-comic screenshot reader" (stopped at: clarification)

Resume a session? Enter number, or press Enter to start fresh:
```

If the user picks a number, `resume()` is called with the loaded state. If they press Enter, `run()` is called as normal.

## What doesn't change

- `CheckpointManager` — already has all the methods needed (`list_sessions`, `load_session`, `save_checkpoint`)
- The checkpoint save calls in `main.py` — resume reuses the same saves
- Tests — agents get logger as an optional arg so no test changes required

## Files changed

| File | Change |
|---|---|
| `src/logger.py` | Add `log_error()` method, add `"type"` field to `log_agent_run()` entries |
| `src/main.py` | Add `resume()` function, add startup session-check flow in `main()` |
| `src/agents/competitor.py` | Accept optional logger, call `log_error()` in except block |
| `src/agents/market.py` | Accept optional logger, call `log_error()` in except block |
| `src/agents/synthesis.py` | Accept optional logger, call `log_error()` in except block |
| `src/orchestrator.py` | Pass logger to agents, call `log_error()` in except blocks |
