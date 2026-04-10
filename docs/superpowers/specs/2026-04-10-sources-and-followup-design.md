# Design: Sources in Report + Checkpoint 3 Follow-up Loop

**Date:** 2026-04-10
**Status:** Approved

## Problem

Two gaps found after the first successful end-to-end run:

1. **No source links in report.** Evidence strings reference sources by name ("Spherical Insights", "Reddit r/German") but include no URLs. The data exists — competitor `source_urls` and market `raw_sources` are in state — but aren't surfaced in the markdown report.

2. **No post-synthesis interaction.** After synthesis the tool immediately asks "save report?" and quits. The PRD describes a Checkpoint 3 loop where users can request a deeper dive on a segment or ask follow-up questions before exiting.

---

## Feature 1: Sources Section in Report

### What changes

`format_synthesis_markdown()` in `src/main.py` receives a new third argument `sources: dict` with shape:

```python
{
    "competitors": [{"name": str, "urls": list[str]}, ...],
    "market": list[str],  # URLs from market_output.raw_sources
}
```

The function appends a `## Sources` section at the bottom of the report:

```markdown
## Sources

### Competitor Research
- **Babbel**: https://... · https://...
- **Busuu**: https://...

### Market Research
- https://...
- https://...
```

If a competitor has no URLs, it's omitted. If market has no URLs, the "Market Research" subsection is omitted. Empty sources dict → no Sources section.

### Where sources are built

In `src/main.py`, both `run()` and `resume()` already have access to `competitor_output` and `market_output` at the point where `format_synthesis_markdown()` is called. The `sources` dict is built inline at call time — no model or agent changes required.

```python
sources = {
    "competitors": [
        {"name": c.name, "urls": c.source_urls}
        for c in competitor_output.competitors
        if c.source_urls
    ],
    "market": market_output.raw_sources,
}
md = format_synthesis_markdown(clarified_idea, synthesis, sources)
```

---

## Feature 2: Checkpoint 3 — Post-Synthesis Loop

### Flow

After synthesis results are displayed, the user sees a repeating menu:

```
What would you like to do?
  1. Deep dive on a segment
  2. Ask a follow-up question
  3. Save report and exit
  4. Exit without saving
```

The loop runs until the user selects 3 or 4.

### Option 1: Segment deep dive

User picks a segment from the synthesized segment list. The market agent re-runs with a narrowed scope — `clarified_idea` plus the selected segment name and targeted follow-up questions — and returns supplemental `MarketResearchOutput`. The synthesis agent re-runs incorporating both the original and new market data, producing an updated `SynthesisOutput`. Updated results are displayed. Loop continues.

The deep dive does **not** overwrite the existing checkpoint — it displays updated results in-session but the saved state remains the original synthesis. This keeps the checkpoint system simple.

### Option 2: Free-text follow-up question

User types any question. A new `answer_question()` method on the orchestrator sends the question plus all already-gathered data (competitor output + market output) to the synthesis agent. The synthesis agent returns:

```python
{
    "answer": str,
    "needs_more_data": bool,
    "search_queries": list[str],  # only populated if needs_more_data=True
}
```

If `needs_more_data=False`: print the answer, loop continues.

If `needs_more_data=True`: orchestrator runs the provided `search_queries` via the search client, passes results back to the synthesis agent for a refined answer, prints the answer, loop continues.

### Option 3/4: Exit

Option 3 saves the report (same markdown export as before, now including sources) and exits. Option 4 exits without saving.

---

## New prompt needed

**`src/prompts/followup.py`** — two prompt templates:

1. `ANSWER_QUESTION_SYSTEM` + `ANSWER_QUESTION_USER_TEMPLATE`: instructs synthesis agent to answer using existing data and return structured JSON with `answer`, `needs_more_data`, `search_queries`.

2. `ANSWER_WITH_SEARCH_SYSTEM` + `ANSWER_WITH_SEARCH_USER_TEMPLATE`: same but includes additional search results, instructs agent to answer definitively (no further escalation).

---

## Files changed

| File | Change |
|---|---|
| `src/main.py` | Update `format_synthesis_markdown()` signature + sources section; add `post_synthesis_loop()` async function; call it in `run()` and `resume()` instead of the current save prompt |
| `src/orchestrator.py` | Add `answer_question(question, clarified_idea, competitor_output, market_output)` method; add `deep_dive_segment(segment_name, clarified_idea, research_plan, existing_market_output)` method |
| `src/prompts/followup.py` | New file: answer-question prompt templates |
| `src/agents/market.py` | Add optional `segment_focus` and `focus_questions` params to `research()` for narrowed deep-dive scope |
| `tests/test_orchestrator.py` | Add tests for `answer_question()` and `deep_dive_segment()` |
| `tests/test_main.py` | Add tests for `format_synthesis_markdown()` with sources arg |

---

## What doesn't change

- `SynthesisOutput` model — no new fields needed
- `CheckpointManager` — deep dive results are not checkpointed
- All existing agent logic — market agent gets optional new params, existing callers unaffected
