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
from src.models import SynthesisOutput, CompetitorResearchOutput, MarketResearchOutput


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


def collect_intake() -> dict:
    """Ask up to 5 optional intake questions. User can skip any by pressing Enter."""
    print("\nA few optional questions to focus the research (press Enter to skip any):\n")
    target_geography = input("  Target geography? (e.g., Germany, US, global): ").strip() or None
    target_segment = input("  Who is the primary user? (e.g., corporate professionals, students): ").strip() or None
    known_raw = input("  Known competitors? (comma-separated): ").strip()
    known_competitors = [c.strip() for c in known_raw.split(",") if c.strip()] if known_raw else []
    pricing_hypothesis = input("  Pricing model? (e.g., freemium, subscription, B2B): ").strip() or None
    key_concern = input("  Biggest risk you're worried about?: ").strip() or None
    return {
        "target_geography": target_geography,
        "target_segment": target_segment,
        "known_competitors": known_competitors,
        "pricing_hypothesis": pricing_hypothesis,
        "key_concern": key_concern,
    }


def format_synthesis_markdown(idea: str, synthesis: SynthesisOutput, sources: dict | None = None) -> str:
    lines = [
        f"# Idea Launchpad — Synthesis Report",
        f"",
        f"**Idea:** {idea}",
        f"**Generated:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        f"**Recommendation: {synthesis.recommendation.value.upper()}**",
        f"",
        f"## Executive Summary",
        f"",
        synthesis.executive_summary,
        f"",
        f"## Opportunity Scores",
        f"",
    ]
    for ds in synthesis.opportunity_scores:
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

    # Competitive Landscape
    cl = synthesis.competitive_landscape
    lines.extend([
        f"## Competitive Landscape",
        f"",
        f"**Density:** {cl.competitive_density}",
        f"**Positioning:** {cl.positioning_summary}",
        f"**Key differentiator needed:** {cl.key_differentiator_needed}",
        f"",
        f"| Category | Competitors | Threat |",
        f"|---|---|---|",
    ])
    for cat in cl.competitor_categories:
        names_str = ", ".join(cat.names)
        lines.append(f"| {cat.category} | {names_str} | {cat.threat_level} |")
    lines.append("")

    # Pain Point Priorities
    if synthesis.pain_point_priorities:
        lines.extend([
            f"## Pain Point Priorities",
            f"",
            f"| # | Pain Point | Severity | Gap | Opportunity |",
            f"|---|---|---|---|---|",
        ])
        for i, pp in enumerate(synthesis.pain_point_priorities, 1):
            lines.append(f"| {i} | {pp.pain_point} | {pp.severity} | {pp.gap_assessment} | {pp.opportunity_size} |")
        lines.append("")

    # Target Segments
    if synthesis.segment_analysis:
        lines.extend([
            f"## Target Segments",
            f"",
            f"| Segment | Size | WTP | Access | Fit | Priority |",
            f"|---|---|---|---|---|---|",
        ])
        for seg in synthesis.segment_analysis:
            lines.append(
                f"| {seg.segment_name} | {seg.size} | {seg.willingness_to_pay} "
                f"| {seg.accessibility} | {seg.product_fit} | {seg.priority} |"
            )
        lines.append("")
        for seg in synthesis.segment_analysis:
            lines.append(f"**{seg.segment_name}:** {seg.rationale}")
            if seg.kill_reason:
                lines.append(f"  *Deprioritized: {seg.kill_reason}*")
        lines.append("")

    # Key Risks
    if synthesis.key_risks:
        lines.extend([
            f"## Key Risks",
            f"",
            f"| Risk | Likelihood | Impact | Mitigation |",
            f"|---|---|---|---|",
        ])
        for risk in synthesis.key_risks:
            lines.append(f"| {risk.risk} | {risk.likelihood} | {risk.impact} | {risk.mitigation} |")
        lines.append("")

    # Insufficient Data Flags
    if synthesis.insufficient_data_flags:
        lines.extend(["## Insufficient Data Flags", ""])
        for flag in synthesis.insufficient_data_flags:
            lines.append(f"- {flag}")
        lines.append("")

    # Sources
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

    return "\n".join(lines)


async def post_synthesis_loop(
    clarified_idea: str,
    synthesis: SynthesisOutput,
    competitor_output: CompetitorResearchOutput,
    market_output: MarketResearchOutput,
    research_plan: dict,
    orch: Orchestrator,
    session_id: str,
    intake: dict | None = None,
) -> None:
    intake = intake or {}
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
            segments = [seg.segment_name for seg in synthesis.segment_analysis]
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
                intake=intake,
            )
            if updated is None:
                print("Deep dive failed. Please try again.")
                continue
            synthesis = updated
            print_header(f"UPDATED RECOMMENDATION: {synthesis.recommendation.value.upper()}")
            print(synthesis.recommendation_narrative)
            print()
            for ds in synthesis.opportunity_scores:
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


async def resume(
    state,
    orch,
    checkpoint,
    logger,
) -> None:
    session_id = state.session_id
    clarified_idea = None
    research_plan = None

    # Step 1: Clarification
    if "clarification" in state.data:
        clarified_idea = state.data["clarification"]["clarified_idea"]
        intake = state.data["clarification"].get("intake", {})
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
        intake = collect_intake()
        checkpoint.save_checkpoint(session_id, "clarification", {
            "original_idea": idea,
            "clarified_idea": clarified_idea,
            "clarification_result": clarification,
            "intake": intake,
        })
        print(f"\n[Checkpoint 1 saved] Clarified idea and intake confirmed.")

    # Step 2: Research Plan
    if "research_plan" in state.data:
        research_plan = state.data["research_plan"]
        print(f"\n[Skipping research plan — already done]")
        print(f"Competitors: {[c['name'] for c in research_plan['competitors']]}")
    else:
        print_step(2, "Research Plan")
        print("Generating research plan...")
        research_plan = await orch.generate_research_plan(clarified_idea, intake=intake)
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
        if "competitor_research" in state.data:
            print("\n[Note: competitor research was done but market research was not — re-running both]")
        print_step(3, "Research Execution")
        print("Running competitor and market research in parallel...")
        print("(This may take a few minutes)\n")
        competitor_output, market_output = await orch.run_research(clarified_idea, research_plan, intake=intake)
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
        from src.models import CompetitorResearchOutput, CompetitorEntry, MarketResearchOutput
        competitor_output = CompetitorResearchOutput(
            competitors=[CompetitorEntry(**c) for c in state.data["competitor_research"]["output"]]
        )
        market_output = MarketResearchOutput(**state.data["market_research"]["output"])
        synthesis = SynthesisOutput(**state.data["synthesis"]["output"])
        await post_synthesis_loop(
            clarified_idea=clarified_idea,
            synthesis=synthesis,
            competitor_output=competitor_output,
            market_output=market_output,
            research_plan=research_plan,
            orch=orch,
            session_id=session_id,
            intake=intake,
        )
        totals = logger.get_session_totals()
        print(f"\nSession stats:")
        print(f"  Total tokens: {totals['total_input_tokens'] + totals['total_output_tokens']}")
        print(f"  Total searches: {totals['total_search_count']}")
        print(f"  Total time: {totals.get('total_wall_clock_seconds', 0):.1f}s")
        print(f"\nSession ID: {session_id}")
        print("Done.")
        return

    print_step(4, "Synthesis")
    print("Synthesizing findings...")
    synthesis = await orch.run_synthesis(clarified_idea, competitor_output, market_output, intake=intake)
    if synthesis is None:
        print("ERROR: Synthesis failed. Check logs for details.")
        return
    checkpoint.save_checkpoint(session_id, "synthesis", {"output": synthesis.model_dump()})

    print_header(f"RECOMMENDATION: {synthesis.recommendation.value.upper()}")
    print(synthesis.recommendation_narrative)
    print()
    for ds in synthesis.opportunity_scores:
        print(f"  {ds.dimension_name}: {ds.score}/5 ({ds.confidence.value} confidence)")
    print()

    await post_synthesis_loop(
        clarified_idea=clarified_idea,
        synthesis=synthesis,
        competitor_output=competitor_output,
        market_output=market_output,
        research_plan=research_plan,
        orch=orch,
        session_id=session_id,
        intake=intake,
    )

    totals = logger.get_session_totals()
    print(f"\nSession stats:")
    print(f"  Total tokens: {totals['total_input_tokens'] + totals['total_output_tokens']}")
    print(f"  Total searches: {totals['total_search_count']}")
    print(f"  Total time: {totals.get('total_wall_clock_seconds', 0):.1f}s")
    print(f"\nSession ID: {session_id}")
    print("Done.")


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

    # Step 1b: Structured Intake
    intake = collect_intake()

    checkpoint.save_checkpoint(session_id, "clarification", {
        "original_idea": idea,
        "clarified_idea": clarified_idea,
        "clarification_result": clarification,
        "intake": intake,
    })
    print(f"\n[Checkpoint 1 saved] Clarified idea and intake confirmed.")

    # Step 2: Research Plan
    print_step(2, "Research Plan")
    print("Generating research plan...")
    research_plan = await orch.generate_research_plan(clarified_idea, intake=intake)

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

    competitor_output, market_output = await orch.run_research(clarified_idea, research_plan, intake=intake)

    if market_output is None:
        print("ERROR: Market research failed. Check logs for details.")
        return

    if not competitor_output.competitors:
        print("WARNING: No competitor data was gathered. All competitor lookups failed.")
        print("Proceeding to synthesis with market data only.\n")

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

    synthesis = await orch.run_synthesis(clarified_idea, competitor_output, market_output, intake=intake)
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

    for ds in synthesis.opportunity_scores:
        print(f"  {ds.dimension_name}: {ds.score}/5 ({ds.confidence.value} confidence)")
    print()

    await post_synthesis_loop(
        clarified_idea=clarified_idea,
        synthesis=synthesis,
        competitor_output=competitor_output,
        market_output=market_output,
        research_plan=research_plan,
        orch=orch,
        session_id=session_id,
        intake=intake,
    )

    # Show session totals
    totals = logger.get_session_totals()
    print(f"\nSession stats:")
    print(f"  Total tokens: {totals['total_input_tokens'] + totals['total_output_tokens']}")
    print(f"  Total searches: {totals['total_search_count']}")
    print(f"  Total time: {totals.get('total_wall_clock_seconds', 0):.1f}s")

    print(f"\nSession ID: {session_id}")
    print("Done.")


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
        asyncio.run(run())


if __name__ == "__main__":
    main()
