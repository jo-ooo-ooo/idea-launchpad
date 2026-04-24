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
from src.models import (
    GapSynthesisOutput, CompetitorResearchOutput, CompetitorEntry,
    GapEvidenceOutput, BuildComplexityOutput,
)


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


def format_report(
    clarified_idea: str,
    gap_synthesis: GapSynthesisOutput,
    competitor_output: CompetitorResearchOutput,
    build_complexity: BuildComplexityOutput | None = None,
) -> str:
    lines = [
        "# Ship or Skip — Report",
        "",
        f"**Idea:** {clarified_idea}",
        f"**Generated:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        "",
        "## Gap Summary",
        "",
        gap_synthesis.gap_summary,
        "",
        f"**Solution completeness:** {gap_synthesis.solution_completeness.value}",
        f"**Confidence:** {gap_synthesis.gap_confidence} ({gap_synthesis.source_count} sources)",
        "",
        "## Top Complaints",
        "",
    ]
    for complaint in gap_synthesis.top_complaints:
        lines.append(f"- {complaint}")
    lines.append("")

    lines.extend([
        "## Competitors",
        "",
        "| Name | Category | Solution Completeness |",
        "|------|----------|-----------------------|",
    ])
    for c in competitor_output.competitors:
        lines.append(f"| {c.name} | {c.category.value} | {c.solution_completeness_note} |")
    lines.append("")

    all_sources = []
    for c in competitor_output.competitors:
        all_sources.extend(c.source_urls)
    if all_sources:
        lines.extend(["## Sources", ""])
        for url in sorted(set(all_sources)):
            lines.append(f"- {url}")
        lines.append("")

    if build_complexity is not None:
        lines.extend([
            "## Build Reality Check",
            "",
            f"**Minimal cycle:** {build_complexity.minimal_cycle}",
            f"**Complexity:** {build_complexity.complexity.value}",
            "",
            "### Tools",
            "",
            "| Tool | Use Case | Shortcut Level |",
            "|------|----------|----------------|",
        ])
        for tool in build_complexity.tools:
            lines.append(f"| {tool.tool} | {tool.use_case} | {tool.shortcut_level} |")
        lines.append("")

        lines.extend([
            "### Services Needed",
            "",
            "| Service | Why Needed | Cost |",
            "|---------|------------|------|",
        ])
        for svc in build_complexity.services_needed:
            lines.append(f"| {svc.service} | {svc.why_needed} | {svc.cost_note} |")
        lines.append("")

        if build_complexity.biggest_unknowns:
            lines.extend(["### Biggest Unknowns", ""])
            for unknown in build_complexity.biggest_unknowns:
                lines.append(f"- {unknown}")
            lines.append("")

    return "\n".join(lines)


async def _run_from_synthesis(
    orch: "Orchestrator",
    config: "Config",
    session_id: str,
    clarified_idea: str,
    competitor_output: "CompetitorResearchOutput",
    gap_evidence: "GapEvidenceOutput",
    checkpoint_mgr: "CheckpointManager",
    logger: "RunLogger",
) -> None:
    """Shared tail: gap synthesis → personal fit checkpoint → optional build reality check."""
    print("\nSynthesizing gap...")
    gap_synthesis = await orch.run_gap_synthesis(clarified_idea, competitor_output, gap_evidence)
    if gap_synthesis is None:
        print("ERROR: Gap synthesis failed. Check logs for details.")
        return

    checkpoint_mgr.save_checkpoint(session_id, "gap_synthesis", {
        "output": gap_synthesis.model_dump(),
    })

    # Step 4: Personal Fit Checkpoint
    print_step(4, "Personal Fit Checkpoint")
    print(f"Gap summary: {gap_synthesis.gap_summary}")
    print(f"\nSolution completeness: {gap_synthesis.solution_completeness.value}")
    print(f"Confidence: {gap_synthesis.gap_confidence} ({gap_synthesis.source_count} sources)")
    print("\nTop complaints:")
    for complaint in gap_synthesis.top_complaints:
        print(f"  - {complaint}")

    choice = get_user_choice(
        "\nWhat would you like to do?",
        [
            "The existing solution is good enough — I'll use it",
            "The gap is real and I want to build this",
            "Save summary and exit",
        ],
    )

    if choice != "The gap is real and I want to build this":
        md = format_report(clarified_idea, gap_synthesis, competitor_output)
        output_path = Path(config.session_dir) / session_id / "report.md"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(md)
        print(f"\nReport saved to {output_path}")
        _print_session_stats(logger, session_id)
        return

    # Step 5: Build Reality Check (conditional)
    print_step(5, "Build Reality Check")
    print("Assessing build complexity...")
    build_complexity = await orch.run_build_complexity(clarified_idea, gap_synthesis)
    if build_complexity is None:
        print("ERROR: Build complexity assessment failed. Saving gap report.")
        md = format_report(clarified_idea, gap_synthesis, competitor_output)
    else:
        checkpoint_mgr.save_checkpoint(session_id, "build_complexity", {
            "output": build_complexity.model_dump(),
        })
        md = format_report(clarified_idea, gap_synthesis, competitor_output, build_complexity)
        print_header(f"BUILD COMPLEXITY: {build_complexity.complexity.value.upper()}")
        print(f"Minimal cycle: {build_complexity.minimal_cycle}")
        print("\nTools:")
        for tool in build_complexity.tools:
            print(f"  - {tool.tool} ({tool.shortcut_level}): {tool.use_case}")
        print("\nBiggest unknowns:")
        for unknown in build_complexity.biggest_unknowns:
            print(f"  - {unknown}")

    output_path = Path(config.session_dir) / session_id / "report.md"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(md)
    print(f"\nFull report saved to {output_path}")
    _print_session_stats(logger, session_id)


async def run() -> None:
    config = Config()

    llm = LLMClient(api_key=config.anthropic_api_key, model=config.default_model)
    search = SearchClient(api_key=config.tavily_api_key, max_results=config.max_search_results)
    checkpoint_mgr = CheckpointManager(session_dir=config.session_dir)
    logger = RunLogger(log_dir=config.log_dir, session_id="pending")

    orch = Orchestrator(
        llm_client=llm,
        search_client=search,
        checkpoint_mgr=checkpoint_mgr,
        logger=logger,
    )

    print_header("Ship or Skip")

    # Step 1: Idea Input & Clarification
    print_step(1, "Idea Input & Clarification")
    idea = input("Enter your product idea:\n> ").strip()
    if not idea:
        print("No idea entered. Exiting.")
        return

    session_id = checkpoint_mgr.create_session(idea)
    logger.session_id = session_id
    print(f"\nSession: {session_id}")

    print("\nAnalyzing your idea...")
    clarification = await orch.clarify_idea(idea)

    if clarification["is_clear"]:
        print(f"\nYour idea is clear: {idea}")
        clarified_idea = idea
    else:
        print("\nYour idea could be interpreted in multiple ways:")
        interps = clarification["interpretations"]
        options = [f"{i['label']}: {i['description']}" for i in interps]
        options.append("Use my original idea as-is")
        options.append("Let me rewrite it")

        choice = get_user_choice("\nWhich interpretation?", options)
        if choice == "Let me rewrite it":
            clarified_idea = input("\nRewrite your idea:\n> ").strip()
            print(f"\nGot it — proceeding with: {clarified_idea}")
        elif choice == "Use my original idea as-is":
            clarified_idea = idea
        else:
            clarified_idea = choice

    checkpoint_mgr.save_checkpoint(session_id, "clarification", {
        "original_idea": idea,
        "clarified_idea": clarified_idea,
        "clarification_result": clarification,
    })
    print(f"\n[Checkpoint 1 saved] Clarified idea confirmed.")

    # Step 2+3: Silent research plan + parallel research
    print_step(2, "Competitor Sweep & Gap Analysis")
    print("Generating research plan...")
    research_plan = await orch.generate_research_plan(clarified_idea)

    print("Running competitor sweep and gap analysis in parallel...")
    print("(This may take a few minutes)\n")
    competitor_output, gap_evidence = await orch.run_research(clarified_idea, research_plan)

    if gap_evidence is None:
        print("ERROR: Gap analysis failed. Check logs for details.")
        return

    checkpoint_mgr.save_checkpoint(session_id, "competitor_research", {
        "output": [c.model_dump() for c in competitor_output.competitors],
    })
    checkpoint_mgr.save_checkpoint(session_id, "gap_evidence", {
        "output": gap_evidence.model_dump(),
    })

    comp_count = len(competitor_output.competitors)
    pain_count = len(gap_evidence.user_pain_points)
    print(f"Research complete: {comp_count} competitors, {pain_count} gap evidence points found.")

    await _run_from_synthesis(
        orch, config, session_id, clarified_idea,
        competitor_output, gap_evidence, checkpoint_mgr, logger,
    )


async def resume_run(session_id: str) -> None:
    config = Config()
    llm = LLMClient(api_key=config.anthropic_api_key, model=config.default_model)
    search = SearchClient(api_key=config.tavily_api_key, max_results=config.max_search_results)
    checkpoint_mgr = CheckpointManager(session_dir=config.session_dir)
    logger = RunLogger(log_dir=config.log_dir, session_id=session_id)
    orch = Orchestrator(
        llm_client=llm,
        search_client=search,
        checkpoint_mgr=checkpoint_mgr,
        logger=logger,
    )

    state = checkpoint_mgr.load_session(session_id)
    if state is None:
        print(f"ERROR: Session {session_id} not found.")
        return
    clarified_idea = state.data.get("clarification", {}).get("clarified_idea")
    if not clarified_idea:
        print(f"ERROR: Session {session_id} is missing clarification data.")
        return

    print_header("Ship or Skip — Resuming")
    print(f"\nIdea: {clarified_idea}")

    has_research = "competitor_research" in state.data and "gap_evidence" in state.data

    if has_research:
        competitor_output = CompetitorResearchOutput(
            competitors=[CompetitorEntry(**c) for c in state.data["competitor_research"]["output"]]
        )
        gap_evidence = GapEvidenceOutput(**state.data["gap_evidence"]["output"])
        print("\nResearch already completed — resuming from gap synthesis...\n")
    else:
        print_step(2, "Competitor Sweep & Gap Analysis")
        print("Generating research plan...")
        research_plan = await orch.generate_research_plan(clarified_idea)
        print("Running competitor sweep and gap analysis in parallel...")
        print("(This may take a few minutes)\n")
        competitor_output, gap_evidence = await orch.run_research(clarified_idea, research_plan)
        if gap_evidence is None:
            print("ERROR: Gap analysis failed. Check logs for details.")
            return
        checkpoint_mgr.save_checkpoint(session_id, "competitor_research", {
            "output": [c.model_dump() for c in competitor_output.competitors],
        })
        checkpoint_mgr.save_checkpoint(session_id, "gap_evidence", {
            "output": gap_evidence.model_dump(),
        })

    await _run_from_synthesis(
        orch, config, session_id, clarified_idea,
        competitor_output, gap_evidence, checkpoint_mgr, logger,
    )


def _print_session_stats(logger: RunLogger, session_id: str) -> None:
    totals = logger.get_session_totals()
    print(f"\nSession stats:")
    print(f"  Total tokens: {totals['total_input_tokens'] + totals['total_output_tokens']}")
    print(f"  Total searches: {totals['total_search_count']}")
    print(f"  Total time: {totals.get('total_wall_clock_seconds', 0):.1f}s")
    print(f"\nSession ID: {session_id}")
    print("Done.")


def main():
    config = Config()
    checkpoint = CheckpointManager(session_dir=config.session_dir)

    incomplete = [
        s for s in checkpoint.list_sessions()
        if s["current_step"] not in ("build_complexity", "gap_synthesis", "created")
    ]

    if incomplete:
        print("\nIncomplete sessions found:")
        for i, s in enumerate(incomplete, 1):
            print(f"  {i}. {s['session_id']} — \"{s['original_idea']}\" (stopped at: {s['current_step']})")
        print()
        choice = input("Resume a session? Enter number, or press Enter to start fresh: ").strip()
        if choice.isdigit() and 1 <= int(choice) <= len(incomplete):
            session_id = incomplete[int(choice) - 1]["session_id"]
            asyncio.run(resume_run(session_id))
            return

    asyncio.run(run())


if __name__ == "__main__":
    main()
