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
    SynthesisOutput, CompetitorResearchOutput, CompetitorEntry,
    MarketResearchOutput,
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


def collect_intake() -> dict:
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


def format_report(
    idea: str,
    synthesis: SynthesisOutput,
    competitor_output: CompetitorResearchOutput,
) -> str:
    lines = [
        "# Ship or Skip — Research Report",
        "",
        f"**Idea:** {idea}",
        f"**Generated:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        f"**Recommendation: {synthesis.recommendation.value.upper()}**",
        "",
        "## Executive Summary",
        "",
        synthesis.executive_summary,
        "",
        "## Opportunity Scores",
        "",
    ]
    for ds in synthesis.opportunity_scores:
        lines.extend([
            f"### {ds.dimension_name} — Score: {ds.score}/5 (Confidence: {ds.confidence.value})",
            "",
            f"**Evidence:** {ds.evidence}",
            "",
            f"**Reasoning:** {ds.reasoning}",
            "",
        ])
        if ds.data_gaps:
            lines.append(f"**Data gaps:** {', '.join(ds.data_gaps)}")
            lines.append("")

    cl = synthesis.competitive_landscape
    lines.extend([
        "## Competitive Landscape",
        "",
        f"**Density:** {cl.competitive_density}",
        f"**Positioning:** {cl.positioning_summary}",
        f"**Key differentiator needed:** {cl.key_differentiator_needed}",
        "",
        "| Category | Competitors | Threat |",
        "|---|---|---|",
    ])
    for cat in cl.competitor_categories:
        lines.append(f"| {cat.category} | {', '.join(cat.names)} | {cat.threat_level} |")
    lines.append("")

    if synthesis.pain_point_priorities:
        lines.extend([
            "## Pain Point Priorities",
            "",
            "| # | Pain Point | Severity | Gap | Opportunity |",
            "|---|---|---|---|---|",
        ])
        for i, pp in enumerate(synthesis.pain_point_priorities, 1):
            lines.append(f"| {i} | {pp.pain_point} | {pp.severity} | {pp.gap_assessment} | {pp.opportunity_size} |")
        lines.append("")

    if synthesis.segment_analysis:
        lines.extend([
            "## Target Segments",
            "",
            "| Segment | Size | WTP | Access | Fit | Priority |",
            "|---|---|---|---|---|---|",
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

    if synthesis.key_risks:
        lines.extend([
            "## Key Risks",
            "",
            "| Risk | Likelihood | Impact | Mitigation |",
            "|---|---|---|---|",
        ])
        for risk in synthesis.key_risks:
            lines.append(f"| {risk.risk} | {risk.likelihood} | {risk.impact} | {risk.mitigation} |")
        lines.append("")

    if synthesis.insufficient_data_flags:
        lines.extend(["## Insufficient Data Flags", ""])
        for flag in synthesis.insufficient_data_flags:
            lines.append(f"- {flag}")
        lines.append("")

    if competitor_output.competitors:
        lines.extend(["## Competitors Researched", ""])
        for comp in competitor_output.competitors:
            lines.append(f"- **{comp.name}** ({comp.category.value}): {comp.use_case_fit}")
        lines.append("")

    return "\n".join(lines)


async def _run_from_synthesis(
    orch: "Orchestrator",
    config: "Config",
    session_id: str,
    clarified_idea: str,
    competitor_output: "CompetitorResearchOutput",
    market_output: "MarketResearchOutput",
    checkpoint_mgr: "CheckpointManager",
    logger: "RunLogger",
    intake: dict | None = None,
) -> None:
    """Shared tail: gap synthesis → personal fit checkpoint → optional build reality check."""
    print("\nSynthesizing gap...")
    gap_synthesis = await orch.run_synthesis(clarified_idea, competitor_output, market_output, intake=intake)
    if gap_synthesis is None:
        print("ERROR: Gap synthesis failed. Check logs for details.")
        return

    checkpoint_mgr.save_checkpoint(session_id, "gap_synthesis", {
        "output": gap_synthesis.model_dump() if hasattr(gap_synthesis, "model_dump") else gap_synthesis,
    })

    # Step 4: Personal Fit Checkpoint
    print_step(4, "Personal Fit Checkpoint")
    print(f"Executive summary: {gap_synthesis.executive_summary}")
    print(f"\nRecommendation: {gap_synthesis.recommendation.value.upper()}")
    print(f"\nNarrative: {gap_synthesis.recommendation_narrative}")
    print("\nTop pain points:")
    for pp in gap_synthesis.pain_point_priorities[:3]:
        print(f"  - {pp.pain_point} (severity: {pp.severity})")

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
        bc_dict = build_complexity if isinstance(build_complexity, dict) else build_complexity.model_dump()
        checkpoint_mgr.save_checkpoint(session_id, "build_complexity", {
            "output": bc_dict,
        })
        md = format_report(clarified_idea, gap_synthesis, competitor_output)
        complexity_val = bc_dict.get("complexity", "unknown")
        print_header(f"BUILD COMPLEXITY: {str(complexity_val).upper()}")
        print(f"Minimal cycle: {bc_dict.get('minimal_cycle', '')}")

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

    intake = collect_intake()
    checkpoint_mgr.save_checkpoint(session_id, "clarification", {
        "original_idea": idea,
        "clarified_idea": clarified_idea,
        "clarification_result": clarification,
        "intake": intake,
    })
    print(f"\n[Checkpoint 1 saved] Clarified idea and intake confirmed.")

    # Step 2+3: Silent research plan + parallel research
    print_step(2, "Competitor Sweep & Gap Analysis")
    print("Generating research plan...")
    research_plan = await orch.generate_research_plan(clarified_idea, intake=intake)

    print("Running competitor sweep and gap analysis in parallel...")
    print("(This may take a few minutes)\n")
    competitor_output, gap_evidence = await orch.run_research(clarified_idea, research_plan, intake=intake)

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
        intake=intake,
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
    intake = state.data["clarification"].get("intake", {})

    print_header("Ship or Skip — Resuming")
    print(f"\nIdea: {clarified_idea}")

    has_research = "competitor_research" in state.data and "gap_evidence" in state.data

    if has_research:
        competitor_output = CompetitorResearchOutput(
            competitors=[CompetitorEntry(**c) for c in state.data["competitor_research"]["output"]]
        )
        gap_evidence = MarketResearchOutput(**state.data["gap_evidence"]["output"])
        print("\nResearch already completed — resuming from gap synthesis...\n")
    else:
        print_step(2, "Competitor Sweep & Gap Analysis")
        print("Generating research plan...")
        research_plan = await orch.generate_research_plan(clarified_idea, intake=intake)
        print("Running competitor sweep and gap analysis in parallel...")
        print("(This may take a few minutes)\n")
        competitor_output, gap_evidence = await orch.run_research(clarified_idea, research_plan, intake=intake)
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
        intake=intake,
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
