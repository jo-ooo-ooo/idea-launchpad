import asyncio
import json
import time

from src.llm_client import LLMClient
from src.utils import parse_json
from src.search import SearchClient
from src.checkpoint import CheckpointManager
from src.logger import RunLogger
from src.agents.competitor import CompetitorAgent
from src.agents.market import MarketAgent
from src.agents.synthesis import SynthesisAgent
from src.models import SynthesisOutput, CompetitorResearchOutput, MarketResearchOutput
from src.prompts.clarification import (
    SYSTEM_PROMPT as CLARIFY_SYSTEM,
    USER_PROMPT_TEMPLATE as CLARIFY_USER,
)
from src.prompts.research_plan import (
    SYSTEM_PROMPT as PLAN_SYSTEM,
    USER_PROMPT_TEMPLATE as PLAN_USER,
)


class Orchestrator:
    def __init__(
        self,
        llm_client: LLMClient,
        search_client: SearchClient,
        checkpoint_mgr: CheckpointManager,
        logger: RunLogger,
    ):
        self.llm = llm_client
        self.search = search_client
        self.checkpoint = checkpoint_mgr
        self.logger = logger
        self.competitor_agent = CompetitorAgent(llm_client=llm_client, search_client=search_client, logger=logger)
        self.market_agent = MarketAgent(llm_client=llm_client, search_client=search_client, logger=logger)
        self.synthesis_agent = SynthesisAgent(llm_client=llm_client, logger=logger)
        self.session_id: str | None = None

    @staticmethod
    def _build_intake_context(intake: dict | None) -> str:
        if not intake:
            return ""
        parts = []
        if intake.get("target_geography"):
            parts.append(f"Target geography: {intake['target_geography']}")
        if intake.get("target_segment"):
            parts.append(f"Target segment hypothesis: {intake['target_segment']}")
        if intake.get("known_competitors"):
            parts.append(f"Known competitors: {', '.join(intake['known_competitors'])}")
        if intake.get("pricing_hypothesis"):
            parts.append(f"Pricing hypothesis: {intake['pricing_hypothesis']}")
        if intake.get("key_concern"):
            parts.append(f"Key concern: {intake['key_concern']}")
        if not parts:
            return ""
        return "\n".join(parts)

    async def clarify_idea(self, idea: str) -> dict:
        start = time.time()
        user_prompt = CLARIFY_USER.format(idea=idea)
        response = await self.llm.call(
            system_prompt=CLARIFY_SYSTEM,
            user_prompt=user_prompt,
        )
        self.logger.log_agent_run(
            agent_name="clarification",
            model=response.model,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            wall_clock_seconds=time.time() - start,
            search_count=0,
        )
        try:
            return parse_json(response.text)
        except json.JSONDecodeError as e:
            self.logger.log_error(
                agent_name="clarification",
                error_message=f"Clarification response was not valid JSON: {e}",
                raw_response=response.text,
            )
            raise RuntimeError(
                f"Clarification response was not valid JSON: {e}\nRaw response: {response.text[:500]}"
            ) from e

    async def generate_research_plan(self, clarified_idea: str, intake: dict | None = None) -> dict:
        start = time.time()
        intake_context = self._build_intake_context(intake)
        intake_block = f"User-provided context:\n{intake_context}\n" if intake_context else ""
        user_prompt = PLAN_USER.format(clarified_idea=clarified_idea, intake_context=intake_block)
        response = await self.llm.call(
            system_prompt=PLAN_SYSTEM,
            user_prompt=user_prompt,
        )
        self.logger.log_agent_run(
            agent_name="research_plan",
            model=response.model,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            wall_clock_seconds=time.time() - start,
            search_count=0,
        )
        try:
            return parse_json(response.text)
        except json.JSONDecodeError as e:
            self.logger.log_error(
                agent_name="research_plan",
                error_message=f"Research plan response was not valid JSON: {e}",
                raw_response=response.text,
            )
            raise RuntimeError(
                f"Research plan response was not valid JSON: {e}\nRaw response: {response.text[:500]}"
            ) from e

    async def run_research(
        self,
        clarified_idea: str,
        research_plan: dict,
        intake: dict | None = None,
    ) -> tuple:
        intake_context = self._build_intake_context(intake)
        competitor_task = self.competitor_agent.research_all(
            competitors=research_plan["competitors"],
            idea_context=clarified_idea,
        )
        market_task = self.market_agent.research(
            clarified_idea=clarified_idea,
            search_keywords=research_plan["search_keywords"],
            research_scope=research_plan["research_scope"],
            intake_context=intake_context,
        )
        competitor_output, market_output = await asyncio.gather(
            competitor_task, market_task
        )
        return competitor_output, market_output

    async def run_synthesis(
        self,
        clarified_idea: str,
        competitor_output,
        market_output,
        intake: dict | None = None,
    ) -> SynthesisOutput | None:
        start = time.time()
        intake_context = self._build_intake_context(intake)
        result, input_tokens, output_tokens = await self.synthesis_agent.synthesize(
            clarified_idea=clarified_idea,
            competitor_output=competitor_output,
            market_output=market_output,
            intake_context=intake_context,
        )
        self.logger.log_agent_run(
            agent_name="synthesis",
            model=self.llm.model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            wall_clock_seconds=time.time() - start,
            search_count=0,
        )
        return result

    async def answer_question(
        self,
        question: str,
        clarified_idea: str,
        competitor_output: CompetitorResearchOutput,
        market_output: MarketResearchOutput,
    ) -> str:
        start = time.time()
        result = await self.synthesis_agent.answer_question(
            question=question,
            clarified_idea=clarified_idea,
            competitor_output=competitor_output,
            market_output=market_output,
        )
        self.logger.log_agent_run(
            agent_name="answer_question",
            model=self.llm.model,
            input_tokens=result["input_tokens"],
            output_tokens=result["output_tokens"],
            wall_clock_seconds=time.time() - start,
            search_count=0,
        )
        if not result["needs_more_data"]:
            return result["answer"]

        if not result.get("search_queries"):
            return result["answer"]

        # Run searches then get refined answer
        search_start = time.time()
        search_results = []
        for query in result.get("search_queries", []):
            results = await self.search.search(query, max_results=5)
            search_results.extend(results)

        refined = await self.synthesis_agent.answer_with_search(
            question=question,
            clarified_idea=clarified_idea,
            competitor_output=competitor_output,
            market_output=market_output,
            search_results=search_results,
        )
        self.logger.log_agent_run(
            agent_name="answer_with_search",
            model=self.llm.model,
            input_tokens=refined["input_tokens"],
            output_tokens=refined["output_tokens"],
            wall_clock_seconds=time.time() - search_start,
            search_count=len(result.get("search_queries", [])),
        )
        return refined["answer"]

    async def deep_dive_segment(
        self,
        segment_name: str,
        clarified_idea: str,
        research_plan: dict,
        existing_competitor_output: CompetitorResearchOutput,
        existing_market_output: MarketResearchOutput,
        intake: dict | None = None,
    ) -> SynthesisOutput | None:
        focus_questions = [
            f"What are the specific pain points of the {segment_name} segment?",
            f"What is the market size and willingness to pay for the {segment_name} segment?",
            f"Which competitors most directly target the {segment_name} segment?",
        ]
        intake_context = self._build_intake_context(intake)
        market_start = time.time()
        supplemental_market = await self.market_agent.research(
            clarified_idea=clarified_idea,
            search_keywords=research_plan["search_keywords"],
            research_scope=research_plan["research_scope"],
            segment_focus=segment_name,
            focus_questions=focus_questions,
            intake_context=intake_context,
        )
        if supplemental_market is None:
            return None

        self.logger.log_agent_run(
            agent_name="deep_dive_market",
            model=self.llm.model,
            input_tokens=0,
            output_tokens=0,
            wall_clock_seconds=time.time() - market_start,
            search_count=0,
        )

        # Merge strategy: pain_points and segments are additive (combine existing + supplemental).
        # market_context, market_sizing, and regulatory_landscape are replaced by the supplemental
        # run since it was focused on the segment and may have more precise data.
        merged_market = MarketResearchOutput(
            user_pain_points=existing_market_output.user_pain_points + supplemental_market.user_pain_points,
            market_context=supplemental_market.market_context,
            market_sizing=supplemental_market.market_sizing,
            user_segments=existing_market_output.user_segments + supplemental_market.user_segments,
            regulatory_landscape=supplemental_market.regulatory_landscape,
            unit_economics=supplemental_market.unit_economics,
            source_urls=list(set(existing_market_output.source_urls + supplemental_market.source_urls)),
        )

        start = time.time()
        result, input_tokens, output_tokens = await self.synthesis_agent.synthesize(
            clarified_idea=clarified_idea,
            competitor_output=existing_competitor_output,
            market_output=merged_market,
            intake_context=intake_context,
        )
        self.logger.log_agent_run(
            agent_name="deep_dive_synthesis",
            model=self.llm.model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            wall_clock_seconds=time.time() - start,
            search_count=0,
        )
        return result
