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
from src.agents.build_complexity import BuildComplexityAgent
from src.models import (
    GapSynthesisOutput, GapEvidenceOutput,
    CompetitorResearchOutput, BuildComplexityOutput,
)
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
        self.build_complexity_agent = BuildComplexityAgent(llm_client=llm_client, search_client=search_client, logger=logger)
        self.session_id: str | None = None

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

    async def generate_research_plan(self, clarified_idea: str) -> dict:
        start = time.time()
        user_prompt = PLAN_USER.format(clarified_idea=clarified_idea)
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
    ) -> tuple[CompetitorResearchOutput, GapEvidenceOutput | None]:
        start = time.time()
        (competitor_output, comp_in, comp_out, comp_searches), (gap_evidence, mkt_in, mkt_out, mkt_searches) = await asyncio.gather(
            self.competitor_agent.research_all(
                competitors=research_plan["competitors"],
                idea_context=clarified_idea,
            ),
            self.market_agent.research(
                clarified_idea=clarified_idea,
                search_keywords=research_plan["search_keywords"],
            ),
        )
        wall = time.time() - start  # gather wall time — both agents ran concurrently, so this reflects the longer one
        self.logger.log_agent_run(
            agent_name="competitor",
            model=self.llm.model,
            input_tokens=comp_in,
            output_tokens=comp_out,
            wall_clock_seconds=wall,
            search_count=comp_searches,
        )
        self.logger.log_agent_run(
            agent_name="market",
            model=self.llm.model,
            input_tokens=mkt_in,
            output_tokens=mkt_out,
            wall_clock_seconds=wall,
            search_count=mkt_searches,
        )
        return competitor_output, gap_evidence

    async def run_gap_synthesis(
        self,
        clarified_idea: str,
        competitor_output: CompetitorResearchOutput,
        gap_evidence: GapEvidenceOutput,
    ) -> GapSynthesisOutput | None:
        start = time.time()
        result, input_tokens, output_tokens = await self.synthesis_agent.synthesize(
            clarified_idea=clarified_idea,
            competitor_output=competitor_output,
            gap_evidence=gap_evidence,
        )
        self.logger.log_agent_run(
            agent_name="gap_synthesis",
            model=self.llm.model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            wall_clock_seconds=time.time() - start,
            search_count=0,
        )
        return result

    async def run_build_complexity(
        self,
        clarified_idea: str,
        gap_synthesis: GapSynthesisOutput,
    ) -> BuildComplexityOutput | None:
        start = time.time()
        result, input_tokens, output_tokens = await self.build_complexity_agent.assess(
            clarified_idea=clarified_idea,
            gap_synthesis=gap_synthesis,
        )
        self.logger.log_agent_run(
            agent_name="build_complexity",
            model=self.llm.model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            wall_clock_seconds=time.time() - start,
            search_count=0,
        )
        return result
