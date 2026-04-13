import json
import sys
from typing import TYPE_CHECKING

from src.llm_client import LLMClient
from src.models import CompetitorResearchOutput, MarketResearchOutput, SynthesisOutput
from src.prompts.synthesis import SYSTEM_PROMPT, USER_PROMPT_TEMPLATE
from src.prompts.followup import (
    ANSWER_QUESTION_SYSTEM,
    ANSWER_QUESTION_USER_TEMPLATE,
    ANSWER_WITH_SEARCH_SYSTEM,
    ANSWER_WITH_SEARCH_USER_TEMPLATE,
)
from src.search import SearchResult
from src.utils import parse_json

if TYPE_CHECKING:
    from src.logger import RunLogger


class SynthesisAgent:
    def __init__(
        self,
        llm_client: LLMClient,
        logger: "RunLogger | None" = None,
    ):
        self.llm = llm_client
        self.logger = logger

    async def synthesize(
        self,
        clarified_idea: str,
        competitor_output: CompetitorResearchOutput,
        market_output: MarketResearchOutput,
        intake_context: str = "",
    ) -> tuple[SynthesisOutput | None, int, int]:
        competitor_data = json.dumps(
            [c.model_dump() for c in competitor_output.competitors],
            indent=2,
        )
        market_data = json.dumps(market_output.model_dump(), indent=2)

        intake_block = f"User-provided context:\n{intake_context}\n" if intake_context else ""

        user_prompt = USER_PROMPT_TEMPLATE.format(
            clarified_idea=clarified_idea,
            competitor_data=competitor_data,
            market_data=market_data,
            intake_context=intake_block,
        )

        response = await self.llm.call(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            max_tokens=4096,
        )

        try:
            data = parse_json(response.text)
            return SynthesisOutput(**data), response.input_tokens, response.output_tokens
        except Exception as e:
            error_msg = f"Failed to parse LLM response: {e}"
            if self.logger:
                self.logger.log_error(
                    agent_name="synthesis",
                    error_message=error_msg,
                    raw_response=response.text,
                )
            else:
                print(f"[synthesis] {error_msg}", file=sys.stderr)
            return None, response.input_tokens, response.output_tokens

    async def answer_question(
        self,
        question: str,
        clarified_idea: str,
        competitor_output: CompetitorResearchOutput,
        market_output: MarketResearchOutput,
    ) -> dict:
        """Returns dict with: answer, needs_more_data, search_queries, input_tokens, output_tokens."""
        competitor_data = json.dumps(
            [c.model_dump() for c in competitor_output.competitors], indent=2
        )
        market_data = json.dumps(market_output.model_dump(), indent=2)
        user_prompt = ANSWER_QUESTION_USER_TEMPLATE.format(
            clarified_idea=clarified_idea,
            competitor_data=competitor_data,
            market_data=market_data,
            question=question,
        )
        response = await self.llm.call(
            system_prompt=ANSWER_QUESTION_SYSTEM,
            user_prompt=user_prompt,
            max_tokens=4096,
        )
        try:
            data = parse_json(response.text)
            return {
                "answer": data.get("answer", ""),
                "needs_more_data": data.get("needs_more_data", False),
                "search_queries": data.get("search_queries", []),
                "input_tokens": response.input_tokens,
                "output_tokens": response.output_tokens,
            }
        except Exception as e:
            error_msg = f"Failed to parse answer_question response: {e}"
            if self.logger:
                self.logger.log_error(
                    agent_name="answer_question",
                    error_message=error_msg,
                    raw_response=response.text,
                )
            else:
                print(f"[synthesis] {error_msg}", file=sys.stderr)
            return {
                "answer": "Sorry, I couldn't process that question. Please try again.",
                "needs_more_data": False,
                "search_queries": [],
                "input_tokens": response.input_tokens,
                "output_tokens": response.output_tokens,
            }

    async def answer_with_search(
        self,
        question: str,
        clarified_idea: str,
        competitor_output: CompetitorResearchOutput,
        market_output: MarketResearchOutput,
        search_results: list[SearchResult],
    ) -> dict:
        """Returns dict with: answer, input_tokens, output_tokens."""
        competitor_data = json.dumps(
            [c.model_dump() for c in competitor_output.competitors], indent=2
        )
        market_data = json.dumps(market_output.model_dump(), indent=2)
        search_text = "\n\n---\n\n".join(
            f"**{r.title}** ({r.url})\n{r.content}" for r in search_results
        )
        user_prompt = ANSWER_WITH_SEARCH_USER_TEMPLATE.format(
            clarified_idea=clarified_idea,
            competitor_data=competitor_data,
            market_data=market_data,
            search_results=search_text,
            question=question,
        )
        response = await self.llm.call(
            system_prompt=ANSWER_WITH_SEARCH_SYSTEM,
            user_prompt=user_prompt,
            max_tokens=4096,
        )
        try:
            data = parse_json(response.text)
            return {
                "answer": data.get("answer", ""),
                "input_tokens": response.input_tokens,
                "output_tokens": response.output_tokens,
            }
        except Exception as e:
            error_msg = f"Failed to parse answer_with_search response: {e}"
            if self.logger:
                self.logger.log_error(
                    agent_name="answer_with_search",
                    error_message=error_msg,
                    raw_response=response.text,
                )
            else:
                print(f"[synthesis] {error_msg}", file=sys.stderr)
            return {
                "answer": "Sorry, I couldn't process the search results. Please try again.",
                "input_tokens": response.input_tokens,
                "output_tokens": response.output_tokens,
            }
