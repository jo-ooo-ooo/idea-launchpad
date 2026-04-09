import json
import re
import sys
from typing import TYPE_CHECKING

from src.llm_client import LLMClient
from src.models import CompetitorResearchOutput, MarketResearchOutput, SynthesisOutput
from src.prompts.synthesis import SYSTEM_PROMPT, USER_PROMPT_TEMPLATE

if TYPE_CHECKING:
    from src.logger import RunLogger


def _parse_json(text: str) -> any:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return json.loads(text.strip())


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
    ) -> tuple[SynthesisOutput | None, int, int]:
        competitor_data = json.dumps(
            [c.model_dump() for c in competitor_output.competitors],
            indent=2,
        )
        market_data = json.dumps(market_output.model_dump(), indent=2)

        user_prompt = USER_PROMPT_TEMPLATE.format(
            clarified_idea=clarified_idea,
            competitor_data=competitor_data,
            market_data=market_data,
        )

        response = await self.llm.call(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            max_tokens=4096,
        )

        try:
            data = _parse_json(response.text)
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
