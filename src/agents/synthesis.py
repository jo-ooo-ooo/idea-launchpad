import json
import sys

from src.llm_client import LLMClient
from src.models import CompetitorResearchOutput, MarketResearchOutput, SynthesisOutput
from src.prompts.synthesis import SYSTEM_PROMPT, USER_PROMPT_TEMPLATE


class SynthesisAgent:
    def __init__(self, llm_client: LLMClient):
        self.llm = llm_client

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
            data = json.loads(response.text)
            return SynthesisOutput(**data), response.input_tokens, response.output_tokens
        except Exception as e:
            print(f"[synthesis] Failed to parse LLM response: {e}", file=sys.stderr)
            print(f"[synthesis] Raw response: {response.text[:500]}", file=sys.stderr)
            return None, response.input_tokens, response.output_tokens
