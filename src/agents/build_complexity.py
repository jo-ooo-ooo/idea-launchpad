import sys
from typing import TYPE_CHECKING

from src.llm_client import LLMClient
from src.models import SynthesisOutput
from src.search import SearchClient
from src.prompts.build_complexity import SYSTEM_PROMPT, USER_PROMPT_TEMPLATE
from src.utils import parse_json

if TYPE_CHECKING:
    from src.logger import RunLogger


class BuildComplexityAgent:
    def __init__(
        self,
        llm_client: LLMClient,
        search_client: SearchClient,
        logger: "RunLogger | None" = None,
    ):
        self.llm = llm_client
        self.search = search_client
        self.logger = logger

    async def assess(
        self,
        clarified_idea: str,
        gap_synthesis: SynthesisOutput | dict,
    ) -> tuple[dict | None, int, int]:
        search_queries = [
            f"{clarified_idea} no-code solution",
            f"{clarified_idea} MCP",
            f"build {clarified_idea} with Lovable",
            f"{clarified_idea} API third-party service",
        ]

        all_results = []
        for query in search_queries:
            results = await self.search.search(query, max_results=4)
            all_results.extend(results)

        seen_urls: set[str] = set()
        unique_results = []
        for r in sorted(all_results, key=lambda r: r.score, reverse=True):
            if r.url not in seen_urls:
                seen_urls.add(r.url)
                unique_results.append(r)

        search_text = "\n\n---\n\n".join(
            f"**{r.title}** ({r.url})\n{r.content}" for r in unique_results[:12]
        )

        gap_summary = (
            gap_synthesis.get("gap_summary", "")
            if isinstance(gap_synthesis, dict)
            else getattr(gap_synthesis, "gap_summary", getattr(gap_synthesis, "executive_summary", ""))
        )
        user_prompt = USER_PROMPT_TEMPLATE.format(
            clarified_idea=clarified_idea,
            gap_summary=gap_summary,
            search_results=search_text,
        )

        response = await self.llm.call(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            max_tokens=2048,
        )

        try:
            data = parse_json(response.text)
            return data, response.input_tokens, response.output_tokens
        except Exception as e:
            error_msg = f"Failed to parse LLM response: {e}"
            if self.logger:
                self.logger.log_error(
                    agent_name="build_complexity",
                    error_message=error_msg,
                    raw_response=response.text,
                )
            else:
                print(f"[build_complexity] {error_msg}", file=sys.stderr)
            return None, response.input_tokens, response.output_tokens
