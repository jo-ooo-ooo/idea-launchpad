import asyncio
import json
import sys
from typing import TYPE_CHECKING

from src.llm_client import LLMClient
from src.models import CompetitorEntry, CompetitorResearchOutput
from src.search import SearchClient
from src.prompts.competitor import SYSTEM_PROMPT, USER_PROMPT_TEMPLATE
from src.utils import parse_json

if TYPE_CHECKING:
    from src.logger import RunLogger


class CompetitorAgent:
    def __init__(
        self,
        llm_client: LLMClient,
        search_client: SearchClient,
        logger: "RunLogger | None" = None,
    ):
        self.llm = llm_client
        self.search = search_client
        self.logger = logger

    async def research_competitor(
        self,
        name: str,
        category: str,
        idea_context: str,
    ) -> tuple[CompetitorEntry | None, int, int, int]:
        queries = [
            f"{name} product review features pricing",
            f"{name} app store reviews user complaints",
            f"{name} {idea_context} competitor analysis",
            f"{name} pricing plans tiers",
        ]
        all_results = []
        for query in queries:
            results = await self.search.search(query, max_results=5)
            all_results.extend(results)
        search_count = len(queries)

        top_urls = [r.url for r in sorted(all_results, key=lambda r: r.score, reverse=True)[:3]]
        page_contents = []
        for url in top_urls:
            content = await self.search.fetch_page(url)
            if content:
                page_contents.append(f"[{url}]\n{content[:3000]}")

        search_text = "\n\n---\n\n".join(
            [f"**{r.title}** ({r.url})\n{r.content}" for r in all_results]
            + page_contents
        )

        user_prompt = USER_PROMPT_TEMPLATE.format(
            competitor_name=name,
            competitor_category=category,
            idea_context=idea_context,
            search_results=search_text,
        )

        response = await self.llm.call(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )

        try:
            data = parse_json(response.text)
            return CompetitorEntry(**data), response.input_tokens, response.output_tokens, search_count
        except Exception as e:
            error_msg = f"Failed to parse LLM response for {name}: {e}"
            if self.logger:
                self.logger.log_error(
                    agent_name="competitor",
                    error_message=error_msg,
                    raw_response=response.text,
                )
            else:
                print(f"[competitor] {error_msg}", file=sys.stderr)
            return None, response.input_tokens, response.output_tokens, search_count

    async def research_all(
        self,
        competitors: list[dict],
        idea_context: str,
    ) -> tuple[CompetitorResearchOutput, int, int, int]:
        tasks = [
            self.research_competitor(
                name=comp["name"],
                category=comp["category"],
                idea_context=idea_context,
            )
            for comp in competitors
        ]
        results = await asyncio.gather(*tasks)
        entries = [r[0] for r in results if r[0] is not None]
        total_input = sum(r[1] for r in results)
        total_output = sum(r[2] for r in results)
        total_searches = sum(r[3] for r in results)
        return CompetitorResearchOutput(competitors=entries), total_input, total_output, total_searches
