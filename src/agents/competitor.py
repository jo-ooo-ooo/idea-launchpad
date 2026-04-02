import asyncio
import json
import sys

from src.llm_client import LLMClient
from src.models import CompetitorEntry, CompetitorResearchOutput
from src.search import SearchClient
from src.prompts.competitor import SYSTEM_PROMPT, USER_PROMPT_TEMPLATE


class CompetitorAgent:
    def __init__(self, llm_client: LLMClient, search_client: SearchClient):
        self.llm = llm_client
        self.search = search_client

    async def research_competitor(
        self,
        name: str,
        category: str,
        idea_context: str,
    ) -> CompetitorEntry | None:
        # Search for competitor info
        queries = [
            f"{name} product review features pricing",
            f"{name} app store reviews user complaints",
            f"{name} {idea_context} competitor analysis",
        ]
        all_results = []
        for query in queries:
            results = await self.search.search(query, max_results=5)
            all_results.extend(results)

        # Fetch top pages for more detail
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
            data = json.loads(response.text)
            return CompetitorEntry(**data)
        except Exception as e:
            print(f"[competitor] Failed to parse LLM response for {name}: {e}", file=sys.stderr)
            print(f"[competitor] Raw response: {response.text[:500]}", file=sys.stderr)
            return None

    async def research_all(
        self,
        competitors: list[dict],
        idea_context: str,
    ) -> CompetitorResearchOutput:
        tasks = [
            self.research_competitor(
                name=comp["name"],
                category=comp["category"],
                idea_context=idea_context,
            )
            for comp in competitors
        ]
        results = await asyncio.gather(*tasks)
        entries = [entry for entry in results if entry is not None]
        return CompetitorResearchOutput(competitors=entries)
