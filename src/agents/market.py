import json
import sys
from typing import TYPE_CHECKING

from src.llm_client import LLMClient
from src.models import MarketResearchOutput
from src.search import SearchClient
from src.prompts.market import SYSTEM_PROMPT, USER_PROMPT_TEMPLATE
from src.utils import parse_json

if TYPE_CHECKING:
    from src.logger import RunLogger


class MarketAgent:
    def __init__(
        self,
        llm_client: LLMClient,
        search_client: SearchClient,
        logger: "RunLogger | None" = None,
    ):
        self.llm = llm_client
        self.search = search_client
        self.logger = logger

    async def research(
        self,
        clarified_idea: str,
        search_keywords: dict,
        research_scope: dict,
        segment_focus: str | None = None,
        focus_questions: list[str] | None = None,
        intake_context: str = "",
    ) -> MarketResearchOutput | None:
        # Run all keyword searches
        all_results = []
        for category, keywords in search_keywords.items():
            for keyword in keywords:
                results = await self.search.search(keyword, max_results=5)
                all_results.extend(results)

        # Deduplicate and fetch top pages
        seen_urls = set()
        unique_results = []
        for r in sorted(all_results, key=lambda r: r.score, reverse=True):
            if r.url not in seen_urls:
                seen_urls.add(r.url)
                unique_results.append(r)

        top_urls = [r.url for r in unique_results[:5]]
        page_contents = []
        for url in top_urls:
            content = await self.search.fetch_page(url)
            if content:
                page_contents.append(f"[{url}]\n{content[:3000]}")

        fetched_urls = set(top_urls)
        search_text = "\n\n---\n\n".join(
            [f"**{r.title}** ({r.url})\n{r.content}" for r in unique_results[:15] if r.url not in fetched_urls]
            + page_contents
        )

        # focus_questions is only meaningful when segment_focus is also provided;
        # passing focus_questions alone (without segment_focus) has no effect by design.
        if segment_focus:
            idea_for_prompt = f"{clarified_idea}\n\nFocus specifically on this segment: {segment_focus}"
            if focus_questions:
                idea_for_prompt += "\n\nKey questions to answer:\n" + "\n".join(f"- {q}" for q in focus_questions)
        else:
            idea_for_prompt = clarified_idea

        intake_block = f"User-provided context:\n{intake_context}\n" if intake_context else ""
        user_prompt = USER_PROMPT_TEMPLATE.format(
            clarified_idea=idea_for_prompt,
            research_scope=json.dumps(research_scope, indent=2),
            search_results=search_text,
            intake_context=intake_block,
        )

        response = await self.llm.call(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )

        try:
            data = parse_json(response.text)
            return MarketResearchOutput(**data)
        except Exception as e:
            error_msg = f"Failed to parse LLM response: {e}"
            if self.logger:
                self.logger.log_error(
                    agent_name="market",
                    error_message=error_msg,
                    raw_response=response.text,
                )
            else:
                print(f"[market] {error_msg}", file=sys.stderr)
            return None
