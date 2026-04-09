from dataclasses import dataclass
import httpx
from bs4 import BeautifulSoup
from tavily import AsyncTavilyClient


@dataclass
class SearchResult:
    title: str
    url: str
    content: str
    score: float


class SearchClient:
    def __init__(self, api_key: str, max_results: int = 10):
        self.client = AsyncTavilyClient(api_key=api_key)
        self.max_results = max_results

    async def search(self, query: str, max_results: int | None = None) -> list[SearchResult]:
        query = query[:400]
        response = await self.client.search(
            query=query,
            max_results=max_results or self.max_results,
        )
        return [
            SearchResult(
                title=r["title"],
                url=r["url"],
                content=r["content"],
                score=r.get("score", 0.0),
            )
            for r in response.get("results", [])
        ]

    async def fetch_page(self, url: str) -> str:
        try:
            async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as http:
                response = await http.get(url)
                if response.status_code != 200:
                    return ""
                soup = BeautifulSoup(response.text, "html.parser")
                for tag in soup(["script", "style", "nav", "footer", "header"]):
                    tag.decompose()
                return soup.get_text(separator="\n", strip=True)
        except Exception:
            return ""
