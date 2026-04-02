import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from src.search import SearchClient, SearchResult


@pytest.fixture
def mock_tavily():
    mock = MagicMock()
    mock.search = AsyncMock(return_value={
        "results": [
            {
                "title": "Test Result",
                "url": "https://example.com/test",
                "content": "This is a test search result about product management.",
                "score": 0.95,
            }
        ]
    })
    return mock


async def test_search_returns_results(mock_tavily):
    with patch("src.search.AsyncTavilyClient", return_value=mock_tavily):
        client = SearchClient(api_key="test-key")
        results = await client.search("product management tools")
        assert len(results) == 1
        assert results[0].title == "Test Result"
        assert results[0].url == "https://example.com/test"


async def test_search_empty_results():
    mock = MagicMock()
    mock.search = AsyncMock(return_value={"results": []})
    with patch("src.search.AsyncTavilyClient", return_value=mock):
        client = SearchClient(api_key="test-key")
        results = await client.search("xyznonexistent")
        assert results == []


async def test_fetch_page_returns_text():
    html = "<html><body><h1>Title</h1><p>Content here</p></body></html>"
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.text = html

    with patch("src.search.httpx.AsyncClient") as mock_httpx:
        mock_httpx.return_value.__aenter__ = AsyncMock(return_value=mock_httpx.return_value)
        mock_httpx.return_value.__aexit__ = AsyncMock(return_value=False)
        mock_httpx.return_value.get = AsyncMock(return_value=mock_response)

        client = SearchClient(api_key="test-key")
        text = await client.fetch_page("https://example.com")
        assert "Content here" in text


async def test_fetch_page_returns_empty_on_error():
    with patch("src.search.httpx.AsyncClient") as mock_httpx:
        mock_httpx.return_value.__aenter__ = AsyncMock(return_value=mock_httpx.return_value)
        mock_httpx.return_value.__aexit__ = AsyncMock(return_value=False)
        mock_httpx.return_value.get = AsyncMock(side_effect=Exception("Connection error"))

        client = SearchClient(api_key="test-key")
        text = await client.fetch_page("https://example.com")
        assert text == ""
