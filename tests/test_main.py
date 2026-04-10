# tests/test_main.py
import pytest
from src.main import format_synthesis_markdown
from src.models import (
    SynthesisOutput, DimensionScore, SegmentSummary, Recommendation,
    ConfidenceLevel,
)


def make_synthesis():
    return SynthesisOutput(
        dimension_scores=[
            DimensionScore(
                dimension_name="Market size",
                evidence="TAM $15B",
                reasoning="Large market",
                score=4,
                confidence=ConfidenceLevel.HIGH,
                data_gaps=[],
            )
        ],
        segments_summary=[
            SegmentSummary(
                segment_name="Power readers",
                assessment="High willingness to pay",
                priority="high",
            )
        ],
        insufficient_data_flags=["Pricing sensitivity"],
        recommendation=Recommendation.GO,
        recommendation_narrative="Strong fundamentals.",
    )


def test_format_synthesis_markdown_no_sources():
    md = format_synthesis_markdown("My idea", make_synthesis())
    assert "## Sources" not in md
    assert "My idea" in md
    assert "**Recommendation: GO**" in md


def test_format_synthesis_markdown_with_competitor_sources():
    sources = {
        "competitors": [
            {"name": "Webtoon", "urls": ["https://webtoon.com", "https://example.com"]},
        ],
        "market": [],
    }
    md = format_synthesis_markdown("My idea", make_synthesis(), sources)
    assert "## Sources" in md
    assert "### Competitor Research" in md
    assert "**Webtoon**" in md
    assert "https://webtoon.com" in md
    assert "### Market Research" not in md  # empty market list → omitted


def test_format_synthesis_markdown_with_market_sources():
    sources = {
        "competitors": [],
        "market": ["https://statista.com/abc", "https://reddit.com/test"],
    }
    md = format_synthesis_markdown("My idea", make_synthesis(), sources)
    assert "## Sources" in md
    assert "### Market Research" in md
    assert "https://statista.com/abc" in md
    assert "### Competitor Research" not in md  # empty competitors list → omitted


def test_format_synthesis_markdown_with_both_sources():
    sources = {
        "competitors": [
            {"name": "Babbel", "urls": ["https://babbel.com"]},
        ],
        "market": ["https://spherical.com"],
    }
    md = format_synthesis_markdown("My idea", make_synthesis(), sources)
    assert "## Sources" in md
    assert "### Competitor Research" in md
    assert "### Market Research" in md


def test_format_synthesis_markdown_empty_sources_dict():
    sources = {"competitors": [], "market": []}
    md = format_synthesis_markdown("My idea", make_synthesis(), sources)
    assert "## Sources" not in md
