import json
import pytest
from unittest.mock import AsyncMock, MagicMock
from src.orchestrator import Orchestrator
from src.llm_client import LLMResponse
from src.search import SearchResult
from src.models import Recommendation


CLARIFICATION_RESPONSE = json.dumps({
    "is_clear": True,
    "interpretations": [],
    "reasoning": "The idea is specific",
})

RESEARCH_PLAN_RESPONSE = json.dumps({
    "competitors": [
        {"name": "Webtoon", "category": "direct", "why_included": "Largest platform"},
    ],
    "search_keywords": {
        "market_trends": ["K-comics"],
        "user_pain_points": ["manhwa site:reddit.com"],
        "market_sizing": ["digital comics market"],
        "regulatory": ["copyright"],
    },
    "research_scope": {
        "geography": "US",
        "segments_to_explore": ["power readers"],
        "regulatory_areas": ["copyright"],
        "time_horizon": "2023-2026",
    },
})

COMPETITOR_RESPONSE = json.dumps({
    "name": "Webtoon",
    "category": "direct",
    "description": "Digital comics platform",
    "monetization_model": "Freemium",
    "key_features": ["Daily episodes"],
    "main_user_flow": "Browse and read",
    "app_store_rating": None,
    "user_pain_points_satisfied": ["Large catalog"],
    "user_pain_points_unsatisfied": ["Translation delays"],
    "source_urls": ["https://example.com"],
})

MARKET_RESPONSE = json.dumps({
    "user_pain_points": [
        {
            "pain_point": "Translation quality",
            "severity": "high",
            "frequency": "common",
            "existing_solutions": "Machine translation",
            "source_description": "Reddit",
            "source_url": "https://reddit.com/test",
            "source_count": 1,
        }
    ],
    "market_context": {
        "technology_shifts": ["OCR"],
        "regulatory_changes": [],
        "cultural_behavioral_trends": ["K-wave"],
        "platform_ecosystem_changes": [],
        "macro_conditions": [],
    },
    "market_sizing": {
        "tam": "$15B",
        "tam_source": "Industry report",
        "sam": "$3B",
        "sam_methodology": "US digital comics market",
        "som": "$150M",
        "som_methodology": "1% of SAM",
        "target_geography": "US",
        "confidence_note": "Estimates based on public data",
    },
    "user_segments": [
        {
            "segment_name": "Power readers",
            "description": "10+ series",
            "estimated_relative_size": "small",
            "primary_pain_point": "Content",
            "distinguishing_behavior": "Multi-platform",
        }
    ],
    "regulatory_landscape": {"key_regulations": ["DMCA"], "risks": ["Copyright"], "uncertainty_flags": ["AI translation"]},
    "unit_economics": {
        "benchmark_cac": "$10",
        "benchmark_conversion_rate": "3%",
        "benchmark_retention": "60% month-1",
        "benchmark_arpu": "$5/month",
        "pricing_analysis": "Freemium with premium tier",
        "confidence_note": "Based on comparable apps",
    },
    "source_urls": ["https://reddit.com/test"],
})

SYNTHESIS_RESPONSE = json.dumps({
    "executive_summary": "Strong opportunity in K-comics translation market.",
    "opportunity_scores": [
        {"dimension_name": f"Dim {i}", "evidence": "E", "reasoning": "R", "score": 4, "confidence": "high", "data_gaps": []}
        for i in range(7)
    ],
    "competitive_landscape": {
        "positioning_summary": "Differentiated by translation quality",
        "competitive_density": "moderate",
        "key_differentiator_needed": "Accurate human-quality translation",
        "competitor_categories": [
            {"category": "direct", "names": ["Webtoon"], "threat_level": "high", "summary": "Dominant platform"}
        ],
    },
    "pain_point_priorities": [
        {
            "pain_point": "Translation quality",
            "severity": "high",
            "gap_assessment": "No high-quality solution exists",
            "opportunity_size": "Large",
        }
    ],
    "segment_analysis": [
        {
            "segment_name": "Power readers",
            "size": "small",
            "willingness_to_pay": "high",
            "accessibility": "moderate",
            "product_fit": "strong",
            "priority": "high",
            "rationale": "High engagement and willingness to pay",
            "kill_reason": None,
        }
    ],
    "key_risks": [
        {
            "risk": "Copyright infringement",
            "likelihood": "medium",
            "impact": "high",
            "mitigation": "License content from publishers",
        }
    ],
    "insufficient_data_flags": [],
    "recommendation": "go",
    "recommendation_narrative": "Strong opportunity",
})


@pytest.mark.asyncio
async def test_full_flow_end_to_end(tmp_path):
    """Test the complete orchestrator flow with mocked dependencies."""

    # Track which call we're on to return different responses
    call_count = 0
    responses = [
        CLARIFICATION_RESPONSE,
        RESEARCH_PLAN_RESPONSE,
        COMPETITOR_RESPONSE,
        MARKET_RESPONSE,
        SYNTHESIS_RESPONSE,
    ]

    async def mock_llm_call(**kwargs):
        nonlocal call_count
        # Route by system_prompt content so parallel calls get the right response.
        system_prompt = kwargs.get("system_prompt", "")
        if "pm clarify" in system_prompt.lower():
            text = CLARIFICATION_RESPONSE
        elif "product research planner" in system_prompt.lower():
            text = RESEARCH_PLAN_RESPONSE
        elif "competitor research analyst" in system_prompt.lower():
            text = COMPETITOR_RESPONSE
        elif "market research analyst" in system_prompt.lower():
            text = MARKET_RESPONSE
        elif "synthesis analyst" in system_prompt.lower():
            text = SYNTHESIS_RESPONSE
        else:
            text = responses[min(call_count, len(responses) - 1)]
        call_count += 1
        return LLMResponse(text=text, input_tokens=100, output_tokens=100, model="test")

    llm = MagicMock()
    llm.model = "test-model"
    llm.call = mock_llm_call

    search = MagicMock()
    search.search = AsyncMock(return_value=[
        SearchResult(title="Result", url="https://example.com", content="Content", score=0.9),
    ])
    search.fetch_page = AsyncMock(return_value="Page text")

    from src.checkpoint import CheckpointManager
    from src.logger import RunLogger

    checkpoint = CheckpointManager(session_dir=str(tmp_path / "sessions"))
    logger = RunLogger(log_dir=str(tmp_path / "logs"), session_id="integration-test")

    orch = Orchestrator(
        llm_client=llm,
        search_client=search,
        checkpoint_mgr=checkpoint,
        logger=logger,
    )

    # Step 1: Clarify
    clarification = await orch.clarify_idea("K-comics translation tool")
    assert clarification["is_clear"] is True

    # Step 2: Research plan
    plan = await orch.generate_research_plan("K-comics translation tool")
    assert len(plan["competitors"]) >= 1

    # Step 3: Research
    comp_output, market_output = await orch.run_research("K-comics translation tool", plan)
    assert comp_output is not None
    assert market_output is not None

    # Step 4: Synthesis
    synthesis = await orch.run_synthesis("K-comics translation tool", comp_output, market_output)
    assert synthesis is not None
    assert synthesis.recommendation == Recommendation.GO
