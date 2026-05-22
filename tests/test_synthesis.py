import json
import pytest
from unittest.mock import AsyncMock, MagicMock
from src.llm_client import LLMResponse
from src.agents.synthesis import SynthesisAgent
from src.models import (
    CompetitorEntry, CompetitorResearchOutput, PricingTier,
    UserPainPoint, MarketContext, MarketSizing, UserSegment,
    RegulatoryLandscape, UnitEconomics, MarketResearchOutput,
    SynthesisOutput, Recommendation,
)


MOCK_SYNTHESIS_JSON = json.dumps({
    "executive_summary": "Strong opportunity in K-comics translation. Large growing market with clear unmet need and low direct competition. Key risk is copyright enforcement.",
    "opportunity_scores": [
        {
            "dimension_name": "Market size",
            "evidence": "TAM $15B from Statista, SAM $3B",
            "reasoning": "Large addressable market with growth",
            "score": 4,
            "confidence": "high",
            "data_gaps": [],
        },
        {
            "dimension_name": "Market growth",
            "evidence": "K-content growing 25% YoY",
            "reasoning": "Strong growth trajectory",
            "score": 5,
            "confidence": "medium",
            "data_gaps": ["No primary growth data"],
        },
        {
            "dimension_name": "Competition intensity",
            "evidence": "Webtoon dominates, few translation tools",
            "reasoning": "Low direct competition for translation",
            "score": 4,
            "confidence": "high",
            "data_gaps": [],
        },
        {
            "dimension_name": "Unmet pain points (opportunity gap)",
            "evidence": "Reddit users complain about translation quality",
            "reasoning": "Clear unmet need",
            "score": 4,
            "confidence": "medium",
            "data_gaps": ["Limited to Reddit data"],
        },
        {
            "dimension_name": "Unit economics viability",
            "evidence": "Comparable reading apps see 3-7% conversion, $5-10 ARPU",
            "reasoning": "Unit economics appear viable at $7/mo price point",
            "score": 3,
            "confidence": "low",
            "data_gaps": ["No exact translation tool benchmarks"],
        },
        {
            "dimension_name": "Market timing (why now)",
            "evidence": "OCR + LLM improving, K-content surging",
            "reasoning": "Technology and culture converging",
            "score": 5,
            "confidence": "high",
            "data_gaps": [],
        },
    ],
    "competitive_landscape": {
        "positioning_summary": "White space in real-time screenshot translation — existing platforms focus on official translations",
        "competitive_density": "sparse",
        "key_differentiator_needed": "Speed and accuracy of OCR-based translation for informal content",
        "competitor_categories": [
            {
                "category": "Digital comics platforms",
                "names": ["Webtoon", "Tapas"],
                "threat_level": "medium",
                "summary": "Large platforms but focused on licensed translations, not user-driven tools",
            }
        ],
    },
    "pain_point_priorities": [
        {
            "pain_point": "Can't read untranslated Korean comics",
            "severity": "high",
            "gap_assessment": "No tools exist for real-time screenshot translation of comics",
            "opportunity_size": "Core value proposition for power readers",
        }
    ],
    "segment_analysis": [
        {
            "segment_name": "Power readers",
            "size": "small",
            "willingness_to_pay": "high",
            "accessibility": "easy",
            "product_fit": "strong",
            "priority": "high",
            "rationale": "High WTP, reachable via Reddit/Discord communities, product directly solves their #1 pain",
            "kill_reason": None,
        }
    ],
    "key_risks": [
        {
            "risk": "Korean publishers enforce copyright on translated content",
            "likelihood": "medium",
            "impact": "high",
            "mitigation": "Partner with publishers for licensed content; position as reading aid not piracy tool",
        }
    ],
    "insufficient_data_flags": ["Pricing sensitivity"],
    "recommendation": "go",
    "recommendation_narrative": "Strong market timing with clear unmet need",
})


@pytest.fixture
def sample_competitor_output():
    return CompetitorResearchOutput(competitors=[
        CompetitorEntry(
            name="Webtoon",
            category="direct",
            description="Digital comics platform",
            monetization_model="Freemium",
            key_features=["Daily free episodes"],
            main_user_flow="Browse → read → unlock",
            app_store_rating=None,
            user_pain_points_satisfied=["Large catalog"],
            user_pain_points_unsatisfied=["Translation delays"],
            estimated_users="82M+ MAU",
            pricing_tiers=[
                PricingTier(tier="Free", price="$0", key_features="Daily free episodes"),
                PricingTier(tier="Daily Pass+", price="$4.99/mo", key_features="Skip wait, no ads"),
            ],
            use_case_fit="Moderate — large catalog but no user-driven translation tools",
            source_urls=["https://example.com"],
        )
    ])


@pytest.fixture
def sample_market_output():
    return MarketResearchOutput(
        user_pain_points=[UserPainPoint(
            pain_point="Can't read untranslated comics",
            severity="high",
            frequency="common",
            existing_solutions="Wait for fan translations",
            source_description="Reddit",
            source_url="https://reddit.com/test",
            source_count=4,
        )],
        market_context=MarketContext(
            technology_shifts=["OCR improving"],
            regulatory_changes=[],
            cultural_behavioral_trends=["K-content growing"],
            platform_ecosystem_changes=[],
            macro_conditions=[],
        ),
        market_sizing=MarketSizing(
            tam="$15B",
            tam_source="Statista 2025",
            sam="$3B",
            sam_methodology="TAM × 20% English share",
            som="$150M",
            som_methodology="SAM × 5% capture",
            target_geography="US",
            confidence_note="TAM sourced, rest estimated",
        ),
        user_segments=[UserSegment(
            segment_name="Power readers",
            description="Read 10+ series",
            estimated_relative_size="small",
            primary_pain_point="Not enough content",
            distinguishing_behavior="Multi-platform",
        )],
        regulatory_landscape=RegulatoryLandscape(
            key_regulations=["DMCA"],
            risks=["Copyright"],
            uncertainty_flags=["AI translation"],
        ),
        unit_economics=UnitEconomics(
            benchmark_cac="$3-8",
            benchmark_conversion_rate="3-7%",
            benchmark_retention="D30: 8%",
            benchmark_arpu="$5-10/mo",
            pricing_analysis="Market supports $5-10/mo",
            confidence_note="Reading app benchmarks",
        ),
        source_urls=["https://reddit.com/test"],
    )


async def test_synthesis_agent_returns_synthesis_output(sample_competitor_output, sample_market_output):
    llm = MagicMock()
    llm.call = AsyncMock(return_value=LLMResponse(
        text=MOCK_SYNTHESIS_JSON,
        model="claude-test",
        input_tokens=300,
        output_tokens=200,
    ))

    agent = SynthesisAgent(llm_client=llm)
    result, input_tokens, output_tokens = await agent.synthesize(
        clarified_idea="A Korean comics translation tool",
        competitor_output=sample_competitor_output,
        market_output=sample_market_output,
    )

    assert isinstance(result, SynthesisOutput)
    assert result.recommendation == Recommendation.GO
    assert len(result.opportunity_scores) == 6
    assert input_tokens == 300
    assert output_tokens == 200


async def test_synthesis_agent_returns_none_on_parse_error(sample_competitor_output, sample_market_output):
    llm = MagicMock()
    llm.call = AsyncMock(return_value=LLMResponse(
        text="not valid json",
        model="claude-test",
        input_tokens=100,
        output_tokens=10,
    ))

    agent = SynthesisAgent(llm_client=llm)
    result, _, _ = await agent.synthesize(
        clarified_idea="test",
        competitor_output=sample_competitor_output,
        market_output=sample_market_output,
    )
    assert result is None


async def test_synthesis_agent_accepts_intake_context(sample_competitor_output, sample_market_output):
    llm = MagicMock()
    llm.call = AsyncMock(return_value=LLMResponse(
        text=MOCK_SYNTHESIS_JSON,
        model="claude-test",
        input_tokens=300,
        output_tokens=200,
    ))

    agent = SynthesisAgent(llm_client=llm)
    result, _, _ = await agent.synthesize(
        clarified_idea="A Korean comics translation tool",
        competitor_output=sample_competitor_output,
        market_output=sample_market_output,
        intake_context="Target market: US manga readers aged 18-35",
    )

    assert isinstance(result, SynthesisOutput)
    call_args = llm.call.call_args
    assert "Target market: US manga readers aged 18-35" in call_args.kwargs["user_prompt"]


async def test_synthesis_agent_includes_competitor_and_market_data_in_prompt(sample_competitor_output, sample_market_output):
    llm = MagicMock()
    llm.call = AsyncMock(return_value=LLMResponse(
        text=MOCK_SYNTHESIS_JSON,
        model="claude-test",
        input_tokens=300,
        output_tokens=200,
    ))

    agent = SynthesisAgent(llm_client=llm)
    await agent.synthesize(
        clarified_idea="A Korean comics translation tool",
        competitor_output=sample_competitor_output,
        market_output=sample_market_output,
    )

    call_args = llm.call.call_args
    user_prompt = call_args.kwargs["user_prompt"]
    assert "Webtoon" in user_prompt
    assert "reddit.com/test" in user_prompt


def test_synthesis_output_has_correct_fields():
    output = SynthesisOutput.model_validate(json.loads(MOCK_SYNTHESIS_JSON))
    assert output.executive_summary
    assert len(output.opportunity_scores) == 6
    assert output.competitive_landscape.competitive_density == "sparse"
    assert len(output.pain_point_priorities) == 1
    assert len(output.segment_analysis) == 1
    assert len(output.key_risks) == 1
    assert output.recommendation == Recommendation.GO
    assert output.recommendation_narrative


def test_synthesis_output_recommendation_enum():
    output = SynthesisOutput.model_validate(json.loads(MOCK_SYNTHESIS_JSON))
    assert output.recommendation == Recommendation.GO
    assert output.recommendation.value == "go"


def test_synthesis_system_prompt_has_go_no_go():
    from src.prompts.synthesis import SYSTEM_PROMPT
    assert "go/no-go" in SYSTEM_PROMPT.lower() or "recommendation" in SYSTEM_PROMPT.lower()


def test_synthesis_prompt_template_has_required_placeholders():
    from src.prompts.synthesis import USER_PROMPT_TEMPLATE
    assert "{clarified_idea}" in USER_PROMPT_TEMPLATE
    assert "{competitor_data}" in USER_PROMPT_TEMPLATE
    assert "{market_data}" in USER_PROMPT_TEMPLATE
    assert "{intake_context}" in USER_PROMPT_TEMPLATE


def test_synthesis_prompt_requires_6_dimensions():
    from src.prompts.synthesis import USER_PROMPT_TEMPLATE
    assert "Market size" in USER_PROMPT_TEMPLATE
    assert "Market growth" in USER_PROMPT_TEMPLATE
    assert "Competition intensity" in USER_PROMPT_TEMPLATE
    assert "Unit economics" in USER_PROMPT_TEMPLATE
    assert "Market timing" in USER_PROMPT_TEMPLATE
